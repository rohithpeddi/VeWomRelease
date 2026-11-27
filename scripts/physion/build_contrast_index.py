#!/usr/bin/env python
"""Clean × glitched same-scene pairs (``setup/MLLM_FT_PHYSICS.md`` §2.1, §2.6, §4.2).

606 scenes hold both a clean and a glitched rendering, giving **2,293 same-scene pairs**; 740 of
the 824 clean clips have a glitched sibling.  These pairs are the single most useful thing in
the dataset for the question the design is actually asking, because the two sides show the *same
intended content* — so a model that picks the implausible one is not picking the one that looks
more like a generator's output.

The index is used twice and the two uses must not touch:

* ``contrast`` / ``pairwise`` **training** rows (§4.2, tier K) — train scenes only;
* the challenge-set **matched pairs** block (§2.6) — test scenes only, and only where both
  sides are seen generators or both are untouched, so that a pair never hands the model the
  generator as the answer.

Every pair is tagged with its viewpoint (``ego`` ids start ``P<digits>_``; the rest are the
64-hex WISA exocentric ids) and both generators, because §6.3 requires every block to be
reported per generator.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.physics.contracts import load_contract  # noqa: E402
from training.physics.rows import iter_jsonl, write_jsonl  # noqa: E402

EGO_RE = re.compile(r"^P\d+_", re.IGNORECASE)


def viewpoint(scene_id: str) -> str:
    return "ego" if EGO_RE.match(scene_id or "") else "exo"


def build(labels: Sequence[Dict[str, Any]], splits: Optional[Dict[str, Any]],
          contract: Dict[str, Any]) -> Dict[str, Any]:
    untouched = {k for k, v in (contract.get("generators") or {}).items() if not v.get("seen")}
    by_scene: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(
        lambda: {"clean": [], "glitched": []})
    for row in labels:
        side = "glitched" if row.get("has_glitches") else "clean"
        by_scene[row.get("scene_id", "")][side].append(row)

    video_info = (splits or {}).get("videos") or {}
    pairs: List[Dict[str, Any]] = []
    stats = Counter()
    clean_with_sibling = set()

    for scene, sides in sorted(by_scene.items()):
        if not sides["clean"] or not sides["glitched"]:
            continue
        stats["scenes_with_both"] += 1
        for clean in sides["clean"]:
            for glitched in sides["glitched"]:
                clean_with_sibling.add(clean["video_id"])
                gc, gg = clean.get("generator"), glitched.get("generator")
                same_family = (gc in untouched) == (gg in untouched)
                clean_info = video_info.get(clean["video_id"]) or {}
                glitched_info = video_info.get(glitched["video_id"]) or {}
                # A pair is a training row only when BOTH sides are training clips.  One clean
                # sibling rendered by the untouched generator would put Hailuo in `train`
                # through the back door, and the hold-out would be gone without anything in the
                # per-clip bookkeeping looking wrong (§2.5).
                split = glitched_info.get("split") or clean_info.get("split") or ""
                cells = {c for c in (clean_info.get("cell"), glitched_info.get("cell")) if c}
                both_in = (lambda *names: bool(cells) and cells <= set(names))
                pairs.append({
                    "pair_id": "%s__%s__%s" % (scene, clean["video_id"], glitched["video_id"]),
                    "scene_id": scene,
                    "viewpoint": viewpoint(scene),
                    "clean": {"video_id": clean["video_id"], "generator": gc,
                              "filename": clean.get("filename"),
                              "duration_s": clean.get("duration_s")},
                    "glitched": {"video_id": glitched["video_id"], "generator": gg,
                                 "filename": glitched.get("filename"),
                                 "duration_s": glitched.get("duration_s"),
                                 "category": glitched.get("clip_category"),
                                 "severity": glitched.get("clip_severity"),
                                 "n_items": glitched.get("n_items")},
                    "split": split,
                    "cells": sorted(cells),
                    # §2.6: a challenge pair may not let the generator identify the answer —
                    # both sides seen, or both untouched.
                    "challenge_eligible": bool(same_family and
                                               both_in("test-scene", "test-both", "test-combo")),
                    "train_eligible": both_in("train"),
                    "dev_eligible": both_in("dev"),
                    "timed": any(i.get("t") is not None or i.get("whole_clip")
                                 for i in (glitched.get("items") or [])),
                })
                stats["pairs"] += 1
                stats["ego_pairs" if viewpoint(scene) == "ego" else "exo_pairs"] += 1
                if pairs[-1]["challenge_eligible"]:
                    stats["challenge_eligible"] += 1
                if pairs[-1]["train_eligible"]:
                    stats["train_eligible"] += 1

    stats["clean_clips_with_sibling"] = len(clean_with_sibling)
    stats["clean_clips_total"] = sum(1 for r in labels if not r.get("has_glitches"))
    return {"pairs": pairs, "stats": dict(stats)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--splits", default=None, help="splits.json; without it pairs carry no cell")
    ap.add_argument("--out", required=True, help="pairs.jsonl")
    ap.add_argument("--report", default=None)
    args = ap.parse_args(argv)

    labels = list(iter_jsonl(Path(args.labels)))
    splits = None
    if args.splits:
        with open(args.splits, "r", encoding="utf-8") as f:
            splits = json.load(f)

    result = build(labels, splits, load_contract())
    write_jsonl(result["pairs"], Path(args.out))
    report = {"written": len(result["pairs"]), "stats": result["stats"],
              "expected_from_design": {"scenes_with_both": 606, "pairs": 2293,
                                       "clean_clips_with_sibling": 740,
                                       "clean_clips_total": 824,
                                       "note": "§2.1 as inspected on 2026-09-19; a mismatch "
                                               "means the label compile changed, not the data"}}
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
