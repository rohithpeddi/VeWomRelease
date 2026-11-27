#!/usr/bin/env python
"""Scene × generator splits and the held-out cells (``setup/MLLM_FT_PHYSICS.md`` §2.5).

    scenes          70 / 10 / 20  train / dev / test, by a stable hash of the SCENE id
    seen generators Sora 2, Kling 2.5, Veo 3.1 Fast, Wan 2.2
    untouched       Hailuo 2.3 — no selection, no calibration, no parser example, no curriculum

    cell         scene split   generator     used for
    train        train         seen          gradient steps
    dev          dev           seen          selection, thresholds, budgets (§6.4)
    test-scene   test          seen          unseen scenes, seen generator
    test-both    test          untouched     THE PRIMARY CELL
    test-gen     train/dev     untouched     secondary, read once
    test-combo   test          seen/untouched  held-out (mechanism, entity.class) cells

2,146 of 2,714 scenes are rendered by more than one generator, so splitting on the CLIP would
put the same scene on both sides of the test boundary and the generalisation number would be a
memorisation number.  The scene is the unit.

``test-combo`` (claim 5) removes 10 ``(mechanism, entity.class)`` cells with at least 8 clips in
test scenes from ``train`` and ``dev`` **entirely** — familiar mechanisms on objects never seen
with them.  Removal is by clip, and a clip lands in ``test-combo`` only if it is in a test scene:
a removed train clip is dropped, not smuggled into the test set.

Invariants checked before anything is written (each one an error, not a warning):
  * no scene appears in two splits;
  * no untouched-generator clip is in ``train`` or ``dev``;
  * no ``test-combo`` (mechanism, class) pair survives in ``train`` or ``dev``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.physics.contracts import load_contract  # noqa: E402
from training.physics.rows import iter_jsonl  # noqa: E402

SPLITS = ("train", "dev", "test")
CELLS = ("train", "dev", "test-scene", "test-both", "test-gen", "test-combo")


def scene_split(scene_id: str, *, salt: str, fractions: Sequence[float]) -> str:
    """A stable hash, not a shuffle: re-running the build, or adding clips, must not move a
    scene across the boundary."""
    h = hashlib.sha1(("%s|%s" % (salt, scene_id)).encode("utf-8")).hexdigest()
    x = int(h[:12], 16) / float(16 ** 12)
    acc = 0.0
    for name, frac in zip(SPLITS, fractions):
        acc += frac
        if x < acc:
            return name
    return SPLITS[-1]


def seen_generators(contract: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    gens = contract.get("generators") or {}
    seen = [k for k, v in gens.items() if v.get("seen")]
    untouched = [k for k, v in gens.items() if not v.get("seen")]
    return sorted(seen), sorted(untouched)


def cell_of(split: str, generator: str, untouched: Sequence[str]) -> str:
    if generator in untouched:
        return "test-both" if split == "test" else "test-gen"
    return {"train": "train", "dev": "dev", "test": "test-scene"}[split]


def combo_cells(labels: Sequence[Dict[str, Any]], assignment: Dict[str, str], *,
                n_cells: int, min_clips: int) -> List[Tuple[str, str]]:
    """The 10 ``(mechanism, entity.class)`` cells to hold out (§2.5).

    Counted on TEST scenes, because a cell that is rare in test cannot support a claim; ordered
    by size and then lexically so the choice is reproducible and not a function of file order.
    """
    counts: Dict[Tuple[str, str], set] = defaultdict(set)
    for row in labels:
        if assignment.get(row.get("scene_id", "")) != "test":
            continue
        for item in row.get("items") or []:
            mech = item.get("mechanism")
            cls = (item.get("entity") or {}).get("class")
            if mech and cls:
                counts[(mech, cls)].add(row["video_id"])
    eligible = sorted(((len(v), k) for k, v in counts.items() if len(v) >= min_clips),
                      key=lambda x: (-x[0], x[1]))
    return [k for _, k in eligible[:n_cells]]


def row_combos(row: Dict[str, Any]) -> set:
    out = set()
    for item in row.get("items") or []:
        mech = item.get("mechanism")
        cls = (item.get("entity") or {}).get("class")
        if mech and cls:
            out.add((mech, cls))
    return out


def build(labels: Sequence[Dict[str, Any]], contract: Dict[str, Any], *, salt: str,
          fractions: Sequence[float], n_combo: int, min_combo_clips: int) -> Dict[str, Any]:
    seen, untouched = seen_generators(contract)
    scenes = sorted({r.get("scene_id", "") for r in labels})
    assignment = {s: scene_split(s, salt=salt, fractions=fractions) for s in scenes}

    combos = combo_cells(labels, assignment, n_cells=n_combo, min_clips=min_combo_clips)
    combo_set = set(combos)

    by_video: Dict[str, Dict[str, Any]] = {}
    counts: Counter = Counter()
    dropped_for_combo = 0
    for row in labels:
        scene = row.get("scene_id", "")
        gen = row.get("generator") or "unknown"
        split = assignment.get(scene, "train")
        cell = cell_of(split, gen, untouched)
        hits = row_combos(row) & combo_set
        if hits:
            if split == "test":
                cell = "test-combo"
            else:
                dropped_for_combo += 1
                continue            # removed from train and dev ENTIRELY (§2.5)
        by_video[row["video_id"]] = {"scene_id": scene, "generator": gen, "split": split,
                                     "cell": cell,
                                     "combo": sorted("%s|%s" % (m, c) for m, c in hits) or None}
        counts[cell] += 1

    out = {
        "version": "physics_splits_v1",
        "contract": contract.get("version"),
        "salt": salt,
        "fractions": list(fractions),
        "seen_generators": seen,
        "untouched_generators": untouched,
        "scene_split": assignment,
        "videos": by_video,
        "test_combo_cells": ["%s|%s" % (m, c) for m, c in combos],
        "counts": dict(counts),
        "dropped_for_combo": dropped_for_combo,
        "n_scenes": len(scenes),
        "scenes_per_split": dict(Counter(assignment.values())),
    }
    _check(out)
    return out


def _check(splits: Dict[str, Any]) -> None:
    untouched = set(splits["untouched_generators"])
    combos = set(splits["test_combo_cells"])
    for vid, info in splits["videos"].items():
        if info["cell"] in ("train", "dev") and info["generator"] in untouched:
            raise AssertionError("%s: untouched generator %s in %s — the hold-out is gone"
                                 % (vid, info["generator"], info["cell"]))
        if info["cell"] in ("train", "dev") and (info.get("combo") or []):
            raise AssertionError("%s: held-out combination %s survives in %s"
                                 % (vid, info["combo"], info["cell"]))
        if splits["scene_split"][info["scene_id"]] != info["split"]:
            raise AssertionError("%s: scene/clip split disagreement" % vid)
    if not combos:
        print("WARNING: no test-combo cells met the size floor; claim 5 has no evidence cell",
              file=sys.stderr)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True, help="physion_labels.jsonl from compile_labels.py")
    ap.add_argument("--out", required=True, help="splits.json")
    ap.add_argument("--salt", default="physics_v1",
                    help="changing this reshuffles every scene; it is part of the result")
    ap.add_argument("--fractions", default="0.7,0.1,0.2")
    ap.add_argument("--n-combo-cells", type=int, default=10)
    ap.add_argument("--min-combo-clips", type=int, default=8)
    args = ap.parse_args(argv)

    labels = list(iter_jsonl(Path(args.labels)))
    fractions = [float(x) for x in args.fractions.split(",")]
    splits = build(labels, load_contract(), salt=args.salt, fractions=fractions,
                   n_combo=args.n_combo_cells, min_combo_clips=args.min_combo_clips)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    print(json.dumps({k: splits[k] for k in
                      ("counts", "scenes_per_split", "test_combo_cells", "dropped_for_combo",
                       "n_scenes")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
