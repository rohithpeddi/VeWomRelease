#!/usr/bin/env python
"""The TEST set for the Qwen3-VL-8B Physion runs: captioning + anomaly detection.

Train and test are split by SCENE (``make_splits.py``, §2.5): no scene is on both sides, and
the untouched generator (Hailuo 2.3) never appears in training.  Test is reported per cell:

    test-scene   unseen scenes, seen generators
    test-both    unseen scenes, unseen generator    <- the primary cell
    test-gen     training scenes, unseen generator
    test-combo   held-out (mechanism, object) combinations

Evaluation rows are built on FULL clips (no crop) and ask the four questions a user of the
model would ask, each with a metric that does not depend on the partial annotations being
exhaustive:

    verdict      every clip, glitched AND clean   -> detection (anomalous?), category, severity
    salient_one  glitched clips with a timed event -> localisation within tau, category
    contrast     clean x glitched same-scene pairs -> which clip is implausible
    caption      clips with a caption              -> ROUGE-L / token F1 against the caption

Two sets are written:
    test.jsonl       stratified by cell x task (the numbers you report)
    test_mini.jsonl  a fixed subset of test.jsonl, evaluated inside the training loop

Clean clips are sampled with priority for ``verdict``: the dataset is 91 % glitched, and a
detection metric on an unbalanced sample would reward "always anomalous".
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.physion.build_mixture import (_event_from_item, build_target,  # noqa: E402
                                           caption_rows, target_event)
from training.physics.contracts import OBSERVED_ONLY, load_contract, parse  # noqa: E402
from training.physics.rows import Row, iter_jsonl, write_rows  # noqa: E402

TEST_CELLS = ("test-scene", "test-both", "test-gen", "test-combo")


def verdict_row(clip: Dict[str, Any], info: Dict[str, Any]) -> Optional[Row]:
    dur = float(clip.get("duration_s") or 0.0)
    glitched = bool(clip.get("has_glitches"))
    sev = clip.get("clip_severity")
    if glitched and (sev is None or int(sev) < 1):
        return None
    return Row(row_id="%s#verdict" % clip["video_id"], schema_id="verdict",
               tier=("C" if glitched else "N"), video_ids=[clip["video_id"]],
               video_paths=[clip.get("filename", "")], scene_id=clip.get("scene_id", ""),
               generator=clip.get("generator", ""), split=info.get("split", ""),
               cell=info.get("cell", ""), duration_s=dur, clip_duration_s=dur,
               clip_severity=(int(sev) if glitched else 0),
               dominant_category=(clip.get("clip_category") if glitched else None),
               flags={"negative_source": "weak" if not glitched else "none"})


def salient_row(clip: Dict[str, Any], info: Dict[str, Any]) -> Optional[Row]:
    if not clip.get("has_glitches"):
        return None
    events = [e for e in (_event_from_item(i, clip) for i in clip.get("items") or []) if e]
    if not any(e.t is not None and e.severity is not None for e in events):
        return None
    dur = float(clip.get("duration_s") or 0.0)
    row = Row(row_id="%s#salient_one" % clip["video_id"], schema_id="salient_one", tier="A",
              video_ids=[clip["video_id"]], video_paths=[clip.get("filename", "")],
              scene_id=clip.get("scene_id", ""), generator=clip.get("generator", ""),
              split=info.get("split", ""), cell=info.get("cell", ""), duration_s=dur,
              clip_duration_s=dur, events=events, supervises_explanation=False,
              clip_severity=clip.get("clip_severity"),
              dominant_category=clip.get("clip_category"))
    return row


def contrast_row(pair: Dict[str, Any], clips: Dict[str, Dict[str, Any]],
                 rng: random.Random) -> Optional[Row]:
    """Clean x glitched siblings.  The glitched clip is placed at A or B at RANDOM (seeded):
    the training rows always put it at B, and a test that did the same would reward "B"."""
    g = clips.get(pair["glitched"]["video_id"])
    c = clips.get(pair["clean"]["video_id"])
    if g is None or c is None:
        return None
    events = [e for e in (_event_from_item(i, g) for i in g.get("items") or []) if e]
    events = [e for e in events if e.t is not None and e.severity is not None]
    if not events:
        return None          # the answer names the event; a witness-free pair has no target
    swap = rng.random() < 0.5
    order = [g, c] if swap else [c, g]
    dur = float(g.get("duration_s") or 0.0)
    return Row(row_id="%s#contrast_test" % pair["pair_id"], schema_id="contrast", tier="K",
               video_ids=[x["video_id"] for x in order],
               video_paths=[x.get("filename", "") for x in order],
               scene_id=pair.get("scene_id", ""),
               generator="%s|%s" % (order[0].get("generator"), order[1].get("generator")),
               split="test", cell=(pair.get("cells") or ["test"])[-1],
               duration_s=dur, clip_duration_s=dur, events=events,
               implausible=("A" if swap else "B"), supervises_explanation=False)


def build(labels: Sequence[Dict[str, Any]], splits: Dict[str, Any],
          pairs: Sequence[Dict[str, Any]], *, per_cell: Dict[str, int], mini_frac: float,
          seed: int) -> Dict[str, List[Row]]:
    rng = random.Random(seed)
    videos = splits.get("videos") or {}
    clips = {c["video_id"]: c for c in labels}
    by_cell_task: Dict[str, Dict[str, List[Row]]] = defaultdict(lambda: defaultdict(list))

    for clip in labels:
        info = videos.get(clip["video_id"]) or {}
        cell = info.get("cell")
        if cell not in TEST_CELLS:
            continue
        v = verdict_row(clip, info)
        if v is not None:
            by_cell_task[cell]["verdict_clean" if v.tier == "N" else "verdict_glitched"].append(v)
        s = salient_row(clip, info)
        if s is not None:
            by_cell_task[cell]["salient_one"].append(s)
        for cap in caption_rows(clip, info):
            by_cell_task[cell]["caption"].append(cap)

    for pair in pairs:
        cells = set(pair.get("cells") or [])
        if not cells or not cells <= set(TEST_CELLS):
            continue
        row = contrast_row(pair, clips, rng)
        if row is None:
            continue
        cell = "test-both" if "test-both" in cells else sorted(cells)[0]
        row.cell = cell
        by_cell_task[cell]["contrast"].append(row)

    test: List[Row] = []
    for cell, tasks in sorted(by_cell_task.items()):
        for task, rows in sorted(tasks.items()):
            rows = sorted(rows, key=lambda r: r.row_id)
            rng.shuffle(rows)
            test.extend(rows[: per_cell.get(task, 0)])

    # The mini set: a fixed fraction of EVERY (cell, task) stratum, so the in-loop curve
    # covers the same mix as the reported numbers.
    mini: List[Row] = []
    strata: Dict[tuple, List[Row]] = defaultdict(list)
    for r in test:
        task = r.schema_id + ("_clean" if r.schema_id == "verdict" and r.tier == "N" else "")
        strata[(r.cell, task)].append(r)
    for key in sorted(strata):
        rows = strata[key]
        mini.extend(rows[: max(1, int(round(len(rows) * mini_frac)))])
    return {"test": test, "test_mini": mini}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=20260927)
    ap.add_argument("--mini-frac", type=float, default=0.3)
    ap.add_argument("--verdict-glitched", type=int, default=100)
    ap.add_argument("--verdict-clean", type=int, default=100)
    ap.add_argument("--salient", type=int, default=100)
    ap.add_argument("--caption", type=int, default=60)
    ap.add_argument("--contrast", type=int, default=60)
    args = ap.parse_args(argv)

    labels = list(iter_jsonl(Path(args.labels)))
    with open(args.splits, "r", encoding="utf-8") as f:
        splits = json.load(f)
    pairs = list(iter_jsonl(Path(args.pairs)))
    per_cell = {"verdict_glitched": args.verdict_glitched, "verdict_clean": args.verdict_clean,
                "salient_one": args.salient, "caption": args.caption, "contrast": args.contrast}
    sets = build(labels, splits, pairs, per_cell=per_cell, mini_frac=args.mini_frac,
                 seed=args.seed)

    contract = load_contract()
    out = Path(args.out_dir)
    report: Dict[str, Any] = {}
    for name, rows in sets.items():
        # every gold row must be expressible as a valid answer, or its metric is meaningless
        bad = 0
        for r in rows:
            settled = copy.deepcopy(r)                          # build_target settles in place
            target = build_target(settled, contract)
            if not parse(target, schema_id=r.schema_id, duration_s=r.duration_s,
                         contract=contract, explanation=settled.supervises_explanation).valid:
                bad += 1
        write_rows(rows, out / ("%s.jsonl" % name))
        report[name] = {"rows": len(rows), "invalid_gold": bad,
                        "by_cell_task": dict(Counter("%s|%s%s" % (
                            r.cell, r.schema_id,
                            "_clean" if (r.schema_id == "verdict" and r.tier == "N") else "")
                            for r in rows))}
    with open(out / "eval_sets_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
