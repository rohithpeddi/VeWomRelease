#!/usr/bin/env python3
"""
Compile per-segment anchors (floor / ceiling per metric) from the score
reports of the anchor cells.

Inputs are ordinary ``evaluation.run_scoring`` reports written with
``--anchor-role`` (raw, unanchored scores):

- ``--ceiling``          reports of the re-encoded-original cell
- ``--floor-frozen``     reports of the frozen-context-frame cell
- ``--floor-mismatch``   reports of the cross-stem re-pairing

At least one ceiling and one floor are required; when both floors exist
the floor is the LOWER score per stem and metric. The output is consumed
by ``run_scoring --anchors`` (see ``evaluation/scoring/anchors.py``).

Usage::

    python scripts/build_anchors.py --dataset oops \\
        --ceiling results/anchors/scores_oops_anchor_ceiling.json \\
        --floor-frozen results/anchors/scores_oops_anchor_frozen.json \\
        --floor-mismatch results/anchors/scores_oops_anchor_mismatch.json \\
        --output results/anchors/anchors_oops.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.scoring.anchors import compile_anchors  # noqa: E402


def _load(paths: Sequence[Path], role: str) -> List[dict]:
    out = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            rep = json.load(f)
        if rep.get("anchors_file"):
            raise SystemExit(f"{p} was scored WITH anchors - anchor cells "
                             f"must be scored raw.")
        declared = rep.get("anchor_role")
        if declared and declared != role:
            raise SystemExit(f"{p} declares anchor_role={declared!r}, "
                             f"passed as {role}")
        if rep.get("window", {}).get("skip_gen_frames") or \
                rep.get("window", {}).get("skip_s"):
            print(f"WARNING: {p} was scored on a skipped window - anchors "
                  f"only apply to reports scored on the same window.",
                  file=sys.stderr)
        out.append(rep)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ceiling", type=Path, nargs="+", required=True)
    ap.add_argument("--floor-frozen", type=Path, nargs="*", default=[])
    ap.add_argument("--floor-mismatch", type=Path, nargs="*", default=[])
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args(argv)

    roles: Dict[str, List[dict]] = {"ceiling": _load(args.ceiling, "ceiling")}
    if args.floor_frozen:
        roles["floor_frozen"] = _load(args.floor_frozen, "floor_frozen")
    if args.floor_mismatch:
        roles["floor_mismatch"] = _load(args.floor_mismatch, "floor_mismatch")
    if len(roles) < 2:
        ap.error("need at least one of --floor-frozen / --floor-mismatch")

    # Refuse to mix weights files across roles: metric params (tau etc.)
    # live in the weights and change raw scores.
    shas = {
        (r.get("provenance") or {}).get("weights_sha256")
        for reps in roles.values() for r in reps
    }
    shas.discard(None)
    if len(shas) > 1:
        raise SystemExit(f"anchor reports were scored with different weights "
                         f"files: {sorted(shas)}")

    anchors = compile_anchors(roles, dataset=args.dataset)
    anchors["source_weights_sha256"] = next(iter(shas)) if shas else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(anchors, f, indent=1)

    g = anchors["global"]
    print(f"anchors for {anchors['num_stems']} stems -> {args.output}")
    print(f"{'metric':44s} {'floor':>7s} {'ceil':>7s} {'span':>7s} {'n':>5s}")
    for m in sorted(g["ceiling"]):
        if m in g["floor"]:
            print(f"{m:44s} {g['floor'][m]:7.3f} {g['ceiling'][m]:7.3f} "
                  f"{g['ceiling'][m] - g['floor'][m]:7.3f} "
                  f"{g['num_stems'].get(m, 0):5d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
