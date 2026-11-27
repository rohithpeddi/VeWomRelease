"""Check, before any GPU time is spent, that every input of the full frozen-agenda run exists.

    python scripts/agentic_full/audit_inputs.py --run $RUN [--write-missing]

Per (cell, dataset): segments listed, segments with an original cache, with a generated candidate
(matched exactly as the runner matches them), with a generated video the Verifier can read, and with
``instance_appearance`` on both sides. Per dataset: calibration coverage (ceiling, frozen floor and
the five cache-edited PP floors, caches and videos) and descriptions. ``--write-missing`` writes the
stem lists of every gap under ``$RUN/audit/``. Exit code 1 when a hard input is missing for more than
``--tolerance`` of a cell's segments.

It stats ~30k paths; run it inside the staging job (or accept a minute of metadata load on a login node).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from evaluation.run_agentic_scoring import _find_dir, generated_video_path, match_candidates
from evaluation.scoring import cache_io

PP_ROLES = ("floor_pp_entry", "floor_pp_exit", "floor_pp_shape", "floor_pp_colour", "floor_pp_teleport")
IA = "instance_appearance.json"


def main(argv: List[str] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--write-missing", action="store_true")
    p.add_argument("--tolerance", type=float, default=0.02, help="allowed fraction of segments without a hard input")
    args = p.parse_args(argv)
    run = args.run
    cells = list(csv.DictReader(open(run / "inputs" / "cells.tsv", encoding="utf-8"), delimiter="\t"))
    desc = json.loads((run / "inputs" / "descriptions.json").read_text(encoding="utf-8")) \
        if (run / "inputs" / "descriptions.json").exists() else {}
    home = Path.home()
    missing: Dict[str, List[str]] = defaultdict(list)
    hard_fail = False

    orig_of: Dict[str, Dict[str, str]] = {}
    for ds in sorted({c["ds"] for c in cells}):
        root = home / "OUTPUTS" / "VideoWorldOOD" / "VideoWorldOODCache" / ds
        orig_of[ds] = {cache_io.stem_of(o): o for o in cache_io.discover_videos(root)}

    print(f"{'cell':34s} {'ds':11s} {'segs':>5s} {'orig':>5s} {'cand':>5s} {'video':>5s} {'IA orig':>7s} {'IA gen':>6s}")
    for c in cells:
        ds, cell = c["ds"], c["cell"]
        stems = Path(c["segments"]).read_text(encoding="utf-8").split()
        gen_root, vid_root = Path(c["gen_cache"]), Path(c["gen_videos"])
        orig_root = home / "OUTPUTS" / "VideoWorldOOD" / "VideoWorldOODCache" / ds
        gen_ids = cache_io.discover_videos(gen_root)
        cands, _ = match_candidates(list(orig_of[ds].values()), gen_ids)
        n = dict(orig=0, cand=0, video=0, ia_o=0, ia_g=0)
        for s in stems:
            o = orig_of[ds].get(s)
            if o is None:
                missing[f"{cell}__{ds}__no_original"].append(s)
                continue
            n["orig"] += 1
            if (orig_root / o / IA).exists():
                n["ia_o"] += 1
            else:
                missing[f"{ds}__no_ia_original"].append(s)
            gens = cands.get(o, [])
            if not gens:
                missing[f"{cell}__{ds}__no_candidate"].append(s)
                continue
            n["cand"] += 1
            g = gens[0]
            if generated_video_path(vid_root, g) is not None:
                n["video"] += 1
            else:
                missing[f"{cell}__{ds}__no_video"].append(g)
            if (gen_root / g / IA).exists():
                n["ia_g"] += 1
            else:
                missing[f"{cell}__{ds}__no_ia_generated"].append(g)
        print(f"{cell:34s} {ds:11s} {len(stems):5d} {n['orig']:5d} {n['cand']:5d} {n['video']:5d} {n['ia_o']:7d} {n['ia_g']:6d}")
        if n["cand"] and n["video"] < (1 - args.tolerance) * n["cand"]:
            hard_fail = True

    print()
    print(f"{'calibration':16s} {'ds':11s} {'segs':>5s} {'cache':>6s} {'IA':>5s} {'video':>6s}")
    for ds in sorted({c["ds"] for c in cells}):
        f = run / "inputs" / f"segments_agenda_{ds}.txt"
        stems = f.read_text(encoding="utf-8").split() if f.exists() else []
        for role in ("ceiling", "floor_frozen") + PP_ROLES:
            croot, vroot = run / "cal" / ds / role, run / "calvids" / ds / role
            nc = ni = nv = 0
            for s in stems:
                d = _find_dir(croot, s)
                if d is None:
                    missing[f"cal__{ds}__{role}__no_cache"].append(s)
                else:
                    nc += 1
                    ni += (d / IA).exists()
                if (vroot / f"{s}.mp4").exists():
                    nv += 1
                else:
                    missing[f"cal__{ds}__{role}__no_video"].append(s)
            print(f"{role:16s} {ds:11s} {len(stems):5d} {nc:6d} {ni:5d} {nv:6d}")
            if role in ("ceiling", "floor_frozen") and nc < (1 - args.tolerance) * len(stems):
                hard_fail = True
        nd = sum(1 for s in stems if desc.get(s))
        print(f"{'descriptions':16s} {ds:11s} {len(stems):5d} {nd:6d}")

    if args.write_missing:
        out = run / "audit"
        out.mkdir(parents=True, exist_ok=True)
        for k, v in missing.items():
            (out / f"{k}.txt").write_text("\n".join(v) + "\n", encoding="utf-8")
        print(f"\nwrote {len(missing)} gap lists to {out}")
    print("AUDIT_FAIL" if hard_fail else "AUDIT_OK")
    return 1 if hard_fail else 0


if __name__ == "__main__":
    sys.exit(main())
