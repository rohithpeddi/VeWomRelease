"""Build the cell table, segment lists and task files of the full frozen-agenda run.

    python scripts/agentic_full/make_tasks.py --run $RUN --groups $RUN/inputs/segment_groups.json \\
        [--steering] [--seg-per-score-shard 25] [--seg-per-agenda-shard 8]

Writes under ``$RUN``:

* ``inputs/segments_<ds>.txt``            original stems scored in this run (Groups A and B, + C with
                                          --steering), one per line
* ``inputs/segments_group_<X>_<ds>.txt``  the same per group, for the analysis
* ``inputs/cells.tsv``                    one row per (cell, dataset): roots, frame rate, segment list
* ``tasks/agenda.tsv``                    Phase A shards (one agenda per segment, shared by every cell)
* ``tasks/score.tsv``                     Phase B shards per (cell, dataset)
* ``inputs/stage_ia.tsv``                 cache roots (+ video roots) that need ``instance_appearance``

Cells: the four closed cells (Group A), Wan-VACE with the Full stack and Cosmos3 without steering
modules under the six conditioning arms (Groups A and B; the Group A open cells are the baseline and
detection rows of these), and with --steering the remaining module stacks on Group C. Cluster
directories still use the pre-rename arm name ``cinematic`` for the baseline arm.

``cosmos_all-<arm>`` cells (added 2026-11-23) score Cosmos3 with its default plugin set, variant
``all`` (TeDiO+BachVid): the Cosmos3 videos evaluated in the benchmark
(``phase2_from_records.OPEN_VARIANT``). Only the datasets in ``COSMOS_ALL_DATASETS`` get them, since a
cell needs complete tool caches before its tasks are planned (CaptainCook4D has none for ``all`` yet).

Only listings are read (no cache contents), so this is safe on a login node.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

H = Path(os.environ.get("HOME", "~")).expanduser()
V = H / "OUTPUTS" / "VideoWorldOOD"
C = V / "VideoWorldOODCache"
G = H / "OUTPUTS" / "VideoGeneration"
DATASETS = ("oops", "captaincook")
ARMS = ("baseline", "detection_text", "event_text", "anticipation_text", "interaction_chunked", "sg_chunked")
ARM_DIR = {"baseline": "cinematic"}          # generation/cache directories predate the rename
CLOSED = (("zero_shot", "wan2.7", 30), ("zero_shot", "pixverse", 24),
          ("detection", "wan2.7", 30), ("detection", "pixverse", 24))
CLOSED_DS = {"oops": "OOPS", "captaincook": "CaptainCook"}
WAN_FULL = "tedio+bachvid+memalign"
# steering stacks not already covered by the conditioning cells (Full / plugin-free anticipation)
WAN_STEER = ("baseline", "tedio", "tedio+bachvid")
COS_STEER = ("tedio", "memalign_diagnose", "all", "bachvid")
# datasets whose Cosmos3 variant-"all" videos have complete tool caches (add one only once its caches are
# built: a planned task over a missing or partial cache root would finish with too few candidates)
COSMOS_ALL_DATASETS = ("oops",)

_ORIG = re.compile(r"^(?P<stem>ood_[a-z]+_\d+_seg\d+_[0-9p]+_[0-9p]+)_[0-9a-f]{8}_original$")


def original_stems(ds: str) -> Dict[str, List[str]]:
    """{seg base: [stems]} from the original cache directory names."""
    out: Dict[str, List[str]] = {}
    for p in sorted((C / ds).iterdir()):
        m = _ORIG.match(p.name)
        if m:
            stem = m.group("stem")
            base = re.match(r"^(ood_[a-z]+_\d+_seg\d+)", stem).group(1)
            out.setdefault(base, []).append(stem)
    return out


def cells(steering: bool) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for ds in DATASETS:
        for setting, model, fps in CLOSED:
            rows.append(dict(cell=f"closed-{setting}-{model}", family="closed", ds=ds, setting=setting,
                             generator=model, gen_fps=fps, groups="A",
                             gen_cache=V / "ClosedVideoWorldOODCache_fs3" / setting / model / ds,
                             gen_videos=V / "VideoGeneration" / "ClosedVideoExtend" / setting / model / CLOSED_DS[ds]))
        for arm in ARMS:
            d = ARM_DIR.get(arm, arm)
            rows.append(dict(cell=f"wan-{arm}", family="wan", ds=ds, setting=arm, generator="wan2.2",
                             gen_fps=16, groups="AB",
                             gen_cache=C / "paper_ablation" / d / WAN_FULL / "1" / ds,
                             gen_videos=V / "VideoGeneration" / "paper_ablation" / d / WAN_FULL / "1" / ds))
            rows.append(dict(cell=f"cosmos-{arm}", family="cosmos", ds=ds, setting=arm, generator="cosmos3",
                             gen_fps=24, groups="AB",
                             gen_cache=C / "anticipation_guided_cosmos3" / d / "baseline" / "1" / ds,
                             gen_videos=G / "anticipation_guided_cosmos3" / d / "baseline" / "1" / ds))
            if ds in COSMOS_ALL_DATASETS:
                rows.append(dict(cell=f"cosmos_all-{arm}", family="cosmos_all", ds=ds, setting=arm,
                                 generator="cosmos3", gen_fps=24, groups="AB",
                                 gen_cache=C / "anticipation_guided_cosmos3" / d / "all" / "1" / ds,
                                 gen_videos=G / "anticipation_guided_cosmos3" / d / "all" / "1" / ds))
        if steering:
            for stack in WAN_STEER:
                rows.append(dict(cell=f"wan-steer-{stack}", family="wan_steer", ds=ds, setting="anticipation_text",
                                 generator="wan2.2", gen_fps=16, groups="C",
                                 gen_cache=C / "paper_ablation" / "anticipation_text" / stack / "1" / ds,
                                 gen_videos=V / "VideoGeneration" / "paper_ablation" / "anticipation_text" / stack / "1" / ds))
            for stack in COS_STEER:
                rows.append(dict(cell=f"cosmos-steer-{stack}", family="cosmos_steer", ds=ds, setting="anticipation_text",
                                 generator="cosmos3", gen_fps=24, groups="C",
                                 gen_cache=C / "plugin_ablation_cosmos3" / stack / ds,
                                 gen_videos=G / "plugin_ablation_cosmos3_view" / stack / ds))
    return rows


def shards(n_items: int, per: int) -> int:
    return max(1, math.ceil(n_items / max(1, per)))


def main(argv: List[str] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--groups", type=Path, required=True, help="figures/specs/segment_groups.json of the paper")
    p.add_argument("--steering", action="store_true")
    p.add_argument("--seg-per-score-shard", type=int, default=25)
    p.add_argument("--seg-per-agenda-shard", type=int, default=8)
    args = p.parse_args(argv)

    groups = json.loads(args.groups.read_text(encoding="utf-8"))
    inputs, tasks = args.run / "inputs", args.run / "tasks"
    inputs.mkdir(parents=True, exist_ok=True)
    tasks.mkdir(parents=True, exist_ok=True)

    stems_of: Dict[Tuple[str, str], List[str]] = {}
    for ds in DATASETS:
        by_base = original_stems(ds)
        b_stems = set(groups["group_B"]["stems"][ds])
        per_group = {
            "A": sorted({s for base in groups["group_A"][ds] for s in by_base.get(base, [])}),
            "B": sorted(b_stems),
            "C": sorted({s for base in groups["group_C"][ds] for s in by_base.get(base, [])}),
        }
        missing = {g: [b for b in groups[f"group_{g}"][ds] if b not in by_base] for g in ("A", "C")}
        for g, stems in per_group.items():
            (inputs / f"segments_group_{g}_{ds}.txt").write_text("\n".join(stems) + "\n", encoding="utf-8")
            stems_of[(g, ds)] = stems
        multi = [b for b in groups["group_A"][ds] if len(by_base.get(b, [])) > 1]
        print(f"{ds}: A={len(per_group['A'])} B={len(per_group['B'])} C={len(per_group['C'])} stems "
              f"(A bases without an original cache: {len(missing['A'])}; bases with >1 stem: {len(multi)})")

    rows = cells(args.steering)
    seg_files: Dict[Tuple[str, str], Path] = {}
    for ds in DATASETS:
        for key in ("A", "AB", "C"):
            stems = sorted({s for g in key for s in stems_of[(g, ds)]})
            f = inputs / f"segments_{key}_{ds}.txt"
            f.write_text("\n".join(stems) + "\n", encoding="utf-8")
            seg_files[(key, ds)] = f
    all_keys = ("AB", "C") if args.steering else ("AB",)

    with open(inputs / "cells.tsv", "w", encoding="utf-8") as f:
        f.write("cell\tfamily\tds\tsetting\tgenerator\tgen_fps\tgroups\tgen_cache\tgen_videos\tsegments\texists\n")
        for r in rows:
            ok = Path(r["gen_cache"]).is_dir() and Path(r["gen_videos"]).is_dir()
            f.write("\t".join(str(r[k]) for k in ("cell", "family", "ds", "setting", "generator", "gen_fps",
                                                   "groups", "gen_cache", "gen_videos"))
                    + f"\t{seg_files[(r['groups'], r['ds'])]}\t{int(ok)}\n")
            if not ok:
                print(f"WARNING: missing root for {r['cell']} / {r['ds']}: {r['gen_cache']} | {r['gen_videos']}")

    n_agenda = n_score = 0
    with open(tasks / "agenda.tsv", "w", encoding="utf-8") as f:
        f.write("#tid\tcell\tds\tsetting\tgenerator\tgen_fps\tgen_cache\tgen_videos\tids_file\tshard\n")
        for ds in DATASETS:
            stems = sorted({s for k in all_keys for s in seg_files[(k, ds)].read_text().split()})
            fids = inputs / f"segments_agenda_{ds}.txt"
            fids.write_text("\n".join(stems) + "\n", encoding="utf-8")
            n = shards(len(stems), args.seg_per_agenda_shard)
            for i in range(n):
                f.write(f"agenda__{ds}__s{i:03d}of{n:03d}\tagenda\t{ds}\t-\t-\t-\t-\t-\t{fids}\t{i}/{n}\n")
                n_agenda += 1
    with open(tasks / "score.tsv", "w", encoding="utf-8") as f:
        f.write("#tid\tcell\tds\tsetting\tgenerator\tgen_fps\tgen_cache\tgen_videos\tids_file\tshard\n")
        for r in rows:
            fids = seg_files[(r["groups"], r["ds"])]
            n_seg = len(fids.read_text().split())
            n = shards(n_seg, args.seg_per_score_shard)
            for i in range(n):
                f.write(f"{r['cell']}__{r['ds']}__s{i:03d}of{n:03d}\t{r['cell']}\t{r['ds']}\t{r['setting']}\t"
                        f"{r['generator']}\t{r['gen_fps']}\t{r['gen_cache']}\t{r['gen_videos']}\t{fids}\t{i}/{n}\n")
                n_score += 1

    with open(inputs / "stage_ia.tsv", "w", encoding="utf-8") as f:
        f.write("#cache_root\tvideo_root\n")
        for ds in DATASETS:
            f.write(f"{C / ds}\t{H / 'DATASETS' / 'VideoWorldOOD' / 'segments' / ds}\n")
            for role in ("ceiling", "floor_frozen"):
                f.write(f"{C / 'anchors' / role / ds}\t{V / 'anchors' / role / ds}\n")
        for r in rows:
            f.write(f"{r['gen_cache']}\t{r['gen_videos']}\n")
    print(f"cells: {len(rows)} (cell, dataset) rows; tasks: {n_agenda} agenda, {n_score} score -> {tasks}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
