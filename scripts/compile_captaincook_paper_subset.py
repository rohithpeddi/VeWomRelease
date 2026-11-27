#!/usr/bin/env python3
"""
Compile the canonical captaincook paper subset (segment allowlist).

Under the 12-hour paper deadline we cap captaincook at N=120 segments. Because
the cells were sharded with DIFFERENT shard counts (4/5/6), a plain "stop at
120 generated" leaves each cell with a *different* 120 — not comparable across
ablation rows. This script freezes ONE canonical set of N segment keys and
writes it as the dataset allowlist, so every cell (re)generates exactly the
same segments.

Selection (default): restrict the candidate pool to segments present in ALL
--require-in-cells (default: the two anticipation_text cells that reach the
target first), then rank that pool by COVERAGE (how many of the 7 cells already
have each segment), tie-broken by canonical key, and take the top N. The
require-in constraint guarantees the canonical set is a subset of those
reference cells, so they are already complete for it and their generation
processes can be killed losslessly to free machines. Coverage ranking then
favours segments the remaining cells already produced, minimising the leftover
regeneration needed to converge every cell onto the identical set.

Output:
  * <datasets_dir>/captaincook_paper<N>_video_ids.txt   (the explicit artifact)
  * with --set-default: back up the live allowlist to
    captaincook_video_ids.completecache.bak and overwrite
    captaincook_video_ids.txt with the N keys (makes it the CC dataset default).

Segment key = canonical ``{video_id}_seg{N}`` (see dataloader/datasets/
video_id_filter.py), independent of the on-disk timestamp/hash suffix.

Usage (run where paper_ablation lives, e.g. a cluster login node):
  python scripts/compile_captaincook_paper_subset.py \
      --ablation-root /home/.../OUTPUTS/VideoGeneration/paper_ablation \
      --n 120 [--set-default]
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configs.setting_aliases import resolve_legacy_path  # noqa: E402

_SEG_KEY_RE = re.compile(r"^(?P<key>.+?_seg\d+)(?:_.*)?$")

# The 7 main-paper captaincook cells (conditioning/variant), relative to the
# ablation root, all under .../1/captaincook.
CELLS = [
    "baseline/tedio+bachvid+memalign",
    "detection_text/tedio+bachvid+memalign",
    "event_text/tedio+bachvid+memalign",
    "interaction_chunked/tedio+bachvid+memalign",
    "sg_chunked/tedio+bachvid+memalign",
    "anticipation_text/tedio+bachvid+memalign",
    "anticipation_text/baseline",
]

# The cells that reach the target segment count first (anticipation_text is the
# fastest conditioning). By default the canonical set is restricted to segments
# present in ALL of these, so these cells are already complete for the canonical
# set and their generation processes can be killed losslessly to free machines.
REFERENCE_CELLS = [
    "anticipation_text/tedio+bachvid+memalign",
    "anticipation_text/baseline",
]

DATASETS_DIR = Path(__file__).resolve().parent.parent / "dataloader" / "datasets"


def seg_key(stem: str) -> str:
    m = _SEG_KEY_RE.match(stem)
    return m.group("key") if m else stem


def cell_keys(ablation_root: str, cell: str) -> set:
    # Pre-rename trees spell the baseline arm "cinematic".
    d = resolve_legacy_path(os.path.join(ablation_root, cell, "1", "captaincook"))
    keys = set()
    for p in glob.glob(os.path.join(d, "*.mp4")):
        if ".chunks" in p:
            continue
        keys.add(seg_key(os.path.basename(p)[:-4]))
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation-root", required=True)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--require-in-cells", default=",".join(REFERENCE_CELLS),
                    help="Comma-separated cell subpaths; the canonical set is "
                         "restricted to segments present in ALL of these cells, "
                         "so those cells are complete for the canonical set and "
                         "their generation processes can be killed losslessly "
                         "(default: the two anticipation_text cells). Pass '' "
                         "to disable and rank over the full union.")
    ap.add_argument("--set-default", action="store_true",
                    help="Back up + overwrite captaincook_video_ids.txt with "
                         "the selected N keys (makes it the CC default).")
    args = ap.parse_args()

    per_cell = {c: cell_keys(args.ablation_root, c) for c in CELLS}
    for c in CELLS:
        print(f"  {c:45s} {len(per_cell[c]):4d}", file=sys.stderr)

    cov = Counter()
    for s in per_cell.values():
        cov.update(s)
    union = list(cov)
    common = [k for k in union if cov[k] == len(CELLS)]
    print(f"  union={len(union)}  common-to-all-{len(CELLS)}={len(common)}",
          file=sys.stderr)

    # Restrict the candidate pool to segments present in ALL reference cells so
    # those cells are already complete for the canonical set (lossless to kill).
    req = [c.strip() for c in args.require_in_cells.split(",") if c.strip()]
    unknown = [c for c in req if c not in per_cell]
    if unknown:
        print(f"ERROR: --require-in-cells has unknown cells {unknown}; "
              f"must be among {list(per_cell)}", file=sys.stderr)
        sys.exit(2)
    if req:
        pool = set.intersection(*(per_cell[c] for c in req))
        print(f"  require-in {req} -> candidate pool={len(pool)}",
              file=sys.stderr)
    else:
        pool = set(union)

    if len(pool) < args.n:
        print(f"ERROR: only {len(pool)} candidate segments available "
              f"(< N={args.n}); relax --require-in-cells, wait for more, or "
              f"lower --n.", file=sys.stderr)
        sys.exit(1)

    # Rank: coverage desc, then key asc (deterministic).
    ranked = sorted(pool, key=lambda k: (-cov[k], k))
    chosen = sorted(ranked[: args.n])  # store sorted by key for readability
    min_cov = min(cov[k] for k in chosen)
    print(f"  selected N={len(chosen)}  (min coverage among chosen = "
          f"{min_cov}/{len(CELLS)} cells)", file=sys.stderr)

    out_named = DATASETS_DIR / f"captaincook_paper{args.n}_video_ids.txt"
    out_named.write_text("\n".join(chosen) + "\n", encoding="utf-8")
    print(f"WROTE {out_named} ({len(chosen)} keys)", file=sys.stderr)

    if args.set_default:
        default = DATASETS_DIR / "captaincook_video_ids.txt"
        if default.exists():
            bak = DATASETS_DIR / "captaincook_video_ids.completecache.bak"
            if not bak.exists():
                bak.write_text(default.read_text(encoding="utf-8"),
                               encoding="utf-8")
                print(f"BACKED UP live allowlist -> {bak}", file=sys.stderr)
        default.write_text("\n".join(chosen) + "\n", encoding="utf-8")
        print(f"SET DEFAULT {default} -> {len(chosen)} keys", file=sys.stderr)

    # keys to stdout for capture/verification
    print("\n".join(chosen))


if __name__ == "__main__":
    main()
