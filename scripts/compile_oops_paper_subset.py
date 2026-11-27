#!/usr/bin/env python3
"""
Compile the canonical OOPS paper subset (segment allowlist).

The oops ablation cells were generated to very different depths (baseline
and FULL cover ~1434 segments, the partial plugin stacks only ~230), so
per-cell mean tables silently compare different segment populations —
the ablation rows are not comparable. This is the oops counterpart of
``compile_captaincook_paper_subset.py``: it freezes ONE canonical set of
N segment keys, so every cell can be (re)generated / scored on exactly
the same segments.

TWO SELECTION MODES:

* PRE-REGISTERED (the DEFAULT — use this for publication numbers):
  draws N segments uniformly at random (seeded, deterministic) from the
  full dataset allowlist, IGNORING what has been generated. Freeze this
  BEFORE (re)generating; cells then generate exactly these segments,
  and any segment a cell fails to generate is reported as a generation
  failure — an outcome, not silently replaced. This is the only mode
  free of availability selection bias.

* ``--availability`` (opt-in, matches the captaincook script): restrict
  the candidate pool to segments present in ALL --require-in-cells
  (default: the partially-generated cells — the binding constraint),
  then rank by COVERAGE across all 12 cells, tie-broken by canonical
  key, and take the top N. Needs no regeneration anywhere — but the
  subset is CONDITIONED ON SUCCESSFUL GENERATION, which favours easier/
  more reliable segments. Fine for quick comparisons; NEVER use it for
  headline paper numbers without acknowledging the bias.

Output:
  * <datasets_dir>/oops_paper<N>_video_ids.txt   (the explicit artifact)
  * with --set-default: back up the live allowlist to
    oops_video_ids.completecache.bak and overwrite oops_video_ids.txt
    with the N keys (makes it the oops dataset default).

Segment key = canonical ``{video_id}_seg{N}`` (see dataloader/datasets/
video_id_filter.py), independent of the on-disk timestamp/hash suffix.

Usage (run where paper_ablation lives, e.g. a cluster login node):
  python scripts/compile_oops_paper_subset.py \
      --ablation-root /home/.../OUTPUTS/VideoGeneration/paper_ablation \
      --n 200 [--set-default]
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

# The 12 oops ablation cells (conditioning/variant), relative to the
# ablation root, all under .../1/oops.
CELLS = [
    "anticipation_text/baseline",
    "anticipation_text/tedio",
    "anticipation_text/tedio+bachvid",
    "anticipation_text/tedio+bachvid+memalign",
    "anticipation_text/tedio+bachvid+memalign+ug_future",
    "anticipation_text/tedio+ug_future",
    "baseline/tedio+bachvid+memalign",
    "detection_text/tedio+bachvid+memalign",
    "event_text/tedio+bachvid+memalign",
    "interaction_chunked/tedio+bachvid+memalign",
    "sg_chunked/tedio+bachvid+memalign",
    "sg_chunked/tedio+bachvid+memalign+intent_align",
]

# The partially-generated cells (~230 segments each as of 2026-07-27) —
# the binding constraint. Restricting the canonical set to segments
# present in ALL of these means the near-complete cells contain it too,
# so no cell needs regeneration to score the canonical subset.
REFERENCE_CELLS = [
    "anticipation_text/tedio",
    "anticipation_text/tedio+bachvid",
    "anticipation_text/tedio+bachvid+memalign+ug_future",
    "anticipation_text/tedio+ug_future",
    "sg_chunked/tedio+bachvid+memalign+intent_align",
]

DATASETS_DIR = Path(__file__).resolve().parent.parent / "dataloader" / "datasets"


def seg_key(stem: str) -> str:
    m = _SEG_KEY_RE.match(stem)
    return m.group("key") if m else stem


def cell_keys(ablation_root: str, cell: str) -> set:
    # Pre-rename trees spell the baseline arm "cinematic".
    d = resolve_legacy_path(os.path.join(ablation_root, cell, "1", "oops"))
    keys = set()
    for p in glob.glob(os.path.join(d, "*.mp4")):
        if ".chunks" in p:
            continue
        keys.add(seg_key(os.path.basename(p)[:-4]))
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation-root", default=None,
                    help="Required with --availability; unused in the "
                         "default pre-registered mode.")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--availability", action="store_true",
                    help="OPT-IN biased mode: select from segments already "
                         "generated across cells (favours easier/more "
                         "reliable generations). Default is the "
                         "pre-registered allowlist sample.")
    ap.add_argument("--from-allowlist", action="store_true",
                    help="Deprecated no-op: pre-registered sampling is now "
                         "the default.")
    ap.add_argument("--seed", type=int, default=20260727,
                    help="RNG seed for the pre-registered sample "
                         "(default frozen).")
    ap.add_argument("--require-in-cells", default=",".join(REFERENCE_CELLS),
                    help="Comma-separated cell subpaths; the canonical set is "
                         "restricted to segments present in ALL of these cells "
                         "(default: the five partially-generated cells, so no "
                         "cell needs regeneration for the canonical subset). "
                         "Pass '' to disable and rank over the full union.")
    ap.add_argument("--set-default", action="store_true",
                    help="Back up + overwrite oops_video_ids.txt with the "
                         "selected N keys (makes it the oops default).")
    args = ap.parse_args()

    if not args.availability:
        # PRE-REGISTERED default: seeded uniform sample from the full
        # allowlist, independent of generation availability.
        import random

        allowlist = DATASETS_DIR / "oops_video_ids.txt"
        bak = DATASETS_DIR / "oops_video_ids.completecache.bak"
        src = bak if bak.exists() else allowlist  # never sample a prior subset
        keys = [k.strip() for k in src.read_text(encoding="utf-8").splitlines()
                if k.strip()]
        if len(keys) < args.n:
            print(f"ERROR: allowlist {src} has only {len(keys)} keys "
                  f"(< N={args.n}).", file=sys.stderr)
            sys.exit(1)
        rng = random.Random(args.seed)
        chosen = sorted(rng.sample(keys, args.n))
        print(f"  PRE-REGISTERED sample: N={args.n} of {len(keys)} from "
              f"{src.name}, seed={args.seed}", file=sys.stderr)
        _write_outputs(chosen, args)
        return

    if not args.ablation_root:
        print("ERROR: --ablation-root is required with --availability.",
              file=sys.stderr)
        sys.exit(2)

    per_cell = {c: cell_keys(args.ablation_root, c) for c in CELLS}
    for c in CELLS:
        print(f"  {c:55s} {len(per_cell[c]):5d}", file=sys.stderr)

    cov = Counter()
    for s in per_cell.values():
        cov.update(s)
    union = list(cov)
    common = [k for k in union if cov[k] == len(CELLS)]
    print(f"  union={len(union)}  common-to-all-{len(CELLS)}={len(common)}",
          file=sys.stderr)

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

    _write_outputs(chosen, args)


def _write_outputs(chosen, args):
    out_named = DATASETS_DIR / f"oops_paper{args.n}_video_ids.txt"
    out_named.write_text("\n".join(chosen) + "\n", encoding="utf-8")
    print(f"WROTE {out_named} ({len(chosen)} keys)", file=sys.stderr)

    if args.set_default:
        default = DATASETS_DIR / "oops_video_ids.txt"
        if default.exists():
            bak = DATASETS_DIR / "oops_video_ids.completecache.bak"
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
