#!/usr/bin/env python3
"""
compile_generation_video_ids — list the segments we generated closed videos for.

Walks a RunningHub generation output tree (the downloaded ``*.mp4`` extensions)
and reduces every output filename to its canonical ``{video_id}_seg{N}`` key,
writing the sorted, de-duplicated union to a single combined allowlist::

    dataloader/datasets/runninghub_generation_video_ids.txt

That file is loaded by
``dataloader.datasets.video_id_filter.load_generation_segment_ids`` to restrict
downstream steps (prompt compilation, evaluation, Box sync) to the generated
subset.

Output filenames look like
``{video_id}_seg{N}_{start}_{end}__ext{duration}s.mp4`` (see
``runninghub.run_wan27_extend.output_paths``); the segment key keeps only the
leading ``{video_id}_seg{N}`` — stripping the timestamps and the ``__ext..``
suffix — via :func:`video_id_filter.cache_name_to_segment_key`.

Run on the machine that holds the generated videos (e.g. UTD)::

    # Wan-2.7 outputs (default location on UTD)
    python -m scripts.compile_generation_video_ids

    # Explicit dir / another setting/model / a dry preview
    python -m scripts.compile_generation_video_ids \
        --gen-dir /path/to/VideoWorldOOD/ClosedVideoExtend/detection/pixverse
    python -m scripts.compile_generation_video_ids --dry-run
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

# Torch-free; safe to import on any machine.
from dataloader.datasets.video_id_filter import (
    cache_name_to_segment_key,
    generation_allowlist_path,
)

#: Where the generated Wan-2.7 extensions live on UTD
#: (layout: ClosedVideoExtend/{setting}/{model}/{dataset}).
DEFAULT_GEN_DIR = "/path/to/VideoWorldOOD/ClosedVideoExtend/zero_shot/wan2.7"


def collect_segment_keys(gen_dir: Path, pattern: str = "*.mp4") -> list[str]:
    """Return the sorted unique ``{video_id}_seg{N}`` keys under ``gen_dir``."""
    keys: set[str] = set()
    for mp4 in gen_dir.rglob(pattern):
        if not mp4.is_file():
            continue
        # Reduce '<id>_segN_<start>_<end>__extKs.mp4' -> '<id>_segN'.
        keys.add(cache_name_to_segment_key(mp4.stem))
    return sorted(keys)


def _dataset_of(key: str) -> str:
    """Best-effort dataset label from an ``ood_<dataset>_...`` key."""
    parts = key.split("_")
    return parts[1] if len(parts) > 1 and parts[0] == "ood" else "other"


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Compile the generated-subset segment-id allowlist from a "
                    "RunningHub output tree.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--gen-dir", type=Path, default=Path(DEFAULT_GEN_DIR),
                    help="Root of the generated .mp4 extensions.")
    ap.add_argument("--pattern", type=str, default="*.mp4",
                    help="Recursive glob applied under --gen-dir.")
    ap.add_argument("--output", type=Path, default=None,
                    help="Output allowlist path (default: "
                         "dataloader/datasets/runninghub_generation_video_ids.txt).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the counts; do not write the file.")
    args = ap.parse_args()

    if not args.gen_dir.is_dir():
        raise SystemExit(f"ERROR: --gen-dir does not exist: {args.gen_dir}")

    keys = collect_segment_keys(args.gen_dir, args.pattern)
    counts = Counter(_dataset_of(k) for k in keys)

    print(f"  gen_dir : {args.gen_dir}")
    print(f"  pattern : {args.pattern}")
    print(f"  segments: {len(keys)}  ({dict(sorted(counts.items()))})")
    if not keys:
        raise SystemExit("ERROR: no matching videos found — nothing written.")

    out = args.output or generation_allowlist_path()
    if args.dry_run:
        print(f"  DRY RUN — would write {out}")
        for k in keys[:10]:
            print(f"    {k}")
        if len(keys) > 10:
            print(f"    ... (+{len(keys) - 10} more)")
        return

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(keys) + "\n", encoding="utf-8")
    print(f"  wrote   : {out}")


if __name__ == "__main__":
    main()
