"""
compile_complete_video_ids — Collect video ids that have all required caches.

Scans the evaluation cache directory and, for every video, checks whether all
required tool caches are present *and* valid (non-empty JSON with meaningful
data — the same validity check used by ``evaluation_progress``).  It then
writes out the list of "complete" video ids per dataset.

Some videos fail object detection (no objects found) and therefore never get
the downstream caches.  By default this script only requires the tools that
are actually run in the pipeline (steps 1-14) and ignores the VBench steps
(15-19), so a fully-processed video like the ~1460 that passed detection is
counted as complete even though VBench hasn't been run.

Cache folder names look like ``{video_id}_seg{N}_{start}_{end}_{md5hash8}{suffix}``
(see ``evaluation.run_tools._video_id`` and ``build_segment_dir_name``).  We
reduce each to the canonical segment key ``{video_id}_seg{N}`` — the identifier
every pipeline can compute from its own segment representation (dataloader,
textual anticipation, ground truth).  The written file
(``dataloader/datasets/<dataset>_video_ids.txt``, one key per line) gates all of
them via :mod:`dataloader.datasets.video_id_filter`.

Usage:
    python -m scripts.compile_complete_video_ids
    python -m scripts.compile_complete_video_ids --dataset oops
    python -m scripts.compile_complete_video_ids --tools all
    python -m scripts.compile_complete_video_ids --cache-dir /path/to/VideoWorldOODCache
    python -m scripts.compile_complete_video_ids --output-dir dataloader/datasets
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from tqdm import tqdm

from configs import get_cache_dir, set_config_path
from evaluation.evaluation_progress import (
    TOOL_STEPS,
    _is_valid_cache_file,
    _discover_datasets,
    _discover_video_dirs,
)
from dataloader.datasets.video_id_filter import cache_name_to_segment_key


# ── Required-tool selection ────────────────────────────────────────────

# "core" = tools actually run in the current pipeline (steps 1-14).
# "all"  = every tool including the VBench metrics (steps 15-19).
_CORE_MAX_STEP = 14


def _required_stems(mode: str) -> List[str]:
    """Return the ordered list of cache stems that must be valid.

    ``mode`` is either "core" (steps 1-14) or "all" (everything).  Duplicates
    are removed while preserving pipeline order.
    """
    seen: set = set()
    stems: List[str] = []
    for step_num, _, stem in TOOL_STEPS:
        if mode == "core" and step_num > _CORE_MAX_STEP:
            continue
        if stem not in seen:
            seen.add(stem)
            stems.append(stem)
    return stems


def _video_is_complete(vdir: Path, required_stems: List[str]) -> bool:
    """True iff every required cache file in ``vdir`` is present and valid."""
    return all(
        _is_valid_cache_file(vdir / f"{stem}.json") for stem in required_stems
    )


# ── Main ───────────────────────────────────────────────────────────────

def compile_complete(
    cache_dir: Path,
    output_dir: Path,
    tools_mode: str,
    dataset_filter: str | None,
) -> None:
    required_stems = _required_stems(tools_mode)

    datasets = _discover_datasets(cache_dir)
    if dataset_filter:
        datasets = [d for d in datasets if d == dataset_filter]
    if not datasets:
        print(f"No datasets found under {cache_dir}"
              + (f" matching '{dataset_filter}'" if dataset_filter else ""))
        return

    print(f"Cache dir : {cache_dir}")
    print(f"Datasets  : {', '.join(datasets)}")
    print(f"Tools     : {tools_mode} ({len(required_stems)} required caches)")
    print()

    output_dir.mkdir(parents=True, exist_ok=True)

    combined: Dict[str, List[str]] = {}

    for ds in datasets:
        vdirs = _discover_video_dirs(cache_dir / ds)
        complete_keys: List[str] = []
        for vdir in tqdm(vdirs, desc=f"Scanning {ds}", unit="video"):
            if _video_is_complete(vdir, required_stems):
                complete_keys.append(cache_name_to_segment_key(vdir.name))

        # De-duplicate (defensive) and sort for stable output.
        complete_keys = sorted(set(complete_keys))
        combined[ds] = complete_keys

        # Per-dataset text file consumed by every pipeline — one key per line.
        txt_path = output_dir / f"{ds}_video_ids.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(complete_keys))
            if complete_keys:
                f.write("\n")

        print(f"  {ds}: {len(complete_keys)} / {len(vdirs)} complete "
              f"-> {txt_path}")

    # Provenance manifest (which tools were required, per-dataset counts).
    manifest_path = output_dir / "video_ids_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "tools_mode": tools_mode,
                "required_stems": required_stems,
                "counts": {ds: len(ids) for ds, ids in combined.items()},
                "total": sum(len(ids) for ids in combined.values()),
            },
            f,
            indent=2,
        )

    total = sum(len(ids) for ids in combined.values())
    print()
    print(f"Total complete videos: {total}")
    print(f"Manifest             : {manifest_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Compile the list of video ids that have all required caches.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Cache directory root (default: from config).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to evaluation config YAML (overrides auto-detection).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Only scan this dataset (default: all discovered datasets).",
    )
    parser.add_argument(
        "--tools",
        type=str,
        default="core",
        choices=["core", "all"],
        help=(
            "Which tools must be complete. 'core' = pipeline steps 1-14 "
            "(default; excludes VBench). 'all' = every tool including VBench."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "dataloader" / "datasets",
        help="Directory to write the compiled lists (default: dataloader/datasets).",
    )
    args = parser.parse_args()

    if args.config:
        set_config_path(args.config)

    cache_dir = args.cache_dir
    if cache_dir is None:
        cache_dir = get_cache_dir()

    compile_complete(
        cache_dir=cache_dir,
        output_dir=args.output_dir,
        tools_mode=args.tools,
        dataset_filter=args.dataset,
    )


if __name__ == "__main__":
    main()
