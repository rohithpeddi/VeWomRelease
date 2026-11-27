"""
Run Context Compression — VLM-based State Extraction Pipeline.

Analyzes video segments using a VLM (Vision-Language Model) to extract
structured world-state summaries.  The VLM is **purely observational**
— it describes what it sees without any hints about errors or expected
behavior.

Produces ``_state.json`` and ``_keyframes.json`` files that are consumed
by ``run_generation_v2v.py`` for state-faithful video generation.

All parameters are read from the config YAML file (``scripts.run`` and
``scripts.context_compression`` sections).

Usage::

    # Use auto-detected config
    python scripts/run_context_compression.py

    # Use explicit config
    python scripts/run_context_compression.py configs/generation/generation_pragya.yaml
"""

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Project root setup
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import torchvision.transforms.functional as TF

from configs import load_base_config, get_output_dir, set_config_path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SUPPORTED_DATASETS = ["captaincook", "holoassist", "oops"]
DEFAULT_FPS = 30.0


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _read_segment_fps(frames_dir: str) -> float:
    """Read the FPS from a segment's metadata.json file."""
    meta_path = Path(frames_dir) / "metadata.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return float(meta.get("fps", DEFAULT_FPS))
    return DEFAULT_FPS


def _build_state_dir(output_dir: str, dataset_name: str) -> str:
    """Build the state output directory path."""
    return os.path.join(output_dir, "anticipation", "state", dataset_name)


def _build_state_paths(
    output_dir: str,
    dataset_name: str,
    frames_dir: str,
) -> tuple:
    """Build state JSON and keyframes JSON paths for a segment."""
    seg_dir_name = Path(frames_dir).name
    state_dir = _build_state_dir(output_dir, dataset_name)
    state_path = os.path.join(state_dir, f"{seg_dir_name}_state.json")
    keyframes_path = os.path.join(state_dir, f"{seg_dir_name}_keyframes.json")
    return state_path, keyframes_path


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run_context_compression(
    dataset_names: List[str],
    output_dir: str,
    vlm_model: str = "qwen25_vl_7b",
    vlm_device: str = "cuda:1",
    max_analysis_keyframes: int = 6,
    visual_prefix_seconds: float = 3.0,
    skip_existing: bool = True,
    max_segments: Optional[int] = None,
    dry_run: bool = False,
    shard_id: Optional[int] = None,
    total_shards: Optional[int] = None,
    video_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run VLM-based context compression on video segments.

    Produces ``_state.json`` and ``_keyframes.json`` files for each
    segment, stored under ``{output_dir}/anticipation/state/{dataset}/``.

    Parameters
    ----------
    dataset_names : list of str
        Datasets to process.
    output_dir : str
        Root output directory.
    vlm_model : str
        VLM model key (e.g. ``"qwen25_vl_7b"``).
    vlm_device : str
        GPU device for VLM (e.g. ``"cuda:1"``).
    max_analysis_keyframes : int
        Max sparse keyframes for VLM analysis.
    visual_prefix_seconds : float
        Duration of dense visual prefix (seconds).
    skip_existing : bool
        Skip segments whose state JSON already exists.
    max_segments : int, optional
        Limit segments per dataset.
    dry_run : bool
        Print plan without loading VLM.
    shard_id, total_shards : int, optional
        For multi-process sharding.

    Returns
    -------
    dict
        Summary statistics.
    """
    from dataloader.generation_loader import get_generation_datasets
    from models.vlms.context_compressor import (
        KeyframeSelector,
        VLMStateMemory,
        save_state_json,
        save_keyframe_selection,
    )

    # Header
    print("=" * 70)
    print("  Context Compression — VLM State Extraction Pipeline")
    print("=" * 70)
    print(f"  Datasets:       {dataset_names}")
    print(f"  VLM model:      {vlm_model}")
    print(f"  VLM device:     {vlm_device}")
    print(f"  Max keyframes:  {max_analysis_keyframes}")
    print(f"  Prefix seconds: {visual_prefix_seconds}")
    print(f"  Output dir:     {output_dir}")
    print(f"  Skip existing:  {skip_existing}")
    print(f"  Max segments:   {max_segments or 'all'}")
    print(f"  Dry run:        {dry_run}")
    if video_ids:
        print(f"  Video IDs:      {video_ids}")
    print("=" * 70)

    # Load datasets
    datasets = get_generation_datasets(dataset_names)

    # Collect work items
    work_items = []
    for ds_name, ds in datasets.items():
        n_segments = len(ds)
        if max_segments is not None:
            n_segments = min(n_segments, max_segments)
        print(f"\n  [{ds_name}] {n_segments} segments (of {len(ds)} total)")
        for idx in range(n_segments):
            work_items.append((ds_name, ds, idx))

    # Apply sharding
    if shard_id is not None and total_shards is not None:
        all_count = len(work_items)
        work_items = [
            item for i, item in enumerate(work_items)
            if i % total_shards == shard_id
        ]
        print(f"\n  Shard {shard_id}/{total_shards}: "
              f"{len(work_items)} work items (of {all_count} total)")
    else:
        print(f"\n  Total work items: {len(work_items)}")

    stats = {
        "total": len(work_items),
        "compressed": 0,
        "skipped": 0,
        "errors": 0,
        "error_details": [],
    }

    # Initialize components
    selector = KeyframeSelector()
    state_memory = None

    if not dry_run:
        print(f"\n  Loading VLM: {vlm_model} on {vlm_device}...")
        state_memory = VLMStateMemory(
            vlm_model=vlm_model,
            vlm_device=vlm_device,
        )
        print(f"  VLM ready.\n")

    # Process each segment
    for item_idx, (ds_name, ds, seg_idx) in enumerate(work_items):
        t0 = time.time()

        try:
            sample = ds[seg_idx]
        except Exception as e:
            print(f"  [{item_idx+1}/{len(work_items)}] "
                  f"ERROR loading {ds_name}[{seg_idx}]: {e}")
            stats["errors"] += 1
            stats["error_details"].append({
                "dataset": ds_name, "segment_idx": seg_idx, "error": str(e),
            })
            continue

        # Skip segments with no frames
        if sample["num_frames"] == 0:
            print(f"  [{item_idx+1}/{len(work_items)}] "
                  f"SKIP {ds_name}[{seg_idx}]: no frames")
            stats["errors"] += 1
            continue

        video_id = sample["video_id"]
        segment_id = sample["segment_id"]

        # Filter by video IDs if specified
        if video_ids and video_id not in video_ids:
            continue

        frames_dir = sample.get("frames_dir", "")

        # Build output paths
        state_path, keyframes_path = _build_state_paths(
            output_dir, ds_name, frames_dir,
        )

        # Skip existing
        if skip_existing and os.path.exists(state_path):
            stats["skipped"] += 1
            continue

        # Read FPS
        fps = _read_segment_fps(frames_dir)

        # Select keyframes
        pnr_index = sample["pnr_index"]
        total_pre_pnr = pnr_index + 1  # frames 0..pnr_index inclusive

        keyframes = selector.select(
            total_pre_pnr_frames=total_pre_pnr,
            pnr_index=pnr_index,
            fps=fps,
            max_keyframes=max_analysis_keyframes,
            visual_prefix_seconds=visual_prefix_seconds,
        )

        if dry_run:
            print(
                f"  [{item_idx+1}/{len(work_items)}] "
                f"{ds_name}/{video_id}/seg_{segment_id} | "
                f"pre-PNR={total_pre_pnr} frames, "
                f"analysis={len(keyframes.analysis_indices)}, "
                f"prefix={len(keyframes.prefix_indices)} | "
                f"→ {state_path}"
            )
            stats["compressed"] += 1
            continue

        # Extract PIL frames for VLM analysis
        frames_tensor = sample["frames"]
        analysis_frames = [
            TF.to_pil_image(frames_tensor[i])
            for i in keyframes.analysis_indices
            if i < frames_tensor.shape[0]
        ]

        if not analysis_frames:
            print(f"  [{item_idx+1}/{len(work_items)}] "
                  f"SKIP {ds_name}/{video_id}: no valid analysis frames")
            stats["errors"] += 1
            continue

        print(
            f"  [{item_idx+1}/{len(work_items)}] "
            f"{ds_name}/{video_id}/seg_{segment_id} | "
            f"analyzing {len(analysis_frames)} keyframes..."
        )

        try:
            # Run VLM (purely observational, no hints)
            state = state_memory.extract(
                analysis_frames, keyframes.analysis_roles,
            )

            # Save state JSON and keyframe selection
            save_state_json(state, state_path)
            save_keyframe_selection(keyframes, keyframes_path)

            elapsed = time.time() - t0
            print(f"    ✓ state extracted in {elapsed:.1f}s → {state_path}")
            stats["compressed"] += 1

        except Exception as e:
            elapsed = time.time() - t0
            print(f"    ✗ ERROR in {elapsed:.1f}s: {e}")
            traceback.print_exc()
            stats["errors"] += 1
            stats["error_details"].append({
                "dataset": ds_name, "video_id": video_id,
                "segment_id": segment_id, "error": str(e),
            })

    # Unload VLM
    if state_memory is not None:
        print("\n  Unloading VLM...")
        state_memory.unload()

    # Summary
    print(f"\n{'=' * 70}")
    print(f"  CONTEXT COMPRESSION COMPLETE")
    print(f"{'=' * 70}")
    print(f"  Compressed: {stats['compressed']}")
    print(f"  Skipped:    {stats['skipped']}")
    print(f"  Errors:     {stats['errors']}")
    print(f"  Output:     {output_dir}/anticipation/state/")
    if stats["errors"] > 0:
        print(f"\n  Error details:")
        for err in stats["error_details"][:10]:
            print(f"    - {err.get('dataset', '?')}/{err.get('video_id', '?')}: "
                  f"{err['error'][:80]}")
    print(f"{'=' * 70}")

    return stats


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    # Accept optional config path as first positional arg or --config flag
    config_path = None
    for i, arg in enumerate(sys.argv[1:], 1):
        if arg == "--config" and i < len(sys.argv) - 1:
            config_path = sys.argv[i + 1]
            break
        elif not arg.startswith("-"):
            config_path = arg
            break

    if config_path:
        set_config_path(config_path)

    # Load config
    cfg = load_base_config()
    gen_cfg = cfg.get("generation", {})
    ant_cfg = gen_cfg.get("anticipation", {})
    vlm_cfg_section = ant_cfg.get("vlm", {})
    scripts_cfg = cfg.get("scripts", {})
    run_cfg = scripts_cfg.get("run", {})
    cc_cfg = scripts_cfg.get("context_compression", {})

    # Read parameters from config
    dataset_names = run_cfg.get("datasets", SUPPORTED_DATASETS)
    dry_run = run_cfg.get("dry_run", False)
    max_segments = run_cfg.get("max_segments", None)
    skip_existing = run_cfg.get("skip_existing", True)

    output_dir = str(get_output_dir())
    vlm_model = cc_cfg.get("vlm_model", None) or vlm_cfg_section.get("model", "qwen25_vl_7b")
    vlm_device = cc_cfg.get("vlm_device", None) or vlm_cfg_section.get("device", "cuda:1")

    # Parse shard
    shard_id = None
    total_shards = None
    shard_str = run_cfg.get("shard", None)
    if shard_str:
        try:
            shard_id, total_shards = (int(x) for x in str(shard_str).split("/"))
        except (ValueError, TypeError):
            print(f"ERROR: Invalid shard format '{shard_str}'. "
                  f"Expected N/M (e.g. 0/3).")
            sys.exit(1)
        if shard_id < 0 or shard_id >= total_shards or total_shards < 1:
            print(f"ERROR: Invalid shard {shard_id}/{total_shards}.")
            sys.exit(1)

    # Video ID filter
    video_ids = run_cfg.get("video_ids", None)

    run_context_compression(
        dataset_names=dataset_names,
        output_dir=output_dir,
        vlm_model=vlm_model,
        vlm_device=vlm_device,
        max_analysis_keyframes=ant_cfg.get("max_analysis_keyframes", 6),
        visual_prefix_seconds=ant_cfg.get("visual_prefix_seconds", 3.0),
        skip_existing=skip_existing,
        max_segments=max_segments,
        dry_run=dry_run,
        shard_id=shard_id,
        total_shards=total_shards,
        video_ids=video_ids,
    )


if __name__ == "__main__":
    main()

