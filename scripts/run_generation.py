"""
Run Video Generation — PNR-Conditioned Continuation Pipeline.

Loads PNR-annotated video segments from CaptainCook, HoloAssist, and Oops
datasets, extracts the PNR frame, and generates continuation video using
Wan2.2 and/or LTX 2.3.

The generated video covers the post-PNR duration (total segment duration
minus PNR timestamp).  For segments whose post-PNR duration exceeds the
model's single-call frame limit, chunked generation is used: the last
frame of each chunk seeds the next call, and all chunks are concatenated.

All parameters are read from the config YAML file (``scripts.run`` and
``scripts.generation`` sections).

Usage::

    # Use auto-detected config
    python scripts/run_generation.py

    # Use explicit config
    python scripts/run_generation.py configs/generation/generation_pragya.yaml
"""

import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Project root setup
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import torch
from PIL import Image

from configs import load_base_config, get_output_dir, set_config_path
from scripts.generation_alignment import (
    MODE_FUTURE_ONLY,
    build_align_meta,
    write_align_sidecar,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SUPPORTED_DATASETS = ["captaincook", "holoassist", "oops"]
SUPPORTED_MODELS = ["wan22", "ltx23", "ltx25"]

# Model single-call frame limits (must be 8k+1)
MODEL_MAX_FRAMES = {
    "wan22": 81,
    "ltx23": 97,
    "ltx25": 121,   # 8*15+1 — VERIFY at the 1-segment checkpoint
}

# Default FPS if metadata is unavailable
DEFAULT_FPS = 30.0


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _snap_to_valid_frame_count(n: int, minimum: int = 9) -> int:
    """Snap a frame count **up** to the nearest valid 8k+1 value.

    Both Wan2.2 and LTX 2.3 require num_frames = 8k + 1
    (e.g. 9, 17, 25, 33, 41, 49, 57, 65, 73, 81, 89, 97).

    We snap *up* rather than down so that the generated video always
    covers at least the requested post-PNR duration.

    Parameters
    ----------
    n : int
        Desired frame count.
    minimum : int
        Minimum frame count (default 9 = 1*8+1).

    Returns
    -------
    int
        Nearest valid frame count ≥ *n* (and ≥ *minimum*).
    """
    if n < minimum:
        return minimum
    # Round up to nearest 8k+1
    remainder = (n - 1) % 8
    if remainder == 0:
        return n  # already valid (e.g. 9, 17, 25, …)
    return n + (8 - remainder)


def _read_segment_fps(frames_dir: str) -> float:
    """Read the FPS from a segment's metadata.json file."""
    meta_path = Path(frames_dir) / "metadata.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return float(meta.get("fps", DEFAULT_FPS))
    return DEFAULT_FPS


def _read_segment_total_frames(frames_dir: str) -> int:
    """Read total extracted frames from segment metadata, or count files."""
    meta_path = Path(frames_dir) / "metadata.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        total = meta.get("extracted_frames", meta.get("total_frames", 0))
        if total > 0:
            return int(total)

    # Fallback: count frame files
    frames_dir = Path(frames_dir)
    if frames_dir.exists():
        return len([
            f for f in frames_dir.iterdir()
            if f.suffix.lower() in (".jpg", ".jpeg", ".png")
        ])
    return 0


def _build_prompt(sample: Dict[str, Any], default_prompt: str) -> str:
    """Build a text prompt from segment metadata.

    Priority:
        1. ``modified_description`` (error-aware variant)
        2. ``step_description`` (original step annotation)
        3. ``default_prompt`` (generic fallback)
    """
    meta = sample.get("metadata", {})

    # CaptainCook has step descriptions
    modified = meta.get("modified_description", "")
    if modified and modified.strip():
        return modified.strip()

    step_desc = meta.get("step_description", "")
    if step_desc and step_desc.strip():
        return step_desc.strip()

    return default_prompt


def _extract_pnr_frame_pil(sample: Dict[str, Any]) -> Image.Image:
    """Extract the PNR frame as a PIL Image from a dataset sample.

    The sample contains ``pnr_frame`` as a tensor (C, H, W) in [0, 1].
    """
    import torchvision.transforms.functional as TF

    pnr_tensor = sample["pnr_frame"]  # (C, H, W), float [0, 1]
    return TF.to_pil_image(pnr_tensor)


def _compute_post_pnr_frames(
    sample: Dict[str, Any],
    fps: float,
) -> int:
    """Compute the number of post-PNR frames to generate.

    Uses real timestamps from the annotation.  If ``end_time == -1``,
    falls back to using the total extracted frame count.
    """
    pnr_ts = sample["pnr_frame_ts"]
    end_time = sample["end_time"]
    start_time = sample["start_time"]

    if end_time > 0:
        post_pnr_seconds = end_time - pnr_ts
    else:
        # end_time == -1 → segment goes to end of video
        # Estimate from total frame count
        total_frames = _read_segment_total_frames(
            sample["metadata"].get("frames_dir", "")
        )
        if total_frames > 0 and fps > 0:
            total_duration = total_frames / fps
            post_pnr_seconds = total_duration - (pnr_ts - start_time)
        else:
            # Fallback: generate a short clip
            post_pnr_seconds = 3.0

    # Clamp to a reasonable minimum
    if post_pnr_seconds < 0.5:
        post_pnr_seconds = 0.5

    return max(9, int(round(post_pnr_seconds * fps)))


# ---------------------------------------------------------------------------
# Chunked generation
# ---------------------------------------------------------------------------

def _concatenate_videos(
    chunk_paths: List[str],
    output_path: str,
    fps: int,
) -> str:
    """Concatenate multiple video chunks into a single output file.

    Uses imageio to read frames from each chunk and write them
    sequentially to the output.
    """
    import imageio

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    writer = imageio.get_writer(output_path, fps=fps)
    for chunk_path in chunk_paths:
        reader = imageio.get_reader(chunk_path)
        for frame in reader:
            writer.append_data(frame)
        reader.close()
    writer.close()

    # Clean up intermediate chunk files
    for chunk_path in chunk_paths:
        try:
            os.remove(chunk_path)
        except OSError:
            pass

    return output_path


def _resize_video_to_match(
    video_path: str,
    target_width: int,
    target_height: int,
    fps: int,
) -> None:
    """Resize a video file in-place to match target dimensions.

    If the video is already at the target resolution, this is a no-op.
    Otherwise, reads all frames, resizes them, and re-writes the file.
    """
    import imageio
    import numpy as np

    reader = imageio.get_reader(video_path)
    first_frame = None
    for f in reader:
        first_frame = f
        break
    reader.close()

    if first_frame is None:
        return

    current_h, current_w = first_frame.shape[:2]
    if current_w == target_width and current_h == target_height:
        return  # Already correct size

    print(f"    Resizing output: {current_w}x{current_h} → "
          f"{target_width}x{target_height}")

    # Read all frames
    reader = imageio.get_reader(video_path)
    frames = []
    for frame in reader:
        pil_frame = Image.fromarray(frame)
        pil_frame = pil_frame.resize(
            (target_width, target_height), Image.LANCZOS,
        )
        frames.append(np.array(pil_frame))
    reader.close()

    # Re-write
    writer = imageio.get_writer(video_path, fps=fps)
    for frame in frames:
        writer.append_data(frame)
    writer.close()


def _load_pre_pnr_frames(
    frames_dir: str,
    pnr_index: int,
) -> List[Image.Image]:
    """Load all pre-PNR frames (0 through PNR inclusive) from disk.

    Frames are expected as ``frame_000000.jpg``, ``frame_000001.jpg``, etc.
    """
    frames_path = Path(frames_dir)
    if not frames_path.exists():
        return []

    frame_files = sorted(
        f for f in frames_path.iterdir()
        if f.suffix.lower() in (".jpg", ".jpeg", ".png")
    )

    # Take frames 0 through pnr_index (inclusive)
    pre_pnr_files = frame_files[:pnr_index + 1]
    return [Image.open(str(f)).convert("RGB") for f in pre_pnr_files]


def _prepend_input_frames(
    video_path: str,
    input_frames: List[Image.Image],
    fps: int,
) -> int:
    """Prepend input (pre-PNR) frames to a generated video in-place.

    The final video becomes: [input frames] + [generated frames].
    Input frames are resized to match the generated video's resolution.
    Returns the number of frames actually prepended (the ``gen_start``
    recorded in the alignment sidecar).
    """
    import imageio
    import numpy as np

    if not input_frames:
        return 0

    # Read all generated frames
    reader = imageio.get_reader(video_path)
    gen_frames = [f for f in reader]
    reader.close()

    if not gen_frames:
        return 0

    target_h, target_w = gen_frames[0].shape[:2]

    # Write combined: input frames + generated frames
    writer = imageio.get_writer(video_path, fps=fps)
    for pil_frame in input_frames:
        resized = pil_frame.resize((target_w, target_h), Image.LANCZOS)
        writer.append_data(np.array(resized))
    for frame in gen_frames:
        writer.append_data(frame)
    writer.close()

    print(f"    Prepended {len(input_frames)} input frames "
          f"(total: {len(input_frames) + len(gen_frames)} frames)")
    return len(input_frames)


def _extract_last_frame_from_video(video_path: str) -> Image.Image:
    """Extract the last frame from a video file as a PIL Image."""
    import imageio

    reader = imageio.get_reader(video_path)
    last_frame = None
    for frame in reader:
        last_frame = frame
    reader.close()

    if last_frame is None:
        raise RuntimeError(f"No frames found in {video_path}")

    return Image.fromarray(last_frame)


def _generate_single_model(
    backend,
    model_name: str,
    pnr_image: Image.Image,
    prompt: str,
    total_num_frames: int,
    output_path: str,
    resolution: Dict[str, int],
    fps: int,
) -> str:
    """Generate video for a single model, using chunked generation if needed.

    Parameters
    ----------
    backend : VideoGenerationBackend
        Loaded backend instance.
    model_name : str
        "wan22" or "ltx23".
    pnr_image : PIL.Image.Image
        PNR frame (already resized to model resolution).
    prompt : str
        Text prompt for generation.
    total_num_frames : int
        Total frames to generate (may exceed model max).
    output_path : str
        Final output video path.
    resolution : dict
        ``{"width": int, "height": int}`` for this model.
    fps : int
        FPS for the output video.

    Returns
    -------
    str
        Path to the saved video.
    """
    max_frames = MODEL_MAX_FRAMES[model_name]
    width = resolution["width"]
    height = resolution["height"]

    # Snap the total to valid frame count
    total_num_frames = _snap_to_valid_frame_count(total_num_frames)

    if total_num_frames <= max_frames:
        # Single-call generation
        num_frames = _snap_to_valid_frame_count(total_num_frames)
        return backend.generate_i2v(
            image=pnr_image,
            prompt=prompt,
            num_frames=num_frames,
            width=width,
            height=height,
            output_path=output_path,
            fps=fps,
        )
    else:
        # Chunked generation
        remaining = total_num_frames
        current_image = pnr_image
        chunk_paths = []
        chunk_idx = 0

        chunk_dir = Path(output_path).parent / f".chunks_{Path(output_path).stem}"
        chunk_dir.mkdir(parents=True, exist_ok=True)

        while remaining > 0:
            chunk_frames = min(
                _snap_to_valid_frame_count(remaining),
                max_frames,
            )
            chunk_frames = _snap_to_valid_frame_count(chunk_frames)

            chunk_path = str(chunk_dir / f"chunk_{chunk_idx:03d}.mp4")

            print(f"    Chunk {chunk_idx}: generating {chunk_frames} frames "
                  f"({remaining} remaining)")

            backend.generate_i2v(
                image=current_image,
                prompt=prompt,
                num_frames=chunk_frames,
                width=width,
                height=height,
                output_path=chunk_path,
                fps=fps,
            )
            chunk_paths.append(chunk_path)

            # Extract last frame for next chunk
            current_image = _extract_last_frame_from_video(chunk_path)
            current_image = current_image.resize(
                (width, height), Image.LANCZOS
            )

            remaining -= chunk_frames
            chunk_idx += 1

        # Concatenate all chunks
        result = _concatenate_videos(chunk_paths, output_path, fps)

        # Clean up chunk directory
        try:
            chunk_dir.rmdir()
        except OSError:
            pass

        return result


# ---------------------------------------------------------------------------
# Model loader
# ---------------------------------------------------------------------------

def _load_backend(
    model_name: str,
    backend_type: str = "native",
    tensor_parallel_size: int = 1,
    vllm_omni_config: dict = None,
):
    """Load a generation backend by name.

    Parameters
    ----------
    model_name : str
        ``"ltx23"`` or ``"wan22"``.
    backend_type : str
        ``"native"`` (default) or ``"vllm-omni"``.
    tensor_parallel_size : int
        GPUs per model instance (vLLM-Omni only).
    vllm_omni_config : dict, optional
        Extra vLLM-Omni options.
    """
    from models.vid_gen.backend import create_backend
    return create_backend(
        model_name,
        backend_type=backend_type,
        tensor_parallel_size=tensor_parallel_size,
        vllm_omni_config=vllm_omni_config,
    )


def _unload_backend(backend):
    """Release GPU memory held by a backend."""
    if backend is not None:
        backend.unload()


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def _update_manifest(
    manifest_path: str,
    entry: Dict[str, Any],
) -> None:
    """Append an entry to the generation manifest JSON file."""
    manifest = []
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

    manifest.append(entry)

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run_generation(
    dataset_names: List[str],
    model_names: List[str],
    output_dir: str,
    skip_existing: bool = True,
    default_prompt: str = "Continue the video naturally from this frame.",
    resolution_config: Optional[Dict] = None,
    max_segments: Optional[int] = None,
    dry_run: bool = False,
    shard_id: Optional[int] = None,
    total_shards: Optional[int] = None,
    backend_type: str = "native",
    tensor_parallel_size: int = 1,
    video_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run the PNR-conditioned video generation pipeline.

    Parameters
    ----------
    dataset_names : list of str
        Datasets to process (e.g. ["captaincook", "holoassist", "oops"]).
    model_names : list of str
        Models to use (e.g. ["wan22", "ltx23"]).
    output_dir : str
        Root output directory for generated videos.
    skip_existing : bool
        If True, skip segments whose output file already exists.
    default_prompt : str
        Fallback prompt when annotation descriptions are unavailable.
    resolution_config : dict, optional
        Per-model resolution config. Loaded from generation.yaml if None.
    max_segments : int, optional
        Maximum segments to process per dataset (for testing).
    dry_run : bool
        If True, print the generation plan without loading models.
    shard_id : int, optional
        0-indexed shard ID for multi-process sharding.
    total_shards : int, optional
        Total number of shards.  When both *shard_id* and *total_shards*
        are given, only work items where ``index % total_shards == shard_id``
        are processed (round-robin assignment).

    Returns
    -------
    dict
        Summary statistics (total, generated, skipped, errors).
    """
    from dataloader.generation_loader import get_generation_datasets

    # Load config defaults
    cfg = load_base_config()
    gen_cfg = cfg.get("generation", {})
    if resolution_config is None:
        resolution_config = gen_cfg.get("resolution", {
            "wan22": {"width": 832, "height": 480},
            "ltx23": {"width": 768, "height": 512},
            "ltx25": {"width": 768, "height": 512},
        })

    # Load datasets
    print("=" * 70)
    print("  PNR-Conditioned Video Generation Pipeline")
    print("=" * 70)
    print(f"  Datasets:      {dataset_names}")
    print(f"  Models:        {model_names}")
    print(f"  Output dir:    {output_dir}")
    print(f"  Skip existing: {skip_existing}")
    print(f"  Max segments:  {max_segments or 'all'}")
    print(f"  Backend:       {backend_type}")
    if backend_type == "vllm-omni":
        print(f"  TP size:       {tensor_parallel_size}")
    print(f"  Dry run:       {dry_run}")
    if video_ids:
        print(f"  Video IDs:     {video_ids}")
    print("=" * 70)

    # Load vLLM-Omni config from generation config
    vllm_omni_config = gen_cfg.get("vllm_omni", {})

    datasets = get_generation_datasets(dataset_names)

    # Collect all work items across datasets
    work_items = []
    for ds_name, ds in datasets.items():
        n_segments = len(ds)
        if max_segments is not None:
            n_segments = min(n_segments, max_segments)

        print(f"\n  [{ds_name}] {n_segments} segments "
              f"(of {len(ds)} total)")

        for idx in range(n_segments):
            work_items.append((ds_name, ds, idx))

    # Apply sharding (round-robin) before processing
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

    manifest_path = os.path.join(output_dir, "generation_manifest.json")
    stats = {
        "total": len(work_items) * len(model_names),
        "generated": 0,
        "skipped": 0,
        "errors": 0,
        "error_details": [],
    }

    # Process one model at a time to avoid OOM
    for model_name in model_names:
        print(f"\n{'=' * 70}")
        print(f"  Model: {model_name}")
        print(f"{'=' * 70}")

        model_resolution = resolution_config.get(model_name, {
            "width": 768, "height": 512,
        })

        backend = None
        if not dry_run:
            print(f"\n  Loading {model_name} (backend={backend_type})...")
            backend = _load_backend(
                model_name,
                backend_type=backend_type,
                tensor_parallel_size=tensor_parallel_size,
                vllm_omni_config=vllm_omni_config,
            )
            print(f"  {model_name} loaded ({backend.backend_type}).\n")

        for item_idx, (ds_name, ds, seg_idx) in enumerate(work_items):
            t0 = time.time()
            try:
                sample = ds[seg_idx]
            except Exception as e:
                print(f"  [{item_idx+1}/{len(work_items)}] "
                      f"ERROR loading {ds_name}[{seg_idx}]: {e}")
                stats["errors"] += 1
                stats["error_details"].append({
                    "model": model_name,
                    "dataset": ds_name,
                    "segment_idx": seg_idx,
                    "error": str(e),
                })
                continue

            video_id = sample["video_id"]
            segment_id = sample["segment_id"]

            # Filter by video IDs if specified
            if video_ids and video_id not in video_ids:
                continue

            # Resolve frames_dir from sample metadata
            frames_dir = sample.get("frames_dir", "")
            if not frames_dir:
                frames_dir = str(sample.get("metadata", {}).get(
                    "frames_dir", ""
                ))
            # Also store frames_dir in metadata for _compute_post_pnr_frames
            sample.setdefault("metadata", {})["frames_dir"] = frames_dir

            # Build output path: i2v/{model}/{dataset}/{segment_name}.mp4
            seg_dir_name = Path(frames_dir).name if frames_dir else (
                f"{video_id}_seg{segment_id}"
            )
            output_path = os.path.join(
                output_dir, "i2v", model_name, ds_name,
                f"{seg_dir_name}.mp4",
            )

            # Skip existing
            if skip_existing and os.path.exists(output_path):
                stats["skipped"] += 1
                continue

            fps = _read_segment_fps(frames_dir)
            total_num_frames = _compute_post_pnr_frames(sample, fps)

            # Build prompt
            prompt = _build_prompt(sample, default_prompt)

            if dry_run:
                print(
                    f"  [{item_idx+1}/{len(work_items)}] "
                    f"{ds_name}/{video_id}/seg_{segment_id} | "
                    f"post-PNR frames={total_num_frames} "
                    f"(fps={fps:.1f}) | "
                    f"prompt={prompt[:60]}... | "
                    f"→ {output_path}"
                )
                stats["generated"] += 1
                continue

            # Extract and resize PNR frame
            pnr_image = _extract_pnr_frame_pil(sample)

            # Capture original input dimensions for post-generation resize
            input_width = pnr_image.width
            input_height = pnr_image.height

            pnr_image = pnr_image.resize(
                (model_resolution["width"], model_resolution["height"]),
                Image.LANCZOS,
            )

            print(
                f"  [{item_idx+1}/{len(work_items)}] "
                f"{ds_name}/{video_id}/seg_{segment_id} | "
                f"frames={total_num_frames} fps={fps:.0f}"
            )

            try:
                _generate_single_model(
                    backend=backend,
                    model_name=model_name,
                    pnr_image=pnr_image,
                    prompt=prompt,
                    total_num_frames=total_num_frames,
                    output_path=output_path,
                    resolution=model_resolution,
                    fps=int(fps),
                )

                # Resize output to match input dimensions
                _resize_video_to_match(
                    output_path, input_width, input_height, int(fps),
                )

                # Concatenate input + generated frames
                pnr_index = sample.get("pnr_index", 0)
                pre_pnr_frames = _load_pre_pnr_frames(
                    frames_dir, pnr_index,
                )
                gen_start = _prepend_input_frames(
                    output_path, pre_pnr_frames, int(fps),
                )

                # I2V generates at the segment fps (no resampling), so
                # gen_fps == orig_fps and gen_start is the raw pre-PNR count.
                align_meta = build_align_meta(
                    stem=seg_dir_name,
                    comparison_mode=MODE_FUTURE_ONLY,
                    gen_start=gen_start,
                    gen_fps=float(int(fps)),
                    orig_fps=fps,
                    pnr_frame_relative=pnr_index,
                    source="i2v",
                )
                try:
                    write_align_sidecar(output_path, align_meta)
                except Exception as sidecar_err:
                    print(f"    ⚠ align sidecar write warning: {sidecar_err}")

                elapsed = time.time() - t0
                print(f"    ✓ saved in {elapsed:.1f}s → {output_path}")
                stats["generated"] += 1

                # Update manifest
                _update_manifest(manifest_path, {
                    "model": model_name,
                    "dataset": ds_name,
                    "video_id": video_id,
                    "segment_id": segment_id,
                    "output_path": output_path,
                    "total_num_frames": total_num_frames,
                    "fps": fps,
                    "generation_fps": float(int(fps)),
                    "comparison_mode": MODE_FUTURE_ONLY,
                    "gen_start": gen_start,
                    "context_frames": gen_start,
                    "pnr_frame_relative": pnr_index,
                    "prompt": prompt,
                    "elapsed_seconds": round(elapsed, 2),
                })

            except Exception as e:
                elapsed = time.time() - t0
                print(f"    ✗ ERROR in {elapsed:.1f}s: {e}")
                traceback.print_exc()
                stats["errors"] += 1
                stats["error_details"].append({
                    "model": model_name,
                    "dataset": ds_name,
                    "video_id": video_id,
                    "segment_id": segment_id,
                    "error": str(e),
                })

        # Unload backend before loading the next one
        if backend is not None:
            print(f"\n  Unloading {model_name}...")
            _unload_backend(backend)
            backend = None

    # Final summary
    print(f"\n{'=' * 70}")
    print(f"  GENERATION COMPLETE")
    print(f"{'=' * 70}")
    print(f"  Generated: {stats['generated']}")
    print(f"  Skipped:   {stats['skipped']}")
    print(f"  Errors:    {stats['errors']}")
    print(f"  Output:    {output_dir}")
    if stats["errors"] > 0:
        print(f"\n  Error details:")
        for err in stats["error_details"][:10]:
            print(f"    - {err['dataset']}/{err.get('video_id', '?')}: "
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
    scripts_cfg = cfg.get("scripts", {})
    run_cfg = scripts_cfg.get("run", {})
    gen_script_cfg = scripts_cfg.get("generation", {})

    # Read parameters from config
    dataset_names = run_cfg.get("datasets", SUPPORTED_DATASETS)
    model_names = gen_script_cfg.get("models", SUPPORTED_MODELS)
    dry_run = run_cfg.get("dry_run", False)
    max_segments = run_cfg.get("max_segments", None)
    backend_type = run_cfg.get("backend", "native")
    tensor_parallel = run_cfg.get("tensor_parallel", 1)

    # Output directory
    output_dir = str(get_output_dir())

    # Skip existing
    skip_existing = run_cfg.get("skip_existing", gen_cfg.get("skip_existing", True))

    # Default prompt
    default_prompt = gen_cfg.get(
        "default_prompt",
        "Continue the video naturally from this frame.",
    )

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
            print(f"ERROR: Invalid shard {shard_id}/{total_shards}. "
                  f"Need 0 <= N < M.")
            sys.exit(1)

    # Video ID filter
    video_ids = run_cfg.get("video_ids", None)

    run_generation(
        dataset_names=dataset_names,
        model_names=model_names,
        output_dir=output_dir,
        skip_existing=skip_existing,
        default_prompt=default_prompt,
        max_segments=max_segments,
        dry_run=dry_run,
        shard_id=shard_id,
        total_shards=total_shards,
        backend_type=backend_type,
        tensor_parallel_size=tensor_parallel,
        video_ids=video_ids,
    )


if __name__ == "__main__":
    main()
