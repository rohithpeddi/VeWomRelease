"""
Run Video Generation — V2V (Video-to-Video) Continuation Pipeline.

Loads PNR-annotated video segments, extracts ALL pre-PNR frames as
visual context, and generates post-PNR continuation using
LTX 2.3 (multi-frame conditioning) or Wan 2.2 VACE (masked generation).

Unlike the I2V pipeline (``run_generation.py``) which uses only the
PNR frame, this V2V pipeline provides the model with full temporal
context — the last ~2 seconds of action before PNR are always preserved
intact, while earlier "history" frames are subsampled if needed to fit
within the model's frame budget.

All parameters are read from the config YAML file (``scripts.run`` and
``scripts.generation_v2v`` sections).

Usage::

    # Use auto-detected config
    python scripts/run_generation_v2v.py

    # Use explicit config
    python scripts/run_generation_v2v.py configs/generation/generation_pragya.yaml
"""
import gc
import json
import os
import random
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
import torchvision.transforms.functional as TF

from configs import load_base_config, get_output_dir, set_config_path
from models.vid_gen.native_backend import MODEL_CAPABILITIES
from models.vid_gen.prompt_builder import V2VPromptBuilder
from configs.setting_aliases import normalize_setting
from scripts.generation_alignment import (
    MODE_FUTURE_ONLY,
    build_align_meta,
    write_align_sidecar,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SUPPORTED_DATASETS = ["captaincook", "holoassist", "oops"]
SUPPORTED_V2V_MODELS = ["ltx23", "ltx25", "wan22_vace", "cosmos3_super"]

# Model single-call frame limits (must be 8k+1)
# cosmos3_super outputs up to 400 frames per call. 241 (= 8*30+1) gives
# gen_per_chunk = 241 - 41 (rolling ctx budget) = 200 generated frames
# per chunk (~8.3 s @ 24 fps) — half the model's output ceiling, chosen
# to minimise chunk boundaries (Cosmos3's 5-frame conditioning makes
# boundaries the weak point) while leaving VRAM headroom. Validate at
# the 1-segment checkpoint before full runs; dial down here if OOM.
MODEL_MAX_FRAMES = {
    "ltx23": 97,
    # ltx25: 121 = 8*15+1 — VERIFY at the 1-segment checkpoint.
    "ltx25": 121,
    "wan22_vace": 81,
    "cosmos3_super": 241,
}

# Native training FPS per model.  Conditioning a 16-fps model on 30-fps
# context makes it see motion at ~2x its trained cadence and produces a
# speed discontinuity at the context/generated boundary.
# cosmos3_super: 24 = the model's native rate (base_fps=24; verified
# by introspection 2026-08-12), consistent with the repo policy of
# running every model at ITS OWN training fps (ltx23 also runs 24
# while wan runs 16). The rate is passed INTO the pipeline (fps +
# frame_rate) and to the encoder, so modeled == encoded everywhere.
MODEL_NATIVE_FPS = {
    "ltx23": 24,
    "ltx25": 24,
    "wan22_vace": 16,
    "cosmos3_super": 24,
}

DEFAULT_FPS = 30.0

# Finalization/completion contract lives in the TORCH-FREE module
# scripts/generation_finalize.py (testable without the model stack).
# Names are re-exported here for existing importers.
from scripts.generation_finalize import (  # noqa: F401 — re-exports
    LOSSLESS_ASSEMBLY_MODELS,
    SIDECAR_MODELS,
    SPOOL_MEMORY_FRAMES,
    FrameSpool,
    finalize_output_video,
    mark_output_in_progress,
    new_run_id,
    output_is_complete,
    validate_final_video,
)


# Plugins whose OUTPUT effect only begins on chunk 1 (chunk 0 is
# cache-only). A single-call generation labeled with one of these is
# provably identical to baseline — mislabeled.
INJECT_ONLY_PLUGINS = {"bachvid"}


def assert_plugins_valid_for_single_call(plugin_config, model_name):
    """Fail a single-call generation whose ONLY enabled plugins can
    never alter a single-call output (BachVid injects from chunk 1)."""
    enabled = {
        name for name, sub in (plugin_config or {}).items()
        if isinstance(sub, dict) and sub.get("enabled")
    }
    if enabled and enabled <= INJECT_ONLY_PLUGINS:
        raise RuntimeError(
            f"{model_name}: plugin variant {sorted(enabled)} on a "
            f"SINGLE-CALL segment — these plugins only take effect "
            f"from chunk 1, so the output would be baseline mislabeled "
            f"as a plugin variant. Drop this arm for short clips or "
            f"raise the generated length past one chunk."
        )


def plugin_config_for_model(gen_cfg: dict, model_name: str):
    """Per-model plugin config selection.

    cosmos3_super / ltx25 read their dedicated sections
    (``generation.plugins_cosmos3`` / ``generation.plugins_ltx25``;
    missing/empty = clean baseline): the Wan-tuned global ``plugins``
    section enables riflex, which has no port on either architecture
    and would hard-fail every run via the wrappers' fail-closed
    variant checks. ltx23 accepts no plugin kwargs at all (the
    backend never forwards them), so it keeps the global section
    harmlessly.
    """
    if model_name == "cosmos3_super":
        return gen_cfg.get("plugins_cosmos3") or {}
    if model_name == "ltx25":
        return gen_cfg.get("plugins_ltx25") or {}
    return gen_cfg.get("plugins")


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _snap_to_valid_frame_count(n: int, minimum: int = 9) -> int:
    """Snap a frame count DOWN to the nearest valid 8k+1 value."""
    if n < minimum:
        return minimum
    k = (n - 1) // 8
    result = k * 8 + 1
    return max(result, minimum)


def _snap_up_to_valid_frame_count(n: int, minimum: int = 9) -> int:
    """Snap a frame count UP to the nearest valid 8k+1 value."""
    if n < minimum:
        return minimum
    remainder = (n - 1) % 8
    if remainder == 0:
        return n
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

    frames_dir = Path(frames_dir)
    if frames_dir.exists():
        return len([
            f for f in frames_dir.iterdir()
            if f.suffix.lower() in (".jpg", ".jpeg", ".png")
        ])
    return 0


# Prompt building is handled by V2VPromptBuilder (models/prompt_builder.py)
# When prompt_style == "anticipated", prompts are read from pre-computed
# textual anticipation JSONs instead.


def _load_anticipated_prompts(
    output_dir: str,
    ds_name: str,
    frames_dir: str,
    video_id: str,
    segment_id: int,
) -> Optional[List[Dict[str, str]]]:
    """Load pre-computed per-chunk anticipation prompts from a world-state JSON.

    Looks up the JSON written by the context-compression pipeline and
    returns the full ``anticipation_prompts`` list (one entry per chunk,
    each with ``positive_prompt`` and optionally ``negative_prompt``).
    Entries may also carry an optional ``events`` list
    (``{"phrase", "start", "end"}`` with chunk-local fractions) which is
    passed through to the IntentAlign plugin when enabled.
    Returns ``None`` if no JSON exists or it contains no prompts.

    Parameters
    ----------
    output_dir : str
        Root output directory (same as used by run_context_compression.py).
    ds_name : str
        Dataset name (e.g. "oops", "captaincook").
    frames_dir : str
        Path to the segment's frames directory.
    video_id : str
        Video identifier.
    segment_id : int
        Segment index.
    """
    seg_dir_name = Path(frames_dir).name if frames_dir else (
        f"{video_id}_seg{segment_id}"
    )
    ant_path = os.path.join(
        output_dir, "anticipation", "textual", ds_name,
        f"{seg_dir_name}_anticipation.json",
    )
    if not os.path.exists(ant_path):
        return None

    try:
        with open(ant_path, "r", encoding="utf-8") as f:
            ant = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None

    prompts = ant.get("anticipation_prompts", [])
    prompts = [p for p in prompts if p.get("positive_prompt")]
    return prompts or None


def _load_predicted_continuation(
    output_dir: str,
    ds_name: str,
    frames_dir: str,
    video_id: str,
    segment_id: int,
) -> Optional[Dict[str, str]]:
    """Load ``predicted_continuation`` from a segment's world-state JSON.

    The context-compression pipeline (``run_context_compression.py``)
    stores the VLM's continuation predictions at coarse time anchors
    (``"+10s"``/``"+20s"``/``"+30s"``) in
    ``<output_dir>/anticipation/state/<ds>/<segment>_state.json``.
    The IntentAlign plugin derives per-chunk intention-event windows
    from these anchors when the anticipation JSON carries no explicit
    ``events``.  Returns ``None`` when unavailable.
    """
    seg_dir_name = Path(frames_dir).name if frames_dir else (
        f"{video_id}_seg{segment_id}"
    )
    state_path = os.path.join(
        output_dir, "anticipation", "state", ds_name,
        f"{seg_dir_name}_state.json",
    )
    if not os.path.exists(state_path):
        return None
    try:
        with open(state_path, "r", encoding="utf-8") as f:
            state = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    cont = state.get("predicted_continuation")
    if isinstance(cont, dict) and cont:
        return {str(k): v for k, v in cont.items() if isinstance(v, str)}
    return None


def _extract_context_frames(
    sample: Dict[str, Any],
) -> Tuple[List[Image.Image], int]:
    """Extract all pre-PNR context frames from a dataset sample.

    Returns
    -------
    tuple of (list of PIL.Image.Image, int)
        Pre-PNR context frames (frame 0 through PNR inclusive) and
        the PNR index.
    """
    frames_tensor = sample["frames"]  # (T, C, H, W), float [0, 1]
    pnr_idx = sample["pnr_index"]

    if frames_tensor.shape[0] == 0:
        raise ValueError(
            f"Empty frames tensor for segment "
            f"{sample.get('video_id', '?')}/seg_{sample.get('segment_id', '?')} "
            f"(frames_dir={sample.get('frames_dir', '?')}). "
            f"The segment's frames directory is missing or contains no images."
        )

    # Clamp pnr_idx to valid range
    pnr_idx = max(0, min(pnr_idx, frames_tensor.shape[0] - 1))

    # Extract frames 0 through PNR (inclusive)
    context_frames = [
        TF.to_pil_image(frames_tensor[i])
        for i in range(pnr_idx + 1)
    ]

    return context_frames, pnr_idx


def _compute_post_pnr_seconds(
    sample: Dict[str, Any],
    segment_fps: float,
) -> float:
    """Compute the post-PNR duration to generate, in seconds."""
    pnr_ts = sample["pnr_frame_ts"]
    end_time = sample["end_time"]
    start_time = sample["start_time"]

    if end_time > 0:
        post_pnr_seconds = end_time - pnr_ts
    else:
        total_frames = _read_segment_total_frames(
            sample.get("metadata", {}).get("frames_dir", "")
        )
        if total_frames > 0 and segment_fps > 0:
            total_duration = total_frames / segment_fps
            post_pnr_seconds = total_duration - (pnr_ts - start_time)
        else:
            post_pnr_seconds = 3.0

    return max(0.5, post_pnr_seconds)


def _resample_frames_to_fps(
    frames: List[Image.Image],
    src_fps: float,
    dst_fps: float,
) -> List[Image.Image]:
    """Uniformly resample a frame list from ``src_fps`` to ``dst_fps``.

    Keeps the first and last frames; used to feed a model context at its
    native training cadence (e.g. 30 fps footage → 16 fps for Wan).
    """
    if not frames or dst_fps >= src_fps or src_fps <= 0:
        return list(frames)

    import numpy as np

    duration = len(frames) / src_fps
    n_out = max(2, int(round(duration * dst_fps)))
    indices = np.round(np.linspace(0, len(frames) - 1, n_out)).astype(int)
    return [frames[i] for i in indices]


# ---------------------------------------------------------------------------
# Video utilities
# ---------------------------------------------------------------------------

def _concatenate_videos(
    chunk_paths: List[str],
    output_path: str,
    fps: int,
    max_frames: Optional[int] = None,
) -> str:
    """Concatenate multiple video chunks into a single output file.

    ``max_frames`` trims the concatenated result to an exact length —
    per-chunk frame counts get snapped to valid model counts, so the
    stitched video can slightly overshoot the requested duration.
    """
    import imageio

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    written = 0
    writer = imageio.get_writer(output_path, fps=fps)
    for chunk_path in chunk_paths:
        if max_frames is not None and written >= max_frames:
            break
        reader = imageio.get_reader(chunk_path)
        for frame in reader:
            if max_frames is not None and written >= max_frames:
                break
            writer.append_data(frame)
            written += 1
        reader.close()
    writer.close()

    # Aggregate per-chunk run fingerprints (models like ltx25 write
    # `<chunk>.run.json` sidecars) into ONE final sidecar, then clean
    # up ALL intermediates — leftover sidecars previously kept the
    # hidden chunk dir alive and the final MP4 carried no provenance.
    chunk_meta = []
    for chunk_path in chunk_paths:
        sidecar = chunk_path + ".run.json"
        if os.path.exists(sidecar):
            try:
                chunk_meta.append(json.loads(
                    Path(sidecar).read_text()))
            except (OSError, json.JSONDecodeError):
                pass
    if chunk_meta:
        Path(str(output_path) + ".run.json").write_text(json.dumps(
            {"chunks": chunk_meta, "n_chunks": len(chunk_meta),
             "frames_written": written, "fps": fps,
             "complete": True},
            indent=1, default=str))

    # Clean up intermediate chunk files + sidecars
    for chunk_path in chunk_paths:
        for victim in (chunk_path, chunk_path + ".run.json"):
            try:
                os.remove(victim)
            except OSError:
                pass

    return output_path


def _write_frames_to_video(
    frames: List[Image.Image],
    output_path: str,
    fps: int,
) -> str:
    """Write a list of PIL frames to a video file."""
    import imageio
    import numpy as np

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    writer = imageio.get_writer(output_path, fps=fps)
    for frame in frames:
        writer.append_data(np.array(frame))
    writer.close()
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


# Default context frames per chunk when chunked generation is needed.
# MUST be ≡ 1 (mod 4): Wan's VAE maps pixel frames 4i-3..4i into latent
# frame i, so a context length of 4k+1 puts the context/generate boundary
# exactly on a latent-frame boundary.  (40 caused a mid-latent-frame seam
# at the start of every chunk.)
DEFAULT_CHUNK_CONTEXT = 41

# Default ratio of trailing frames to preserve intact during subsampling.
PRESERVE_TAIL_RATIO = 0.3

# Number of leading real-context frames used as a persistent identity/scene
# anchor across all chunks (passed to VACE's reference path when supported).
DEFAULT_ANCHOR_FRAMES = 1


def _v2v_extra_kwargs(backend, **candidates) -> dict:
    """Filter optional V2V kwargs to those the backend's signature accepts.

    Lets the chunked loop request Tier-0 features (contiguous context via
    ``subsample=False``, identity ``reference_images``) without breaking
    backends/models that don't support them (vLLM-Omni, LTX). ``None`` values
    are dropped so unset options fall back to the backend default.
    """
    import inspect
    params = inspect.signature(backend.generate_v2v).parameters
    return {
        k: v for k, v in candidates.items()
        if k in params and v is not None
    }


def _subsample_frames(
    frames: List[Image.Image],
    max_context: int,
    preserve_tail_ratio: float = PRESERVE_TAIL_RATIO,
) -> List[Image.Image]:
    """Subsample a frame list to fit within a context budget.

    Strategy (70/30 split):
      - Always keep frame 0 (scene establishment)
      - Preserve the last ``preserve_tail_ratio`` fraction of source
        frames intact (recent action)
      - Uniformly subsample the earlier "history" frames

    Parameters
    ----------
    frames : list of PIL.Image.Image
        Source frames to subsample.
    max_context : int
        Target number of frames after subsampling.
    preserve_tail_ratio : float
        Fraction of source frames to keep intact from the end.

    Returns
    -------
    list of PIL.Image.Image
        Subsampled frames.
    """
    import numpy as np

    if len(frames) <= max_context:
        return list(frames)

    if max_context < 1:
        return [frames[-1]]

    if max_context == 1:
        return [frames[-1]]

    # Last 30% of source preserved intact
    tail_count = max(1, int(len(frames) * preserve_tail_ratio))
    tail_start = max(1, len(frames) - tail_count)
    tail_indices = list(range(tail_start, len(frames)))
    n_tail = len(tail_indices)

    # Budget for early history (frame 0 + sampled middle)
    n_early = max_context - n_tail - 1  # -1 for frame 0
    if n_early <= 0:
        # Tail alone exceeds budget — subsample from tail region
        n_from_tail = max(max_context - 1, 1)
        indices = [0] + sorted(
            int(x) for x in np.linspace(
                tail_start, len(frames) - 1, n_from_tail,
            ).tolist()
        )
    else:
        early_indices = sorted(
            int(x) for x in np.linspace(
                1, tail_start - 1, n_early,
            ).tolist()
        )
        indices = [0] + early_indices + tail_indices

    indices = sorted(set(indices))
    return [frames[i] for i in indices]


def _read_frames_from_video(video_path: str) -> List[Image.Image]:
    """Read all frames from a video file as PIL Images."""
    import imageio

    reader = imageio.get_reader(video_path)
    frames = [Image.fromarray(f) for f in reader]
    reader.close()
    return frames


def _align_ctx_budget(n: int, model_max: int) -> int:
    """Round a context budget UP to 4k+1 and clamp below the model max.

    Keeps the context/generate boundary on a latent-frame boundary while
    always reserving at least 8 frames of generation budget.
    """
    n = max(5, n)
    rem = (n - 1) % 4
    if rem:
        n += 4 - rem
    max_ctx = model_max - 8
    if n > max_ctx:
        n = (max_ctx - 1) // 4 * 4 + 1
    return n


def _unpack_v2v_result(backend_result) -> tuple:
    """Normalize a backend.generate_v2v result to (path, frames_or_None)."""
    if isinstance(backend_result, tuple):
        return backend_result[0], backend_result[1]
    return backend_result, None


def _generate_v2v_chunked(
    backend,
    model_name: str,
    context_frames: List[Image.Image],
    prompt: str,
    num_gen_frames: int,
    width: int,
    height: int,
    output_path: str,
    fps: int,
    chunk_context_frames: Optional[int] = None,
    seed: int = 42,
    anchor_frames: int = DEFAULT_ANCHOR_FRAMES,
    plugin_config: Optional[dict] = None,
    chunk_prompts: Optional[List[Dict[str, str]]] = None,
    predicted_continuation: Optional[Dict[str, str]] = None,
    collect_frames: bool = False,
    run_id: Optional[str] = None,
):
    """Generate V2V continuation with contiguous-overlap chunked generation.

    With ``collect_frames=True`` (lossless assembly path — use with
    backends whose MODEL_CAPABILITIES declare raw_frame_return), the
    final concatenation encode is SKIPPED: returns
    ``(None, frames, chunk_sidecar_meta)`` for the caller's
    single-encode finalizer (finalize_output_video), where ``frames``
    is a list (single call) or a RAM-capped FrameSpool (chunked).
    Chunk artifacts are RETAINED until the caller finalizes and calls
    the spool's ``cleanup()``. Backends declaring
    ``raw_handoff_no_encode`` additionally skip the per-chunk H.264
    encode. Otherwise returns the encoded output path (legacy).

    When the total frames to generate exceeds the model's single-call
    limit, this uses a **contiguous rolling-context** approach (Tier-0):

    1. **Chunk 0:** Condition on the most recent ``chunk_context_frames``
       *contiguous* real context frames (native cadence preserved) and
       generate up to ``gen_per_chunk`` new frames.
    2. **Chunk N > 0:** Condition on the last ``chunk_context_frames``
       *contiguous* frames of the generated timeline so far (the overlap
       window), and generate the next batch.  VACE returns only the new
       frames, so the overlap acts purely as continuation conditioning.
       Frames are handed between chunks **in memory** when the backend
       supports it — re-reading lossy H.264 chunk files accumulates
       compression drift and color shift across chunks.
    3. **Identity anchor:** The first ``anchor_frames`` real context frames
       are passed to every chunk as ``reference_images`` (when supported),
       locking character/scene across the whole extension.
    4. **Per-chunk seed:** ``seed + chunk_idx`` avoids frozen/repetitive
       motion from re-using identical noise each chunk.
    5. **Per-chunk prompts:** when ``chunk_prompts`` is provided
       (anticipated mode), chunk N uses entry ``min(N, len-1)`` so the
       described action progresses instead of repeating.
    6. **Concatenation:** Generated frames are stitched and trimmed to
       exactly ``num_gen_frames``.

    Parameters
    ----------
    backend : VideoGenerationBackend
        Loaded backend instance.
    model_name : str
        Model identifier (for looking up max frames).
    context_frames : list of PIL.Image.Image
        Pre-PNR context frames (already resampled to generation FPS).
    prompt : str
        Text description for generation (fallback for all chunks).
    num_gen_frames : int
        Total post-PNR frames to generate.
    width, height : int
        Output resolution.
    output_path : str
        Final output video path.
    fps : int
        Output video FPS.
    chunk_context_frames : int, optional
        Size of the contiguous overlap/context window per chunk.
        Default: 41 (latent-frame aligned).
    seed : int
        Base random seed; chunk N uses ``seed + N``.
    anchor_frames : int
        Number of leading real-context frames used as a persistent identity
        anchor (VACE ``reference_images``).  0 disables the anchor.
    plugin_config : dict, optional
        ``generation.plugins`` config forwarded to the model.
    chunk_prompts : list of dict, optional
        Per-chunk prompt dicts with ``positive_prompt`` and optionally
        ``negative_prompt`` (from the anticipation pipeline).  An entry
        may also carry ``events`` for the IntentAlign plugin.
    predicted_continuation : dict, optional
        World-state continuation anchors (``"+10s"`` → description) used
        to derive per-chunk IntentAlign event windows when the prompt
        entries carry no explicit ``events``.

    Returns
    -------
    str
        Path to the saved video.
    """
    model_max = MODEL_MAX_FRAMES.get(model_name, 97)
    ctx_budget = _align_ctx_budget(
        chunk_context_frames or DEFAULT_CHUNK_CONTEXT, model_max,
    )
    # No individual snapping of the gen count — only the TOTAL
    # (context + gen) must hit a valid frame count, and the model
    # enforces that internally.  ctx=41, gen=40 → total 81. ✓
    gen_per_chunk = model_max - ctx_budget

    # Persistent identity/scene anchor = first real context frame(s) —
    # only for models that actually USE a reference path (capability
    # declaration, not signature-sniffing: LTX accepts the kwarg but
    # ignores it, and logging "anchor=1f" there would be a lie).
    _caps = MODEL_CAPABILITIES.get(model_name, {})
    anchor = (context_frames[:anchor_frames]
              if anchor_frames > 0 and _caps.get("reference_images")
              else None)

    def _prompt_for_chunk(idx: int) -> tuple:
        """(positive, negative) prompt for chunk idx."""
        if chunk_prompts:
            entry = chunk_prompts[min(idx, len(chunk_prompts) - 1)]
            return (
                entry.get("positive_prompt") or prompt,
                entry.get("negative_prompt"),
            )
        return prompt, None

    def _events_for_chunk(idx: int, frames_done: int, this_gen: int):
        """Intention events for chunk idx (IntentAlign), or None.

        Explicit ``events`` on the chunk's prompt entry win; otherwise
        events are derived from the world-state continuation anchors
        using the chunk's position on the generated timeline.
        """
        if chunk_prompts:
            entry = chunk_prompts[min(idx, len(chunk_prompts) - 1)]
            events = entry.get("events")
            if events:
                return events
        if predicted_continuation and fps > 0:
            from models.vid_gen.plugins.intent_align import (
                derive_event_windows,
            )
            events = derive_event_windows(
                predicted_continuation,
                chunk_start_s=frames_done / fps,
                chunk_duration_s=this_gen / fps,
            )
            return events or None
        return None

    # Check if a single call is sufficient
    single_call_ctx = _align_ctx_budget(
        min(len(context_frames), ctx_budget), model_max,
    )
    if num_gen_frames <= model_max - single_call_ctx:
        # Single call is enough — no chunking needed. Keep VACE's internal
        # subsample (context is the full real history here) but still anchor.
        # Inject-only plugin variants (bachvid) can never act here.
        assert_plugins_valid_for_single_call(plugin_config, model_name)
        pos, neg = _prompt_for_chunk(0)
        result = backend.generate_v2v(
            context_frames=context_frames,
            prompt=pos,
            num_gen_frames=num_gen_frames,
            width=width,
            height=height,
            output_path=output_path,
            fps=fps,
            seed=seed,
            **_v2v_extra_kwargs(
                backend,
                reference_images=anchor,
                plugin_config=plugin_config,
                negative_prompt=neg,
                chunk_idx=0,
                return_frames=True,
                # Raw handoff without the intermediate H.264 encode —
                # the driver's finalizer produces the only mp4. None
                # (dropped by the filter) when the capability is absent.
                encode_output=(False if collect_frames
                               and _caps.get("raw_handoff_no_encode")
                               else None),
                intent_events=_events_for_chunk(0, 0, num_gen_frames),
            ),
        )
        path, frames = _unpack_v2v_result(result)
        if collect_frames:
            if frames is None:
                frames = _read_frames_from_video(path)
            if not frames:
                raise RuntimeError(
                    f"{model_name}: single-call generation produced "
                    f"ZERO frames — backend/pipeline fault.")
            meta = []
            sc = str(path) + ".run.json"
            if os.path.exists(sc):
                try:
                    meta.append(json.loads(Path(sc).read_text()))
                except (OSError, json.JSONDecodeError):
                    pass
            return None, frames[:num_gen_frames], meta
        # Model snapping can overshoot the requested count — trim exact.
        if frames is not None and len(frames) > num_gen_frames:
            _write_frames_to_video(frames[:num_gen_frames], path, fps)
        return path

    # --- Chunked generation with contiguous rolling context ---
    print(f"    Chunked V2V: {num_gen_frames} frames needed, "
          f"max {model_max}/call, ctx_budget={ctx_budget} (contiguous) → "
          f"{gen_per_chunk} gen/chunk"
          + (f", anchor={len(anchor)}f" if anchor else ", no anchor"))

    # Tier-0 features for the chunked path: contiguous context (no second
    # subsample), persistent identity anchor, and in-memory frame handoff —
    # all guarded by backend support.
    chunk_extra = _v2v_extra_kwargs(
        backend, subsample=False, reference_images=anchor,
        plugin_config=plugin_config, return_frames=True,
        # Raw handoff mode: skip the per-chunk H.264 encode entirely
        # (the frames only feed the rolling context and the final
        # encode — writing+deleting chunk mp4s was pure waste).
        encode_output=(False if collect_frames
                       and _caps.get("raw_handoff_no_encode")
                       else None),
    )

    # RUN-scoped suffix (never just the PID — same-process retries and
    # PID reuse would share it): a concurrent attempt or the successor
    # of a crashed one must never see another run's chunk artifacts —
    # stale spool frames in a reused directory could silently mix into
    # a different run's assembly.
    chunk_dir = Path(output_path).parent / (
        f".chunks_{Path(output_path).stem}.{run_id or new_run_id()}")
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunk_paths = []
    manifest_records: list = []

    # Rolling state: contiguous tail of the real→generated timeline.
    tail_buffer = list(context_frames[-ctx_budget:])
    remaining = num_gen_frames
    chunk_idx = 0
    # Lossless-assembly accumulator: RAM-capped, spills losslessly to
    # PNGs under the chunk dir. Retained (with the chunk sidecars)
    # until the caller's finalize SUCCEEDS. Honest recovery scope: a
    # same-process finalize retry has everything; after a CRASH only
    # the spilled tail remains on disk (forensics), and the sample is
    # rerun via output_is_complete. Legacy mode never accumulates
    # frames (it concatenates the chunk files).
    gen_spool = FrameSpool(chunk_dir / "spool") if collect_frames else None
    if gen_spool is not None:
        gen_spool.cleanup_root = chunk_dir

    while remaining > 0:
        this_gen = min(gen_per_chunk, remaining)
        chunk_seed = seed + chunk_idx
        pos, neg = _prompt_for_chunk(chunk_idx)
        chunk_events = _events_for_chunk(
            chunk_idx, num_gen_frames - remaining, this_gen,
        )

        chunk_path = str(chunk_dir / f"chunk_{chunk_idx:03d}.mp4")
        print(f"    Chunk {chunk_idx} (V2V): {this_gen} gen frames "
              f"with {len(tail_buffer)} contiguous context "
              f"({remaining} remaining), seed={chunk_seed}")

        result = backend.generate_v2v(
            context_frames=tail_buffer,
            prompt=pos,
            num_gen_frames=this_gen,
            width=width,
            height=height,
            output_path=chunk_path,
            fps=fps,
            seed=chunk_seed,
            **{
                **chunk_extra,
                **_v2v_extra_kwargs(
                    backend, chunk_idx=chunk_idx, negative_prompt=neg,
                    intent_events=chunk_events,
                ),
            },
        )
        chunk_path, gen_frames = _unpack_v2v_result(result)
        if gen_frames is None:
            # Backend without in-memory handoff — fall back to file read.
            gen_frames = _read_frames_from_video(chunk_path)
        if not gen_frames:
            # A zero-frame chunk would loop forever (remaining never
            # decreases) — fail loudly instead.
            raise RuntimeError(
                f"{model_name}: chunk {chunk_idx} produced ZERO frames "
                f"({remaining} still required) — backend/pipeline "
                f"fault; aborting instead of looping."
            )
        chunk_paths.append(chunk_path)
        if gen_spool is not None:
            gen_spool.extend(gen_frames)
            # Per-chunk manifest: what was generated with what — makes
            # an interrupted long run inspectable (and is the substrate
            # for future resume-from-spool support).
            manifest_records.append({
                "chunk_idx": chunk_idx, "n_frames": len(gen_frames),
                "seed": chunk_seed, "prompt": pos,
            })
            try:
                (chunk_dir / "manifest.json").write_text(json.dumps({
                    "model": model_name, "output_path": str(output_path),
                    "num_gen_frames": num_gen_frames, "fps": fps,
                    "frames_spooled": len(gen_spool),
                    "chunks": manifest_records,
                }, indent=1))
            except OSError:
                pass

        # Slide the contiguous overlap window forward over the new frames.
        tail_buffer = (tail_buffer + gen_frames)[-ctx_budget:]

        remaining -= len(gen_frames)
        chunk_idx += 1

    if collect_frames:
        # Lossless assembly path: hand the accumulated frames (exactly
        # trimmed) plus per-chunk sidecar metadata to the caller's
        # single-encode finalizer. Chunk artifacts (spool + sidecars +
        # manifest) are RETAINED until the caller's finalize succeeds
        # and calls gen_spool.cleanup() — never deleted before the
        # final mp4 exists.
        chunk_meta = []
        for cp in chunk_paths:
            sc = cp + ".run.json"
            if os.path.exists(sc):
                try:
                    chunk_meta.append(json.loads(Path(sc).read_text()))
                except (OSError, json.JSONDecodeError):
                    pass
        return None, gen_spool.trim(num_gen_frames), chunk_meta

    # Concatenate all gen-only chunks, trimmed to the exact request.
    result = _concatenate_videos(
        chunk_paths, output_path, fps, max_frames=num_gen_frames,
    )

    # Clean up chunk directory
    try:
        chunk_dir.rmdir()
    except OSError:
        pass

    return result


# ---------------------------------------------------------------------------
# Model loader
# ---------------------------------------------------------------------------

def _load_v2v_backend(
    model_name: str,
    backend_type: str = "native",
    tensor_parallel_size: int = 1,
    vllm_omni_config: dict = None,
):
    """Load a V2V generation backend by name.

    Parameters
    ----------
    model_name : str
        ``"ltx23"`` or ``"wan22_vace"``.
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

def _repair_manifest(raw: str) -> list:
    """Try to recover entries from a corrupted manifest JSON.

    When multiple shards write concurrently without locking the file can end
    up containing two (or more) concatenated JSON arrays, e.g.
    ``[...][...]``.  This helper uses ``json.JSONDecoder.raw_decode`` to
    extract all valid top-level arrays/objects and merge them.
    """
    decoder = json.JSONDecoder()
    entries: list = []
    idx = 0
    while idx < len(raw):
        # Skip whitespace
        while idx < len(raw) and raw[idx] in " \t\n\r":
            idx += 1
        if idx >= len(raw):
            break
        try:
            obj, end_idx = decoder.raw_decode(raw, idx)
            if isinstance(obj, list):
                entries.extend(obj)
            elif isinstance(obj, dict):
                entries.append(obj)
            idx = end_idx
        except json.JSONDecodeError:
            # Skip one character and keep trying
            idx += 1
    return entries


def _update_manifest(manifest_path: str, entry: Dict[str, Any]) -> None:
    """Append an entry to the generation manifest JSON file.

    Uses ``fcntl`` file-locking (Linux) to safely handle concurrent writes
    from multiple shards.  If the manifest is already corrupted (e.g. from
    a previous un-locked run) it attempts to repair it before appending.
    """
    os.makedirs(os.path.dirname(manifest_path) or ".", exist_ok=True)

    try:
        import fcntl

        with open(manifest_path, "a+", encoding="utf-8") as f:
            # Acquire an exclusive lock (blocks until available)
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.seek(0)
                raw = f.read().strip()
                if raw:
                    try:
                        manifest = json.loads(raw)
                        if not isinstance(manifest, list):
                            manifest = [manifest]
                    except json.JSONDecodeError:
                        manifest = _repair_manifest(raw)
                else:
                    manifest = []

                manifest.append(entry)

                f.seek(0)
                f.truncate()
                json.dump(manifest, f, indent=2)
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    except ImportError:
        # Windows fallback — no fcntl; use simple read/write
        manifest = []
        if os.path.exists(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as f:
                raw = f.read().strip()
            if raw:
                try:
                    manifest = json.loads(raw)
                    if not isinstance(manifest, list):
                        manifest = [manifest]
                except json.JSONDecodeError:
                    manifest = _repair_manifest(raw)
        manifest.append(entry)
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run_v2v_generation(
    dataset_names: List[str],
    model_names: List[str],
    output_dir: str,
    skip_existing: bool = True,
    resolution_config: Optional[Dict] = None,
    max_segments: Optional[int] = None,
    dry_run: bool = False,
    shard_id: Optional[int] = None,
    total_shards: Optional[int] = None,
    max_context_frames: Optional[int] = None,
    backend_type: str = "native",
    tensor_parallel_size: int = 1,
    video_ids: Optional[List[str]] = None,
    prompt_style: str = "simple",
    chunk_context_frames: Optional[int] = None,
    anchor_frames: int = DEFAULT_ANCHOR_FRAMES,
    generation_fps: Any = "native",
) -> Dict[str, Any]:
    """Run the V2V video generation pipeline.

    Parameters
    ----------
    dataset_names : list of str
        Datasets to process.
    model_names : list of str
        V2V models to use (e.g. ["ltx23", "wan22_vace"]).
    output_dir : str
        Root output directory for generated videos.
    skip_existing : bool
        Skip segments whose output already exists.
    default_prompt : str
        Fallback prompt when descriptions are unavailable.
    resolution_config : dict, optional
        Per-model resolution config.
    max_segments : int, optional
        Maximum segments per dataset (for testing).
    dry_run : bool
        Print plan without loading models.
    shard_id, total_shards : int, optional
        For multi-process sharding.
    max_context_frames : int, optional
        Override max context frames (default: use all available).
    generation_fps : "native", int, or None
        FPS at which to condition and generate.  ``"native"`` (default)
        uses the model's training FPS (Wan: 16); an int forces that
        rate; ``None``/0 keeps the segment's original FPS (legacy
        behavior — causes a motion-cadence mismatch for Wan).
        Never upsamples above the segment FPS.

    Returns
    -------
    dict
        Summary statistics.
    """
    from dataloader.generation_loader import get_generation_datasets

    # Load config defaults
    cfg = load_base_config()
    gen_cfg = cfg.get("generation", {})
    prompt_config = gen_cfg.get("prompt_config", {})
    prompt_builder = V2VPromptBuilder(prompt_config)

    # Base seed for chunked generation (chunk N uses seed + N).
    seed = int(gen_cfg.get("seed", 42))

    if resolution_config is None:
        resolution_config = gen_cfg.get("resolution", {
            "ltx23": {"width": 768, "height": 512},
            "ltx25": {"width": 768, "height": 512},
            "wan22_vace": {"width": 832, "height": 480},
            "cosmos3_super": {"width": 832, "height": 480},
        })

    # Header
    print("=" * 70)
    print("  V2V PNR-Conditioned Video Continuation Pipeline")
    print("=" * 70)
    print(f"  Datasets:      {dataset_names}")
    print(f"  Models:        {model_names}")
    print(f"  Output dir:    {output_dir}")
    print(f"  Skip existing: {skip_existing}")
    print(f"  Max segments:  {max_segments or 'all'}")
    print(f"  Max context:   {max_context_frames or 'all (auto)'}")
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

    # Shuffle work items so parallel runs across machines process in
    # different order — combined with skip_existing this balances load.
    random.shuffle(work_items)

    manifest_path = os.path.join(output_dir, "v2v_generation_manifest.json")
    stats = {
        "total": len(work_items) * len(model_names),
        "generated": 0,
        "skipped": 0,
        "errors": 0,
        "error_details": [],
    }

    # Process one model at a time
    for model_name in model_names:
        print(f"\n{'=' * 70}")
        print(f"  V2V Model: {model_name}")
        print(f"{'=' * 70}")

        model_resolution = resolution_config.get(model_name, {
            "width": 768, "height": 512,
        })
        model_max = MODEL_MAX_FRAMES.get(model_name, 97)

        backend = None
        if not dry_run:
            print(f"\n  Loading {model_name} (V2V, backend={backend_type})...")
            backend = _load_v2v_backend(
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
                    "model": model_name, "dataset": ds_name,
                    "segment_idx": seg_idx, "error": str(e),
                })
                continue

            # Skip segments with no frames (directory missing or empty)
            if sample["num_frames"] == 0:
                print(f"  [{item_idx+1}/{len(work_items)}] "
                      f"SKIP {ds_name}[{seg_idx}]: no frames found "
                      f"(frames_dir={sample.get('frames_dir', '?')})")
                stats["errors"] += 1
                stats["error_details"].append({
                    "model": model_name, "dataset": ds_name,
                    "segment_idx": seg_idx,
                    "error": f"No frames in {sample.get('frames_dir', '?')}",
                })
                continue

            video_id = sample["video_id"]
            segment_id = sample["segment_id"]

            # Filter by video IDs if specified
            if video_ids and video_id not in video_ids:
                continue

            frames_dir = sample.get("frames_dir", "")
            if not frames_dir:
                frames_dir = str(Path(sample.get("metadata", {}).get(
                    "frames_dir", ""
                )))

            # Build output path: v2v/{prompt_style}/{model}/{dataset}/{segment_name}.mp4
            seg_dir_name = Path(frames_dir).name if frames_dir else (
                f"{video_id}_seg{segment_id}"
            )
            output_path = os.path.join(
                output_dir, "v2v", prompt_style, model_name, ds_name,
                f"{seg_dir_name}.mp4",
            )

            # Skip existing (sidecar-gated for models that write one)
            if skip_existing and output_is_complete(output_path,
                                                    model_name):
                stats["skipped"] += 1
                continue

            # Read segment FPS and resolve the generation FPS.
            if frames_dir:
                sample.setdefault("metadata", {})["frames_dir"] = frames_dir
            seg_fps = _read_segment_fps(frames_dir)

            gen_fps = generation_fps
            if gen_fps in (None, 0, "native"):
                gen_fps = MODEL_NATIVE_FPS.get(model_name, seg_fps) \
                    if generation_fps == "native" else seg_fps
            gen_fps = float(gen_fps)
            if seg_fps > 0:
                gen_fps = min(gen_fps, seg_fps)

            # Post-PNR duration in seconds → frames at generation FPS.
            post_pnr_seconds = _compute_post_pnr_seconds(sample, seg_fps)
            num_gen_frames = max(9, int(round(post_pnr_seconds * gen_fps)))

            # Extract context frames; resample to the generation cadence
            # so the model sees motion at its trained speed.
            context_frames, pnr_idx = _extract_context_frames(sample)
            if gen_fps < seg_fps:
                context_frames = _resample_frames_to_fps(
                    context_frames, seg_fps, gen_fps,
                )

            # Apply optional user-specified context cap.  Keep the MOST
            # RECENT frames — the continuation is conditioned on the
            # action leading up to the PNR boundary, so dropping the
            # tail would sever the conditioning.
            if max_context_frames is not None:
                context_frames = context_frames[-max_context_frames:]

            # Build prompt(s) — either per-chunk prompts from the
            # pre-computed anticipation JSON, or a single prompt from
            # the baseline prompt builder.
            # World-state continuation anchors → IntentAlign event
            # windows (only worth loading when the plugin is enabled).
            predicted_continuation = None
            intent_cfg = (gen_cfg.get("plugins") or {}).get(
                "intent_align", {},
            )
            if intent_cfg.get("enabled"):
                predicted_continuation = _load_predicted_continuation(
                    output_dir, ds_name, frames_dir, video_id, segment_id,
                )

            chunk_prompts = None
            if prompt_style == "anticipated":
                chunk_prompts = _load_anticipated_prompts(
                    output_dir, ds_name, frames_dir, video_id, segment_id,
                )
                if not chunk_prompts:
                    print(
                        f"  [{item_idx+1}/{len(work_items)}] "
                        f"SKIP {ds_name}/{video_id}/seg_{segment_id}: "
                        f"no anticipation JSON found")
                    stats["errors"] += 1
                    stats["error_details"].append({
                        "model": model_name, "dataset": ds_name,
                        "video_id": video_id, "segment_id": segment_id,
                        "error": "No anticipation JSON found",
                    })
                    continue
                prompt = chunk_prompts[0]["positive_prompt"]
            else:
                prompt = prompt_builder.build(
                    sample=sample,
                    dataset_name=ds_name,
                    prompt_style=prompt_style,
                )

            if dry_run:
                print(
                    f"  [{item_idx+1}/{len(work_items)}] "
                    f"{ds_name}/{video_id}/seg_{segment_id} | "
                    f"context={len(context_frames)} frames, "
                    f"gen={num_gen_frames} frames "
                    f"(seg_fps={seg_fps:.1f}, gen_fps={gen_fps:.1f}, "
                    f"max={model_max}) | "
                    f"prompt={prompt[:50]}... | "
                    f"→ {output_path}"
                )
                stats["generated"] += 1
                continue

            # Resize context frames to model resolution
            width = model_resolution["width"]
            height = model_resolution["height"]

            # Capture original input dimensions for post-generation resize
            input_width = context_frames[0].width
            input_height = context_frames[0].height

            print(
                f"  [{item_idx+1}/{len(work_items)}] "
                f"{ds_name}/{video_id}/seg_{segment_id} | "
                f"context={len(context_frames)} gen={num_gen_frames}"
            )

            try:
                use_lossless = model_name in LOSSLESS_ASSEMBLY_MODELS
                run_id = None
                if use_lossless:
                    # Invalidate stale completion state BEFORE
                    # generation — a forced rerun must never pair new
                    # media with an old sidecar's provenance.
                    run_id = new_run_id()
                    # (task/conditioning terminology is stamped by
                    # mark_output_in_progress itself — protected keys.)
                    mark_output_in_progress(
                        output_path, run_id,
                        extra={"model": model_name, "mode": "v2v"})
                gen_result = _generate_v2v_chunked(
                    backend=backend,
                    model_name=model_name,
                    context_frames=context_frames,
                    prompt=prompt,
                    num_gen_frames=num_gen_frames,
                    width=width,
                    height=height,
                    output_path=output_path,
                    fps=int(round(gen_fps)),
                    chunk_context_frames=chunk_context_frames,
                    seed=seed,
                    anchor_frames=anchor_frames,
                    plugin_config=plugin_config_for_model(
                        gen_cfg, model_name),
                    chunk_prompts=chunk_prompts,
                    predicted_continuation=predicted_continuation,
                    collect_frames=use_lossless,
                    run_id=run_id,
                )

                if use_lossless:
                    # SINGLE final encode: resize + prepend + validate
                    # + atomic replace, all from raw in-memory frames.
                    # The alignment sidecar is written INSIDE the
                    # completion transaction (scoring requires it) —
                    # the complete flag comes last, only after media
                    # AND alignment both landed.
                    _, gen_frames_final, chunk_meta = gen_result
                    align_meta = build_align_meta(
                        stem=seg_dir_name,
                        comparison_mode=MODE_FUTURE_ONLY,
                        gen_start=len(context_frames),
                        gen_fps=gen_fps,
                        orig_fps=seg_fps,
                        pnr_frame_relative=pnr_idx,
                        source="v2v",
                    )
                    gen_start = finalize_output_video(
                        gen_frames_final, context_frames, output_path,
                        int(round(gen_fps)), input_width, input_height,
                        chunk_meta=chunk_meta,
                        extra_meta={
                            "model": model_name,
                            "gen_fps": gen_fps, "source_fps": seg_fps,
                            "requested_gen_frames": num_gen_frames,
                        },
                        align_meta=align_meta,
                        run_id=run_id,
                    )
                    # Finalize succeeded — only now drop the retained
                    # chunk artifacts (spool/manifest/sidecars).
                    cleanup = getattr(gen_frames_final, "cleanup", None)
                    if callable(cleanup):
                        cleanup()
                else:
                    # Legacy file-based postprocess.
                    _resize_video_to_match(
                        output_path, input_width, input_height,
                        int(round(gen_fps)),
                    )
                    gen_start = _prepend_input_frames(
                        output_path, context_frames,
                        int(round(gen_fps)),
                    )
                    align_meta = build_align_meta(
                        stem=seg_dir_name,
                        comparison_mode=MODE_FUTURE_ONLY,
                        gen_start=gen_start,
                        gen_fps=gen_fps,
                        orig_fps=seg_fps,
                        pnr_frame_relative=pnr_idx,
                        source="v2v",
                    )
                    try:
                        write_align_sidecar(output_path, align_meta)
                    except Exception as sidecar_err:
                        print(f"    ⚠ align sidecar write warning: "
                              f"{sidecar_err}")

                elapsed = time.time() - t0
                print(f"    ✓ saved in {elapsed:.1f}s → {output_path}")
                stats["generated"] += 1

                try:
                    _update_manifest(manifest_path, {
                        "model": model_name,
                        "dataset": ds_name,
                        "video_id": video_id,
                        "segment_id": segment_id,
                        "output_path": output_path,
                        "context_frames": len(context_frames),
                        "gen_frames": num_gen_frames,
                        "fps": seg_fps,
                        "generation_fps": gen_fps,
                        "comparison_mode": MODE_FUTURE_ONLY,
                        "gen_start": gen_start,
                        "pnr_frame_relative": pnr_idx,
                        "prompt": prompt,
                        "n_chunk_prompts": len(chunk_prompts) if chunk_prompts else 0,
                        "elapsed_seconds": round(elapsed, 2),
                        # Precise task naming (mode stays for tool
                        # compatibility): continuation, not restyling.
                        "mode": "v2v",
                        "task": "video_continuation",
                        "conditioning": "multi_frame_prefix",
                        "output_layout": "context_plus_generated_future",
                    })
                except Exception as manifest_err:
                    print(f"    ⚠ manifest write warning: {manifest_err}")

            except Exception as e:
                elapsed = time.time() - t0
                print(f"    ✗ ERROR in {elapsed:.1f}s: {e}")
                traceback.print_exc()
                stats["errors"] += 1
                stats["error_details"].append({
                    "model": model_name, "dataset": ds_name,
                    "video_id": video_id, "segment_id": segment_id,
                    "error": str(e),
                })

        # Unload backend
        if backend is not None:
            print(f"\n  Unloading {model_name}...")
            _unload_backend(backend)
            backend = None

    # Summary
    print(f"\n{'=' * 70}")
    print(f"  V2V GENERATION COMPLETE")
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
    # Also accept --shard N/M to override config shard setting
    config_path = None
    cli_shard = None
    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg == "--config" and i + 1 < len(sys.argv):
            config_path = sys.argv[i + 1]
            i += 2
        elif arg == "--shard" and i + 1 < len(sys.argv):
            cli_shard = sys.argv[i + 1]
            i += 2
        elif not arg.startswith("-") and config_path is None:
            config_path = arg
            i += 1
        else:
            i += 1

    if config_path:
        set_config_path(config_path)

    # Load config
    cfg = load_base_config()
    gen_cfg = cfg.get("generation", {})
    scripts_cfg = cfg.get("scripts", {})
    run_cfg = scripts_cfg.get("run", {})
    v2v_cfg = scripts_cfg.get("generation_v2v", {})

    # Read parameters from config
    dataset_names = run_cfg.get("datasets", SUPPORTED_DATASETS)
    model_names = v2v_cfg.get("models", ["ltx23"])
    dry_run = run_cfg.get("dry_run", False)
    max_segments = run_cfg.get("max_segments", None)
    backend_type = run_cfg.get("backend", "native")
    tensor_parallel = run_cfg.get("tensor_parallel", 1)
    max_context_frames = v2v_cfg.get("max_context_frames", None)
    chunk_context_frames = v2v_cfg.get("chunk_context_frames", None)
    anchor_frames = int(v2v_cfg.get("anchor_frames", DEFAULT_ANCHOR_FRAMES))
    generation_fps = v2v_cfg.get("generation_fps", "native")

    # Output directory
    output_dir = str(get_output_dir())

    # Skip existing
    skip_existing = run_cfg.get("skip_existing", gen_cfg.get("skip_existing", True))

    # Prompt style (no longer uses default_prompt)
    # Old config value "cinematic" is normalised to "baseline"; new outputs
    # go under v2v/baseline/ (pre-rename trees on disk keep v2v/cinematic/).
    prompt_style = normalize_setting(v2v_cfg.get("prompt_style", "baseline"))

    # Parse shard — CLI --shard overrides config
    shard_id = None
    total_shards = None
    shard_str = cli_shard or run_cfg.get("shard", None)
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

    run_v2v_generation(
        dataset_names=dataset_names,
        model_names=model_names,
        output_dir=output_dir,
        skip_existing=skip_existing,
        max_segments=max_segments,
        dry_run=dry_run,
        shard_id=shard_id,
        total_shards=total_shards,
        max_context_frames=max_context_frames,
        backend_type=backend_type,
        tensor_parallel_size=tensor_parallel,
        video_ids=video_ids,
        prompt_style=prompt_style,
        chunk_context_frames=chunk_context_frames,
        anchor_frames=anchor_frames,
        generation_fps=generation_fps,
    )


if __name__ == "__main__":
    main()
