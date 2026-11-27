"""
vLLM-Omni Backend — Optimised DiT Serving.

Uses the ``vllm.omni.Omni`` engine for high-performance diffusion
model inference with support for:
    - **Tensor parallelism** — split the model across multiple GPUs
    - **Cache-DiT** — cache reuse across denoising steps
    - **CFG parallel** — parallelize classifier-free guidance computation
    - **VAE tiling/slicing** — reduce VRAM usage for high-resolution output

Prerequisites::

    pip install vllm>=0.20.0
    pip install vllm-omni

    # OR from source:
    git clone https://github.com/vllm-project/vllm-omni.git
    cd vllm-omni && pip install -e .

Usage::

    from models.vid_gen.vllm_omni_backend import VLLMOmniBackend

    backend = VLLMOmniBackend("ltx23", tensor_parallel_size=2)
    backend.generate_i2v(image=pil_img, prompt="...", ...)
    backend.unload()
"""

import gc
import io
import os
import tempfile
from typing import Any, Dict, List, Optional

import torch
from PIL import Image

from configs import resolve_model_path
from models.vid_gen.backend import VideoGenerationBackend


# vLLM-Omni model class names for each supported model
# cosmos3_super: "Cosmos3OmniDiffusersPipeline" is the name registered
# by vllm-omni >= 0.22.0 (per the official Cosmos3-Super recipe);
# overridable via the generation.vllm_omni.model_classes config hook.
_VLLM_MODEL_CLASS_MAP = {
    "ltx23": "LTX2ImageToVideoPipeline",
    "wan22": "Wan2.2-I2V-A14B-Diffusers",
    "wan22_vace": "Wan2.2-TI2V-5B-Diffusers",
    "cosmos3_super": "Cosmos3OmniDiffusersPipeline",
}

# Leading pixel frames anchored by Cosmos3's default conditioning
# (latent indexes [0, 1] with the 4x temporal VAE) — mirrors the
# native wrapper's frame accounting.
_COSMOS_COND_PX = 5


def _import_omni():
    """Import the Omni engine across vllm-omni packaging generations.

    Newer releases (>= 0.22) ship a top-level ``vllm_omni`` package;
    older ones exposed ``vllm.omni``. Try both before failing.
    """
    try:
        from vllm_omni import Omni
        return Omni
    except ImportError:
        pass
    from vllm.omni import Omni
    return Omni


def _import_sampling_params():
    """Import OmniDiffusionSamplingParams across packaging generations.

    vllm-omni 0.26 documents it under ``vllm_omni.inputs.data``; older
    builds used ``vllm_omni.sampling_params`` / ``vllm.omni.…``.
    """
    try:
        from vllm_omni.inputs.data import OmniDiffusionSamplingParams
        return OmniDiffusionSamplingParams
    except ImportError:
        pass
    try:
        from vllm_omni.sampling_params import OmniDiffusionSamplingParams
        return OmniDiffusionSamplingParams
    except ImportError:
        pass
    from vllm.omni.sampling_params import OmniDiffusionSamplingParams
    return OmniDiffusionSamplingParams


def _build_sampling_params(**kwargs):
    """Construct sampling params, dropping kwargs the installed class
    does not accept (e.g. ``fps`` on older builds) with a log line.

    The 0.26 dataclass only honors a caller-set ``guidance_scale`` when
    the companion ``guidance_scale_provided`` flag is True — set it
    automatically so guidance experiments are never silently ignored.
    """
    import inspect as _inspect

    cls = _import_sampling_params()
    if kwargs.get("guidance_scale") is not None:
        kwargs.setdefault("guidance_scale_provided", True)
    try:
        accepted = set(_inspect.signature(cls).parameters)
        dropped = sorted(k for k in kwargs if k not in accepted)
        if dropped:
            print(f"  vLLM-Omni: sampling params dropped unsupported "
                  f"fields: {dropped}")
        kwargs = {k: v for k, v in kwargs.items() if k in accepted}
    except (TypeError, ValueError):
        pass
    return cls(**kwargs)


def _unwrap_output(result):
    """Normalize Omni.generate() results across vllm-omni generations.

    0.26 returns a list of ``OmniRequestOutput``; the decoded frames
    live in the unwrapped result (``.images`` / ``.video``). Older
    builds returned an object with ``.frames``/``.video`` directly —
    those pass through unchanged for _save_output_video's fallbacks.
    """
    if isinstance(result, (list, tuple)):
        if not result:
            raise RuntimeError("vLLM-Omni: generate() returned no outputs.")
        result = result[0]

    try:
        from vllm_omni.outputs import OmniRequestOutput
    except ImportError:
        return result
    if isinstance(result, OmniRequestOutput):
        unwrapped = OmniRequestOutput.unwrap_result(result)
        for attr in ("images", "video", "frames"):
            val = getattr(unwrapped, attr, None)
            if val is not None:
                return val
        return unwrapped
    return result


# Plausible channel-axis sizes for layout disambiguation.
_CHANNEL_SIZES = (1, 3, 4)


def _video_array_to_thwc(arr, from_tensor: bool = False):
    """Resolve a 4-D video array's layout to (T, H, W, C), or None.

    NumPy sources check channels-LAST first — decoders emit (T,H,W,C),
    and a short video like (1,16,16,3) must never be misread as
    channel-first. Torch tensors follow the official (C,T,H,W)
    convention FIRST (a (3,1,H,W) tensor is 1 RGB frame, not 3
    grayscale frames), then (T,C,H,W), then channels-last. Strong
    channel evidence (size 3/4) outranks the weak size-1 match in
    every rule.
    """
    import numpy as np

    s = arr.shape
    strong = (3, 4)
    if not from_tensor:
        for chs in (strong, (1,)):
            if s[-1] in chs:
                return arr                              # (T, H, W, C)
            if s[1] in chs:
                return np.transpose(arr, (0, 2, 3, 1))  # (T, C, H, W)
            if s[0] in chs:
                return np.transpose(arr, (1, 2, 3, 0))  # (C, T, H, W)
        return None
    # Tensor origin: official (C, T, H, W) rule first.
    for chs in (strong, (1,)):
        if s[0] in chs:
            return np.transpose(arr, (1, 2, 3, 0))      # (C, T, H, W)
        if s[1] in chs:
            return np.transpose(arr, (0, 2, 3, 1))      # (T, C, H, W)
        if s[-1] in chs:
            return arr                                  # (T, H, W, C)
    return None


def _video_5d_to_thwc(arr, from_tensor: bool = False):
    """Resolve a (1, ...) rank-five video to (T, H, W, C), or None.

    Candidates: (B,C,T,H,W) — the official tensor convention — and
    (B,T,H,W,C) — the decoder numpy convention. Preference follows
    the origin, but a candidate whose SPATIAL dims look channel-like
    (3/4) loses to one with clean spatial dims: (1,3,16,16,3) as
    B,C,T,H,W would mean W=3, so the B,T,H,W,C reading (3 RGB frames)
    wins regardless of origin.
    """
    import numpy as np

    s = arr.shape
    strong = (3, 4)

    def _clean(dims):
        return all(d not in strong for d in dims)

    # (name, channel_dim_size, spatial_dim_sizes)
    bcthw = ("bcthw", s[1], (s[3], s[4]))
    bthwc = ("bthwc", s[4], (s[2], s[3]))
    order = (bcthw, bthwc) if from_tensor else (bthwc, bcthw)

    choice = None
    for require_clean in (True, False):
        for chs in (strong, (1,)):
            for name, ch, sp in order:
                if ch in chs and (_clean(sp) or not require_clean):
                    choice = name
                    break
            if choice:
                break
        if choice:
            break
    if choice is None:
        return None
    if choice == "bcthw":
        return np.transpose(arr[0], (1, 2, 3, 0))
    return arr[0]


def _fix_pixel_range(arr, from_tensor: bool = False):
    """Frames must reach export_to_video in [0, 1] — it multiplies
    every numpy frame by 255 unconditionally, so uint8 values would
    wrap (200 -> 56). Mirror the official example:

    - integer frames -> float32 / 255
    - TENSOR floats: [-1, 1] -> [0, 1] UNCONDITIONALLY (the vLLM
      tensor convention — an all-nonnegative bright video must not be
      exported dark by a sign heuristic)
    - numpy floats: mapped only when negatives are observed (decoder
      numpy is already [0, 1]), then clipped
    """
    import numpy as np

    if not isinstance(arr, np.ndarray):
        return arr
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.float32) / 255.0
    if np.issubdtype(arr.dtype, np.floating):
        if from_tensor:
            arr = (arr + 1.0) / 2.0
        elif arr.size and float(arr.min()) < -0.01:
            arr = (arr + 1.0) / 2.0
        arr = np.clip(arr, 0.0, 1.0)
    return arr


def _tensor_to_numpy(t):
    """Tensor → numpy. Float tensors go through .float() first: Cosmos3
    runs BF16, and numpy has no bfloat16 ('Got unsupported ScalarType
    BFloat16') — the official exporter calls .float().numpy() too."""
    t = t.detach()
    if t.is_floating_point():
        t = t.float()
    return t.cpu().numpy()


def _normalize_frame(f):
    """Single frame: tensor→numpy, (C,H,W)→(H,W,C), range-fixed
    (tensor floats use the unconditional [-1,1] mapping)."""
    import numpy as np

    was_tensor = torch.is_tensor(f)
    if was_tensor:
        f = _tensor_to_numpy(f)
    if isinstance(f, np.ndarray) and f.ndim == 3:
        s = f.shape
        for chs in ((3, 4), (1,)):
            if s[-1] in chs:
                break
            if s[0] in chs:
                f = np.transpose(f, (1, 2, 0))
                break
    return _fix_pixel_range(f, from_tensor=was_tensor)


def normalize_output_frames(output, _depth: int = 0):
    """Flatten ANY known vLLM-Omni output form to a flat frame list.

    The official v0.26 example unwraps singleton lists, handles both
    channel-last and channel-first(-temporal) tensor layouts, and
    converts [-1, 1] floats — mirroring all of that here so a valid
    result is never rejected or miscounted AFTER an expensive
    generation. Handles, recursively:

    - ``OmniRequestOutput`` (+ lists thereof) via _unwrap_output
    - dicts with a frames-carrying key (images/video/frames)
    - attribute-style results (.images/.video/.frames)
    - ``(video, audio)`` 2-tuples (sound generation) → video part
    - singleton lists/tuples wrapping a nested video representation
    - nested frame lists ([[f0, f1, ...]])
    - 5-D arrays/tensors with B == 1: (1,T,H,W,C) / (1,C,T,H,W)
    - 4-D arrays/tensors: (T,H,W,C) / (T,C,H,W) / (C,T,H,W) — torch
      origin prefers the official (C,T,H,W) rule
    - lists of per-frame tensors/arrays ((H,W,C) or (C,H,W))
    - pixel ranges: integer frames → float32/255 (export_to_video
      multiplies numpy frames by 255 — untouched uint8 would wrap);
      tensor floats [-1,1] → [0,1] unconditionally; numpy floats
      mapped only when negatives are observed, then clipped

    Returns a flat list (PIL images and/or HxWxC arrays), or None when
    the structure is unrecognized — callers must treat None as an
    error, never guess.
    """
    import numpy as np

    if output is None or _depth > 6:
        return None

    # Attribute/dict carriers first.
    if isinstance(output, dict):
        for key in ("images", "video", "frames"):
            if output.get(key) is not None:
                return normalize_output_frames(output[key], _depth + 1)
        return None
    for attr in ("images", "video", "frames"):
        val = getattr(output, attr, None)
        if val is not None and not isinstance(output, (list, tuple)) \
                and not torch.is_tensor(output) \
                and not isinstance(output, np.ndarray):
            return normalize_output_frames(val, _depth + 1)

    # Tensors -> numpy (layout resolution keeps the origin hint:
    # torch convention is channel-first, decoder numpy channels-last).
    was_tensor = torch.is_tensor(output)
    if was_tensor:
        output = _tensor_to_numpy(output)

    if isinstance(output, np.ndarray):
        if output.ndim == 5:
            if output.shape[0] != 1:
                return None  # multi-sample batch — caller must slice
            # Resolve the RANK-FIVE layout BEFORE dropping the batch
            # axis — squeezing first destroys the channel/time
            # evidence for short videos ((1,3,16,16,3) would become
            # 16 malformed frames).
            video = _video_5d_to_thwc(output, from_tensor=was_tensor)
            if video is None:
                return None
            return list(_fix_pixel_range(video, from_tensor=was_tensor))
        if output.ndim == 4:
            video = _video_array_to_thwc(output, from_tensor=was_tensor)
            if video is None:
                return None
            return list(_fix_pixel_range(video, from_tensor=was_tensor))
        if output.ndim == 3:
            # Raw single frame ((H,W,C) or (C,H,W)).
            if was_tensor:
                return [_normalize_frame(torch.from_numpy(output))]
            return [_normalize_frame(output)]
        return None

    if isinstance(output, (list, tuple)):
        if not output:
            return None
        # (video, audio) tuple from sound-enabled generation: the
        # video part is anything nested/4-D+; audio is a 1/2-D wave
        # (or None). Applies to TUPLES only — a 2-frame list stays
        # a 2-frame video.
        if isinstance(output, tuple) and len(output) == 2:
            first, second = output
            first_video_like = (
                isinstance(first, (list, dict))
                or (torch.is_tensor(first) and first.dim() >= 4)
                or (isinstance(first, np.ndarray) and first.ndim >= 4)
            )
            second_audio_like = second is None or (
                (torch.is_tensor(second) and second.dim() <= 2)
                or (isinstance(second, np.ndarray) and second.ndim <= 2)
            )
            if first_video_like and second_audio_like:
                return normalize_output_frames(first, _depth + 1)
        if len(output) == 1:
            item = output[0]
            # A singleton wrapping a NESTED representation (list of
            # frames, 4/5-D array, dict, carrier object) unwraps; a
            # genuine single frame stays a 1-frame list.
            if isinstance(item, (list, tuple, dict)) \
                    or (torch.is_tensor(item) and item.dim() > 3) \
                    or (isinstance(item, np.ndarray) and item.ndim > 3) \
                    or any(getattr(item, a, None) is not None
                           for a in ("images", "video", "frames")):
                return normalize_output_frames(item, _depth + 1)
            return [_normalize_frame(item)]
        # Multi-item list: nested frame lists flatten one level.
        if isinstance(output[0], (list, tuple)):
            return normalize_output_frames(output[0], _depth + 1)
        return [_normalize_frame(f) for f in output]

    return None

# Negative prompt loaded from configs/prompts/negative/default.yaml
from configs.prompts import get_negative_prompt as _get_neg_prompt


def _get_negative_prompt() -> str:
    """Load negative prompt from YAML (cached by the loader)."""
    return _get_neg_prompt()


class VLLMOmniBackend(VideoGenerationBackend):
    """Video generation backend using vLLM-Omni.

    Wraps ``vllm.omni.Omni`` for optimised diffusion inference with
    tensor parallelism, Cache-DiT, and CFG-parallel support.

    Parameters
    ----------
    model_name : str
        ``"ltx23"``, ``"wan22"``, or ``"wan22_vace"``.
    tensor_parallel_size : int
        Number of GPUs for tensor parallelism (default 1).
    extra_config : dict
        Additional vLLM-Omni configuration overrides.
    """

    def __init__(
        self,
        model_name: str,
        tensor_parallel_size: int = 1,
        extra_config: Optional[Dict[str, Any]] = None,
    ):
        if model_name not in _VLLM_MODEL_CLASS_MAP:
            raise ValueError(
                f"Model {model_name!r} not supported by VLLMOmniBackend. "
                f"Supported: {list(_VLLM_MODEL_CLASS_MAP.keys())}"
            )

        self._model_name = model_name
        self._tp_size = tensor_parallel_size
        # Per-model override merge: generation.vllm_omni.model_overrides
        # nests model-specific settings (e.g. Cosmos3's 8-GPU topology)
        # so LTX/Wan never inherit them from the shared section.
        base_cfg = dict(extra_config or {})
        overrides = (base_cfg.pop("model_overrides", None) or {}) \
            .get(model_name, {})
        base_cfg.update(overrides)
        self._extra_config = base_cfg
        self._engine = None

        # Resolve model path from config
        self._model_path = resolve_model_path(model_name)
        self._model_class = _VLLM_MODEL_CLASS_MAP[model_name]

        # Override model class from config if provided
        model_classes = self._extra_config.get("model_classes", {})
        if model_name in model_classes:
            self._model_class = model_classes[model_name]

        print(f"VLLMOmniBackend initialised.")
        print(f"  model:          {model_name}")
        print(f"  model_path:     {self._model_path}")
        print(f"  model_class:    {self._model_class}")
        print(f"  tensor_parallel: {self._tp_size}")
        print(f"  extra_config:   {self._extra_config}")

    # ------------------------------------------------------------------
    # Lazy engine loading
    # ------------------------------------------------------------------

    def _ensure_engine(self):
        """Lazy-load the Omni engine on first use."""
        if self._engine is not None:
            return

        try:
            Omni = _import_omni()
        except ImportError as e:
            raise RuntimeError(
                "vLLM-Omni is not installed. Install with:\n"
                "  pip install vllm-omni\n"
                "Or from source:\n"
                "  git clone https://github.com/vllm-project/vllm-omni.git\n"
                "  cd vllm-omni && pip install -e .\n"
                f"Original error: {e}"
            ) from e

        print(f"Loading vLLM-Omni engine for {self._model_name}...")

        engine_kwargs = {
            "model": self._model_path,
            "tensor_parallel_size": self._tp_size,
        }

        # Apply model class name
        engine_kwargs["model_class_name"] = self._model_class

        # Apply optional features from extra_config
        if self._extra_config.get("vae_use_tiling", True):
            engine_kwargs["vae_use_tiling"] = True
        if self._extra_config.get("vae_use_slicing", True):
            engine_kwargs["vae_use_slicing"] = True

        # Cache-DiT acceleration — reuses intermediate DiT block outputs
        # across denoising steps for faster inference.
        # Strategies: "dbcache" (dual block), "taylorseer", "scm"
        cache_backend = self._extra_config.get("cache_backend", None)
        if cache_backend:
            engine_kwargs["cache_backend"] = cache_backend
            cache_strategy = self._extra_config.get(
                "cache_strategy", "dbcache",
            )
            engine_kwargs["cache_strategy"] = cache_strategy
            print(f"  Cache-DiT enabled: backend={cache_backend}, "
                  f"strategy={cache_strategy}")

        # CFG parallel — parallelize classifier-free guidance branches
        if self._extra_config.get("cfg_parallel", False):
            engine_kwargs["cfg_parallel"] = True
            print(f"  CFG-parallel enabled")

        # Official multi-GPU topology (vllm-omni 0.26): fields go into
        # a DiffusionParallelConfig passed as parallel_config= — NOT as
        # loose Omni kwargs (verified against the pinned 0.26.0
        # image_to_video example). tensor_parallel_size moves into the
        # config when one is built.
        parallel_fields = {
            k: self._extra_config[k] for k in (
                "cfg_parallel_size", "ulysses_degree", "ring_degree",
                "vae_patch_parallel_size", "use_hsdp",
                "hsdp_shard_size", "hsdp_replicate_size",
                "pipeline_parallel_size",
            ) if k in self._extra_config
        }
        if parallel_fields:
            try:
                from vllm_omni.diffusion.data import (
                    DiffusionParallelConfig,
                )
            except ImportError as e:
                # Fail CLOSED: the topology was explicitly requested
                # (for Cosmos it is the difference between the official
                # 8-GPU deployment and an un-runnable TP=1 64B load) —
                # silently dropping it would run a config production
                # never intended.
                raise RuntimeError(
                    f"vLLM-Omni: DiffusionParallelConfig is unavailable "
                    f"but the config requests topology fields "
                    f"{sorted(parallel_fields)}. Refusing to fall back "
                    f"to plain tensor parallelism. Original error: {e}"
                ) from e
            parallel_fields.setdefault(
                "tensor_parallel_size", self._tp_size,
            )
            engine_kwargs["parallel_config"] = (
                DiffusionParallelConfig(**parallel_fields)
            )
            engine_kwargs.pop("tensor_parallel_size", None)
            print(f"  parallel_config: {parallel_fields}")

        # Engine-level knobs from the 0.26 Omni constructor.
        if self._extra_config.get("enable_layerwise_offload"):
            engine_kwargs["enable_layerwise_offload"] = True
            print("  layerwise offload enabled")
        if "init_timeout" in self._extra_config:
            # 64B sharded init is slow — the official Super recipe uses
            # 1800 s.
            engine_kwargs["init_timeout"] = int(
                self._extra_config["init_timeout"],
            )
            print(f"  init_timeout: {engine_kwargs['init_timeout']}s")
        if self._model_name == "cosmos3_super":
            # Official baseline scheduler shift (Omni constructor kwarg).
            engine_kwargs["flow_shift"] = float(
                self._extra_config.get("flow_shift", 10.0),
            )

        # Explicit GPU assignment (e.g. [0, 2, 3] to skip GPU 1 used by VLM)
        gpu_ids = self._extra_config.get("gpu_ids", None)
        if gpu_ids:
            engine_kwargs["gpu_ids"] = gpu_ids
            print(f"  GPU IDs: {gpu_ids}")

        self._engine = Omni(**engine_kwargs)
        print(f"  vLLM-Omni engine loaded (TP={self._tp_size}).")

    # ------------------------------------------------------------------
    # VideoGenerationBackend interface
    # ------------------------------------------------------------------

    def generate_i2v(
        self,
        image: Image.Image,
        prompt: str,
        num_frames: int,
        width: int,
        height: int,
        output_path: str,
        fps: int = 24,
        num_inference_steps: int = 30,
        guidance_scale: float = 3.0,
        seed: int = 42,
    ) -> str:
        self._ensure_engine()

        # Resize image to model resolution
        image_resized = image.resize((width, height), Image.LANCZOS)

        params = _build_sampling_params(
            height=height,
            width=width,
            num_frames=num_frames,
            fps=float(fps),
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )

        print(
            f"  vLLM-Omni I2V: {width}x{height}, "
            f"{num_frames} frames, {num_inference_steps} steps"
        )

        # Cosmos3's preprocessor expects a SINGLE image, not a list.
        image_payload = (
            image_resized if self._model_name == "cosmos3_super"
            else [image_resized]
        )
        output = self._generate(
            prompt=prompt,
            negative_prompt=_get_negative_prompt(),
            params=params,
            multi_modal_data={"image": image_payload},
        )

        # Save output video
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        self._save_output_video(output, output_path, fps)

        print(f"  Video saved to: {output_path}")
        return output_path

    def _generate(
        self,
        prompt: str,
        negative_prompt: Optional[str],
        params: Any,
        multi_modal_data: Dict[str, Any],
    ):
        """Call Omni.generate() with the 0.26 prompt-dict contract.

        Multimodal data belongs INSIDE the prompt dict on current
        vllm-omni; the legacy keyword form is kept as a fallback for
        older builds. The result is normalized via _unwrap_output.
        """
        prompt_dict = {
            "prompt": prompt,
            "multi_modal_data": multi_modal_data,
        }
        if negative_prompt:
            prompt_dict["negative_prompt"] = negative_prompt

        try:
            result = self._engine.generate(prompt_dict, params)
        except TypeError as e:
            # Retry the legacy keyword form ONLY for a signature-level
            # mismatch — a TypeError raised inside the model must
            # surface, not be masked by a doomed retry.
            msg = str(e)
            if "multi_modal_data" not in msg and "prompt" not in msg \
                    and "unexpected keyword" not in msg \
                    and "positional argument" not in msg:
                raise
            legacy_prompt = {
                k: v for k, v in prompt_dict.items()
                if k != "multi_modal_data"
            }
            result = self._engine.generate(
                legacy_prompt, params, multi_modal_data=multi_modal_data,
            )
        return _unwrap_output(result)

    def generate_v2v(
        self,
        context_frames: List[Image.Image],
        prompt: str,
        num_gen_frames: int,
        width: int,
        height: int,
        output_path: str,
        fps: int = 24,
        num_inference_steps: int = 30,
        guidance_scale: Optional[float] = None,
        conditioning_strength: float = 1.0,
        seed: int = 42,
    ) -> str:
        """Generate V2V continuation via vLLM-Omni.

        LTX-2: all context frames are passed as conditioning images.
        Cosmos3: the last 5 context frames are passed as a ``video``
        conditioning clip; ``num_frames`` is the TOTAL output (the
        conditioning occupies the leading frames), so the request is
        padded and the conditioning echo is stripped before saving —
        the saved video contains only NEW frames, mirroring the native
        wrapper's accounting.
        """
        self._ensure_engine()

        # Resize context frames
        context_resized = [
            f.resize((width, height), Image.LANCZOS)
            for f in context_frames
        ]

        is_cosmos = self._model_name == "cosmos3_super"
        if guidance_scale is None:
            guidance_scale = 6.0 if is_cosmos else 3.0

        if is_cosmos:
            # Conditioning geometry comes from the SHARED yaml knob
            # (same source as the native wrapper) — hardcoding [0, 1]
            # here would silently desynchronize the backends when the
            # experiment knob changes.
            from models.vid_gen.cosmos3_prompt import (
                load_model_yaml_defaults,
            )
            cond_idx = list(
                load_model_yaml_defaults().get(
                    "condition_latent_indexes") or [0, 1]
            )
            cond_px = max(cond_idx) * 4 + 1  # 4x temporal VAE
            if len(context_resized) > cond_px:
                print(
                    f"  vLLM-Omni: condensing {len(context_resized)} "
                    f"context frames to the last {cond_px} "
                    f"(Cosmos3 conditioning span)."
                )
                context_resized = context_resized[-cond_px:]
            elif len(context_resized) < cond_px and context_resized:
                # vLLM pads short clips internally — pad HERE so the
                # strip count below stays exact (padding with the
                # first frame keeps the anchored span aligned).
                pad = [context_resized[0]] * (
                    cond_px - len(context_resized)
                )
                context_resized = pad + context_resized
            # num_frames is TOTAL output; snap to the Wan-VAE 4k+1 grid.
            total_frames = cond_px + num_gen_frames
            rem = (total_frames - 1) % 4
            if rem:
                total_frames += 4 - rem
            mm_data = {"video": context_resized}
        else:
            cond_idx, cond_px = None, len(context_resized)
            total_frames = len(context_resized) + num_gen_frames
            mm_data = {"image": context_resized}

        param_kwargs = dict(
            height=height,
            width=width,
            num_frames=total_frames,
            # The Cosmos vLLM pipeline reads frame_rate (default 24);
            # fps is set too for older builds. Both must carry the
            # caller's rate so any non-24 experiment would model at
            # the encoded rate, never silently at the default.
            fps=float(fps),
            frame_rate=float(fps),
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
        )
        if is_cosmos:
            # Pin the conditioning semantics explicitly (extra_args
            # passes through to the pipeline) so a library default
            # change cannot silently alter runs. flow_shift is an
            # engine-constructor kwarg (set in _ensure_engine).
            param_kwargs["extra_args"] = {
                "condition_frame_indexes_vision": cond_idx,
                "condition_video_keep": "last",
                # Official Super recipe value — the Cosmos3 vLLM
                # DEFAULT is 512, which would silently truncate the
                # structured JSON prompts.
                "max_sequence_length": 4096,
            }
        params = _build_sampling_params(**param_kwargs)

        print(
            f"  vLLM-Omni V2V: {len(context_resized)} context + "
            f"{num_gen_frames} gen = {total_frames} total, "
            f"{num_inference_steps} steps"
        )

        # Cosmos3: official structured JSON prompt + JSON negative
        # asset (same fixed transform as the native wrapper, so
        # backend comparisons stay equivalent). Respects the shared
        # prompt_format knob from cosmos3_super.yaml — "plain" runs
        # the raw-text ablation on both backends.
        effective_prompt = prompt
        effective_negative = _get_negative_prompt()
        if is_cosmos:
            from models.vid_gen.cosmos3_prompt import (
                build_json_prompt,
                load_default_negative,
                load_model_yaml_defaults,
            )
            prompt_format = load_model_yaml_defaults().get(
                "prompt_format", "json",
            )
            if prompt_format == "json":
                effective_prompt = build_json_prompt(
                    prompt,
                    width=width,
                    height=height,
                    fps=float(fps),
                    duration_s=total_frames / max(float(fps), 1e-6),
                )
                json_negative = load_default_negative(
                    str(self._model_path))
                if json_negative is not None:
                    effective_negative = json_negative
                # JSON prompts carry the metadata fields — suppress the
                # appended metadata prose sentences. vLLM-Omni declares
                # these as use_*_template (NOT diffusers' add_* names).
                params_extra = getattr(params, "extra_args", None)
                if isinstance(params_extra, dict):
                    params_extra["use_resolution_template"] = False
                    params_extra["use_duration_template"] = False

        output = self._generate(
            prompt=effective_prompt,
            negative_prompt=effective_negative,
            params=params,
            multi_modal_data=mm_data,
        )

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        if is_cosmos:
            # Strip the leading conditioning echo; deliver exactly
            # num_gen_frames new frames or fail loudly. Always strip
            # cond_px — the clip was padded to exactly that length
            # above.
            frames = self._coerce_frames(output)
            n_cond = cond_px
            if frames is None or len(frames) < n_cond + num_gen_frames:
                got = "un-coercible output" if frames is None \
                    else f"{len(frames)} frames"
                raise RuntimeError(
                    f"vLLM-Omni Cosmos3: expected >= "
                    f"{n_cond + num_gen_frames} frames "
                    f"({n_cond} cond + {num_gen_frames} new), got {got} "
                    f"— frame accounting would corrupt the timeline."
                )
            new_frames = frames[n_cond:n_cond + num_gen_frames]
            self._save_output_video(new_frames, output_path, fps)
        else:
            self._save_output_video(output, output_path, fps)

        print(f"  Video saved to: {output_path}")
        return output_path

    @staticmethod
    def _coerce_frames(output) -> Optional[List]:
        """Flatten a generate() result to a frame list (see
        normalize_output_frames — covers singleton/nested/batched
        forms so valid outputs are never miscounted)."""
        return normalize_output_frames(output)

    def unload(self) -> None:
        if self._engine is not None:
            # Shut down worker processes / distributed groups before
            # dropping the reference — otherwise they can survive
            # between experiment runs and hold GPU memory.
            for meth in ("close", "shutdown"):
                fn = getattr(self._engine, meth, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception as e:  # noqa: BLE001
                        print(f"  vLLM-Omni: engine.{meth}() failed: {e}")
                    break
            del self._engine
            self._engine = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  vLLM-Omni engine unloaded.")

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def backend_type(self) -> str:
        return "vllm-omni"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _save_output_video(output, output_path: str, fps: int) -> None:
        """Save vLLM-Omni output to a video file.

        The output format varies depending on the model and vLLM-Omni
        version. This method handles the common cases:
        1. Output has a ``.video`` attribute (tensor or list of frames)
        2. Output has a ``.frames`` attribute (diffusers-style)
        3. Output is a raw tensor/ndarray
        """
        # Anything the normalizer recognizes (flat/singleton/nested/
        # batched forms) exports directly.
        frames = normalize_output_frames(output)
        if frames:
            from diffusers.utils import export_to_video

            try:
                export_to_video(frames, output_path, fps=fps,
                                macro_block_size=1)
            except TypeError:
                export_to_video(frames, output_path, fps=fps)
            return

        try:
            # Try diffusers-style export first
            from diffusers.utils import export_to_video

            if hasattr(output, "frames"):
                frames = output.frames
                if isinstance(frames, list) and len(frames) > 0:
                    if isinstance(frames[0], list):
                        frames = frames[0]
                    export_to_video(frames, output_path, fps=fps)
                    return

            if hasattr(output, "video"):
                video = output.video
                if hasattr(video, "cpu"):
                    video = video.cpu()
                # Assume (T, H, W, C) or (T, C, H, W) tensor
                import numpy as np
                if hasattr(video, "numpy"):
                    video = video.numpy()
                if video.shape[-1] != 3 and video.shape[1] == 3:
                    # (T, C, H, W) → (T, H, W, C)
                    video = np.transpose(video, (0, 2, 3, 1))
                # Scale to [0, 255] if needed
                if video.max() <= 1.0:
                    video = (video * 255).clip(0, 255).astype(np.uint8)
                frames_pil = [Image.fromarray(f) for f in video]
                export_to_video(frames_pil, output_path, fps=fps)
                return

        except ImportError:
            pass

        # Fallback: use imageio
        import numpy as np
        try:
            import imageio
            writer = imageio.get_writer(output_path, fps=fps)
            video_data = output.video if hasattr(output, "video") else output
            if hasattr(video_data, "cpu"):
                video_data = video_data.cpu().numpy()
            for frame in video_data:
                if frame.max() <= 1.0:
                    frame = (frame * 255).clip(0, 255).astype(np.uint8)
                if frame.shape[0] == 3:
                    frame = np.transpose(frame, (1, 2, 0))
                writer.append_data(frame)
            writer.close()
        except Exception as e:
            raise RuntimeError(
                f"Failed to save output video to {output_path}. "
                f"Output type: {type(output)}, "
                f"attributes: {dir(output)}: {e}"
            ) from e
