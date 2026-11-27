"""
Cosmos3-Super — Omnimodal World Model, Video Future Prediction.

Direct GPU inference using HuggingFace Diffusers ``Cosmos3OmniPipeline``
(nvidia/Cosmos3-Super, 64B Mixture-of-Transformers: autoregressive
"understanding" pathway + bidirectional "generation" pathway over a
packed joint sequence).

API contract (verified against the official diffusers Cosmos3 docs,
2026-08-12 — these differ from Wan-style pipelines in every particular):

* Output is ``result.video`` (flat list of frames), NOT ``.frames[0]``.
* ``num_frames`` is the TOTAL output length; the conditioning occupies
  the LEADING latent frames (``condition_frame_indexes_vision``,
  default ``[0, 1]``) — with the Wan VAE's 4x temporal compression
  that is 1 + 4*(k-1) leading PIXEL frames (5 for the default), which
  must be stripped from the output to get only new content.
* ``fps`` is a modeling input (fps modulation + temporal mRoPE + prompt
  metadata; ``base_fps=24``), not just an encode setting — it is passed
  through from the caller so the model and the MP4 agree.
* V2V conditioning: pass a clip via ``video=`` with
  ``condition_video_keep="last"`` so the anchored frames come from the
  END of the supplied clip (the most recent context).
* Official baseline: UniPC scheduler with ``flow_shift=10.0``,
  35 steps, guidance 6.0.
* The ``cosmos_guardrail`` safety checker runs BY DEFAULT and is
  mandatory under the NVIDIA Open Model License — its weights must be
  prefetched before offline (compute-node) runs.

The 64B BF16 checkpoint (~133 GB) does not fit a single A100-80GB, so
the pipeline is loaded with ``device_map="balanced"`` and shards across
every GPU visible to the process (restrict with CUDA_VISIBLE_DEVICES;
4x A100-80 is this project's target layout — NOTE the official minimum
is 2x H200/B300, so A100 VRAM headroom is unvalidated).

Usage:
    from models.vid_gen.cosmos3_super import Cosmos3SuperModel

    model = Cosmos3SuperModel()
    output = model.generate_continuation(
        context_frames=[pil_img_0, ..., pil_img_pnr],
        prompt="A person continues cooking",
        num_gen_frames=200,
    )
"""

import hashlib
import inspect
import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from configs import resolve_model_path, validate_model_path
from models.vid_gen.plugins import create_plugin_stack
from models.vid_gen.profiling import GenerationProfiler, maybe_hash_frames

logger = logging.getLogger(__name__)

# Leading latent frames anchored to the conditioning clip (the diffusers
# default). With the Wan VAE (4x temporal), latent 0 = pixel frame 0 and
# each further latent = 4 pixel frames -> [0, 1] anchors 5 pixel frames.
DEFAULT_CONDITION_LATENT_INDEXES = [0, 1]

# Sentinel for "no plugin stack built yet" (None is a valid config).
_UNSET = object()


class Cosmos3SuperModel:
    """Video-to-Video continuation model using NVIDIA Cosmos3-Super.

    Mirrors :class:`Wan22VACEModel`'s interface so the chunked V2V
    driver dispatches to it unchanged. Key semantic differences from
    VACE, all properties of the model:

    * Conditioning is short: the anchored span is ~5 pixel frames (the
      default ``condition_frame_indexes_vision=[0, 1]``), so
      cross-chunk consistency rests on those frames plus the text
      prompt — more drift than VACE's 41-frame masked conditioning is
      expected. Logged on every call.
    * ``num_frames`` is total output; this wrapper handles the
      request-total / strip-leading-conditioning arithmetic and always
      returns EXACTLY ``num_gen_frames`` new frames (or raises).

    Args:
        model_id: HuggingFace model ID or local path.
            If None, resolves from the active config.
        torch_dtype: Data type for model weights. Cosmos3 is BF16-only.
        device_map: Accelerate device-map strategy. The 133 GB
            checkpoint requires multi-GPU sharding ("balanced").
        max_frames: Maximum TOTAL frames per pipeline call (model
            supports 5-400).
        condition_latent_indexes: Leading latent frame indexes anchored
            to the conditioning clip (pinned explicitly so a library
            default change cannot silently alter experiments).
        cond_stride: Stride when selecting the conditioning clip from
            the context tail (1 = last frames, contiguous/cadence-true).
        enable_safety_checker: Run the cosmos_guardrail safety checker
            (default True — mandatory under the NVIDIA license; the
            video guardrail may pixelate detected faces, which matters
            for downstream evaluation — flip only deliberately).
        restore_input_resolution: Resize output frames back to the
            context frames' original resolution before saving/returning
            (default True). Generation itself still runs at the
            requested width x height.
        prompt_format: "json" (default) wraps the conditioning text
            into the official Cosmos3 structured JSON prompt (the
            recommended quality baseline — a FIXED transform, identical
            for every conditioning arm, with the text passed verbatim
            in context/temporal_caption and intent events mapped to
            timestamped actions). "plain" passes raw text (off the
            official baseline; keep as an ablation knob).
    """

    MAX_FRAMES = 400

    def __init__(
        self,
        model_id: Optional[str] = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        device_map: str = "balanced",
        max_frames: int = 400,
        condition_latent_indexes: Optional[List[int]] = None,
        cond_stride: int = 1,
        enable_safety_checker: bool = True,
        restore_input_resolution: bool = True,
        prompt_format: str = "json",
        allow_nonbaseline_scheduler: bool = False,
    ):
        if model_id is None:
            model_id = resolve_model_path("cosmos3_super")
        validate_model_path(model_id)

        from diffusers import Cosmos3OmniPipeline

        self.model_id = model_id
        self.max_frames = max_frames

        # Constructor args win; otherwise the model YAML's
        # inference.default_params section is the experiment knob
        # (NativeBackend constructs this wrapper with defaults, so the
        # YAML is the only reachable configuration surface for runs).
        yaml_defaults = self._load_yaml_defaults()
        if condition_latent_indexes is None:
            condition_latent_indexes = yaml_defaults.get(
                "condition_latent_indexes")
        if prompt_format == "json":  # constructor default → YAML may override
            prompt_format = yaml_defaults.get("prompt_format", prompt_format)

        idx = list(
            condition_latent_indexes or DEFAULT_CONDITION_LATENT_INDEXES
        )
        if (not idx or idx != sorted(set(idx)) or idx[0] < 0
                or any(not isinstance(i, int) for i in idx)):
            raise ValueError(
                f"condition_latent_indexes must be sorted, unique, "
                f"non-negative ints, got {idx!r}"
            )
        self.cond_latent_indexes = idx
        self.cond_stride = max(1, cond_stride)
        self.restore_input_resolution = restore_input_resolution
        if prompt_format not in ("json", "plain"):
            raise ValueError(
                f"prompt_format must be 'json' or 'plain', "
                f"got {prompt_format!r}"
            )
        self.prompt_format = prompt_format
        # Official negative prompt asset (JSON string), used when the
        # caller provides none. None -> plain-text fallback below.
        from models.vid_gen.cosmos3_prompt import load_default_negative
        self._default_negative = load_default_negative(str(model_id))

        n_visible = torch.cuda.device_count()
        if n_visible == 0:
            # Fail with a config-shaped message, not a ZeroDivisionError
            # from the device-map arithmetic below.
            raise RuntimeError(
                "Cosmos3: no CUDA devices visible "
                "(torch.cuda.device_count() == 0) — the 64B checkpoint "
                "cannot load without GPUs. Check CUDA_VISIBLE_DEVICES "
                "and the node allocation."
            )
        print(f"Loading Cosmos3-Super pipeline: {model_id}")
        print(f"  dtype={torch_dtype}, device_map={device_map}, "
              f"visible_gpus={n_visible}, "
              f"safety_checker={'on' if enable_safety_checker else 'OFF'}")
        if n_visible < 2:
            logger.warning(
                "Cosmos3-Super is a 64B/133GB BF16 model — %d visible "
                "GPU(s) will almost certainly OOM. Expose >=2 (ideally "
                "4) A100-80GB via CUDA_VISIBLE_DEVICES.", n_visible,
            )

        load_kwargs = dict(
            torch_dtype=torch_dtype,
            local_files_only=True,
        )
        if not enable_safety_checker:
            # Construction-time disable: no checker instantiated, no
            # guardrail models downloaded/loaded (documented API).
            load_kwargs["enable_safety_checker"] = False

        transformer = None
        if device_map == "balanced":
            # GPU-VALIDATION FINDING (2026-08-16, gpu-node): diffusers'
            # PIPELINE-level "balanced" strategy assigns WHOLE
            # components to devices (meta-load + per-component
            # placement in _get_final_device_map). The 128 GB BF16
            # transformer fits no single A100-80, so accelerate
            # silently offloaded it to CPU — ~3 GB total GPU residency
            # and 65-135 s/step at ~0% GPU utilization. Fix: shard the
            # TRANSFORMER ITSELF layer-wise across the visible GPUs,
            # hand the pre-sharded model to the pipeline, and place the
            # small components on cuda:0.
            import accelerate
            from diffusers import Cosmos3OmniTransformer

            # EXPLICIT device map, not "auto": the root forward does
            # inline tensor arithmetic mixing top-level submodules
            # (_apply_timestep_embeds_to_noisy_tokens crashed with
            # cuda:0-vs-cuda:3 when "auto" scattered the glue modules
            # with the layers). Rule: every top-level non-layer module
            # AND the root embeds live on cuda:0; ONLY the 64 MoT
            # blocks (layers.N, ~1.95 GB each) are distributed, with
            # GPU 0 taking a reduced share — it also hosts the glue
            # (~3.3 GB), VAE/tokenizers, and denoising activations.
            n = torch.cuda.device_count()
            cfg = Cosmos3OmniTransformer.load_config(
                model_id, subfolder="transformer",
                local_files_only=True)
            with accelerate.init_empty_weights():
                empty = Cosmos3OmniTransformer.from_config(cfg)
            n_layers = len(empty.layers)
            dmap = {name: 0 for name, _ in empty.named_children()
                    if name != "layers"}
            for pname, _ in empty.named_parameters(recurse=False):
                dmap[pname] = 0
            if n == 1:
                gpu0_share = n_layers
            elif n == 2:
                # 2-GPU packing (speedup Phase 1 — VRAM UNVALIDATED on
                # GPU): equal-headroom split. GPU 0 hosts ~15.5 GB of
                # non-layer residents (glue ~3.3 GB + VAE/text encoder/
                # guardrail + denoising activations — the 35-vs-32 GB
                # delta measured on the validated 4-GPU layout,
                # 2026-08-16), ≈ 8 layers' worth at ~1.95 GB/layer →
                # (64 − 8) / 2 = 28, minus 1 more for activation
                # headroom on the I/O device. 27/37 ≈ 68 GB on GPU 0
                # and ~72 GB on GPU 1 of 80 — validate at 241 frames
                # (COSMOS_PROFILE=1 reports per-device peaks) before
                # any campaign use; tune with COSMOS3_GPU0_LAYERS if
                # either side OOMs.
                gpu0_share = max(1, round(n_layers / 2) - 5)
            else:
                # Validated 4-GPU layout (2026-08-16): 10/18/18/18.
                gpu0_share = max(1, round(n_layers / n) - 6)
            env_share = os.environ.get("COSMOS3_GPU0_LAYERS", "").strip()
            if env_share:
                # Node-side tuning knob — rebalance without a code edit.
                try:
                    gpu0_share = int(env_share)
                except ValueError:
                    raise ValueError(
                        f"COSMOS3_GPU0_LAYERS must be an integer layer "
                        f"count, got {env_share!r}")
                if not 1 <= gpu0_share <= n_layers:
                    raise ValueError(
                        f"COSMOS3_GPU0_LAYERS must be in [1, {n_layers}], "
                        f"got {gpu0_share}")
                print(f"  COSMOS3_GPU0_LAYERS override: GPU 0 takes "
                      f"{gpu0_share} of {n_layers} layers")
            rest = n_layers - gpu0_share
            for i in range(n_layers):
                if i < gpu0_share or n == 1:
                    dmap[f"layers.{i}"] = 0
                else:
                    dmap[f"layers.{i}"] = 1 + (i - gpu0_share) * (n - 1) \
                        // rest
            del empty
            counts = {}
            for k in dmap.values():
                counts[k] = counts.get(k, 0) + 1
            print(f"  Transformer: explicit shard across {n} GPUs "
                  f"(modules/device: {counts})")
            transformer = Cosmos3OmniTransformer.from_pretrained(
                model_id, subfolder="transformer",
                torch_dtype=torch_dtype, local_files_only=True,
                device_map=dmap,
            )
            load_kwargs["transformer"] = transformer
        else:
            load_kwargs["device_map"] = device_map

        try:
            self.pipe = Cosmos3OmniPipeline.from_pretrained(
                model_id, **load_kwargs,
            )
        except TypeError as e:
            # Retry ONLY for the missing construction kwarg — a
            # TypeError raised inside diffusers' loading machinery must
            # surface, not be masked by a doomed retry.
            if "enable_safety_checker" not in str(e):
                raise
            load_kwargs.pop("enable_safety_checker", None)
            self.pipe = Cosmos3OmniPipeline.from_pretrained(
                model_id, **load_kwargs,
            )
        # NOTE: no pipeline-wide .to(device) — the sharded transformer
        # owns its placement via accelerate hooks.

        if transformer is not None:
            # Small components join the shard's I/O device; the safety
            # checker is left wherever the pipeline put it (its text
            # guard can be multi-GB — moving it could evict transformer
            # layers from GPU 0).
            moved = []
            for name, comp in self.pipe.components.items():
                if name == "transformer" or "safety" in name.lower():
                    continue
                if not isinstance(comp, torch.nn.Module):
                    continue
                if getattr(comp, "hf_device_map", None):
                    continue
                comp.to("cuda:0")
                moved.append(name)
            print(f"  Components moved to cuda:0: {moved}")

            dmap = getattr(transformer, "hf_device_map", None) or {}
            from collections import Counter
            per_dev = Counter(str(v) for v in dmap.values())
            print(f"  Transformer device map: {dict(per_dev)}")
            if per_dev.get("cpu") or per_dev.get("disk"):
                # Fail CLOSED: CPU-offloaded generation is 10-50x slow
                # and must never silently burn the GPU allocation.
                raise RuntimeError(
                    f"Cosmos3: transformer still partially on CPU/disk "
                    f"({dict(per_dev)}) — free GPU memory or raise "
                    f"max_memory; refusing offloaded generation.")

        # Official baseline scheduler: UniPC with flow_shift=10.0.
        # Part of NVIDIA's published baseline (with 35 steps / guidance
        # 6 / 24 fps) — NOT an optional optimization, so a failure to
        # configure it fails CLOSED unless explicitly overridden.
        try:
            from diffusers.schedulers.scheduling_unipc_multistep import (
                UniPCMultistepScheduler,
            )
            self.pipe.scheduler = UniPCMultistepScheduler.from_config(
                self.pipe.scheduler.config,
                flow_shift=10.0,
                use_karras_sigmas=False,
            )
            print("  Scheduler: UniPCMultistepScheduler (flow_shift=10.0)")
        except Exception as e:  # noqa: BLE001
            if not allow_nonbaseline_scheduler:
                raise RuntimeError(
                    f"Cosmos3: could not configure the official UniPC "
                    f"scheduler (flow_shift=10): {e}. Outputs from the "
                    f"checkpoint's stock scheduler would be OFF the "
                    f"published baseline and must not silently enter "
                    f"experiments. Pass allow_nonbaseline_scheduler="
                    f"True only for a deliberate, recorded deviation."
                ) from e
            logger.warning(
                "Cosmos3: UniPC scheduler configuration failed (%s) — "
                "continuing with the stock scheduler because "
                "allow_nonbaseline_scheduler=True (deliberate, "
                "recorded deviation).", e,
            )

        # Guardrail control — use the documented pipeline methods.
        if not enable_safety_checker:
            disable = getattr(self.pipe, "disable_safety_checker", None)
            if callable(disable):
                disable()
                logger.warning(
                    "Cosmos3: safety checker DISABLED by config — the "
                    "checker is mandatory under the NVIDIA Open Model "
                    "License; use for internal validation only.",
                )
            else:
                logger.warning(
                    "Cosmos3: disable_safety_checker() not available on "
                    "this diffusers build — checker remains active.",
                )

        # Reduce VRAM usage where the VAE exposes the standard hooks
        # (the Cosmos3 VAE is AutoencoderKLWan — both exist).
        vae = getattr(self.pipe, "vae", None)
        for meth in ("enable_slicing", "enable_tiling"):
            fn = getattr(vae, meth, None)
            if callable(fn):
                fn()

        # Verify the pinned conditioning API exists — fail loudly at
        # load time, not mid-experiment.
        pipe_params = inspect.signature(self.pipe.__call__).parameters
        missing = [
            p for p in ("video", "num_frames", "fps")
            if p not in pipe_params
        ]
        if missing:
            raise RuntimeError(
                f"Cosmos3OmniPipeline.__call__ lacks expected parameters "
                f"{missing} — the installed diffusers build does not "
                f"match the documented Cosmos3 API. Refusing to run "
                f"with silently different semantics."
            )
        self._supports_negative = "negative_prompt" in pipe_params
        self._supports_cond_indexes = (
            "condition_frame_indexes_vision" in pipe_params
        )
        self._supports_cond_keep = "condition_video_keep" in pipe_params
        # Metadata-sentence templates: appended AFTER the prompt string
        # by tokenize_prompt. With structured JSON prompts (which carry
        # resolution/duration/fps as fields) the appended prose would
        # trail the serialized JSON — disable both for prompt_format
        # "json"; keep them for "plain" where they ARE the metadata.
        self._supports_templates = (
            "add_resolution_template" in pipe_params
            and "add_duration_template" in pipe_params
        )
        if not (self._supports_cond_indexes and self._supports_cond_keep):
            logger.warning(
                "Cosmos3: condition_frame_indexes_vision/"
                "condition_video_keep not accepted by this build — "
                "relying on library defaults ([0, 1] leading latents, "
                "keep='first'). Conditioning frames are pre-selected "
                "from the context TAIL by this wrapper either way.",
            )

        # Plugin stack persists across generate_continuation calls so
        # stateful plugins survive chunk boundaries. Rebuilt only when
        # the plugin config changes.
        self._plugin_stack = None
        self._plugin_stack_key: Any = _UNSET

        # Opt-in wall-clock profiling (COSMOS_PROFILE=1) — inert
        # otherwise. Wraps encode_prompt / vae.decode / guardrail once
        # and prints a per-chunk report from generate_continuation.
        self._profiler = GenerationProfiler.from_env()
        self._profiler.instrument(self.pipe)

        print(f"  Pipeline loaded (sharded). "
              f"condition_latent_indexes={self.cond_latent_indexes}, "
              f"cond_pixel_frames={self.cond_pixel_frames}")

    @staticmethod
    def _load_yaml_defaults() -> Dict[str, Any]:
        """Read inference.default_params from the model YAML (guarded)."""
        from models.vid_gen.cosmos3_prompt import load_model_yaml_defaults
        return load_model_yaml_defaults()

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------

    @property
    def _t_stride(self) -> int:
        """VAE temporal compression (AutoencoderKLWan: 4)."""
        return getattr(self.pipe, "vae_scale_factor_temporal", 4) or 4

    @property
    def cond_pixel_frames(self) -> int:
        """Pixel frames covered by the anchored leading latent frames.

        Latent frame 0 maps to pixel frame 0; latent frame i covers
        pixel frames up to ``i * t_stride`` — so the span is
        ``max(indexes) * t_stride + 1`` (NOT the index count, which
        would be wrong for non-contiguous indexes). Default ``[0, 1]``
        with t_stride 4 → 5 pixel frames, matching the model card's
        "up to 5 frames" conditioning.
        """
        if not self.cond_latent_indexes:
            return 0
        return max(self.cond_latent_indexes) * self._t_stride + 1

    @staticmethod
    def _snap_up_4k1(n: int) -> int:
        """Snap a frame count UP to the Wan-VAE-valid 4k+1 grid."""
        if n < 5:
            return 5
        rem = (n - 1) % 4
        return n if rem == 0 else n + (4 - rem)

    def _select_cond_frames(
        self, frames: List[Image.Image],
    ) -> List[Image.Image]:
        """Select the conditioning clip from the rolling context tail.

        Default (stride 1): the last ``cond_pixel_frames`` contiguous
        frames — cadence-matched, prioritising the action immediately
        before the generation boundary. ``cond_stride > 1`` widens the
        covered span at the cost of cadence inside the anchored frames.
        """
        n = self.cond_pixel_frames
        if not frames or n <= 0:
            return []
        span = n * self.cond_stride
        tail = list(frames[-span:])
        # Stride from the END so the final context frame is always kept.
        selected = tail[::-1][::self.cond_stride][::-1]
        return selected[-n:]

    def _latent_geometry(
        self, total_frames: int, height: int, width: int,
    ) -> Tuple[int, int, int]:
        """Compute token geometry of the video span for plugins.

        Returns (num_latent_frames, spatial_tokens_per_frame,
        native_num_latent_frames). The Cosmos3 transformer patchifies
        latents with ``latent_patch_size`` (spatial); temporal patch
        is 1.
        """
        t_stride = self._t_stride
        # Measured (cosmos3_arch.json, 2026-08-13): this AutoencoderKLWan
        # variant compresses 16x spatially, NOT Wan's usual 8x — a stale
        # fallback of 8 would inflate spatial_tokens_per_frame 4x.
        s_stride = getattr(self.pipe, "vae_scale_factor_spatial", None)
        if not s_stride:
            vae_cfg = getattr(getattr(self.pipe, "vae", None), "config", None)
            s_stride = getattr(vae_cfg, "scale_factor_spatial", None) or 16

        transformer = getattr(self.pipe, "transformer", None)
        cfg = getattr(transformer, "config", None)
        p = getattr(cfg, "latent_patch_size", None)
        if not isinstance(p, int) or p < 1:
            p = getattr(cfg, "patch_size", None)
        if isinstance(p, (tuple, list)) and len(p) == 3:
            p = p[1]
        if not isinstance(p, int) or p < 1:
            p = 2  # Cosmos3OmniTransformer default latent_patch_size

        num_latent = (total_frames - 1) // t_stride + 1
        spatial = (
            (height // (s_stride * p)) * (width // (s_stride * p))
        )
        native_latent = (self.max_frames - 1) // t_stride + 1
        return num_latent, spatial, native_latent

    def _get_plugin_stack(self, plugin_config: Optional[Dict[str, Any]]):
        """Return the persistent plugin stack for this config.

        Same caching contract as the Wan wrapper; the stack is built
        with ``arch="cosmos3"`` so plugin names resolve to their
        Cosmos3 ports (unported plugins are loudly skipped).
        """
        key = repr(plugin_config) if plugin_config else None
        if self._plugin_stack is None or key != self._plugin_stack_key:
            self._plugin_stack = create_plugin_stack(
                plugin_config, arch="cosmos3",
            )
            self._plugin_stack_key = key
        return self._plugin_stack

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def generate_continuation(
        self,
        context_frames: List[Image.Image],
        prompt: str,
        num_gen_frames: int,
        width: int = 832,
        height: int = 480,
        num_inference_steps: int = 35,
        guidance_scale: float = 6.0,
        seed: int = 42,
        output_path: str = "outputs/cosmos3_super_output.mp4",
        fps: int = 24,
        subsample: bool = True,
        reference_images: Optional[List[Image.Image]] = None,
        negative_prompt: Optional[str] = None,
        plugin_config: Optional[Dict[str, Any]] = None,
        chunk_idx: int = 0,
        return_frames: bool = False,
        intent_events: Optional[List[Dict[str, Any]]] = None,
    ) -> Union[str, Tuple[str, List[Image.Image]]]:
        """Generate video continuation from context frames.

        Signature-compatible with ``Wan22VACEModel.generate_continuation``
        so ``NativeBackend.generate_v2v`` forwards the identical kwarg
        set. ``subsample`` is accepted for compatibility; both values
        funnel into the same conditioning-tail selection.

        ``fps`` is passed INTO the pipeline (fps modulation / mRoPE /
        prompt metadata) as well as to the MP4 encoder, so the modeled
        and encoded frame rates always agree. Experiments run at the
        official 24 fps (MODEL_NATIVE_FPS — the repo policy runs each
        model at its own training rate; ltx23 is also 24, wan is 16).

        Returns the saved video path (new frames only — the leading
        conditioning echo is stripped); with ``return_frames=True``
        also the generated frames as PIL images. Always yields exactly
        ``num_gen_frames`` frames or raises.
        """
        num_gen_frames = int(num_gen_frames)
        if num_gen_frames < 1:
            raise ValueError(f"num_gen_frames must be >= 1, "
                             f"got {num_gen_frames}")
        if not context_frames:
            raise ValueError(
                "Cosmos3: context_frames is empty — video continuation "
                "requires at least one conditioning frame."
            )

        cond_px = self.cond_pixel_frames

        # --- Frame accounting: num_frames is the TOTAL output --------
        total_frames = self._snap_up_4k1(num_gen_frames + cond_px)
        if total_frames > self.max_frames:
            raise ValueError(
                f"Cosmos3: requested {num_gen_frames} new frames + "
                f"{cond_px} conditioning frames = {total_frames} total "
                f"exceeds the model's {self.max_frames}-frame limit. "
                f"Lower the driver's MODEL_MAX_FRAMES budget."
            )

        cond = self._select_cond_frames(context_frames)
        cond_resized = [
            frame.resize((width, height), Image.LANCZOS) for frame in cond
        ]
        if len(cond_resized) < cond_px:
            # Very short context (< 5 frames): pad by repeating the
            # first frame so the anchored span stays aligned.
            pad = [cond_resized[0]] * (cond_px - len(cond_resized)) \
                if cond_resized else []
            cond_resized = pad + cond_resized

        # Original input resolution — outputs are restored to it below.
        orig_size = context_frames[-1].size if context_frames else \
            (width, height)

        print(
            f"  Cosmos3 conditioning: {len(context_frames)} context frames "
            f"→ {len(cond_resized)} anchored (latent indexes "
            f"{self.cond_latent_indexes}, stride {self.cond_stride}); "
            f"long-horizon context beyond the anchored span is DROPPED. "
            f"Requesting {total_frames} total = {cond_px} cond + "
            f"{total_frames - cond_px} new (delivering {num_gen_frames})."
        )

        if reference_images:
            print("  [Cosmos3] reference_images requested but unsupported "
                  "— ignoring identity anchor.")

        generator = torch.manual_seed(seed)

        # The stack is persistent across calls (see _get_plugin_stack) so
        # stateful plugins survive chunk boundaries.
        plugin_stack = self._get_plugin_stack(plugin_config)
        skipped = getattr(plugin_stack, "skipped_names", [])
        if skipped:
            # ANY requested plugin without a cosmos3 port invalidates
            # the variant label (a "tedio+riflex" output with riflex
            # skipped is not what its label claims). Fail instead of
            # writing a mislabeled result — use cosmos-valid variant
            # specs (tedio / bachvid / memalign combinations).
            raise RuntimeError(
                f"Cosmos3: requested plugins {skipped} have no cosmos3 "
                f"port — this variant cannot run as labeled on "
                f"cosmos3_super. Remove them from the variant spec "
                f"(cosmos-portable plugins: tedio, bachvid, memalign)."
            )

        # Negative prompt: caller-provided beats the official JSON
        # asset beats nothing. (The vLLM path uses the same asset so
        # backend comparisons stay equivalent.) Resolved HERE, pre-
        # flight, so the kernel fingerprint below and the pipeline
        # call share one value.
        effective_negative = negative_prompt
        if effective_negative is None and self.prompt_format == "json":
            effective_negative = self._default_negative

        # Kernel-capture context BEFORE start_run, built ONLY from
        # pre-flight values: (a) a plugin-setup or prompt-build failure
        # inside the try can then never print the PREVIOUS variant's
        # retained kernel lines into this variant's aborted report, and
        # (b) the label is deterministic for identical calls, so same-
        # variant chunks with matching inputs keep their retained
        # capture. A FINGERPRINT of the actual WORKLOAD, not just
        # names: guidance_scale (the pipeline runs ONE transformer pass
        # at 1.0, two otherwise), prompt format, fps, geometry, steps,
        # and a digest of the exact prompt/negative/intent-event inputs
        # (the built JSON prompt is a fixed transform of these, so the
        # input digest pins the token lengths without needing the
        # not-yet-built prompt).
        cfg_digest = hashlib.sha1(
            repr(plugin_config).encode()).hexdigest()[:8]
        ptxt_digest = hashlib.sha1(repr(
            (prompt, effective_negative, intent_events,
             self.prompt_format),
        ).encode()).hexdigest()[:8]
        self._profiler.set_context(
            f"{', '.join(plugin_stack.names) or 'baseline'}"
            f"|cfg#{cfg_digest}"
            f"|{total_frames}f@{width}x{height}"
            f"|{num_inference_steps}st|g{guidance_scale:g}"
            f"|fps{fps}|{self.prompt_format}"
            f"|ptxt#{ptxt_digest}"
        )
        # Profiling starts only AFTER every fail-fast validation above,
        # so an early raise can never orphan the NVML sampler thread
        # (start_run itself is resource-atomic: its device sync runs
        # before any telemetry resource starts). From here every exit
        # path reaches report(): the mid-pipe except below, the tail
        # except after the finally, or the normal end-of-method report
        # (report() itself is idempotent).
        self._profiler.start_run()
        try:
            # --- Plugin lifecycle: setup ---
            if not plugin_stack.is_empty:
                num_latent, spatial_per_frame, native_latent = (
                    self._latent_geometry(total_frames, height, width)
                )
                # Latent frames occupied by conditioning: generation
                # begins after the HIGHEST anchored index (for
                # non-contiguous indexes like [0, 2], latents 0..2 are
                # the context span, not just the 2 listed).
                context_latent = max(self.cond_latent_indexes) + 1
                logger.info(
                    "  Cosmos3: plugins active: [%s] "
                    "(latent frames=%d, tokens/frame=%d, chunk=%d)",
                    ", ".join(plugin_stack.names),
                    num_latent, spatial_per_frame, chunk_idx,
                )
                with self._profiler.section("plugin_setup"):
                    plugin_stack.setup(
                        self.pipe,
                        num_frames=total_frames,
                        chunk_idx=chunk_idx,
                        num_inference_steps=num_inference_steps,
                        num_latent_frames=num_latent,
                        spatial_tokens_per_frame=spatial_per_frame,
                        native_num_latent_frames=native_latent,
                        context_latent_frames=context_latent,
                        prompt=prompt,
                        intent_events=intent_events,
                    )

            # --- Prompt format: official structured JSON by default --
            if self.prompt_format == "json":
                from models.vid_gen.cosmos3_prompt import build_json_prompt
                pipeline_prompt = build_json_prompt(
                    prompt,
                    width=width,
                    height=height,
                    fps=float(fps),
                    duration_s=total_frames / max(float(fps), 1e-6),
                    intent_events=intent_events,
                )
                print(f"  Cosmos3: structured JSON prompt "
                      f"({len(pipeline_prompt)} chars, "
                      f"{len(intent_events or [])} timed actions)")
            else:
                pipeline_prompt = prompt

            # (effective_negative resolved pre-flight, above the
            # kernel-fingerprint block.)
            call_kwargs = dict(
                prompt=pipeline_prompt,
                video=cond_resized,
                num_frames=total_frames,
                height=height,
                width=width,
                fps=float(fps),
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
            )
            # Pin the conditioning semantics explicitly so a library
            # default change cannot silently alter experiments.
            if self._supports_cond_indexes:
                call_kwargs["condition_frame_indexes_vision"] = list(
                    self.cond_latent_indexes,
                )
            if self._supports_cond_keep:
                # The wrapper pre-selects the tail, but "last" is the
                # correct semantic either way (most recent context).
                call_kwargs["condition_video_keep"] = "last"
            if effective_negative is not None and self._supports_negative:
                call_kwargs["negative_prompt"] = effective_negative
            if self.prompt_format == "json" and self._supports_templates:
                # JSON prompts carry the metadata as fields — the
                # appended prose sentences would trail the serialized
                # JSON string.
                call_kwargs["add_resolution_template"] = False
                call_kwargs["add_duration_template"] = False
            if "max_sequence_length" in inspect.signature(
                    self.pipe.__call__).parameters:
                # Official Super recipe value; keeps native and vLLM
                # prompt budgets identical (structured JSON prompts
                # are long).
                call_kwargs["max_sequence_length"] = 4096

            # --- Step callback: plugin lifecycle + profiler ----------
            # The profiler chains AROUND the plugin callback (plugins
            # run first, profiler stamps after) and registers alone
            # when no plugins are active — its passthrough callback
            # does not touch latents.
            step_cb = (plugin_stack.step_callback
                       if not plugin_stack.is_empty else None)
            step_cb = self._profiler.chain_step_callback(step_cb)
            if step_cb is not None:
                pipe_params = inspect.signature(
                    self.pipe.__call__,
                ).parameters
                if "callback_on_step_end" in pipe_params:
                    call_kwargs["callback_on_step_end"] = step_cb
                    if not plugin_stack.is_empty and \
                            "callback_on_step_end_tensor_inputs" in \
                            pipe_params:
                        tensor_inputs = ["latents"]
                        supported = getattr(
                            self.pipe, "_callback_tensor_inputs", ["latents"],
                        )
                        for name in plugin_stack.extra_callback_tensor_inputs():
                            if name in supported and name not in tensor_inputs:
                                tensor_inputs.append(name)
                        call_kwargs["callback_on_step_end_tensor_inputs"] = (
                            tensor_inputs
                        )
                elif not plugin_stack.is_empty:
                    logger.warning(
                        "  Cosmos3: pipeline does not support "
                        "callback_on_step_end — per-step plugin hooks "
                        "will not fire.",
                    )

            with self._profiler.section("pipe_call"):
                output = self.pipe(**call_kwargs)
        except BaseException:
            # Partial report on failure — an OOM's per-device peak
            # memory is exactly what the 2-GPU packing validation
            # needs to see. No-op when profiling is off.
            self._profiler.report(chunk_idx=chunk_idx, aborted=True)
            raise
        finally:
            # --- Plugin lifecycle: teardown (always, even on error) ---
            # Timed so plugin-variant overhead (processor restore,
            # diagnostic flushing) is attributed, not folded into the
            # unexplained gap; section() suppresses its own sync
            # failure while an exception is unwinding through here.
            if not plugin_stack.is_empty:
                with self._profiler.section("plugin_teardown"):
                    plugin_stack.teardown(self.pipe)

        # Everything after the pipe call still runs under the profiler
        # lifecycle: a raise anywhere below (effectiveness gate, frame
        # accounting, export) must stop the sampler and print a partial
        # report, never orphan the thread.
        try:
            # --- Plugin effectiveness gate (fail-closed) ---------------
            # A run labeled with plugins must never silently be
            # baseline: raise if any requested plugin provably did
            # nothing.
            if not plugin_stack.is_empty:
                assert_fn = getattr(plugin_stack, "assert_effective", None)
                if callable(assert_fn):
                    report = assert_fn()
                    logger.info(
                        "  Cosmos3 plugin effectiveness: %s", report)

            # --- Extract ONLY the new frames ---------------------------
            # Cosmos3 returns `.video`: the full clip with the anchored
            # conditioning frames at the HEAD. Strip exactly cond_px
            # leading frames, then trim the 4k+1 snapping overshoot from
            # the tail so the driver's frame accounting stays exact.
            all_frames = getattr(output, "video", None)
            if all_frames is None:
                raise RuntimeError(
                    f"Cosmos3: pipeline output has no .video attribute "
                    f"(got {type(output).__name__}) — API drift; "
                    f"refusing to guess the output layout."
                )
            if len(all_frames) < cond_px + num_gen_frames:
                raise RuntimeError(
                    f"Cosmos3: pipeline returned {len(all_frames)} "
                    f"frames, expected >= {cond_px + num_gen_frames} "
                    f"({cond_px} cond + {num_gen_frames} new). "
                    f"Frame accounting would corrupt the chunk timeline."
                )
            with self._profiler.section("frames_to_pil"):
                gen_frames = [
                    self._to_pil(f) for f in
                    all_frames[cond_px:cond_px + num_gen_frames]
                ]
            # Canary identity check (COSMOS_HASH_FRAMES=1, independent
            # of COSMOS_PROFILE): hash the raw model output BEFORE the
            # resolution restore and the H.264 encode. The label must
            # be collision-proof across the canary's concurrent
            # processes: chunk files are all named chunk_NNN.mp4 and
            # the layouts share seeds BY DESIGN, so a bare basename +
            # seed would collide — include the parent path components
            # (segment identity) and the GPU set (layout identity).
            out_id = "/".join(
                output_path.replace("\\", "/").split("/")[-3:])
            gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
            maybe_hash_frames(
                gen_frames, chunk_idx=chunk_idx,
                label=f"{out_id} seed={seed} gpus={gpus}")

            # --- Restore the input resolution --------------------------
            # Generation runs at (width, height); outputs are returned
            # at the context frames' original resolution so results
            # match the source videos.
            if self.restore_input_resolution and \
                    tuple(orig_size) != (width, height):
                print(f"  Cosmos3: restoring output resolution "
                      f"{width}x{height} → {orig_size[0]}x{orig_size[1]}")
                with self._profiler.section("restore_resolution"):
                    gen_frames = [
                        f.resize(orig_size, Image.LANCZOS)
                        for f in gen_frames
                    ]

            os.makedirs(os.path.dirname(output_path) or ".",
                        exist_ok=True)
            with self._profiler.section("export_video"):
                self._export_video(gen_frames, output_path, fps)
            print(f"  Video saved to: {output_path} "
                  f"({len(gen_frames)} new frames @ {fps} fps)")
        except BaseException:
            self._profiler.report(chunk_idx=chunk_idx, aborted=True)
            raise

        self._profiler.report(chunk_idx=chunk_idx)
        if return_frames:
            return output_path, gen_frames
        return output_path

    @staticmethod
    def _export_video(frames: List[Image.Image], output_path: str,
                      fps: int) -> None:
        """Save frames, tolerating non-16-divisible resolutions.

        Cosmos3 outputs (and restored input resolutions) are not always
        divisible by 16 — macro_block_size=1 avoids imageio resizing.
        """
        from diffusers.utils import export_to_video
        try:
            export_to_video(frames, output_path, fps=fps,
                            macro_block_size=1)
        except TypeError:
            # Older export_to_video without macro_block_size.
            export_to_video(frames, output_path, fps=fps)

    @staticmethod
    def _to_pil(frame: Any) -> Image.Image:
        """Convert a pipeline output frame (PIL or ndarray) to PIL."""
        if isinstance(frame, Image.Image):
            return frame
        arr = np.asarray(frame)
        if arr.dtype != np.uint8:
            arr = (np.clip(arr, 0.0, 1.0) * 255).round().astype(np.uint8)
        return Image.fromarray(arr)
