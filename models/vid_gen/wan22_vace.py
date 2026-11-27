"""
Wan2.2-VACE-14B — Video Any-to-Video Controllable Extension.

Direct GPU inference using HuggingFace Diffusers ``WanVACEPipeline``.
Generates video continuation from context frames using masked generation:
context frames are preserved (mask = black), and future frames are
generated (mask = white).

Usage:
    from models.wan22_vace import Wan22VACEModel

    model = Wan22VACEModel()
    output = model.generate_continuation(
        context_frames=[pil_img_0, pil_img_1, ..., pil_img_pnr],
        prompt="A person continues cooking",
        num_gen_frames=41,
    )
"""

import inspect
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from configs import resolve_model_path, validate_model_path
from models.vid_gen.plugins import create_plugin_stack

logger = logging.getLogger(__name__)

# Default ratio of trailing context frames to preserve intact.
PRESERVE_TAIL_RATIO = 0.3

# Wan's standard negative prompt (from the official Wan repo).  Wan
# models are trained/evaluated with CFG against this prompt; leaving the
# negative prompt empty measurably degrades quality.
DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
    "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)

# VRAM placement strategies, selected per run with WAN22_VRAM_MODE.
#
# WHY THIS EXISTS: at 832x480 a CaptainCook chunk leaves ~3 GB free on an
# 80 GB card (78.8/81.9 GB measured 2026-07-23), so MemAlign's guide-mode
# probe - a fwd+bwd through the first max(probe_blocks)+1 DiT blocks -
# OOMs on every chunk and self-disables. The probe runs on whichever
# device holds the shallow blocks, so the fix is to get the NON-
# transformer weights (UMT5-XXL text encoder ~11 GB + VAE) off that card.
#
#   "single"   Everything on one GPU. The shipped behaviour - unchanged.
#   "offload"  pipe.enable_model_cpu_offload(): components live on CPU and
#              are paged in around their own forward. Frees the same VRAM
#              on ONE GPU, at the cost of a host round-trip per chunk
#              (text encoding runs once per chunk, so this is seconds).
#   "shard"    Everything "dual" does, PLUS the DiT blocks themselves are
#              split across the visible GPUs: cuda:0 keeps only the first
#              WAN22_GPU0_BLOCKS (default 6, which covers the probe's
#              blocks 0-4) and the rest move to cuda:1. Measured on a cc
#              chunk, 'dual' left ~35 GB free on cuda:0 and the probe
#              still OOMed; moving ~34 of 40 blocks off frees ~21 GB more.
#              Needs the VACE hint fix below.
#   "dual"     The UMT5-XXL text encoder lives on the SECOND visible
#              GPU, reached through an accelerate align-device hook;
#              the transformer keeps the first GPU to itself. Two GPUs
#              per item, no host round-trip.
#              The VAE deliberately STAYS on the first GPU: the
#              pipeline calls vae.encode()/vae.decode(), not the VAE's
#              forward, and an align-device hook only wraps forward -
#              so a moved VAE would meet cuda:0 inputs with cuda:1
#              weights. It is well under a gigabyte anyway; the text
#              encoder is the ~11 GB that matters.
#
# "dual" needs the execution device pinned: diffusers assumes ONE device
# per pipeline and derives it from whichever component it finds first, so
# without the pin it would allocate latents on the text encoder's card.
VRAM_MODES = ("single", "offload", "dual", "shard")

# How many leading DiT blocks stay on cuda:0 under "shard". MemAlign's
# probe re-forwards blocks 0..max(probe_blocks) and keeps that graph for
# its backward, so every probe block MUST be on the device the latents
# live on (cuda:0) or the probe pays a cross-device transfer per step.
# Default 6 covers the shipped probe_blocks [2, 4] with room to spare.
WAN22_GPU0_BLOCKS_DEFAULT = 6


def _pin_pipeline_device(pipe, device: "torch.device") -> None:
    """Force ``pipe.device`` / ``pipe._execution_device`` to *device*.

    Both are read-only properties on the pipeline CLASS, so the instance
    is re-pointed at a throwaway subclass that overrides them. Every
    component that does not live on *device* carries an accelerate hook
    that moves its inputs and outputs, so the pipeline can keep treating
    *device* as the one place tensors are created.
    """
    base = type(pipe)
    pinned = type(
        f"_DevicePinned{base.__name__}",
        (base,),
        {
            "device": property(lambda self: device),
            "_execution_device": property(lambda self: device),
        },
    )
    pipe.__class__ = pinned


def _place_on_second_gpu(pipe, names, home, guest) -> list:
    """Move *names* to *guest*, hooked so callers still see *home*.

    ``AlignDevicesHook(io_same_device=True)`` moves a module's inputs to
    *guest* on the way in and its outputs back to the caller's device on
    the way out - the same mechanism diffusers' own offloading uses, so
    the rest of the pipeline never learns the component moved.
    Returns the names actually moved.

    Only pass components the pipeline invokes through ``__call__`` /
    ``forward``. A component reached by a named method (the VAE's
    ``encode``/``decode``) bypasses the hook and would see its inputs
    on the wrong device.
    """
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module

    moved = []
    for name in names:
        comp = getattr(pipe, name, None)
        if not isinstance(comp, torch.nn.Module):
            continue
        if getattr(comp, "_hf_hook", None) is not None:
            raise RuntimeError(
                f"Wan22VACE: component {name!r} already carries an "
                f"accelerate hook - refusing to stack placements.")
        comp.to(guest)
        add_hook_to_module(
            comp,
            AlignDevicesHook(execution_device=guest, io_same_device=True),
        )
        moved.append(name)
    if not moved:
        raise RuntimeError(
            f"Wan22VACE: none of {list(names)} are modules on this "
            f"pipeline - cannot free VRAM on {home}.")
    return moved


def _shard_transformer_blocks(model_id, torch_dtype, n_gpus: int):
    """Load the VACE transformer with its BLOCKS split across GPUs.

    Mirrors the layout proven for cosmos3: every top-level non-block module
    and every root parameter pinned to cuda:0, and ONLY ``blocks.N``
    distributed. diffusers' pipeline-level "balanced" strategy is no use here
    - it assigns whole components, so the transformer would land on one card
    or be offloaded to CPU wholesale.

    cuda:0 deliberately takes a SMALL share: it also hosts the VAE, the VACE
    conditioning blocks, the latents, and all of MemAlign's probe activations,
    which is the memory this mode exists to free.
    """
    import accelerate
    from diffusers import WanVACETransformer3DModel

    cfg = WanVACETransformer3DModel.load_config(
        model_id, subfolder="transformer", local_files_only=True)
    with accelerate.init_empty_weights():
        empty = WanVACETransformer3DModel.from_config(cfg)
    n_blocks = len(empty.blocks)

    dmap = {name: 0 for name, _ in empty.named_children() if name != "blocks"}
    for pname, _ in empty.named_parameters(recurse=False):
        dmap[pname] = 0

    raw = os.environ.get("WAN22_GPU0_BLOCKS", "").strip()
    gpu0 = int(raw) if raw else WAN22_GPU0_BLOCKS_DEFAULT
    if not 1 <= gpu0 <= n_blocks:
        raise ValueError(
            f"WAN22_GPU0_BLOCKS must be in [1, {n_blocks}], got {gpu0}")
    rest = max(n_blocks - gpu0, 1)
    others = max(n_gpus - 1, 1)
    for i in range(n_blocks):
        dmap[f"blocks.{i}"] = (
            0 if i < gpu0 else 1 + (i - gpu0) * others // rest)
    del empty

    counts = {}
    for v in dmap.values():
        counts[v] = counts.get(v, 0) + 1
    print(f"  Transformer: {n_blocks} blocks sharded across {n_gpus} GPUs "
          f"(modules/device: {counts}, cuda:0 keeps {gpu0} blocks)")

    transformer = WanVACETransformer3DModel.from_pretrained(
        model_id, subfolder="transformer", torch_dtype=torch_dtype,
        local_files_only=True, device_map=dmap,
    )

    placed = getattr(transformer, "hf_device_map", None) or {}
    stray = {k: v for k, v in placed.items() if str(v) in ("cpu", "disk")}
    if stray:
        # Fail CLOSED: CPU-offloaded denoising is 10-50x slower and would
        # burn the GPU allocation while looking like it is working.
        raise RuntimeError(
            f"Wan22VACE: {len(stray)} transformer modules landed on "
            f"cpu/disk ({sorted(stray)[:4]}...) - free GPU memory before "
            f"retrying; refusing offloaded generation.")
    return transformer


def _patch_vace_hint_devices(transformer) -> None:
    """Make the VACE hint addition survive a block-wise shard.

    ``WanVACETransformer3DModel.forward`` ends every hinted layer with::

        hidden_states = hidden_states + control_hint * scale

    computed INLINE in the root forward, so no module hook can intercept it.
    ``hidden_states`` is on the device of the block that just ran, while
    ``control_hint`` comes from ``vace_blocks`` on cuda:0 and ``scale`` is
    pinned to the pipeline device by the pipeline itself. Past the shard
    boundary all three disagree and the add raises.

    diffusers itself only fixed the sibling case (it moves ``shift``/
    ``scale`` to ``hidden_states.device`` right after this loop, with a
    comment about accelerate multi-GPU), so the hint path is simply unhandled
    upstream.

    Two surgical fixes, no forward reimplementation:

    1. Each ``vace_blocks[i]`` gets a forward hook moving its hint to the
       device of the block that consumes it (``vace_layers[i]``). Only the
       FIRST output moves - the second chains to the next vace block and
       must stay put.
    2. ``control_hidden_states_scale`` is demoted to CPU. ``torch.unbind``
       then yields 0-dim CPU scalars, which PyTorch is happy to multiply
       against a tensor on ANY device - so one tensor serves every shard.
    """
    vace_layers = list(getattr(transformer.config, "vace_layers", None) or [])
    blocks = getattr(transformer, "blocks", None)
    vace_blocks = getattr(transformer, "vace_blocks", None)
    if not vace_layers or blocks is None or vace_blocks is None:
        raise RuntimeError(
            "Wan22VACE: cannot locate vace_layers/blocks/vace_blocks - "
            "refusing to shard a model whose hint wiring is unknown.")

    def _device_of(module):
        for prm in module.parameters():
            return prm.device
        return None

    def _make_mover(target):
        def _hook(_module, _args, output):
            if (isinstance(output, tuple) and output
                    and torch.is_tensor(output[0])
                    and output[0].device != target):
                return (output[0].to(target),) + tuple(output[1:])
            return output
        return _hook

    moved = 0
    for i, layer_idx in enumerate(vace_layers):
        if i >= len(vace_blocks) or layer_idx >= len(blocks):
            continue
        target = _device_of(blocks[layer_idx])
        if target is None or target == _device_of(vace_blocks[i]):
            continue
        vace_blocks[i].register_forward_hook(_make_mover(target))
        moved += 1

    inner_forward = transformer.forward

    def _forward(*args, **kwargs):
        scale = kwargs.get("control_hidden_states_scale")
        if torch.is_tensor(scale) and scale.device.type == "cuda":
            kwargs["control_hidden_states_scale"] = scale.cpu()
        return inner_forward(*args, **kwargs)

    transformer.forward = _forward
    print(f"  VACE hints: {moved}/{len(vace_layers)} routed across the "
          f"shard, conditioning scale demoted to CPU")


# Sentinel for "no plugin stack built yet" (None is a valid config).
_UNSET = object()


class Wan22VACEModel:
    """Video-to-Video continuation model using Wan 2.2 VACE.

    Uses ``WanVACEPipeline`` from Diffusers to perform masked video
    generation.  Pre-PNR context frames are injected as the conditioning
    video with a black mask (keep); post-PNR frames have a white mask
    (generate).

    When the total frame count exceeds the model's maximum, context
    frames are subsampled.  The last 30% of context frames (recent
    action) are preserved intact; the first 70% (early history) are
    uniformly subsampled.

    Args:
        model_id: HuggingFace model ID or local path.
            If None, resolves from the active config.
        torch_dtype: Data type for model weights.
        device: Target device ("cuda", "cuda:0", etc.).
        enable_cpu_offload: If True, uses model_cpu_offload.
        max_frames: Maximum frames per generation call (default 81).
        vram_mode: One of :data:`VRAM_MODES` - where the non-
            transformer components live. Defaults to the
            ``WAN22_VRAM_MODE`` environment variable, then
            ``"single"`` (the shipped behaviour). ``"dual"`` needs a
            second visible GPU and is what makes MemAlign's guide
            probe fit a CaptainCook chunk.
    """

    MAX_FRAMES = 81

    def __init__(
        self,
        model_id: Optional[str] = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
        enable_cpu_offload: bool = True,
        max_frames: int = 81,
        vram_mode: Optional[str] = None,
    ):
        if model_id is None:
            model_id = resolve_model_path("wan22_vace")
        validate_model_path(model_id)

        from diffusers import WanVACEPipeline

        vram_mode = (vram_mode
                     or os.environ.get("WAN22_VRAM_MODE")
                     or "single").strip().lower()
        if vram_mode not in VRAM_MODES:
            raise ValueError(
                f"WAN22_VRAM_MODE must be one of {VRAM_MODES}, "
                f"got {vram_mode!r}")

        self.model_id = model_id
        self.device = device
        self.vram_mode = vram_mode
        self.max_frames = max_frames

        print(f"Loading Wan2.2-VACE-14B pipeline: {model_id}")
        print(f"  dtype={torch_dtype}, device={device}, "
              f"cpu_offload={enable_cpu_offload}, "
              f"vram_mode={vram_mode}")

        load_kwargs = dict(torch_dtype=torch_dtype, local_files_only=True)
        sharded = None
        if vram_mode == "shard":
            n_visible = torch.cuda.device_count()
            if n_visible < 2:
                raise RuntimeError(
                    f"WAN22_VRAM_MODE=shard needs 2+ visible GPUs, saw "
                    f"{n_visible}.")
            sharded = _shard_transformer_blocks(
                model_id, torch_dtype, n_visible)
            load_kwargs["transformer"] = sharded

        self.pipe = WanVACEPipeline.from_pretrained(
            model_id, **load_kwargs)
        if vram_mode == "offload":
            # Components are paged in around their own forward, so the
            # pipeline must NOT be moved onto the device first.
            self.pipe.enable_model_cpu_offload(device=device)
        elif vram_mode == "dual":
            n_visible = torch.cuda.device_count()
            if n_visible < 2:
                # Fail closed: falling back to one GPU here would hand
                # back a MemAlign arm that never actually guided.
                raise RuntimeError(
                    f"WAN22_VRAM_MODE=dual needs 2 visible GPUs, saw "
                    f"{n_visible}. Point CUDA_VISIBLE_DEVICES at a "
                    f"pair.")
            home = torch.device("cuda:0")
            guest = torch.device("cuda:1")
            self.pipe.to(home)
            moved = _place_on_second_gpu(
                self.pipe, ("text_encoder",), home, guest)
            _pin_pipeline_device(self.pipe, home)
            self.device = str(home)
            print(f"  VRAM mode 'dual': {moved} -> {guest}, "
                  f"transformer alone on {home}")
        elif vram_mode == "shard":
            home = torch.device("cuda:0")
            guest = torch.device("cuda:1")
            # No pipeline-wide .to(): the sharded transformer owns its
            # own placement through accelerate hooks and moving it would
            # undo the shard.
            for name, comp in self.pipe.components.items():
                if name == "transformer":
                    continue
                if not isinstance(comp, torch.nn.Module):
                    continue
                if getattr(comp, "hf_device_map", None):
                    continue
                comp.to(home)
            moved = _place_on_second_gpu(
                self.pipe, ("text_encoder",), home, guest)
            _patch_vace_hint_devices(sharded)
            _pin_pipeline_device(self.pipe, home)
            self.device = str(home)
            print(f"  VRAM mode 'shard': {moved} -> {guest}, "
                  f"blocks split, latents + probe on {home}")
        else:
            self.pipe.to(device)

        # Reduce VRAM usage
        self.pipe.vae.enable_slicing()
        self.pipe.vae.enable_tiling()

        # Detect whether this diffusers build's WanVACEPipeline supports a
        # persistent reference image (identity anchor). Older builds do not.
        self._supports_reference = (
            "reference_images" in inspect.signature(self.pipe.__call__).parameters
        )

        # Plugin stack persists across generate_continuation calls so that
        # stateful plugins (BachVid identity cache) survive chunk
        # boundaries. Rebuilt only when the plugin config changes.
        self._plugin_stack = None
        self._plugin_stack_key: Any = _UNSET
        # Activity record from the most recent generate() call.
        # PluginStack.teardown discards plugin return values, so the
        # record is pulled explicitly via PluginStack.stats().
        self.last_plugin_stats: Dict[str, Any] = {}

        print(f"  Pipeline loaded on {device}. "
              f"reference_images={'supported' if self._supports_reference else 'unavailable'}")

    @staticmethod
    def subsample_context(
        frames: List[Image.Image],
        max_context: int,
        preserve_tail_ratio: float = PRESERVE_TAIL_RATIO,
    ) -> tuple:
        """Subsample context frames to fit within model frame budget.

        Strategy (70/30 split):
          - Always keep frame 0 (scene establishment)
          - Preserve the last ``preserve_tail_ratio`` fraction of source
            frames intact (recent action leading up to PNR)
          - Uniformly subsample the earlier "history" frames

        Parameters
        ----------
        frames : list of PIL.Image.Image
            All context frames.
        max_context : int
            Maximum number of context frames allowed.
        preserve_tail_ratio : float
            Fraction of source frames to preserve intact from the end.
            Default is 0.3 (30%).

        Returns
        -------
        tuple of (list of PIL.Image.Image, list of int)
            Subsampled frames and their original indices.
        """
        if max_context < 1:
            last = len(frames) - 1
            return [frames[last]], [last]

        if len(frames) <= max_context:
            return frames, list(range(len(frames)))

        if max_context == 1:
            last = len(frames) - 1
            return [frames[last]], [last]

        # Compute tail region: last 30% of source frames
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
        return [frames[i] for i in indices], indices

    @staticmethod
    def _snap_to_valid(n: int, minimum: int = 9) -> int:
        """Snap frame count UP to nearest valid 8k+1 value."""
        if n < minimum:
            return minimum
        remainder = (n - 1) % 8
        if remainder == 0:
            return n
        return n + (8 - remainder)

    @staticmethod
    def _snap_down_to_valid(n: int, minimum: int = 9) -> int:
        """Snap frame count DOWN to nearest valid 8k+1 value."""
        if n < minimum:
            return minimum
        return (n - 1) // 8 * 8 + 1

    @staticmethod
    def _align_context_mod4(
        frames: List[Image.Image],
        keep_first: bool = False,
    ) -> List[Image.Image]:
        """Trim context so its length is ≡ 1 (mod 4).

        Wan's VAE maps pixel frames ``4i-3..4i`` into latent frame ``i``.
        A context length that is not ≡ 1 (mod 4) puts the context/generate
        boundary *inside* a latent frame — that latent frame then mixes
        real context pixels with blank generation placeholders and
        produces a visible seam at the start of the generated segment.

        Parameters
        ----------
        frames : list of PIL.Image.Image
            Context frames.
        keep_first : bool
            When True, keep frame 0 (scene establishment) and drop the
            frames immediately after it; otherwise drop from the front.
        """
        drop = (len(frames) - 1) % 4
        if drop == 0:
            return list(frames)
        if keep_first and len(frames) > drop + 1:
            return [frames[0]] + list(frames[1 + drop:])
        return list(frames[drop:])

    def _latent_geometry(
        self, total_frames: int, height: int, width: int,
    ) -> Tuple[int, int, int]:
        """Compute DiT token geometry for this generation call.

        Returns
        -------
        tuple of (num_latent_frames, spatial_tokens_per_frame,
                  native_num_latent_frames)

        The DiT operates on *latent* frames (Wan VAE compresses time
        4x) and on patchified spatial tokens — plugins need these, not
        pixel-frame counts, to align tokens with frames.
        """
        t_stride = getattr(self.pipe, "vae_scale_factor_temporal", 4) or 4
        s_stride = getattr(self.pipe, "vae_scale_factor_spatial", 8) or 8

        patch = (1, 2, 2)
        transformer = getattr(self.pipe, "transformer", None)
        cfg = getattr(transformer, "config", None)
        p = getattr(cfg, "patch_size", None)
        if isinstance(p, (tuple, list)) and len(p) == 3:
            patch = tuple(p)

        num_latent = (total_frames - 1) // t_stride + 1
        spatial = (
            (height // (s_stride * patch[1]))
            * (width // (s_stride * patch[2]))
        )
        native_latent = (self.max_frames - 1) // t_stride + 1
        return num_latent, spatial, native_latent

    def _get_plugin_stack(self, plugin_config: Optional[Dict[str, Any]]):
        """Return the persistent plugin stack for this config.

        The same stack instance is reused across chunks so stateful
        plugins (BachVid's identity cache) keep their state between
        ``generate_continuation`` calls.  The stack is rebuilt only when
        the plugin config actually changes.
        """
        key = repr(plugin_config) if plugin_config else None
        if self._plugin_stack is None or key != self._plugin_stack_key:
            self._plugin_stack = create_plugin_stack(plugin_config)
            self._plugin_stack_key = key
        return self._plugin_stack

    @staticmethod
    def _build_mask_frames(
        n_context: int,
        n_gen: int,
        width: int,
        height: int,
    ) -> List[Image.Image]:
        """Build mask frames for VACE generation.

        Black (0) = keep/condition, White (255) = generate.

        Parameters
        ----------
        n_context : int
            Number of context frames (masked black).
        n_gen : int
            Number of generation frames (masked white).
        width, height : int
            Frame resolution.

        Returns
        -------
        list of PIL.Image.Image
            Mask frames (n_context + n_gen total).
        """
        black = Image.new("L", (width, height), 0)
        white = Image.new("L", (width, height), 255)
        return [black] * n_context + [white] * n_gen

    @torch.inference_mode()
    def generate_continuation(
        self,
        context_frames: List[Image.Image],
        prompt: str,
        num_gen_frames: int,
        width: int = 832,
        height: int = 480,
        num_inference_steps: int = 30,
        guidance_scale: float = 5.0,
        seed: int = 42,
        output_path: str = "outputs/wan22_vace_output.mp4",
        fps: int = 16,
        subsample: bool = True,
        reference_images: Optional[List[Image.Image]] = None,
        negative_prompt: Optional[str] = None,
        plugin_config: Optional[Dict[str, Any]] = None,
        chunk_idx: int = 0,
        return_frames: bool = False,
        intent_events: Optional[List[Dict[str, Any]]] = None,
    ) -> Union[str, Tuple[str, List[Image.Image]]]:
        """Generate video continuation from context frames.

        Context frames are injected as the conditioning video with a
        black mask (keep).  Post-PNR frames use a white mask (generate).

        Parameters
        ----------
        context_frames : list of PIL.Image.Image
            Pre-PNR frames (frame 0 through PNR inclusive).
        prompt : str
            Text description for video generation.
        num_gen_frames : int
            Number of post-PNR frames to generate.
        width, height : int
            Output resolution.
        num_inference_steps : int
            Number of denoising steps.
        guidance_scale : float
            Classifier-free guidance scale.
        seed : int
            Random seed for reproducibility.
        output_path : str
            Where to save the output video.
        fps : int
            Output video FPS.
        subsample : bool
            If True (default), 70/30-subsample ``context_frames`` to fit the
            frame budget.  Set False when the caller has already prepared a
            *contiguous* context window (e.g. the chunked extension loop) so
            temporal cadence is preserved — avoids the double-subsampling that
            causes motion jitter.  When False and context still exceeds the
            budget, the trailing (most recent) frames are kept intact.
        reference_images : list of PIL.Image.Image, optional
            Persistent identity/scene anchor passed to VACE's reference path
            (if the installed diffusers build supports it).  Used to keep the
            character and background consistent across chunked extensions.
        negative_prompt : str, optional
            Negative prompt forwarded to the pipeline when provided.
        plugin_config : dict, optional
            The ``generation.plugins`` config dict.  When provided, creates
            a :class:`PluginStack` that hooks into the denoising process to
            apply inference-time enhancements (TeDiO, FreeLong++, etc.).
        chunk_idx : int
            Chunk index in chunked generation (0-based).  Used by
            BachVid to switch between cache mode (chunk 0) and inject
            mode (chunk ≥ 1).
        return_frames : bool
            When True, also return the generated frames as PIL images
            (lets the chunked driver pass frames between chunks in
            memory instead of round-tripping through lossy H.264).
        intent_events : list of dict, optional
            Structured intention events for the IntentAlign plugin —
            ``{"phrase": str, "start": float, "end": float}`` with
            start/end as fractions of the generated span.  Ignored when
            the plugin is disabled.

        Returns
        -------
        str or (str, list of PIL.Image.Image)
            Path to the saved output video (generated portion only);
            with ``return_frames=True``, also the generated frames.
            The generated frame count may slightly exceed
            ``num_gen_frames`` due to frame-count validity snapping.
        """
        from diffusers.utils import export_to_video

        # --- Frame budgeting -------------------------------------------
        # Constraints:
        #   * total frames must be a valid 8k+1 count and ≤ max_frames
        #   * context length must be ≡ 1 (mod 4) so the context/generate
        #     boundary lands on a latent-frame boundary (see
        #     _align_context_mod4) — this is what makes chunk
        #     transitions seamless.
        num_gen_frames = max(4, num_gen_frames)
        max_total = self._snap_down_to_valid(self.max_frames)

        if subsample:
            # Reserve the gen budget, subsample history into the rest.
            gen_budget = min(num_gen_frames, max_total - 5)
            max_context = max(1, max_total - gen_budget)
            context_frames_sub, _ = self.subsample_context(
                context_frames, max_context,
            )
            context_frames_sub = self._align_context_mod4(
                context_frames_sub, keep_first=True,
            )
        else:
            # Caller supplied an already-budgeted contiguous window.
            # Preserve cadence; only trim from the front (oldest).
            context_frames_sub = list(context_frames)
            max_context = max(1, max_total - 8)
            if len(context_frames_sub) > max_context:
                context_frames_sub = context_frames_sub[-max_context:]
            context_frames_sub = self._align_context_mod4(
                context_frames_sub, keep_first=False,
            )

        total_frames = self._snap_to_valid(
            len(context_frames_sub) + num_gen_frames,
        )
        if total_frames > max_total:
            total_frames = max_total
        # Guarantee at least one generated latent frame.
        if len(context_frames_sub) > total_frames - 4:
            keep = (total_frames - 4 - 1) // 4 * 4 + 1
            context_frames_sub = context_frames_sub[-keep:]
        num_gen_frames = total_frames - len(context_frames_sub)

        if len(context_frames_sub) < len(context_frames):
            tail_kept = int(len(context_frames) * PRESERVE_TAIL_RATIO)
            print(
                f"  Context subsampled: {len(context_frames)} → "
                f"{len(context_frames_sub)} frames "
                f"(preserved last {min(tail_kept, len(context_frames))} intact)"
            )

        # Resize context frames
        context_resized = [
            frame.resize((width, height), Image.LANCZOS)
            for frame in context_frames_sub
        ]

        # Build conditioning video (context frames + blank generation frames)
        blank = Image.new("RGB", (width, height), (128, 128, 128))
        condition_video = context_resized + [blank] * num_gen_frames

        # Build mask video
        mask_video = self._build_mask_frames(
            len(context_resized), num_gen_frames, width, height,
        )

        print(
            f"  VACE generation: {len(context_resized)} context + "
            f"{num_gen_frames} gen = {total_frames} total frames"
        )

        generator = torch.manual_seed(seed)

        # The stack is persistent across calls (see _get_plugin_stack) so
        # stateful plugins survive chunk boundaries.
        plugin_stack = self._get_plugin_stack(plugin_config)

        # Everything from plugin setup to the pipeline call runs inside a
        # single try/finally: if setup or callback wiring fails partway,
        # teardown still removes any hooks/patches already installed.
        try:
            # --- Plugin lifecycle: setup ---
            if not plugin_stack.is_empty:
                num_latent, spatial_per_frame, native_latent = (
                    self._latent_geometry(total_frames, height, width)
                )
                # Latent frames occupied by the (mod-4 aligned) context —
                # the context/generate boundary in latent-frame units,
                # needed by IntentAlign to isolate the generated region.
                t_stride = getattr(
                    self.pipe, "vae_scale_factor_temporal", 4,
                ) or 4
                context_latent = (len(context_resized) - 1) // t_stride + 1
                logger.info(
                    "  VACE: plugins active: [%s] "
                    "(latent frames=%d, tokens/frame=%d, chunk=%d)",
                    ", ".join(plugin_stack.names),
                    num_latent, spatial_per_frame, chunk_idx,
                )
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

            call_kwargs = dict(
                prompt=prompt,
                video=condition_video,
                mask=mask_video,
                num_frames=total_frames,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
                # Wan quality depends on its standard negative prompt.
                negative_prompt=(
                    negative_prompt if negative_prompt is not None
                    else DEFAULT_NEGATIVE_PROMPT
                ),
            )
            if reference_images and self._supports_reference:
                # Resize anchor frames to model resolution before handing
                # to VACE.
                call_kwargs["reference_images"] = [
                    img.resize((width, height), Image.LANCZOS)
                    for img in reference_images
                ]
            elif reference_images and not self._supports_reference:
                print("  [VACE] reference_images requested but unsupported "
                      "by this diffusers build — ignoring identity anchor.")

            # --- Plugin lifecycle: step callback ---
            if not plugin_stack.is_empty:
                # Check if the pipeline supports callback_on_step_end
                pipe_params = inspect.signature(
                    self.pipe.__call__,
                ).parameters
                if "callback_on_step_end" in pipe_params:
                    call_kwargs["callback_on_step_end"] = (
                        plugin_stack.step_callback
                    )
                    if "callback_on_step_end_tensor_inputs" in pipe_params:
                        tensor_inputs = ["latents"]
                        # Plugins may request extra tensors (e.g.
                        # IntentAlign's bidirectional mode edits
                        # prompt_embeds).  Only request names the pipeline
                        # actually supports.
                        supported = getattr(
                            self.pipe, "_callback_tensor_inputs", ["latents"],
                        )
                        for name in plugin_stack.extra_callback_tensor_inputs():
                            if name in supported and name not in tensor_inputs:
                                tensor_inputs.append(name)
                        call_kwargs["callback_on_step_end_tensor_inputs"] = (
                            tensor_inputs
                        )
                else:
                    logger.warning(
                        "  VACE: pipeline does not support "
                        "callback_on_step_end — per-step plugin hooks "
                        "will not fire.",
                    )

            output = self.pipe(**call_kwargs)
        finally:
            # --- Plugin lifecycle: collect stats, then teardown ---
            if not plugin_stack.is_empty:
                try:
                    self.last_plugin_stats = plugin_stack.stats()
                except Exception as e:  # noqa: BLE001
                    logger.warning(
                        "  VACE: plugin stats collection failed: %s", e,
                    )
                    self.last_plugin_stats = {}
                for _name, _rec in self.last_plugin_stats.items():
                    logger.info(
                        "  VACE: plugin %s activity: %s", _name, _rec,
                    )
                plugin_stack.teardown(self.pipe)

        # Extract only generated frames.  Slice from the TAIL: when
        # reference_images are in play some diffusers builds prepend
        # reference latent frames to the output, so counting from the
        # front would mis-slice.  The generated segment is always the
        # last num_gen_frames.
        all_frames = output.frames[0]
        if len(all_frames) > num_gen_frames:
            gen_frames = all_frames[-num_gen_frames:]
        else:
            gen_frames = all_frames

        # Save
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        export_to_video(gen_frames, output_path, fps=fps)
        print(f"  Video saved to: {output_path}")

        if return_frames:
            return output_path, [self._to_pil(f) for f in gen_frames]
        return output_path

    @staticmethod
    def _to_pil(frame: Any) -> Image.Image:
        """Convert a pipeline output frame (PIL or ndarray) to PIL."""
        if isinstance(frame, Image.Image):
            return frame
        arr = np.asarray(frame)
        if arr.dtype != np.uint8:
            arr = (np.clip(arr, 0.0, 1.0) * 255).round().astype(np.uint8)
        return Image.fromarray(arr)
