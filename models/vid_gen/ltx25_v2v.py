"""
LTX-2.5 — Video-to-Video continuation wrapper (plugin-capable).

Generation is written against the VERIFIED 2.5 contract (upstream
commit fd4ded7f, 2026-08-14): the pipeline returns
``(video_iterator, audio, tiling_config)``; conditioning frames are
stripped by slicing the iterator BEFORE the single encode (no second
lossy re-encode, no audio-container corruption); the synchronized
audio is explicitly discarded (visual-only experiments — recorded in
the run fingerprint); temp conditioning dirs are cleaned in
``finally``; the MP4 is written to a temporary name and atomically
renamed ONLY after the plugin-effectiveness gate passes, so a failed
gate never leaves a mislabeled file for ``skip_existing`` to accept.

Context-budget helpers (subsample_context, snapping) are inherited
from :class:`LTX23V2VModel`; loading and the generation body are
2.5-specific.

Plugin support attaches via the LtxPluginStack's transformer-context
wrapping (the 2.5 stage builds its transformer inside a context
manager per call — see ltx_plugins/stack.py). Only bachvid is
portable; requesting anything else hard-fails before generation.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image

from configs import resolve_model_path
from models.vid_gen.ltx23_v2v import LTX23V2VModel, PRESERVE_TAIL_RATIO
from models.vid_gen.ltx25 import (
    build_guiders,
    build_ltx25_pipeline,
    encode_video_25,
    load_ltx25_yaml,
    resolve_ltx25_components,
    strip_leading_frames,
    take_frames,
    tee_frames_to_pil,
    unpack_pipeline_result,
    write_run_fingerprint,
)
from models.vid_gen.plugins import create_plugin_stack

logger = logging.getLogger(__name__)

# Sentinel for "no plugin stack built yet" (None is a valid config).
_UNSET = object()


class LTX25V2VModel(LTX23V2VModel):
    """Video continuation via LTX-2.5 (triple-return contract)."""

    MAX_FRAMES = 121  # 8*15+1 — VERIFY at the 1-segment checkpoint

    def __init__(
        self,
        model_dir: Optional[str] = None,
        gemma_root: Optional[str] = None,   # unused: encoder is bundled
        device: str = "cuda",
        max_frames: int = 121,
    ):
        # No super().__init__ — the 2.3 init globs checkpoints and
        # searches gemma candidates; dtype is bf16 upstream (no knob).
        components = resolve_ltx25_components(model_dir)
        self.model_dir = Path(model_dir or resolve_model_path("ltx25"))
        self.components = components
        self.device = device
        self.max_frames = max_frames
        self._pipeline = None
        self.checkpoint_path = components["transformer_path"]
        self.gemma_root = components["text_encoder_path"]

        # Plugin stack persists across generate_continuation calls so
        # stateful plugins (BachVid identity cache) survive chunk
        # boundaries. Rebuilt only when the plugin config changes.
        self._plugin_stack = None
        self._plugin_stack_key: Any = _UNSET

        print("LTX-2.5 V2V Model wrapper initialized.")
        for k, v in components.items():
            print(f"  {k}: {v}")
        print(f"  device={device}, max_frames={max_frames} "
              f"(dtype: bf16, hardcoded upstream)")

        self._check_prerequisites()

    def _load_pipeline(self):
        if self._pipeline is not None:
            return
        print("Loading LTX-2.5 V2V pipeline (split component pack)...")
        self._pipeline = build_ltx25_pipeline(self.components, self.device)
        print("  Pipeline loaded.")

    # ------------------------------------------------------------------
    # Plugin lifecycle
    # ------------------------------------------------------------------

    def _get_plugin_stack(self, plugin_config: Optional[Dict[str, Any]]):
        key = repr(plugin_config) if plugin_config else None
        if self._plugin_stack is None or key != self._plugin_stack_key:
            self._plugin_stack = create_plugin_stack(
                plugin_config, arch="ltx25",
            )
            self._plugin_stack_key = key
        return self._plugin_stack

    # ------------------------------------------------------------------
    # Generation (2.5 contract)
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def generate_continuation(
        self,
        context_frames: List[Image.Image],
        prompt: str,
        num_gen_frames: int,
        width: int = 768,
        height: int = 512,
        num_inference_steps: int = 30,
        seed: int = 42,
        output_path: str = "outputs/ltx25_v2v_output.mp4",
        fps: int = 24,
        guidance_scale: float = 3.0,
        conditioning_strength: float = 1.0,
        conditioning_strengths: Optional[List[float]] = None,
        negative_prompt: Optional[str] = None,
        reference_images: Optional[List[Image.Image]] = None,
        plugin_config: Optional[Dict[str, Any]] = None,
        chunk_idx: int = 0,
        return_frames: bool = False,
        encode_output: bool = True,
        intent_events: Optional[List[Dict[str, Any]]] = None,
    ):
        from ltx_pipelines.utils.args import ImageConditioningInput

        if reference_images:
            # LTX has no persistent-identity/reference path — say so
            # instead of silently ignoring the runner's anchor.
            print("  [LTX-2.5] reference_images requested but "
                  "unsupported — ignoring identity anchor.")

        # Fail-closed input validation (ValueError, never assert —
        # asserts vanish under `python -O`).
        if not context_frames:
            raise ValueError("ltx25: context_frames is empty — V2V "
                             "continuation needs at least one frame")
        if num_gen_frames <= 0:
            raise ValueError(
                f"ltx25: num_gen_frames must be positive, "
                f"got {num_gen_frames}")
        if width % 32 or height % 32:
            raise ValueError(
                f"ltx25: dims must be divisible by 32, "
                f"got {width}x{height}")
        if not encode_output and not return_frames:
            raise ValueError(
                "ltx25: encode_output=False requires return_frames="
                "True — otherwise the generation would be discarded")

        plugin_stack = self._get_plugin_stack(plugin_config)
        skipped = getattr(plugin_stack, "skipped_names", [])
        if skipped:
            raise RuntimeError(
                f"LTX-2.5: requested plugins {skipped} have no ltx25 "
                f"port — this variant cannot run as labeled. "
                f"ltx25-portable plugins: bachvid."
            )

        self._load_pipeline()

        # --- Frame budgeting (inherited helpers) ----------------------
        max_context = self.max_frames - num_gen_frames
        if max_context < 1:
            # The runner chunks oversized requests BEFORE calling the
            # wrapper — reaching here means a direct caller asked for
            # more than one call can produce. The 2.3-era behavior
            # silently truncated; refuse instead (a quietly shorter
            # continuation would corrupt future-only evaluation).
            raise ValueError(
                f"ltx25: num_gen_frames={num_gen_frames} + >=1 context "
                f"frame exceeds the {self.max_frames}-frame single-call "
                f"limit — use the chunked runner "
                f"(run_generation_v2v._generate_v2v_chunked) for "
                f"longer continuations")
        context_frames_sub, _ = self.subsample_context(
            context_frames, max_context,
        )
        total_frames = min(
            self._snap_up(len(context_frames_sub) + num_gen_frames),
            self.max_frames,
        )
        if len(context_frames_sub) < len(context_frames):
            tail_kept = int(len(context_frames) * PRESERVE_TAIL_RATIO)
            print(f"  Context subsampled: {len(context_frames)} → "
                  f"{len(context_frames_sub)} frames (preserved last "
                  f"{min(tail_kept, len(context_frames))} intact)")
        n_context = len(context_frames_sub)
        print(f"  LTX-2.5 V2V: {n_context} context + {num_gen_frames} "
              f"gen = {total_frames} total (audio discarded — "
              f"visual-only)")

        if not plugin_stack.is_empty:
            logger.info("  LTX-2.5: plugins active: [%s] (chunk=%d)",
                        ", ".join(plugin_stack.names), chunk_idx)
            plugin_stack.setup(
                self._pipeline,
                num_frames=total_frames,
                chunk_idx=chunk_idx,
                num_inference_steps=num_inference_steps,
                prompt=prompt,
                intent_events=intent_events,
            )

        tmpdir = tempfile.mkdtemp(prefix="ltx25_v2v_ctx_")
        # Unique temp name — concurrent processes sharing an output dir
        # must never collide on a fixed ".tmp" suffix.
        tmp_out = f"{output_path}.tmp.{os.getpid()}.mp4"
        try:
            # Per-frame strength policy (configs/all_models/ltx25.yaml
            # inference.conditioning_strength_policy): "uniform"
            # (default — the scientific baseline) or "ramp" (older
            # frames weaker, last frame 1.0 — an explicit experimental
            # arm). Caller-provided conditioning_strengths always win.
            if conditioning_strengths is not None:
                if len(conditioning_strengths) != n_context:
                    raise ValueError(
                        f"ltx25: conditioning_strengths has "
                        f"{len(conditioning_strengths)} entries but "
                        f"{n_context} context frames are conditioned "
                        f"(after subsampling from "
                        f"{len(context_frames)}) — refusing a silent "
                        f"partial application")
                bad = [s for s in conditioning_strengths
                       if not (isinstance(s, (int, float))
                               and s == s and 0.0 < float(s) <= 1.0)]
                if bad:
                    raise ValueError(
                        f"ltx25: conditioning strengths must be finite "
                        f"and in (0, 1], got {bad}")
            else:
                pol = (load_ltx25_yaml().get("inference", {}) or {}) \
                    .get("conditioning_strength_policy", {}) or {}
                policy = str(pol.get("policy", "uniform"))
                if policy not in ("uniform", "ramp"):
                    raise ValueError(
                        f"ltx25: unknown conditioning_strength_policy "
                        f"{policy!r} (expected 'uniform' or 'ramp')")
                lo = float(pol.get("min_strength", 0.4))
                if not 0.0 < lo <= 1.0:
                    raise ValueError(
                        f"ltx25: min_strength must be in (0, 1], "
                        f"got {lo}")
                if policy == "ramp" and n_context > 1:
                    conditioning_strengths = [
                        lo + (1.0 - lo) * i / (n_context - 1)
                        for i in range(n_context)
                    ]
                    print(f"  Conditioning ramp: {lo:.2f} → 1.00 over "
                          f"{n_context} frames")

            image_conds = []
            applied_strengths = []
            for frame_pos, frame in enumerate(context_frames_sub):
                resized = frame.resize((width, height), Image.LANCZOS)
                tmp_path = os.path.join(tmpdir, f"ctx_{frame_pos:04d}.png")
                resized.save(tmp_path)
                strength = (
                    conditioning_strengths[frame_pos]
                    if conditioning_strengths is not None
                    and frame_pos < len(conditioning_strengths)
                    else conditioning_strength
                )
                applied_strengths.append(round(float(strength), 4))
                image_conds.append(ImageConditioningInput(
                    path=tmp_path, frame_idx=frame_pos,
                    strength=strength))
            print(f"  Registered {len(image_conds)} conditioning frames")

            video_guider, audio_guider = build_guiders(guidance_scale)
            # Caller-provided negative prompt (anticipation arms) wins;
            # the repo default is the fallback.
            if negative_prompt is None:
                from configs.prompts import get_negative_prompt
                negative_prompt = get_negative_prompt()

            result = self._pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                seed=seed,
                height=height,
                width=width,
                num_frames=total_frames,
                frame_rate=float(fps),
                num_inference_steps=num_inference_steps,
                video_guider_params=video_guider,
                audio_guider_params=audio_guider,
                images=image_conds,
            )
            video_iter, _audio, tiling = unpack_pipeline_result(result)

            # Strip the conditioned context AND cap to exactly
            # num_gen_frames BEFORE the single encode — the runner
            # never has to trim by decode-and-rewrite.
            video_iter = take_frames(
                strip_leading_frames(video_iter, n_context),
                num_gen_frames,
            )
            # Lossless in-memory handoff: the SAME decoded frames feed
            # the encoder and the caller (never H.264 round-tripped).
            raw_frames: List[Image.Image] = []
            if return_frames:
                video_iter = tee_frames_to_pil(video_iter, raw_frames)

            os.makedirs(os.path.dirname(output_path) or ".",
                        exist_ok=True)
            if encode_output:
                encode_video_25(video_iter, fps, tmp_out, tiling,
                                num_frames=total_frames)
            else:
                # Raw handoff (driver capability raw_handoff_no_encode):
                # drain the pipeline through the tee WITHOUT the
                # intermediate H.264 encode — these frames only feed
                # the rolling context and the driver's single final
                # encode, so a chunk mp4 would be written and deleted
                # unwatched.
                for _ in video_iter:
                    pass
        except Exception:
            # Pipeline/encode failure: never leave a partial temp mp4
            # behind (it consumes storage and confuses retries).
            try:
                os.remove(tmp_out)
            except OSError:
                pass
            raise
        finally:
            if not plugin_stack.is_empty:
                plugin_stack.teardown(self._pipeline)
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)

        # --- Fail-closed effectiveness gate BEFORE finalizing ---------
        # A failed gate leaves NO output file (the .tmp is removed), so
        # skip_existing can never accept a mislabeled result.
        report = None
        if not plugin_stack.is_empty:
            assert_fn = getattr(plugin_stack, "assert_effective", None)
            if callable(assert_fn):
                try:
                    report = assert_fn()
                except Exception:
                    if os.path.exists(tmp_out):
                        os.remove(tmp_out)
                    raise
                logger.info("  LTX-2.5 plugin effectiveness: %s", report)

        if encode_output:
            try:
                os.replace(tmp_out, output_path)
            except OSError:
                # Failed rename must not strand the temp either.
                try:
                    os.remove(tmp_out)
                except OSError:
                    pass
                raise
        write_run_fingerprint(output_path, dict(
            model="ltx25", mode="v2v", prompt=prompt,
            negative_prompt=negative_prompt, seed=seed,
            width=width, height=height, total_frames=total_frames,
            n_context=n_context, num_gen_frames=num_gen_frames,
            raw_frames_returned=len(raw_frames) if return_frames
            else None,
            context_frame_indices=list(range(n_context)),
            conditioning_strengths=applied_strengths,
            fps=fps, steps=num_inference_steps,
            guidance=guidance_scale, chunk_idx=chunk_idx,
            encoded=encode_output,
            plugins=list(getattr(plugin_stack, "names", [])),
            plugin_effectiveness=report, audio="discarded",
        ))
        if encode_output:
            print(f"  Stripped {n_context} context frames pre-encode; "
                  f"video saved to: {output_path}")
        else:
            print(f"  Stripped {n_context} context frames; raw handoff "
                  f"of {len(raw_frames)} frames (no chunk encode)")
        if return_frames:
            if len(raw_frames) != num_gen_frames:
                raise RuntimeError(
                    f"ltx25: in-memory handoff yielded "
                    f"{len(raw_frames)} frames, expected "
                    f"{num_gen_frames} — tee/pipeline mismatch; "
                    f"refusing a corrupt rolling context."
                )
            return output_path, raw_frames
        return output_path
