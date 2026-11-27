"""
LTX-2.3 V2V — Video-to-Video Continuation Model.

Extends the base LTX-2.3 model with multi-frame conditioning for video
continuation.  All pre-PNR context frames are saved as temporary images
and passed as ``ImageConditioningInput`` entries at their corresponding
temporal positions, giving the model full visual context before
generating the post-PNR continuation.

Prerequisites:
    The ``ltx-pipelines`` package must be importable.  Install via::

        cd LTX-2 && uv sync && source .venv/bin/activate

    The model checkpoint (``.safetensors``) and Gemma text-encoder weights
    must exist under the paths configured in ``generation.yaml``.

Usage::

    from models.ltx23_v2v import LTX23V2VModel

    model = LTX23V2VModel()
    output = model.generate_continuation(
        context_frames=[pil_img_0, ..., pil_img_pnr],
        prompt="A person continues cooking",
        num_gen_frames=49,
        width=768, height=512,
    )
"""

import glob
import os
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from PIL import Image

from configs import resolve_model_path, validate_model_path

# Default ratio of trailing context frames to preserve intact.
PRESERVE_TAIL_RATIO = 0.3


class LTX23V2VModel:
    """Video-to-Video continuation model using LTX-2.3 multi-frame conditioning.

    Each pre-PNR context frame is registered as an ``ImageConditioningInput``
    at its target frame index.  The model generates new frames while
    respecting the anchored context.

    When the total frame count (context + generation) exceeds the model's
    maximum, context frames are subsampled.  The last 30% of context
    frames (recent action) are preserved intact; the first 70% (early
    history) are uniformly subsampled.

    Args:
        model_dir: Path to downloaded LTX-2.3 model directory.
            If None, resolves from the active config.
        gemma_root: Path to Gemma text-encoder weights.
            If None, uses ``{model_dir}/../gemma-3-4b-it``.
        torch_dtype: Data type for model weights.
        device: Target device ("cuda", "cuda:0", etc.).
        max_frames: Maximum frames per generation call (default 97).
    """

    # LTX 2.3 requires num_frames = 8k + 1
    MAX_FRAMES = 97

    def __init__(
        self,
        model_dir: Optional[str] = None,
        gemma_root: Optional[str] = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
        max_frames: int = 97,
    ):
        if model_dir is None:
            model_dir = resolve_model_path("ltx23")
        validate_model_path(model_dir)
        self.model_dir = Path(model_dir)
        self.torch_dtype = torch_dtype
        self.device = device
        self.max_frames = max_frames
        self._pipeline = None

        # Resolve checkpoint .safetensors file
        self.checkpoint_path = self._find_checkpoint(self.model_dir)

        # Resolve Gemma text-encoder root
        if gemma_root is None:
            # Try common locations relative to model_dir.
            # LTX-2's GEMMA3_CONFIG_FOR_LTX expects Gemma 3 12B
            # (hidden_size=3840, 48 layers).  The QAT-q4_0-unquantized
            # variant stores 4B-sized tensors (hidden_size=2560) despite
            # being labelled "12b", so we must try the standard 12B
            # weights first to avoid state_dict size mismatches.
            candidates = [
                self.model_dir.parent / "gemma-3-12b-it",
                self.model_dir.parent / "gemma-3-4b-it",
                self.model_dir / "gemma",
                # QAT variant last — its tensors are 4B-sized and
                # incompatible with GEMMA3_CONFIG_FOR_LTX.
                self.model_dir.parent / "gemma-3-12b-it-qat-q4_0-unquantized",
            ]
            for c in candidates:
                if c.exists():
                    gemma_root = str(c)
                    break
            if gemma_root is None:
                gemma_root = str(candidates[0])  # fallback
        self.gemma_root = gemma_root

        print(f"LTX-2.3 V2V Model wrapper initialized.")
        print(f"  model_dir:       {model_dir}")
        print(f"  checkpoint_path: {self.checkpoint_path}")
        print(f"  gemma_root:      {self.gemma_root}")
        print(f"  dtype={torch_dtype}, device={device}")
        print(f"  max_frames={max_frames}")

        self._check_prerequisites()

    @staticmethod
    def _find_checkpoint(model_dir: Path) -> str:
        """Find the .safetensors checkpoint file in the model directory."""
        patterns = [
            str(model_dir / "*.safetensors"),
            str(model_dir / "**/*.safetensors"),
        ]
        for pattern in patterns:
            files = glob.glob(pattern, recursive=True)
            if files:
                # Prefer files with "ltx" in the name
                ltx_files = [f for f in files if "ltx" in Path(f).name.lower()]
                return ltx_files[0] if ltx_files else files[0]
        # Fallback — assume model_dir itself is the checkpoint path
        return str(model_dir)

    def _check_prerequisites(self):
        """Check that the LTX-2 codebase is available."""
        try:
            import ltx_pipelines  # noqa: F401
            print("  ltx-pipelines package found.")
        except ImportError:
            print("  WARNING: ltx-pipelines not found.")
            print("  Setup: cd LTX-2 && uv sync && source .venv/bin/activate")

    def _load_pipeline(self):
        """Lazy-load the pipeline on first use."""
        if self._pipeline is not None:
            return

        try:
            from ltx_pipelines import TI2VidOneStagePipeline

            print("Loading LTX-2.3 V2V pipeline...")
            self._pipeline = TI2VidOneStagePipeline(
                checkpoint_path=self.checkpoint_path,
                gemma_root=self.gemma_root,
                loras=[],
                device=torch.device(self.device),
            )
            print("  Pipeline loaded.")
        except ImportError as e:
            raise RuntimeError(
                "ltx-pipelines not installed. Ensure the LTX-2 venv is active:\n"
                "  cd LTX-2 && uv sync && source .venv/bin/activate\n"
                f"Original error: {e}"
            )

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

        # Deduplicate and sort
        indices = sorted(set(indices))
        return [frames[i] for i in indices], indices

    @staticmethod
    def _snap_to_valid(n: int, minimum: int = 9) -> int:
        """Snap frame count DOWN to nearest valid 8k+1 value."""
        if n < minimum:
            return minimum
        k = (n - 1) // 8
        result = k * 8 + 1
        return max(result, minimum)

    @staticmethod
    def _snap_up(n: int, minimum: int = 9) -> int:
        """Snap frame count UP to nearest valid 8k+1 value."""
        if n < minimum:
            return minimum
        remainder = (n - 1) % 8
        if remainder == 0:
            return n  # already valid
        return n + (8 - remainder)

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
        output_path: str = "outputs/ltx23_v2v_output.mp4",
        fps: int = 24,
        guidance_scale: float = 3.0,
        conditioning_strength: float = 1.0,
        conditioning_strengths: Optional[List[float]] = None,
    ) -> str:
        """Generate video continuation conditioned on context frames.

        All context frames are saved as temporary images and registered
        as ``ImageConditioningInput`` entries at their corresponding
        temporal positions.  The model generates ``num_gen_frames`` of
        continuation after the last context frame.

        If the total frame count exceeds the model limit, context frames
        are subsampled (preserving the last ~2s of action).

        Parameters
        ----------
        context_frames : list of PIL.Image.Image
            Pre-PNR frames (frame 0 through PNR inclusive).
        prompt : str
            Text description for video generation.
        num_gen_frames : int
            Number of post-PNR frames to generate.
        width, height : int
            Output resolution (must be divisible by 32).
        num_inference_steps : int
            Number of denoising steps.
        seed : int
            Random seed for reproducibility.
        output_path : str
            Where to save the output video.
        fps : int
            Frames per second for the output video.
        guidance_scale : float
            Classifier-free guidance scale.
        conditioning_strength : float
            Default strength of image conditioning (1.0 = exact
            preservation).  Used for all frames when
            ``conditioning_strengths`` is not provided.
        conditioning_strengths : list of float, optional
            Per-frame conditioning strengths.  When provided, must
            have the same length as the (subsampled) context frames.
            Overrides ``conditioning_strength`` for each frame.

        Returns
        -------
        str
            Path to the saved output video (generated portion only).
        """
        from ltx_core.components.guiders import MultiModalGuiderParams
        from ltx_pipelines.utils.args import ImageConditioningInput
        from ltx_pipelines.utils.media_io import encode_video

        assert width % 32 == 0, f"Width must be divisible by 32, got {width}"
        assert height % 32 == 0, f"Height must be divisible by 32, got {height}"

        self._load_pipeline()

        # Compute context budget — do NOT pre-snap num_gen_frames;
        # we snap the total only once (upward) at the end to avoid
        # compounding rounding losses.
        max_context = self.max_frames - num_gen_frames
        if max_context < 1:
            # Generation alone exceeds limit — cap generation
            num_gen_frames = self.max_frames - 1
            max_context = 1

        context_frames_sub, context_indices = self.subsample_context(
            context_frames, max_context,
        )

        # Snap total UP to nearest valid 8k+1, capped at model max
        total_frames = len(context_frames_sub) + num_gen_frames
        total_frames = min(self._snap_up(total_frames), self.max_frames)

        if len(context_frames_sub) < len(context_frames):
            tail_kept = int(len(context_frames) * PRESERVE_TAIL_RATIO)
            print(
                f"  Context subsampled: {len(context_frames)} → "
                f"{len(context_frames_sub)} frames "
                f"(preserved last {min(tail_kept, len(context_frames))} intact)"
            )

        print(
            f"  V2V generation: {len(context_frames_sub)} context + "
            f"{num_gen_frames} gen = {total_frames} total frames"
        )

        # Save context frames as temporary images for ImageConditioningInput
        tmpdir = tempfile.mkdtemp(prefix="ltx_v2v_ctx_")
        image_conds = []
        for frame_pos, frame in enumerate(context_frames_sub):
            # Resize to model resolution
            resized = frame.resize((width, height), Image.LANCZOS)
            tmp_path = os.path.join(tmpdir, f"ctx_{frame_pos:04d}.png")
            resized.save(tmp_path)
            # Per-frame strength if provided, else uniform default
            strength = (
                conditioning_strengths[frame_pos]
                if conditioning_strengths is not None
                   and frame_pos < len(conditioning_strengths)
                else conditioning_strength
            )
            image_conds.append(
                ImageConditioningInput(
                    path=tmp_path,
                    frame_idx=frame_pos,
                    strength=strength,
                )
            )

        print(f"  Registered {len(image_conds)} conditioning frames")

        # Build guider params
        video_guider = MultiModalGuiderParams(
            cfg_scale=guidance_scale,
            stg_scale=0.0,
            rescale_scale=0.7,
            modality_scale=3.0,
            skip_step=0,
            stg_blocks=[],
        )
        audio_guider = MultiModalGuiderParams(
            cfg_scale=7.0,
            stg_scale=0.0,
            rescale_scale=0.7,
            modality_scale=3.0,
            skip_step=0,
            stg_blocks=[],
        )

        from configs.prompts import get_negative_prompt
        negative_prompt = get_negative_prompt()

        # Generate
        video_iterator, audio = self._pipeline(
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

        # Save full output (context + generated frames)
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        encode_video(
            video=video_iterator,
            fps=float(fps),
            audio=audio,
            output_path=output_path,
            video_chunks_number=1,
        )

        # Strip conditioned context frames — keep only generated portion.
        # The model outputs total_frames (context + gen); the original
        # pre-PNR frames will be prepended by the caller, so we must
        # discard the conditioned copies to avoid duplication.
        import imageio
        n_context = len(context_frames_sub)
        reader = imageio.get_reader(output_path)
        all_out_frames = [f for f in reader]
        reader.close()

        gen_only = all_out_frames[n_context:]
        if gen_only:
            writer = imageio.get_writer(output_path, fps=float(fps))
            for frame in gen_only:
                writer.append_data(frame)
            writer.close()
            print(f"  Stripped {n_context} context frames from output "
                  f"({len(all_out_frames)} → {len(gen_only)} frames)")

        # Clean up temp files
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)

        print(f"  Video saved to: {output_path}")
        return output_path
