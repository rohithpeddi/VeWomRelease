"""
LTX-2.3 — Audio-Video DiT (I2V mode).

Direct GPU inference using the native ltx-pipelines package.
Note: Diffusers support for LTX-2.3 is not yet available.

Prerequisites::

    cd LTX-2 && uv sync && source .venv/bin/activate

Requirements:
    - Python >= 3.12
    - CUDA > 12.7
    - PyTorch ~= 2.7

Usage::

    from models.ltx23 import LTX23Model

    model = LTX23Model()  # Reads path from the active config
    output = model.generate_video(
        prompt="A cat walking on a beach",
        width=768, height=512, num_frames=97,
    )
"""

import glob
import os
import tempfile
from pathlib import Path
from typing import Optional, Union

import torch
from PIL import Image

from configs import resolve_model_path, validate_model_path


class LTX23Model:
    """Direct GPU inference for LTX-2.3 (Image-to-Video).

    Uses the native ltx-pipelines ``TI2VidOneStagePipeline``.

    Setup:
        1. cd LTX-2 && uv sync
        2. Download checkpoints:
           hf download Lightricks/LTX-2.3 --local-dir models/LTX-2.3

    Args:
        model_dir: Path to downloaded LTX-2.3 model checkpoints.
            If None, resolves from the active config.
        gemma_root: Path to Gemma text-encoder weights.
            If None, auto-detected relative to model_dir.
        torch_dtype: Data type for model weights.
        device: Target device ("cuda", "cuda:0", etc.).
    """

    def __init__(
        self,
        model_dir: Optional[str] = None,
        gemma_root: Optional[str] = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
    ):
        if model_dir is None:
            model_dir = resolve_model_path("ltx23")
        validate_model_path(model_dir)
        self.model_dir = Path(model_dir)
        self.torch_dtype = torch_dtype
        self.device = device
        self._pipeline = None

        # Resolve checkpoint .safetensors file
        self.checkpoint_path = self._find_checkpoint(self.model_dir)

        # Resolve Gemma text-encoder root
        if gemma_root is None:
            # LTX-2's GEMMA3_CONFIG_FOR_LTX expects Gemma 3 12B
            # (hidden_size=3840, 48 layers).  Try standard 12B first;
            # QAT-q4_0-unquantized stores 4B-sized tensors and won't work.
            candidates = [
                self.model_dir.parent / "gemma-3-12b-it",
                self.model_dir.parent / "gemma-3-4b-it",
                self.model_dir / "gemma",
                # QAT variant last — incompatible tensor sizes.
                self.model_dir.parent / "gemma-3-12b-it-qat-q4_0-unquantized",
            ]
            for c in candidates:
                if c.exists():
                    gemma_root = str(c)
                    break
            if gemma_root is None:
                gemma_root = str(candidates[0])
        self.gemma_root = gemma_root

        print(f"LTX-2.3 I2V Model wrapper initialized.")
        print(f"  model_dir:       {model_dir}")
        print(f"  checkpoint_path: {self.checkpoint_path}")
        print(f"  gemma_root:      {self.gemma_root}")
        print(f"  dtype={torch_dtype}, device={device}")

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
                ltx_files = [f for f in files if "ltx" in Path(f).name.lower()]
                return ltx_files[0] if ltx_files else files[0]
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

            print("Loading LTX-2.3 I2V pipeline...")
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

    @torch.inference_mode()
    def generate_video(
        self,
        prompt: str,
        image: Optional[Union[str, Path, Image.Image]] = None,
        width: int = 768,
        height: int = 512,
        num_frames: int = 97,
        num_inference_steps: int = 30,
        seed: int = 42,
        output_path: str = "outputs/ltx23_output.mp4",
        fps: float = 24.0,
        guidance_scale: float = 3.0,
    ) -> str:
        """Generate video from text prompt (and optional image).

        Resolution constraints:
            - Width and height must be divisible by 32
            - Frame count must be 8k+1 (e.g. 9, 17, 25, ..., 97)

        Args:
            prompt: Text description for video generation.
            image: Optional input image for image-to-video mode.
            width: Output video width (divisible by 32).
            height: Output video height (divisible by 32).
            num_frames: Number of frames (must be 8k+1).
            num_inference_steps: Number of denoising steps.
            seed: Random seed for reproducibility.
            output_path: Where to save the output video.
            fps: Frames per second for the output.
            guidance_scale: Classifier-free guidance scale.

        Returns:
            Path to the saved output video.
        """
        from ltx_core.components.guiders import MultiModalGuiderParams
        from ltx_pipelines.utils.args import ImageConditioningInput
        from ltx_pipelines.utils.media_io import encode_video

        assert width % 32 == 0, f"Width must be divisible by 32, got {width}"
        assert height % 32 == 0, f"Height must be divisible by 32, got {height}"
        assert (num_frames - 1) % 8 == 0, \
            f"num_frames must be 8k+1 (e.g. 9, 17, 25, ..., 97), got {num_frames}"

        self._load_pipeline()

        # Handle image conditioning
        image_conds = []
        if image is not None:
            if isinstance(image, (str, Path)):
                image = Image.open(str(image)).convert("RGB")

            # Save to temp file for ImageConditioningInput
            tmpdir = tempfile.mkdtemp(prefix="ltx_i2v_")
            tmp_path = os.path.join(tmpdir, "input_frame.png")
            image.resize((width, height), Image.LANCZOS).save(tmp_path)
            image_conds.append(
                ImageConditioningInput(
                    path=tmp_path,
                    frame_idx=0,
                    strength=1.0,
                )
            )

        print(f"Generating video: {width}x{height}, {num_frames} frames, "
              f"{num_inference_steps} steps")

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

        video_iterator, audio = self._pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=float(fps),
            num_inference_steps=num_inference_steps,
            video_guider_params=video_guider,
            audio_guider_params=audio_guider,
            images=image_conds,
        )

        # Save output
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        encode_video(
            video=video_iterator,
            fps=float(fps),
            audio=audio,
            output_path=output_path,
            video_chunks_number=1,
        )

        # When image conditioning is used, frame 0 of the model output
        # is a conditioned copy of the input PNR frame.  The caller
        # prepends original pre-PNR frames (including PNR) afterward,
        # so strip frame 0 here to avoid a duplicate PNR frame.
        if image_conds:
            import imageio
            reader = imageio.get_reader(output_path)
            all_out_frames = [f for f in reader]
            reader.close()

            if len(all_out_frames) > 1:
                writer = imageio.get_writer(output_path, fps=float(fps))
                for frame in all_out_frames[1:]:
                    writer.append_data(frame)
                writer.close()
                print(f"  Stripped conditioned frame 0 "
                      f"({len(all_out_frames)} → {len(all_out_frames) - 1} frames)")

        # Clean up temp files
        if image_conds:
            import shutil
            shutil.rmtree(os.path.dirname(image_conds[0].path), ignore_errors=True)

        print(f"  Video saved to: {output_path}")
        return output_path

    @torch.inference_mode()
    def generate_audio_video(
        self,
        prompt: str,
        image: Optional[Union[str, Path, Image.Image]] = None,
        width: int = 768,
        height: int = 512,
        num_frames: int = 97,
        num_inference_steps: int = 30,
        seed: int = 42,
        output_path: str = "outputs/ltx23_av_output.mp4",
    ) -> str:
        """Generate joint audio-video from text prompt.

        Same interface as generate_video but produces synchronized
        audio and video output.

        Args:
            prompt: Text description for audio-video generation.
            image: Optional input image.
            width: Output video width (divisible by 32).
            height: Output video height (divisible by 32).
            num_frames: Number of frames (must be 8k+1).
            num_inference_steps: Number of denoising steps.
            seed: Random seed for reproducibility.
            output_path: Where to save the output video with audio.

        Returns:
            Path to the saved output video (with audio track).
        """
        # LTX-2.3 generates audio and video jointly within a single
        # forward pass — this delegates to generate_video.
        print("Note: Audio-video joint generation via LTX-2.3 native pipeline.")
        return self.generate_video(
            prompt=prompt,
            image=image,
            width=width,
            height=height,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            seed=seed,
            output_path=output_path,
        )
