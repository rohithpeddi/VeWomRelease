"""
Wan2.2-I2V-A14B — Image-to-Video (MoE DiT).

Direct GPU inference using HuggingFace Diffusers.
Generates video from an input image + text prompt.

Usage:
    from models.wan22_i2v import Wan22I2VModel

    model = Wan22I2VModel()
    output_path = model.generate(
        image="input.jpg",
        prompt="A cat wearing sunglasses on a surfboard",
    )
"""

import os
from pathlib import Path
from typing import Optional, Union

import torch
from PIL import Image

from configs import resolve_model_path, validate_model_path


class Wan22I2VModel:
    """Direct GPU inference for Wan2.2-I2V-A14B.

    Loads the WanImageToVideoPipeline onto GPU(s) with optional
    CPU offloading for memory efficiency.

    Args:
        model_id: HuggingFace model ID or local path.
            If None, resolves from the active config + configs/all_models/wan22_i2v.yaml.
        torch_dtype: Data type for model weights.
        device: Target device ("cuda", "cuda:0", etc.).
        enable_cpu_offload: If True, uses model_cpu_offload to
            reduce VRAM usage (moves modules to CPU when idle).
    """

    def __init__(
        self,
        model_id: Optional[str] = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
        enable_cpu_offload: bool = True,
    ):
        if model_id is None:
            model_id = resolve_model_path("wan22_i2v")
        validate_model_path(model_id)
        from diffusers import WanImageToVideoPipeline

        self.model_id = model_id
        self.device = device
        print(f"Loading Wan2.2-I2V-A14B pipeline: {model_id}")
        print(f"  dtype={torch_dtype}, device={device}, cpu_offload={enable_cpu_offload}")

        self.pipe = WanImageToVideoPipeline.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            local_files_only=True,
        ).to(device)

        # Reduce VRAM usage
        self.pipe.vae.enable_slicing()
        self.pipe.vae.enable_tiling()

        print(f"  Pipeline loaded on {device}.")

    @torch.inference_mode()
    def generate(
        self,
        image: Union[str, Path, Image.Image],
        prompt: str,
        num_frames: int = 81,
        height: int = 480,
        width: int = 832,
        num_inference_steps: int = 30,
        guidance_scale: float = 5.0,
        seed: int = 42,
        output_path: str = "outputs/wan22_output.mp4",
        fps: int = 16,
    ) -> str:
        """Generate video from image + text prompt.

        Args:
            image: Input image (PIL Image, file path, or URL).
            prompt: Text description for video generation.
            num_frames: Number of video frames (must be 8k+1, e.g. 81).
            height: Output video height in pixels.
            width: Output video width in pixels.
            num_inference_steps: Number of denoising steps.
            guidance_scale: Classifier-free guidance scale.
            seed: Random seed for reproducibility.
            output_path: Where to save the output video.
            fps: Frames per second for the output video.

        Returns:
            Path to the saved output video.
        """
        from diffusers.utils import export_to_video

        # Load image if path provided
        if isinstance(image, (str, Path)):
            image = Image.open(str(image)).convert("RGB")

        generator = torch.manual_seed(seed)

        print(f"Generating video: {width}x{height}, {num_frames} frames, {num_inference_steps} steps")
        output = self.pipe(
            image=image,
            prompt=prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            num_frames=num_frames,
            height=height,
            width=width,
            generator=generator,
        )

        # Save output video
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        export_to_video(output.frames[0], output_path, fps=fps)
        print(f"  Video saved to: {output_path}")

        return output_path
