"""
FLUX.2-dev — Image Generation/Editing (Rectified Flow Transformer).

Direct GPU inference using HuggingFace Diffusers.
Supports text-to-image generation and multi-reference editing.

IMPORTANT: This is a gated model. You must:
    1. Accept the license at https://huggingface.co/black-forest-labs/FLUX.2-dev
    2. Set HF_TOKEN environment variable

Usage:
    from models.flux2 import Flux2Model

    model = Flux2Model()
    image = model.generate("A futuristic city at sunset, cinematic lighting")
    image.save("output.png")
"""

import os
from typing import Optional

import torch
from PIL import Image

from configs import resolve_model_path, validate_model_path


class Flux2Model:
    """Direct GPU inference for FLUX.2-dev.

    Loads the Flux2Pipeline onto GPU(s). Supports full-precision and
    4-bit quantized variants for different VRAM budgets.

    Args:
        model_id: HuggingFace model ID or local path.
            If None, resolves from the active config + configs/all_models/flux2.yaml.
        torch_dtype: Data type for model weights.
        device: Target device ("cuda", "cuda:0", etc.).
        use_4bit: If True, loads the 4-bit quantized variant
            (diffusers/FLUX.2-dev-bnb-4bit) for consumer GPUs.
        enable_cpu_offload: If True, uses model_cpu_offload.
    """

    def __init__(
        self,
        model_id: Optional[str] = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
        use_4bit: bool = False,
        enable_cpu_offload: bool = True,
    ):
        if model_id is None:
            model_id = resolve_model_path("flux2")
        validate_model_path(model_id)
        from diffusers import Flux2Pipeline

        # Check for HF token
        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token and "black-forest-labs" in model_id:
            print("WARNING: HF_TOKEN not set. FLUX.2-dev is a gated model.")
            print("  1. Accept license: https://huggingface.co/black-forest-labs/FLUX.2-dev")
            print("  2. export HF_TOKEN=<your_hf_token>")

        if use_4bit:
            model_id = "diffusers/FLUX.2-dev-bnb-4bit"
            print(f"Loading FLUX.2-dev (4-bit quantized): {model_id}")
        else:
            print(f"Loading FLUX.2-dev: {model_id}")

        self.model_id = model_id
        self.device = device
        print(f"  dtype={torch_dtype}, device={device}")

        load_kwargs = {"torch_dtype": torch_dtype}
        if hf_token:
            load_kwargs["token"] = hf_token

        load_kwargs["local_files_only"] = True
        self.pipe = Flux2Pipeline.from_pretrained(model_id, **load_kwargs)

        self.pipe.enable_model_cpu_offload()
        print("  Pipeline loaded.")

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = 50,
        guidance_scale: float = 4.0,
        seed: int = 42,
        num_images: int = 1,
    ) -> Image.Image:
        """Generate image from text prompt.

        Args:
            prompt: Text description of the desired image.
            width: Output image width in pixels.
            height: Output image height in pixels.
            num_inference_steps: Number of denoising steps.
                28 steps is a good speed-quality tradeoff.
            guidance_scale: Classifier-free guidance scale.
            seed: Random seed for reproducibility.
            num_images: Number of images to generate.

        Returns:
            Generated PIL Image (first image if num_images > 1).
        """
        generator = torch.manual_seed(seed)

        print(f"Generating image: {width}x{height}, {num_inference_steps} steps")
        output = self.pipe(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            num_images_per_prompt=num_images,
            generator=generator,
        )

        image = output.images[0]
        print("  Image generated.")

        return image
