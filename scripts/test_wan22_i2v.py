"""
Test Wan2.2-I2V-A14B with Distill-Loras via standalone Diffusers pipeline.

This script demonstrates direct inference (not via vLLM-Omni server)
using the Diffusers library with the Wan2.2 model.

All parameters are read from the config YAML file
(``scripts.test_wan22_i2v`` section).

Prerequisites:
    conda activate lightx2v (or vllm-omni-serve)
    pip install diffusers torch transformers accelerate

Usage::

    # Use auto-detected config
    python scripts/test_wan22_i2v.py

    # Use explicit config
    python scripts/test_wan22_i2v.py configs/generation/generation_pragya.yaml
"""

import os
import sys

import torch
from PIL import Image

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs import load_base_config, set_config_path, resolve_model_path, validate_model_path


def test_wan22_i2v_diffusers(image_path: str, prompt: str, model_path: str = None, output_path: str = "outputs/wan22_output.mp4"):
    """Run Wan2.2-I2V-A14B inference via Diffusers."""
    from diffusers import WanImageToVideoPipeline

    if model_path is None:
        model_path = resolve_model_path("wan22_i2v")
    validate_model_path(model_path)

    print(f"Loading Wan2.2-I2V-A14B pipeline from: {model_path}")
    pipe = WanImageToVideoPipeline.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )

    # Enable memory optimizations
    pipe.enable_model_cpu_offload()

    print(f"Loading input image: {image_path}")
    image = Image.open(image_path).convert("RGB")

    print(f"Generating video with prompt: {prompt}")
    output = pipe(
        image=image,
        prompt=prompt,
        num_inference_steps=30,
        guidance_scale=5.0,
        num_frames=81,          # Must be 8k+1
        height=480,
        width=832,
        generator=torch.manual_seed(42),
    )

    # Save output video
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    from diffusers.utils import export_to_video
    export_to_video(output.frames[0], output_path, fps=16)
    print(f"Video saved to: {output_path}")


def test_wan22_native(ckpt_dir: str, image_path: str, prompt: str):
    """Run Wan2.2 via native codebase (requires cloned Wan2.2 repo)."""
    print("=" * 60)
    print("Native Wan2.2 Inference")
    print("=" * 60)
    print()
    print("To run via the native codebase:")
    print(f"  git clone https://github.com/Wan-Video/Wan2.2.git")
    print(f"  cd Wan2.2")
    print(f"  pip install -r requirements.txt")
    print()
    print("Single GPU:")
    print(f"  python generate.py --task i2v-A14B --size 1280*720 \\")
    print(f"      --ckpt_dir {ckpt_dir} \\")
    print(f"      --offload_model True --convert_model_dtype \\")
    print(f"      --image {image_path} \\")
    print(f"      --prompt \"{prompt}\"")
    print()
    print("Multi-GPU (8x):")
    print(f"  torchrun --nproc_per_node=8 generate.py --task i2v-A14B \\")
    print(f"      --size 1280*720 --ckpt_dir {ckpt_dir} \\")
    print(f"      --dit_fsdp --t5_fsdp --ulysses_size 8 \\")
    print(f"      --image {image_path} \\")
    print(f"      --prompt \"{prompt}\"")


if __name__ == "__main__":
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

    cfg = load_base_config()
    scripts_cfg = cfg.get("scripts", {})
    test_cfg = scripts_cfg.get("test_wan22_i2v", {})

    # Read parameters from config
    image_path = test_cfg.get("image", "examples/i2v_input.jpg")
    prompt = test_cfg.get("prompt",
        "A white cat wearing sunglasses sits on a surfboard, "
        "beach scenery in background, cinematic style.")
    output_path = test_cfg.get("output", "outputs/wan22_output.mp4")
    method = test_cfg.get("method", "diffusers")
    ckpt_dir = test_cfg.get("ckpt_dir", None)

    if method == "diffusers":
        test_wan22_i2v_diffusers(image_path, prompt, output_path=output_path)
    else:
        ckpt_dir = ckpt_dir or resolve_model_path("wan22_i2v")
        test_wan22_native(ckpt_dir, image_path, prompt)
