"""
Run Diffusion Models — Direct GPU Inference Demo.

Demonstrates image generation with CogView4-6B, FLUX.2-dev,
and image editing with Qwen-Image-Edit-2511.

All parameters are read from the config YAML file
(``scripts.diffusion_models`` section).

Usage::

    # Use auto-detected config
    python scripts/run_diffusion_models.py

    # Use explicit config
    python scripts/run_diffusion_models.py configs/generation/generation_pragya.yaml
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs import load_base_config, set_config_path

OUTPUT_DIR = "outputs"


def run_cogview4(prompt: str, seed: int = 42):
    """Demonstrate CogView4-6B text-to-image generation."""
    from models.vid_gen.cogview4 import CogView4Model

    print("\n" + "=" * 60)
    print("CogView4-6B — Text-to-Image")
    print("=" * 60)
    print(f"Prompt: {prompt}")

    model = CogView4Model()
    image = model.generate(
        prompt=prompt,
        width=1024,
        height=1024,
        num_inference_steps=50,
        guidance_scale=3.5,
        seed=seed,
    )

    out_path = os.path.join(OUTPUT_DIR, "cogview4_output.png")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    image.save(out_path)
    print(f"  Saved to: {out_path}")


def run_flux2(prompt: str, seed: int = 42, use_4bit: bool = False):
    """Demonstrate FLUX.2-dev text-to-image generation."""
    from models.vid_gen.flux2 import Flux2Model

    print("\n" + "=" * 60)
    print("FLUX.2-dev — Text-to-Image")
    print("=" * 60)
    print(f"Prompt: {prompt}")
    print(f"4-bit quantization: {use_4bit}")

    model = Flux2Model(use_4bit=use_4bit)
    image = model.generate(
        prompt=prompt,
        width=1024,
        height=1024,
        num_inference_steps=28,
        guidance_scale=4.0,
        seed=seed,
    )

    out_path = os.path.join(OUTPUT_DIR, "flux2_output.png")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    image.save(out_path)
    print(f"  Saved to: {out_path}")


def run_qwen_image_edit(image_path: str, prompt: str, seed: int = 0):
    """Demonstrate Qwen-Image-Edit-2511 image editing."""
    from models.vid_gen.qwen_image_edit import QwenImageEditModel

    print("\n" + "=" * 60)
    print("Qwen-Image-Edit-2511 — Image Editing")
    print("=" * 60)
    print(f"Input: {image_path}")
    print(f"Prompt: {prompt}")

    model = QwenImageEditModel()
    edited = model.edit(
        images=image_path,
        prompt=prompt,
        true_cfg_scale=4.0,
        num_inference_steps=40,
        seed=seed,
    )

    out_path = os.path.join(OUTPUT_DIR, "qwen_edit_output.png")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    edited.save(out_path)
    print(f"  Saved to: {out_path}")


def main():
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
    dm_cfg = scripts_cfg.get("diffusion_models", {})

    # Read parameters from config
    model_choice = dm_cfg.get("model", "cogview4")
    prompt = dm_cfg.get("prompt",
        "A photorealistic image of a cherry red sports car "
        "on a coastal road at golden hour, cinematic lighting")
    image_path = dm_cfg.get("image", None)
    edit_prompt = dm_cfg.get("edit_prompt", "Change the background to a sunset beach")
    seed = dm_cfg.get("seed", 42)
    flux2_4bit = dm_cfg.get("flux2_4bit", False)

    if model_choice in ("cogview4", "all"):
        run_cogview4(prompt, seed)

    if model_choice in ("flux2", "all"):
        run_flux2(prompt, seed, flux2_4bit)

    if model_choice in ("qwen-image-edit", "all"):
        if not image_path:
            print("ERROR: scripts.diffusion_models.image must be set "
                  "for qwen-image-edit")
            sys.exit(1)
        run_qwen_image_edit(image_path, edit_prompt, seed)

    print("\n" + "=" * 60)
    print("All selected demos complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
