"""
Run Qwen3.6-35B-A3B — Direct GPU Inference Demo.

Demonstrates text, image, and video understanding using the
Qwen36Model wrapper (loads directly onto GPUs via device_map="auto").

All parameters are read from the config YAML file
(``scripts.qwen36`` section).

Usage::

    # Use auto-detected config
    python scripts/run_qwen36.py

    # Use explicit config
    python scripts/run_qwen36.py configs/generation/generation_pragya.yaml
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs import load_base_config, set_config_path
from models.vlms.qwen36 import Qwen36Model


def run_text_demo(model: Qwen36Model, enable_thinking: bool = True):
    """Demonstrate text-only generation."""
    print("\n" + "=" * 60)
    print("Demo 1: Text Generation")
    print("=" * 60)

    prompt = "Explain the concept of diffusion models in 3 sentences."
    system_prompt = (
        "You are a helpful AI assistant specializing in machine learning. "
        "Keep your answers precise and technically accurate."
    )

    print(f"Prompt: {prompt}")
    print(f"Thinking: {'enabled' if enable_thinking else 'disabled'}")
    print("-" * 60)

    response = model.generate_text(
        prompt=prompt,
        system_prompt=system_prompt,
        enable_thinking=enable_thinking,
        max_new_tokens=1024,
    )

    print(f"Response:\n{response}")


def run_image_demo(model: Qwen36Model, image_path: str, enable_thinking: bool = True):
    """Demonstrate image understanding."""
    print("\n" + "=" * 60)
    print("Demo 2: Image Understanding")
    print("=" * 60)

    prompt = (
        "Describe this image in detail. "
        "What objects are present, and what is happening?"
    )

    print(f"Image: {image_path}")
    print(f"Prompt: {prompt}")
    print("-" * 60)

    response = model.generate_from_image(
        image=image_path,
        prompt=prompt,
        enable_thinking=enable_thinking,
        max_new_tokens=2048,
    )

    print(f"Response:\n{response}")


def run_video_demo(model: Qwen36Model, video_path: str, enable_thinking: bool = True):
    """Demonstrate video understanding."""
    print("\n" + "=" * 60)
    print("Demo 3: Video Understanding")
    print("=" * 60)

    prompt = (
        "Watch this video carefully. Describe the sequence of events "
        "and identify any key actions or state changes."
    )

    print(f"Video: {video_path}")
    print(f"Prompt: {prompt}")
    print("-" * 60)

    response = model.generate_from_video(
        video_path=video_path,
        prompt=prompt,
        fps=2.0,
        enable_thinking=enable_thinking,
        max_new_tokens=4096,
    )

    print(f"Response:\n{response}")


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
    qwen_cfg = scripts_cfg.get("qwen36", {})

    # Read parameters from config
    model_id = qwen_cfg.get("model_id", None)
    enable_thinking = qwen_cfg.get("enable_thinking", True)
    image_path = qwen_cfg.get("image", None)
    video_path = qwen_cfg.get("video", None)
    dtype_str = qwen_cfg.get("dtype", "auto")

    import torch
    if dtype_str == "bfloat16":
        dtype = torch.bfloat16
    elif dtype_str == "float16":
        dtype = torch.float16
    else:
        dtype = dtype_str

    # Load model
    model = Qwen36Model(
        model_id=model_id,
        torch_dtype=dtype,
        device_map="auto",
    )

    # Run text demo (always)
    run_text_demo(model, enable_thinking)

    # Run image demo (if image provided)
    if image_path:
        run_image_demo(model, image_path, enable_thinking)

    # Run video demo (if video provided)
    if video_path:
        run_video_demo(model, video_path, enable_thinking)

    print("\n" + "=" * 60)
    print("All demos complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
