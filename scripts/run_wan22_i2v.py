"""
Run Wan2.2-I2V-A14B — Direct GPU Inference Demo.

Demonstrates image-to-video generation using the Wan22I2VModel
wrapper (loads directly onto GPU via diffusers).

All parameters are read from the config YAML file
(``scripts.wan22_i2v`` section).

Usage::

    # Use auto-detected config
    python scripts/run_wan22_i2v.py

    # Use explicit config
    python scripts/run_wan22_i2v.py configs/generation/generation_pragya.yaml
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs import load_base_config, set_config_path
from models.vid_gen.wan22_i2v import Wan22I2VModel

OUTPUT_DIR = "outputs"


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
    wan_cfg = scripts_cfg.get("wan22_i2v", {})

    # Read parameters from config
    model_id = wan_cfg.get("model_id", None)
    image_path = wan_cfg.get("image", None)
    prompt = wan_cfg.get("prompt",
        "A cinematic video of the subject slowly moving, "
        "with subtle lighting changes and atmospheric depth")
    num_frames = wan_cfg.get("num_frames", 81)
    height = wan_cfg.get("height", 480)
    width = wan_cfg.get("width", 832)
    steps = wan_cfg.get("steps", 30)
    seed = wan_cfg.get("seed", 42)
    cpu_offload = wan_cfg.get("cpu_offload", True)

    if not image_path:
        print("ERROR: scripts.wan22_i2v.image must be set in the config file.")
        sys.exit(1)

    # Load model
    model = Wan22I2VModel(
        model_id=model_id,
        enable_cpu_offload=cpu_offload,
    )

    # Generate video
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, "wan22_i2v_output.mp4")

    model.generate(
        image=image_path,
        prompt=prompt,
        num_frames=num_frames,
        height=height,
        width=width,
        num_inference_steps=steps,
        seed=seed,
        output_path=output_path,
    )

    print(f"\nVideo saved to: {output_path}")


if __name__ == "__main__":
    main()
