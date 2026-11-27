"""
Test All Models — Smoke Tests for Every Downloaded Model.

Runs a minimal generation/inference with each model to verify:
  1. Weights load from the configured MODEL_DIR
  2. Forward pass completes without errors
  3. Output is saved to disk

All parameters are read from the config YAML file
(``scripts.test_all_models`` section).

Usage::

    # Use auto-detected config
    python scripts/test_all_models.py

    # Use explicit config
    python scripts/test_all_models.py configs/generation/generation_pragya.yaml

Models tested (matching setup/download_models.sh):
    1. qwen36          — Qwen3.6-35B-A3B (text/image/video understanding)
    2. wan22-i2v        — Wan2.2-I2V-A14B (image-to-video generation)
    3. ltx23            — LTX-2.3 (text/image-to-video generation)
    4. flux2            — FLUX.2-dev (text-to-image generation)
    5. qwen-image-edit  — Qwen-Image-Edit-2511 (image editing)
    6. cogview4         — CogView4-6B (text-to-image generation)
"""

import gc
import os
import sys
import time
import traceback

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs import load_base_config, set_config_path

OUTPUT_DIR = "outputs/test_results"

# Models included in "all". Heavyweight models (cosmos3-super: 64B,
# 133 GB, multi-GPU) are opt-in only — run them explicitly with
# --models cosmos3-super.
ALL_MODELS = [
    "cogview4",
    "flux2",
    "qwen-image-edit",
    "wan22-i2v",
    "qwen36",
    "ltx23",
    "ltx25",
]

# --------------------------------------------------------------------------- #
#  Individual model tests
# --------------------------------------------------------------------------- #


def test_cogview4() -> str:
    """Test CogView4-6B: text-to-image generation."""
    from models.vid_gen.cogview4 import CogView4Model

    model = CogView4Model()
    image = model.generate(
        prompt="A small tabby kitten sitting on a wooden table, soft lighting",
        width=512,
        height=512,
        num_inference_steps=20,
        guidance_scale=3.5,
        seed=42,
    )

    out = os.path.join(OUTPUT_DIR, "test_cogview4.png")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    image.save(out)
    return out


def test_flux2() -> str:
    """Test FLUX.2-dev: text-to-image generation."""
    from models.vid_gen.flux2 import Flux2Model

    model = Flux2Model()
    image = model.generate(
        prompt="A neon-lit city street at night during rain, reflections on wet pavement",
        width=512,
        height=512,
        num_inference_steps=15,
        guidance_scale=4.0,
        seed=42,
    )

    out = os.path.join(OUTPUT_DIR, "test_flux2.png")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    image.save(out)
    return out


def test_qwen_image_edit() -> str:
    """Test Qwen-Image-Edit-2511: image editing.

    Uses the CogView4 test output as input, or generates a blank image.
    """
    from PIL import Image
    from models.vid_gen.qwen_image_edit import QwenImageEditModel

    # Use existing test image or create a simple one
    input_path = os.path.join(OUTPUT_DIR, "test_cogview4.png")
    if os.path.exists(input_path):
        input_img = Image.open(input_path).convert("RGB")
    else:
        input_img = Image.new("RGB", (512, 512), color=(120, 180, 220))
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        input_img.save(os.path.join(OUTPUT_DIR, "test_placeholder.png"))

    model = QwenImageEditModel()
    edited = model.edit(
        images=input_img,
        prompt="Make it look like a watercolor painting",
        num_inference_steps=20,
        seed=42,
    )

    out = os.path.join(OUTPUT_DIR, "test_qwen_edit.png")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    edited.save(out)
    return out


def test_wan22_i2v() -> str:
    """Test Wan2.2-I2V-A14B: image-to-video generation.

    Uses the CogView4 test output or a blank image as input.
    Generates a very short clip (9 frames) for speed.
    """
    from PIL import Image
    from models.vid_gen.wan22_i2v import Wan22I2VModel

    input_path = os.path.join(OUTPUT_DIR, "test_cogview4.png")
    if os.path.exists(input_path):
        input_img = Image.open(input_path).convert("RGB")
    else:
        input_img = Image.new("RGB", (832, 480), color=(120, 180, 220))

    model = Wan22I2VModel()
    out = os.path.join(OUTPUT_DIR, "test_wan22_i2v.mp4")
    model.generate(
        image=input_img,
        prompt="Slow camera zoom into the scene, cinematic",
        num_frames=17,           # minimal: 2*8+1
        height=480,
        width=832,
        num_inference_steps=10,  # fast smoke test
        seed=42,
        output_path=out,
    )
    return out


def test_qwen36() -> str:
    """Test Qwen3.6-35B-A3B: text understanding."""
    from models.vlms.qwen36 import Qwen36Model

    model = Qwen36Model()
    response = model.generate_text(
        prompt="What is 2+2? Reply with just the number.",
        enable_thinking=False,
        max_new_tokens=32,
    )

    out = os.path.join(OUTPUT_DIR, "test_qwen36.txt")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(out, "w") as f:
        f.write(response)
    print(f"  Response: {response.strip()}")
    return out


def test_ltx23() -> str:
    """Test LTX-2.3: text-to-video generation.

    NOTE: Requires the ltx-pipelines package from the LTX-2 repo.
    """
    from models.vid_gen.ltx23 import LTX23Model

    model = LTX23Model()
    out = model.generate_video(
        prompt="A candle flickering gently on a dark wooden table",
        width=512,
        height=384,
        num_frames=9,            # minimal: 1*8+1
        num_inference_steps=10,  # fast smoke test
        seed=42,
        output_path=os.path.join(OUTPUT_DIR, "test_ltx23.mp4"),
    )
    return out


def test_ltx25() -> str:
    """Test LTX-2.5: text-to-video generation (split component pack).

    NOTE: Requires the vewom_ltx25 env (pinned LTX-2 checkout with 2.5
    support) and the gated ltx25 weights.
    """
    from models.vid_gen.ltx25 import LTX25Model

    model = LTX25Model()
    out = model.generate_video(
        prompt="A candle flickering gently on a dark wooden table",
        width=512,
        height=384,
        num_frames=9,            # minimal: 1*8+1
        num_inference_steps=10,  # fast smoke test
        seed=42,
        output_path=os.path.join(OUTPUT_DIR, "test_ltx25.mp4"),
    )
    return out


def test_cosmos3_super() -> str:
    """Test Cosmos3-Super: 5-frame-conditioned video continuation.

    NOTE: 64B/133GB BF16 model — needs multiple GPUs visible
    (CUDA_VISIBLE_DEVICES=0,1,2,3 recommended on A100-80GB nodes).
    """
    from PIL import Image

    from models.vid_gen.cosmos3_super import Cosmos3SuperModel

    model = Cosmos3SuperModel()
    # Synthetic 5-frame gray context with a moving white square, so the
    # continuation has motion to latch onto.
    frames = []
    for i in range(5):
        img = Image.new("RGB", (832, 480), (128, 128, 128))
        for x in range(80):
            for y in range(80):
                img.putpixel((100 + i * 30 + x, 200 + y), (255, 255, 255))
        frames.append(img)
    out = model.generate_continuation(
        context_frames=frames,
        prompt="A white square slides smoothly to the right across a "
               "gray background",
        num_gen_frames=33,       # short smoke run
        width=832,
        height=480,
        num_inference_steps=10,  # fast smoke test
        seed=42,
        output_path=os.path.join(OUTPUT_DIR, "test_cosmos3_super.mp4"),
    )
    return out


# --------------------------------------------------------------------------- #
#  Registry
# --------------------------------------------------------------------------- #

TEST_REGISTRY = {
    "cogview4":        ("CogView4-6B (text->image)",           test_cogview4),
    "flux2":           ("FLUX.2-dev (text->image)",            test_flux2),
    "qwen-image-edit": ("Qwen-Image-Edit-2511 (image edit)",   test_qwen_image_edit),
    "wan22-i2v":       ("Wan2.2-I2V-A14B (image->video)",      test_wan22_i2v),
    "qwen36":          ("Qwen3.6-35B-A3B (text understanding)", test_qwen36),
    "ltx23":           ("LTX-2.3 (text->video)",               test_ltx23),
    "ltx25":           ("LTX-2.5 (text->video, split pack)",   test_ltx25),
    "cosmos3-super":   ("Cosmos3-Super (video continuation)",  test_cosmos3_super),
}


# --------------------------------------------------------------------------- #
#  Runner
# --------------------------------------------------------------------------- #


def run_test(name: str) -> bool:
    """Run a single model test. Returns True on success."""
    label, fn = TEST_REGISTRY[name]
    print("\n" + "=" * 70)
    print(f"  TEST: {label}")
    print("=" * 70)

    t0 = time.time()
    try:
        output = fn()
        elapsed = time.time() - t0
        print(f"\n  [PASS] completed in {elapsed:.1f}s -- output: {output}")
        return True
    except Exception as e:
        elapsed = time.time() - t0
        print(f"\n  [FAIL] failed in {elapsed:.1f}s -- {e}")
        traceback.print_exc()
        return False
    finally:
        # Free GPU memory between tests
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


def main():
    # Accept an optional config path (first positional arg or --config)
    # and an optional --models a,b,c override (beats the config value).
    config_path = None
    cli_models = None
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--config" and i + 1 < len(args):
            config_path = args[i + 1]
            i += 2
        elif arg == "--models" and i + 1 < len(args):
            cli_models = [
                m.strip() for m in args[i + 1].split(",") if m.strip()
            ]
            i += 2
        elif not arg.startswith("-") and config_path is None:
            config_path = arg
            i += 1
        else:
            i += 1

    if config_path:
        set_config_path(config_path)

    cfg = load_base_config()
    scripts_cfg = cfg.get("scripts", {})
    test_cfg = scripts_cfg.get("test_all_models", {})

    # CLI --models wins; otherwise read from config
    model_list = cli_models or test_cfg.get("models", ["all"])

    # Handle "list" mode — check if "list" is in the models list
    if "list" in model_list:
        print("\nAvailable models:")
        for name, (label, _) in TEST_REGISTRY.items():
            print(f"  {name:20s} — {label}")
        return

    models_to_test = ALL_MODELS if "all" in model_list else model_list

    print(f"\nRunning {len(models_to_test)} model test(s)...")
    print(f"Output directory: {os.path.abspath(OUTPUT_DIR)}")

    results = {}
    for name in models_to_test:
        results[name] = run_test(name)

    # Summary
    print("\n" + "=" * 70)
    print("  RESULTS SUMMARY")
    print("=" * 70)
    for name in models_to_test:
        label, _ = TEST_REGISTRY[name]
        status = "[PASS]" if results[name] else "[FAIL]"
        print(f"  {status}  {label}")

    passed = sum(results.values())
    total = len(results)
    print(f"\n  {passed}/{total} tests passed.")
    print("=" * 70)

    if passed < total:
        sys.exit(1)


if __name__ == "__main__":
    main()
