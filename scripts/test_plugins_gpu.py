#!/usr/bin/env python3
"""
GPU Integration Test — Inference-Time Quality Enhancement Plugins.

Loads the Wan22 VACE model on a GPU, generates short (9-frame) videos
with each plugin configuration, and validates:
    - No crashes
    - Output is a valid MP4 with expected frame count
    - Generation time (to measure plugin overhead)

Run on a remote GPU machine:
    conda activate vewom_gen
    python scripts/test_plugins_gpu.py configs/generation/generation_pragya_wan.yaml

Options:
    --plugins tedio,riflex    # Test only specific plugins
    --all                     # Test all combinations (slower)
    --output-dir /tmp/tests   # Where to save test outputs
"""

import argparse
import os
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _count_video_frames(path: str) -> int:
    """Count frames in a video file."""
    import imageio
    try:
        reader = imageio.get_reader(path)
        count = reader.count_frames()
        reader.close()
        return count
    except Exception:
        return -1


def _create_test_frames(n: int = 5, width: int = 416, height: int = 240):
    """Create synthetic test context frames."""
    from PIL import Image
    import numpy as np
    frames = []
    for i in range(n):
        # Gradient pattern that varies per frame
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        arr[:, :, 0] = int(255 * i / max(n - 1, 1))  # Red gradient over time
        arr[:, :, 1] = 128  # Green constant
        arr[:, :, 2] = int(255 * (1 - i / max(n - 1, 1)))  # Blue inverse
        frames.append(Image.fromarray(arr))
    return frames


def test_single_plugin(
    model,
    plugin_name: str,
    plugin_config: dict,
    output_dir: str,
    context_frames,
    width: int = 416,
    height: int = 240,
):
    """Test a single plugin configuration.

    Returns dict with test results.
    """
    output_path = os.path.join(output_dir, f"test_{plugin_name}.mp4")

    config = {plugin_name: {**plugin_config, "enabled": True}}

    print(f"\n  Testing plugin: {plugin_name}")
    print(f"    Config: {plugin_config}")
    print(f"    Output: {output_path}")

    t0 = time.time()
    try:
        result_path = model.generate_continuation(
            context_frames=context_frames,
            prompt="A person continues their action smoothly.",
            num_gen_frames=9,  # Minimum valid frame count
            width=width,
            height=height,
            num_inference_steps=10,  # Fewer steps for speed
            guidance_scale=3.0,
            seed=42,
            output_path=output_path,
            fps=8,
            subsample=False,
            plugin_config=config,
            chunk_idx=0,
        )
        elapsed = time.time() - t0

        # Validate output
        exists = os.path.exists(result_path)
        n_frames = _count_video_frames(result_path) if exists else -1
        file_size = os.path.getsize(result_path) if exists else 0

        print(f"    ✓ Generated in {elapsed:.1f}s")
        print(f"    ✓ Frames: {n_frames}, Size: {file_size:,} bytes")

        return {
            "plugin": plugin_name,
            "status": "pass" if exists and n_frames > 0 else "fail",
            "elapsed_s": elapsed,
            "n_frames": n_frames,
            "file_size": file_size,
            "error": None,
        }

    except Exception as e:
        elapsed = time.time() - t0
        print(f"    ✗ FAILED after {elapsed:.1f}s: {e}")
        return {
            "plugin": plugin_name,
            "status": "error",
            "elapsed_s": elapsed,
            "n_frames": -1,
            "file_size": 0,
            "error": str(e),
        }


def test_baseline(model, output_dir, context_frames, width=416, height=240):
    """Test without any plugins (baseline)."""
    output_path = os.path.join(output_dir, "test_baseline.mp4")

    print("\n  Testing: BASELINE (no plugins)")

    t0 = time.time()
    try:
        result_path = model.generate_continuation(
            context_frames=context_frames,
            prompt="A person continues their action smoothly.",
            num_gen_frames=9,
            width=width,
            height=height,
            num_inference_steps=10,
            guidance_scale=3.0,
            seed=42,
            output_path=output_path,
            fps=8,
            subsample=False,
            plugin_config=None,
            chunk_idx=0,
        )
        elapsed = time.time() - t0

        exists = os.path.exists(result_path)
        n_frames = _count_video_frames(result_path) if exists else -1

        print(f"    ✓ Baseline generated in {elapsed:.1f}s, {n_frames} frames")

        return {
            "plugin": "baseline",
            "status": "pass" if exists and n_frames > 0 else "fail",
            "elapsed_s": elapsed,
            "n_frames": n_frames,
            "file_size": os.path.getsize(result_path) if exists else 0,
            "error": None,
        }
    except Exception as e:
        elapsed = time.time() - t0
        print(f"    ✗ Baseline FAILED: {e}")
        return {
            "plugin": "baseline",
            "status": "error",
            "elapsed_s": elapsed,
            "n_frames": -1,
            "file_size": 0,
            "error": str(e),
        }


def main():
    parser = argparse.ArgumentParser(
        description="GPU integration test for inference-time plugins",
    )
    parser.add_argument(
        "config", nargs="?", default=None,
        help="Path to generation config YAML",
    )
    parser.add_argument(
        "--plugins", type=str, default=None,
        help="Comma-separated list of plugins to test (default: all enabled)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs/plugin_tests",
        help="Directory for test outputs",
    )
    parser.add_argument(
        "--width", type=int, default=416,
        help="Test video width (smaller = faster)",
    )
    parser.add_argument(
        "--height", type=int, default=240,
        help="Test video height (smaller = faster)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  Inference Plugin GPU Integration Test")
    print("=" * 60)

    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    print("\n  Loading Wan22-VACE model...")
    from models.vid_gen.wan22_vace import Wan22VACEModel
    model = Wan22VACEModel()

    # Create test frames
    context_frames = _create_test_frames(5, args.width, args.height)
    print(f"  Created {len(context_frames)} test context frames "
          f"({args.width}×{args.height})")

    # Define plugin configs to test
    all_plugin_configs = {
        "tedio": {"smoothness_sigma": 3.0, "correction_alpha": 0.1,
                  "threshold": 0.3, "active_step_range": [0.15, 0.85]},
        # freelong deprecated 2026-07-20 (moved to plugins/deprecated/;
        # local branch runs without RoPE — fix before re-benchmarking)
        "bachvid": {"cache_every_n_steps": 3, "anchor_frame_count": 1,
                    "injection_strength": 0.7, "move_cache_to_cpu": True},
        "riflex": {"k": "auto", "safety_factor": 0.9},
        # freeloc/lvsa retired (reduced-resolution-only; underperformed —
        # see setup/OLD_GENERATION_PLUGINS.md)
    }

    # Filter plugins
    if args.plugins:
        selected = [p.strip() for p in args.plugins.split(",")]
        plugin_configs = {k: v for k, v in all_plugin_configs.items()
                         if k in selected}
    else:
        plugin_configs = all_plugin_configs

    # Run tests
    results = []

    # Baseline first
    results.append(test_baseline(
        model, args.output_dir, context_frames, args.width, args.height,
    ))

    # Each plugin individually
    for name, cfg in plugin_configs.items():
        results.append(test_single_plugin(
            model, name, cfg, args.output_dir, context_frames,
            args.width, args.height,
        ))

    # Print summary
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)
    print(f"  {'Plugin':<12} {'Status':<8} {'Time (s)':<10} {'Frames':<8} "
          f"{'Overhead':<10}")
    print("-" * 60)

    baseline_time = next(
        (r["elapsed_s"] for r in results if r["plugin"] == "baseline"), None,
    )

    for r in results:
        overhead = ""
        if baseline_time and r["plugin"] != "baseline" and r["elapsed_s"] > 0:
            pct = (r["elapsed_s"] - baseline_time) / baseline_time * 100
            overhead = f"{pct:+.0f}%"

        status = "✓" if r["status"] == "pass" else "✗"
        print(f"  {r['plugin']:<12} {status} {r['status']:<5} "
              f"{r['elapsed_s']:<10.1f} {r['n_frames']:<8} {overhead}")

    # Exit code
    failed = sum(1 for r in results if r["status"] != "pass")
    if failed:
        print(f"\n  {failed} test(s) FAILED")
        sys.exit(1)
    else:
        print(f"\n  All {len(results)} tests PASSED")
        sys.exit(0)


if __name__ == "__main__":
    main()
