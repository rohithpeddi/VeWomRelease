"""
Run the Early Detection pipeline (Part 1) — zero-shot and/or agent modes.

Detects whether/what mishap is going wrong from pre-PNR context, filling the
``mishap`` + ``boundary`` sub-objects and writing the per-video ThinkingCache that
the Anticipation pipeline consumes. See setup/EARLY_DETECTION.md /
setup/RUN_EARLY_DETECTION.md.

Usage::

    # Agent detection (s0-s3; needs tool caches)
    python scripts/run_early_detection.py --config configs/anticipation/config_pragya.yaml --mode agent

    # Zero-shot baseline (single MLLM call)
    python scripts/run_early_detection.py --config configs/anticipation/config_pragya.yaml --mode zero_shot
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
try:
    import torch.multiprocessing as mp
    mp.set_start_method("spawn", force=True)
except (ImportError, RuntimeError):
    pass

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from anticipation.common import driver, zeroshot_pipeline          # noqa: E402
from anticipation.detection.pipeline import detection_pipeline     # noqa: E402

_RUNNERS = {
    "zero_shot": zeroshot_pipeline.run_detection_segment,
    "agent": detection_pipeline.run_segment,
}
_METHOD_LABEL = {
    "zero_shot": "detection/zero_shot",
    "agent": "detection/agent",
}
# The ThinkingCache uses a shared "zero_shot" namespace so both
# run_early_detection and run_anticipation share the same cache files.
_CACHE_METHOD_LABEL = {
    "zero_shot": "detection/zero_shot",
    "agent": "detection/agent",
}


def main() -> None:
    p = driver.base_arg_parser("Run the Early Detection pipeline.")
    p.add_argument("--mode", choices=["zero_shot", "agent"], default=None,
                   help="Override modes (default: from config).")
    driver.run("Early Detection", p.parse_args(), _RUNNERS, _METHOD_LABEL,
               cache_method_labels=_CACHE_METHOD_LABEL)


if __name__ == "__main__":
    main()
