"""
Run the Early Detection pipeline (Part 1) via **API-hosted** MLLMs.

The API twin of ``run_early_detection.py``: the same zero-shot and agent
pipelines run unchanged, but every model in ``vlm_models`` is resolved from
the ``scripts.anticipation.api_models`` registry (DashScope, Moonshot,
OpenRouter) and queried over its OpenAI-compatible chat API — no GPU, no
local weights.  All outputs and ThinkingCaches land in ``api_``-prefixed
namespaces (``api_detection/...``), fully separated from local-model runs.

API keys come from the environment, never from configs::

    export DASHSCOPE_API_KEY=<your_api_key>     # QwenCloud (qwen3_vl_plus, qwen37_plus)
    export MOONSHOT_API_KEY=<your_api_key>      # Kimi (kimi_k26)
    export OPENROUTER_API_KEY=<your_openrouter_api_key> # OpenRouter (minimax_m3, stepfun_step37_flash)

Usage::

    # Zero-shot baseline (single MLLM call per segment)
    python scripts/run_api_early_detection.py \
        --config configs/anticipation/config_api_utd.yaml --mode zero_shot

    # Agent detection (s1-s3; needs the PNR-truncated context tool cache)
    python scripts/run_api_early_detection.py \
        --config configs/anticipation/config_api_utd.yaml --mode agent

    # One model / dataset subset
    python scripts/run_api_early_detection.py \
        --config configs/anticipation/config_api_utd.yaml \
        --mode zero_shot --models qwen3_vl_plus --datasets oops
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from anticipation.api_based import api_driver                       # noqa: E402
from anticipation.common import zeroshot_pipeline                   # noqa: E402
from anticipation.detection.pipeline import detection_pipeline      # noqa: E402

# The unchanged pipeline entry points — they only touch the runner through
# the duck-typed query surface APIVLMRunner implements.
_RUNNERS = {
    "zero_shot": zeroshot_pipeline.run_detection_segment,
    "agent": detection_pipeline.run_segment,
}
# api_-prefixed output namespaces: <output_root>/api_detection/<mode>/...
_METHOD_LABEL = {
    "zero_shot": "api_detection/zero_shot",
    "agent": "api_detection/agent",
}
# ThinkingCache namespaces (shared with run_api_anticipation.py so the
# anticipation pipeline reads exactly what detection wrote):
# <cache_root>/thinking/api_detection/<mode>/<model>/<dataset>/<stem>.json
_CACHE_METHOD_LABEL = {
    "zero_shot": "api_detection/zero_shot",
    "agent": "api_detection/agent",
}


def main() -> None:
    p = api_driver.base_arg_parser(
        "Run the Early Detection pipeline via API-hosted MLLMs.")
    p.add_argument("--mode", choices=["zero_shot", "agent"], default=None,
                   help="Override modes (default: from config).")
    api_driver.run("Early Detection", p.parse_args(), _RUNNERS, _METHOD_LABEL,
                   cache_method_labels=_CACHE_METHOD_LABEL)


if __name__ == "__main__":
    main()
