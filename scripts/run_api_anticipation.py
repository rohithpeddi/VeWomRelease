"""
Run the Anticipation pipeline (Part 2, textual tasks) via **API-hosted** MLLMs.

The API twin of ``run_anticipation.py``: forecasts event → interaction →
scene_graph with the unchanged zero-shot / agent pipelines, but each model in
``vlm_models`` is resolved from the ``scripts.anticipation.api_models``
registry and queried over its OpenAI-compatible chat API — no GPU, no local
weights.  All outputs land in ``api_``-prefixed namespaces
(``api_anticipation/...``), and the pipelines condition on the ThinkingCache
written by ``run_api_early_detection.py`` (``api_detection/...``) — run that
first (or set ``forecast.run_detection_if_missing: true``).

API keys come from the environment, never from configs::

    export DASHSCOPE_API_KEY=<your_api_key>     # QwenCloud (qwen3_vl_plus, qwen37_plus)
    export MOONSHOT_API_KEY=<your_api_key>      # Kimi (kimi_k26)
    export OPENROUTER_API_KEY=<your_openrouter_api_key> # OpenRouter (minimax_m3, stepfun_step37_flash)

Usage::

    # Cascaded three-phase anticipation (event + K-step rollouts;
    # the historical "zero_shot" mode)
    python scripts/run_api_anticipation.py \
        --config configs/anticipation/config_api_utd.yaml --mode cascaded

    # Agent forecasting (plan→observe→reflect per level; needs the
    # api_detection agent cache + the context tool cache)
    python scripts/run_api_anticipation.py \
        --config configs/anticipation/config_api_utd.yaml --mode agent

    # Subset of levels
    python scripts/run_api_anticipation.py \
        --config configs/anticipation/config_api_utd.yaml \
        --mode agent --levels event,interaction
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from anticipation.api_based import api_driver                       # noqa: E402
from anticipation.common import zeroshot_pipeline                   # noqa: E402
from anticipation.forecast.pipeline import anticipation_pipeline    # noqa: E402

# The unchanged pipeline entry points — they only touch the runner through
# the duck-typed query surface APIVLMRunner implements.
# NOTE: the single-pass ``zero_shot`` mode (singlepass_pipeline) is not wired
# for the API twin yet — the modes here are cascaded + agent only.
_RUNNERS = {
    "cascaded": zeroshot_pipeline.run_anticipation_segment,
    "agent": anticipation_pipeline.run_segment,
}
# api_-prefixed output namespaces: <output_root>/api_anticipation/<mode>/...
_METHOD_LABEL = {
    "cascaded": "api_anticipation/cascaded",
    "agent": "api_anticipation/agent",
}
# Primary ThinkingCache = the api_detection cache written by
# run_api_early_detection.py.  cascaded shares one namespace (detection +
# anticipation in the same file, under the historical zero_shot cache name);
# agent opens it read-only as `detection_cache` and writes its own reasoning
# into the secondary api_anticipation/agent cache.
_CACHE_METHOD_LABEL = {
    "cascaded": "api_detection/zero_shot",
    "agent": "api_detection/agent",
}
_SECONDARY_CACHE_LABEL = {
    "cascaded": None,      # shares a single namespace
    "agent": "api_anticipation/agent",
}


def _apply_levels(cfg, args) -> None:
    if getattr(args, "levels", None):
        cfg.forecast.levels = [s.strip() for s in args.levels.split(",") if s.strip()]


def main() -> None:
    p = api_driver.base_arg_parser(
        "Run the Anticipation pipeline via API-hosted MLLMs.")
    p.add_argument("--mode", choices=["cascaded", "agent"], default=None,
                   help="Override modes (default: from config). cascaded = "
                        "the historical 'zero_shot' three-phase chain; the "
                        "single-pass zero_shot mode is not wired for the API "
                        "twin yet.")
    p.add_argument("--levels", default=None,
                   help="Comma-separated subset of event,interaction,scene_graph.")
    api_driver.run("Anticipation", p.parse_args(), _RUNNERS, _METHOD_LABEL,
                   cfg_hook=_apply_levels,
                   cache_method_labels=_CACHE_METHOD_LABEL,
                   secondary_cache_labels=_SECONDARY_CACHE_LABEL)


if __name__ == "__main__":
    main()
