"""
API-based anticipation — cloud-hosted MLLMs behind OpenAI-compatible APIs.

Self-contained twin of the local (vLLM/transformers) execution path: the
same pipelines (``zeroshot_pipeline``, ``detection_pipeline``,
``anticipation_pipeline``) run unchanged; only the runner and the driver
differ.  Nothing in ``anticipation/common``, ``anticipation/detection``,
``anticipation/forecast`` or ``anticipation/groundtruth`` is modified —
this package reuses them by import only.

Modules
-------
``api_config``
    ``APIModelSpec`` + registry, loaded from the ``scripts.anticipation.
    api_models`` block of the active config (see
    ``configs/anticipation/api_base.yaml``).
``api_runner``
    :class:`APIVLMRunner` — duck-types the ``VLMRunner`` query surface over
    an OpenAI-compatible chat-completions API (DashScope, Moonshot,
    OpenRouter).
``api_driver``
    The API twin of :func:`anticipation.common.driver.run`; enforces the
    ``api_`` prefix on every output/cache namespace.

Entry points: ``scripts/run_api_early_detection.py`` and
``scripts/run_api_anticipation.py``.
"""
