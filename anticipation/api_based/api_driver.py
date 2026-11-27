"""
Driver loop for the API-based Early Detection and Anticipation entry points.

The API twin of :func:`anticipation.common.driver.run`: the same
``modes × models × datasets × horizons × segments`` loop, the same
ThinkingCache open/persist flow (detection cache → anticipation, primary +
secondary namespaces), the same output layout — but every model is an
:class:`~anticipation.api_based.api_runner.APIVLMRunner` resolved from the
``scripts.anticipation.api_models`` registry instead of a locally loaded
vLLM/transformers engine.

Differences from the local driver (everything else is mirrored):

* Models come from :class:`APIModelRegistry`; unknown keys fail with a
  pointer to the local entry points.
* No vLLM micro-batching gateway — ``parallel.num_workers`` segment threads
  issue HTTP calls directly, throttled per model by the runner's
  ``max_concurrent_requests`` semaphore.
* Every output ``method`` label and ThinkingCache namespace **must** start
  with ``api_`` so API artifacts never mix with local-model artifacts:
  ``<output_root>/api_detection/...``, ``<cache_root>/thinking/api_detection/...``.

Reuses (never modifies) the small helpers of ``anticipation.common.driver``
(``out_stem``, ``_write_rollout_spec``, sharding, mode resolution, arg
parser) so file naming and rollout-spec behaviour stay byte-identical with
the local pipelines.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional

# Reused helpers from the local driver (imported, not copied, so the two
# drivers can never drift on file naming or rollout-spec semantics).
from anticipation.common.driver import (  # noqa: F401  (RunFn re-exported)
    RunFn,
    _parse_shard,
    _shard,
    _write_rollout_spec,
    base_arg_parser,
    out_stem,
    resolve_modes,
)
from anticipation.common import provenance
from anticipation.common.cache import ThinkingCache
from anticipation.common.dataset_iter import collect_segments
from anticipation.common.log_setup import setup_logging
from anticipation.common.timestamp_spec import load_spec_if_exists
from anticipation.config import AnticipationConfig
from anticipation.api_based.api_config import APIModelRegistry, compressed_tool_cache_root
from anticipation.api_based.api_runner import APIVLMRunner
from anticipation.api_based.cache_compressor import load_compressed_evidence

logger = logging.getLogger(__name__)

#: Every API-run output/cache namespace must start with this.
API_PREFIX = "api_"


def _refresh_tool_evidence(
    secondary_cache: ThinkingCache,
    compressed_root,
    cfg: AnticipationConfig,
    seg,
    dataset: str,
) -> None:
    """Sync the ``tool_evidence`` slot with the persistent compressed cache.

    Runs on EVERY segment (not only when the slot is empty), so rebuilding
    the compressed cache (``create_compressed_tool_cache.py --overwrite``)
    refreshes subsequent API runs instead of serving a stale slot forever.
    A segment missing from the compressed cache keeps whatever the slot
    holds (or falls back to runtime evidence computation with a warning).
    """
    if compressed_root is None or not cfg.forecast.use_tool_context:
        return
    ev = load_compressed_evidence(
        compressed_root, seg.video_id,
        dataset=dataset, segment_id=seg.segment_id,
    )
    if ev:
        if secondary_cache.read_slot("tool_evidence") != ev:
            secondary_cache.write_slot("tool_evidence", ev,
                                       stage="compressed_cache")
    elif not secondary_cache.has("tool_evidence"):
        logger.warning(
            "    No compressed evidence for %s seg%d under %s — falling "
            "back to runtime computation.",
            seg.video_id, seg.segment_id, compressed_root)


def _require_api_prefix(*label_maps: Optional[Dict[str, Optional[str]]]) -> None:
    """Refuse to run when any method/cache label lacks the ``api_`` prefix.

    Guarantees API predictions and ThinkingCaches land in ``api_*`` folders,
    fully separated from local-model artifacts under the same output root.
    """
    for label_map in label_maps:
        for mode, label in (label_map or {}).items():
            if label is None:
                continue
            if not str(label).startswith(API_PREFIX):
                raise ValueError(
                    f"API driver labels must start with '{API_PREFIX}': "
                    f"mode '{mode}' has label '{label}'."
                )


def run(
    title: str,
    args: argparse.Namespace,
    runners: Dict[str, RunFn],
    method_labels: Dict[str, str],
    cfg_hook: Optional[Callable[[AnticipationConfig, argparse.Namespace], None]] = None,
    cache_method_labels: Optional[Dict[str, str]] = None,
    secondary_cache_labels: Optional[Dict[str, str]] = None,
) -> None:
    """Execute the API driver for one entry point.

    Same contract as :func:`anticipation.common.driver.run` — ``runners``
    maps mode → ``run_segment``; ``method_labels`` maps mode → the output
    ``method`` directory; ``cache_method_labels`` names the primary
    ThinkingCache namespace (the detection cache the pipelines read), and
    ``secondary_cache_labels`` (anticipation/agent) opens a second cache the
    pipeline writes its own reasoning into, receiving the primary as
    ``detection_cache``.
    """
    from configs import set_config_path
    set_config_path(args.config)
    cfg = AnticipationConfig.load()
    registry = APIModelRegistry.load()
    if cfg_hook is not None:
        cfg_hook(cfg, args)

    _require_api_prefix(method_labels, cache_method_labels, secondary_cache_labels)

    modes = resolve_modes(args, cfg, list(runners))
    models = args.models.split(",") if args.models else cfg.vlm_models
    datasets = args.datasets.split(",") if args.datasets else cfg.datasets
    dry_run = args.dry_run or cfg.dry_run
    shard = cfg.shard_tuple() if args.shard is None else _parse_shard(args.shard)
    max_segments = args.max_segments if args.max_segments is not None else cfg.max_segments
    out_root = cfg.output_root()
    cache_root = cfg.cache_root()
    multi_horizon = len(cfg.horizons) > 1
    # Persistent compressed tool cache (VideoWorldOODContextCompressedCache):
    # when configured, each agent-anticipation segment's `tool_evidence` slot
    # is loaded from it directly — no runtime evidence computation.
    compressed_root = compressed_tool_cache_root(cfg)
    skip_policy = cfg.skip_existing_policy
    if getattr(args, "regenerate_stale", False):
        skip_policy = "fingerprint"

    # ── Initialise logging (log file name is api_-prefixed too) ───────
    run_name = API_PREFIX + title.lower().replace(" ", "_")
    log_file = setup_logging(out_root, run_name=run_name)

    logger.info("=" * 72)
    logger.info("  %s (API)", title)
    logger.info("  modes=%s  models=%s", modes, models)
    logger.info("  datasets=%s  horizons=%s", datasets, cfg.horizons)
    logger.info("  output=%s  cache=%s  dry_run=%s  shard=%s",
                out_root, cache_root, dry_run, shard)
    logger.info("  compressed tool cache=%s",
                compressed_root or "<unset — runtime evidence computation>")
    logger.info("  skip_policy=%s", skip_policy)
    logger.info("  log_file=%s", log_file)
    logger.info("=" * 72)
    if cache_root is None:
        logger.warning(
            "ThinkingCache is disabled (cache.enabled: false) — detection "
            "slots will NOT persist across runs, so anticipation runs that "
            "require the detection cache will fail. Enable the cache before "
            "running the two-script detection → anticipation flow."
        )

    stats = {"processed": 0, "skipped": 0, "errors": 0, "stale": 0}

    _cache_labels = cache_method_labels or method_labels
    _secondary_labels = secondary_cache_labels or {}

    for mode in modes:
        run_fn = runners[mode]
        method = method_labels[mode]
        cache_method = _cache_labels[mode]
        secondary_method = _secondary_labels.get(mode)
        logger.info("#" * 72)
        logger.info("#  MODE: %s  ->  method='%s'  cache='%s'  secondary='%s'",
                    mode, method, cache_method, secondary_method or "<none>")
        logger.info("#" * 72)

        for model in models:
            try:
                model_spec = registry.spec(model)
            except Exception as exc:
                logger.error("ERROR preparing %s: %s", model, exc,
                             exc_info=True)
                continue
            model_identity = {
                "kind": "api",
                "key": model,
                "spec": dataclasses.asdict(model_spec),
            }
            runner = None
            if not dry_run:
                logger.info("── Preparing API model: %s ──", model)
                try:
                    runner = APIVLMRunner(
                        model_spec, max_new_tokens=cfg.max_new_tokens,
                    ).load()
                except Exception as exc:  # missing key / unknown model / ...
                    logger.error("ERROR preparing %s: %s", model, exc,
                                 exc_info=True)
                    continue
            try:
                for dataset in datasets:
                    segments = _shard(collect_segments(cfg, dataset), shard)
                    if max_segments:
                        segments = segments[:max_segments]
                    out_dir = out_root / method / model / dataset
                    out_dir.mkdir(parents=True, exist_ok=True)
                    logger.info("  %s/%s/%s: %d segments",
                                method, model, dataset, len(segments))

                    # Frozen post-PNR timestamps shared with the ground truth.
                    ts_spec = (
                        load_spec_if_exists(cfg.timestamp_spec_dir(), dataset)
                        if cfg.timestamps.use else None
                    )
                    spec_sha = None
                    if ts_spec is not None:
                        spec_sha = provenance.file_sha1(
                            cfg.timestamp_spec_dir() / f"{dataset}_timestamps.json")
                        logger.info("  timestamp spec loaded: %d segments (%s, sha=%s)",
                                    len(ts_spec), cfg.timestamp_spec_dir(), spec_sha)
                    else:
                        logger.info("  no timestamp spec — deriving K from future extent")

                    for horizon in cfg.horizons:
                        prov = provenance.build_provenance(cfg, extra={
                            "timestamp_spec_sha1": spec_sha,
                            "active_horizon": horizon,
                            "active_mode": mode,
                            "method": method,
                            "cache_method": cache_method,
                            "secondary_cache_method": secondary_method,
                            "model": model_identity,
                        })
                        current_fp = prov["fingerprint"]
                        logger.info("  horizon=%s fingerprint=%s",
                                    horizon, current_fp)
                        todo: List[tuple] = []
                        for i, seg in enumerate(segments):
                            stem = out_stem(seg, horizon, multi_horizon)
                            out_file = out_dir / f"{stem}.json"
                            if cfg.skip_existing and out_file.exists():
                                if skip_policy == "fingerprint":
                                    if provenance.read_fingerprint(out_file) == current_fp:
                                        stats["skipped"] += 1
                                        continue
                                    stats["stale"] += 1
                                    logger.info(
                                        "    [%d/%d] %s is STALE "
                                        "(fingerprint mismatch) — regenerating.",
                                        i + 1, len(segments), out_file.name)
                                else:
                                    stats["skipped"] += 1
                                    continue
                            if dry_run:
                                logger.info("    [%d/%d] -> %s (dry)",
                                            i + 1, len(segments), out_file.name)
                                continue
                            todo.append((i, seg, stem, out_file))

                        def _one(i, seg, stem, out_file) -> str:
                            """Process one segment; returns 'processed'|'error'."""
                            t0 = time.time()
                            try:
                                logger.info(
                                    "    [%d/%d] Processing %s  (video=%s, seg=%d)...",
                                    i + 1, len(segments), out_file.name,
                                    seg.video_id, seg.segment_id)
                                logger.debug("    horizon=%s  video_path=%s",
                                             horizon, seg.video_path)
                                cache = ThinkingCache.open(
                                    cache_root, cache_method, model, dataset, stem,
                                    video_id=seg.video_id,
                                    segment_id=seg.segment_id,
                                    horizon=horizon, vlm_model=model,
                                )

                                # Dual-cache: primary = detection (read),
                                # secondary = the pipeline's own writes.
                                # rollout_spec goes only into the cache the
                                # forecast reads it from.
                                extra_kwargs: Dict[str, Any] = {
                                    "provenance": prov,
                                }
                                secondary_cache = None
                                if secondary_method:
                                    secondary_cache = ThinkingCache.open(
                                        cache_root, secondary_method, model,
                                        dataset, stem,
                                        video_id=seg.video_id,
                                        segment_id=seg.segment_id,
                                        horizon=horizon, vlm_model=model,
                                    )
                                    _write_rollout_spec(secondary_cache, cfg, seg, ts_spec)
                                    # Sync the segment's tool_evidence slot
                                    # with the persistent compressed cache;
                                    # the pipeline's _load_tool_evidence then
                                    # short-circuits on the filled slot (no
                                    # runtime compression). Missing entries
                                    # degrade to the runtime path unchanged.
                                    _refresh_tool_evidence(
                                        secondary_cache, compressed_root,
                                        cfg, seg, dataset)
                                    extra_kwargs["detection_cache"] = cache
                                    extra_kwargs["cache"] = secondary_cache
                                else:
                                    _write_rollout_spec(cache, cfg, seg, ts_spec)
                                    extra_kwargs["cache"] = cache

                                pred = run_fn(
                                    runner, cfg, dataset, seg.video_path,
                                    seg.video_id, seg.segment_id, horizon,
                                    **extra_kwargs,
                                )
                                # Skip writing broken predictions so
                                # skip_existing won't mask them on retry.
                                if getattr(pred, "mode", "") == "parse_error":
                                    logger.error(
                                        "    [%d/%d] Parse error for %s — not written.",
                                        i + 1, len(segments), out_file.name)
                                    return "error"
                                with open(out_file, "w", encoding="utf-8") as f:
                                    json.dump(pred.to_dict(), f, indent=2,
                                              ensure_ascii=False)
                                if cfg.cache.enabled and cfg.cache.persist:
                                    cache.persist()
                                    if secondary_cache is not None:
                                        secondary_cache.persist()
                                elapsed = time.time() - t0
                                logger.info("    [%d/%d] Finished %s (%.1fs)",
                                            i + 1, len(segments),
                                            out_file.name, elapsed)
                                return "processed"
                            except Exception as exc:
                                logger.error("    [%d/%d] ERROR %s: %s",
                                             i + 1, len(segments),
                                             out_file.name, exc, exc_info=True)
                                return "error"

                        # HTTP calls are naturally concurrent — no gateway
                        # needed; the runner's semaphore is the throttle.
                        workers = cfg.parallel.num_workers
                        if workers > 1 and todo:
                            logger.info("  Running %d segments with %d workers "
                                        "(concurrent API requests).",
                                        len(todo), workers)
                            with ThreadPoolExecutor(max_workers=workers) as pool:
                                futures = [pool.submit(_one, *item) for item in todo]
                                for fut in as_completed(futures):
                                    status = fut.result()
                                    key = "processed" if status == "processed" else "errors"
                                    stats[key] += 1
                        else:
                            for item in todo:
                                status = _one(*item)
                                key = "processed" if status == "processed" else "errors"
                                stats[key] += 1
            finally:
                if runner is not None:
                    runner.unload()

    logger.info("=" * 72)
    logger.info("  DONE  processed=%d skipped=%d stale=%d errors=%d",
                stats["processed"], stats["skipped"], stats["stale"],
                stats["errors"])
    logger.info("=" * 72)
