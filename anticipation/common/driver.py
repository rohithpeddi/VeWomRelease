"""
Shared driver loop for the Early Detection and Anticipation entry points.

Loops over ``modes × models × datasets × horizons × segments``, dispatching each
segment to the selected pipeline's ``run_segment`` (uniform signature, accepting a
per-video :class:`~anticipation.common.cache.ThinkingCache`) and writing one
``GlobalPrediction`` JSON per segment. The ThinkingCache is opened (loading any
existing file so anticipation sees what detection wrote) and persisted per segment.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from anticipation.common import frames as F
from anticipation.common import provenance
from anticipation.common.cache import ThinkingCache
from anticipation.common.dataset_iter import collect_segments
from anticipation.common.log_setup import setup_logging
from anticipation.common.timestamp_spec import TimestampSpec, load_spec_if_exists
from anticipation.common.vlm_runner import VLMRunner
from anticipation.config import AnticipationConfig

logger = logging.getLogger(__name__)

#: run_segment(runner, cfg, dataset, video_path, video_id, segment_id, horizon, cache)
RunFn = Callable[..., object]


def _shard(items: List, shard: Optional[tuple]) -> List:
    if not shard:
        return items
    sid, total = shard
    return [x for i, x in enumerate(items) if i % total == sid]


def _parse_shard(s: Optional[str]) -> Optional[tuple]:
    if not s:
        return None
    a, b = s.split("/")
    return int(a), int(b)


def out_stem(seg, horizon: str, multi_horizon: bool) -> str:
    """``{video_id}_seg{segment_id}`` (+ ``_{horizon}`` when multi-horizon).

    The ``_seg{N}`` suffix is ALWAYS included — segment 0 too — so every
    prediction/cache filename matches the ``{video_id}_seg{N}`` convention of
    the source VideoContext clips (``{video_id}_seg{N}.mp4``). Historically
    segment 0 dropped the suffix (``{video_id}.json``), which broke that
    consistency; see scripts/rename_outputs_to_seg.py for the one-time
    migration of pre-existing outputs.
    """
    stem = f"{seg.video_id}_seg{seg.segment_id}"
    if multi_horizon:
        stem += f"_{horizon}"
    return stem


def _write_rollout_spec(
    cache: ThinkingCache, cfg: AnticipationConfig, seg,
    ts_spec: Optional[TimestampSpec] = None,
) -> None:
    """Stash the rollout spec (fps, K, timestamps) in the cache for L2/L3.

    Prefers the **frozen timestamp spec** (built by
    ``scripts/build_timestamp_spec.py``) when one is available for this
    segment — so predictions share the exact timestamps used for the ground
    truth. Falls back to deriving K from the segment's future extent × ``fps``.

    K is an oracle input — the post-PNR extent at ``fps`` — not a prediction.
    """
    tc = cfg.forecast.temporal
    if not tc.enabled:
        return

    # Preferred path: the frozen, shared timestamp spec.  The spec is the
    # single alignment authority — capping the predictor's K below the spec
    # would silently misalign predictions with the ground truth (which uses
    # the spec verbatim) — so when the spec exceeds max_graphs we follow the
    # spec and say so, rather than silently ignoring the cap.
    if ts_spec is not None:
        seg_spec = ts_spec.get(seg.video_id, seg.segment_id)
        if seg_spec is not None:
            rollout = seg_spec.to_rollout_spec()
            spec_k = int(rollout.get("K", 0) or 0)
            if spec_k > tc.max_graphs:
                logger.warning(
                    "rollout_spec %s seg %s: spec K=%d exceeds "
                    "forecast.temporal.max_graphs=%d — the frozen timestamp "
                    "spec is the alignment authority and wins (rebuild the "
                    "spec with timestamps.max_frames to actually bound K).",
                    seg.video_id, seg.segment_id, spec_k, tc.max_graphs,
                )
            cache.write_slot("rollout_spec", rollout)
            return

    # Fallback: derive from the segment's future extent.
    if tc.k_source == "fixed":
        k = max(1, min(tc.fixed_k, tc.max_graphs))
    else:
        # "video_duration": future extent (PNR→end) × fps, capped at
        # max_graphs.  (A "gt_graph_count" source was documented historically
        # but never implemented; the config layer now rejects it.)
        k = F.num_future_graphs(
            seg.pnr_ts, getattr(seg, "end_ts", None),
            tc.fps, tc.max_graphs, tc.default_horizon_sec,
        )
    cache.write_slot("rollout_spec", {
        "fps": tc.fps,
        "K": k,
        "timestamps": F.future_timestamps(tc.fps, k),
        "k_source": tc.k_source,
    })


def resolve_modes(args, cfg: AnticipationConfig, available: List[str]) -> List[str]:
    """Modes to run: ``--mode`` if given, else config ∩ available, else available."""
    if getattr(args, "mode", None):
        return [args.mode]
    from_cfg = [m for m in cfg.modes if m in available]
    return from_cfg or available


def run(
    title: str,
    args: argparse.Namespace,
    runners: Dict[str, RunFn],
    method_labels: Dict[str, str],
    cfg_hook: Optional[Callable[[AnticipationConfig, argparse.Namespace], None]] = None,
    cache_method_labels: Optional[Dict[str, str]] = None,
    secondary_cache_labels: Optional[Dict[str, str]] = None,
    mode_cfg_transforms: Optional[Dict[str, Callable]] = None,
) -> None:
    """Execute the driver for one entry point.

    ``runners`` maps mode → ``run_segment``; ``method_labels`` maps mode → the
    output ``method`` directory name. ``cache_method_labels`` (if given) maps
    mode → the ThinkingCache method directory name (defaults to
    ``method_labels`` when not provided — use this to share a cache namespace
    across scripts that write to different output dirs, e.g.
    ``zero_shot_detection`` and ``zero_shot_anticipation`` sharing the
    ``zero_shot`` cache).

    ``secondary_cache_labels`` (optional) maps mode → a second cache method.
    When provided, a secondary ThinkingCache is opened under that namespace and
    passed to run_fn as ``detection_cache=primary, cache=secondary``.  This
    enables the anticipation pipeline to read from the detection cache (primary)
    while writing its own reasoning to the secondary cache.

    ``mode_cfg_transforms`` (optional) maps mode → a function returning the
    EFFECTIVE config that mode runs under (e.g. ``re_agent`` forcing
    ``refine.enabled``).  The driver applies it before fingerprinting AND
    before dispatching, so the provenance a pipeline stamps is exactly the
    provenance the skip-check compares against — without this, a mode that
    self-modifies its config would fingerprint differently from the driver
    and be considered stale forever.

    ``cfg_hook`` (if given) may mutate the loaded config from CLI args.
    """
    from configs import deep_merge, get_model_dir, load_model_config, set_config_path
    set_config_path(args.config)
    cfg = AnticipationConfig.load()
    perception_vlm = load_model_config("perception").get("vlm", {})
    if cfg_hook is not None:
        cfg_hook(cfg, args)

    modes = resolve_modes(args, cfg, list(runners))
    models = args.models.split(",") if args.models else cfg.vlm_models
    datasets = args.datasets.split(",") if args.datasets else cfg.datasets
    dry_run = args.dry_run or cfg.dry_run
    shard = cfg.shard_tuple() if args.shard is None else _parse_shard(args.shard)
    max_segments = args.max_segments if args.max_segments is not None else cfg.max_segments
    out_root = cfg.output_root()
    cache_root = cfg.cache_root()
    multi_horizon = len(cfg.horizons) > 1

    # Fingerprint-aware skipping: under the "fingerprint" policy an existing
    # file is only skipped when its stored provenance fingerprint matches the
    # current prompts+config+code generation — pre-fix / pre-fingerprint
    # files are regenerated instead of silently preserved.  The fingerprint
    # itself is computed per (mode, model, dataset, horizon) inside the loops:
    # mode transforms, effective model config/checkpoint, the active horizon,
    # and the dataset's timestamp-spec contents are all part of it.
    skip_policy = cfg.skip_existing_policy
    if getattr(args, "regenerate_stale", False):
        skip_policy = "fingerprint"

    # ── Initialise logging ───────────────────────────────────────────
    # Derive a clean run-name from the title (e.g. "Early Detection" → "early_detection")
    run_name = title.lower().replace(" ", "_")
    log_file = setup_logging(out_root, run_name=run_name)

    logger.info("=" * 72)
    logger.info("  %s", title)
    logger.info("  modes=%s  models=%s", modes, models)
    logger.info("  datasets=%s  horizons=%s", datasets, cfg.horizons)
    logger.info("  output=%s  cache=%s  dry_run=%s  shard=%s",
                out_root, cache_root, dry_run, shard)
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
        # Effective config for this mode (e.g. re_agent forces refine on).
        # Used for dispatch AND fingerprinting so stamped == checked.
        transform = (mode_cfg_transforms or {}).get(mode)
        cfg_m = transform(cfg) if transform else cfg
        logger.info("#" * 72)
        logger.info("#  MODE: %s  ->  method='%s'  cache='%s'  secondary='%s'",
                    mode, method, cache_method, secondary_method or "<none>")
        logger.info("#" * 72)

        for model in models:
            model_overrides = cfg_m.vlm_overrides_for(model)
            model_cfg = deep_merge(perception_vlm.get(model, {}) or {},
                                   model_overrides)
            model_path = get_model_dir() / model_cfg.get("local_dir", model)
            model_identity = {
                "kind": "local",
                "key": model,
                "effective_config": model_cfg,
                "artifact_sha1": provenance.model_artifact_sha1(model_path),
            }
            runner = None
            if not dry_run:
                logger.info("── Loading model: %s ──", model)
                try:
                    runner = VLMRunner(
                        model, cfg.vlm_device, cfg.max_new_tokens,
                        vlm_overrides=model_overrides,
                    ).load()
                except Exception as exc:  # pragma: no cover
                    logger.error("ERROR loading %s: %s", model, exc, exc_info=True)
                    continue
            try:
                for dataset in datasets:
                    segments = _shard(collect_segments(cfg, dataset), shard)
                    if max_segments:
                        segments = segments[:max_segments]
                    out_dir = out_root / method / model / dataset
                    out_dir.mkdir(parents=True, exist_ok=True)
                    logger.info("  %s/%s/%s: %d segments", method, model, dataset, len(segments))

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
                        # The exact run identity is passed to the pipeline so
                        # stamped provenance is byte-for-byte what skip checks.
                        prov = provenance.build_provenance(cfg_m, extra={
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

                        # Build the work list first (skip/dry checks are cheap
                        # and sequential); the actual segment work then runs
                        # either sequentially or on the worker pool.
                        todo: List[tuple] = []
                        for i, seg in enumerate(segments):
                            stem = out_stem(seg, horizon, multi_horizon)
                            out_file = out_dir / f"{stem}.json"
                            if cfg.skip_existing and out_file.exists():
                                if skip_policy == "fingerprint":
                                    if provenance.read_fingerprint(out_file) == current_fp:
                                        stats["skipped"] += 1
                                        continue
                                    # Stale (older generation or unstamped)
                                    # → fall through and regenerate.
                                    stats["stale"] += 1
                                    logger.info(
                                        "    [%d/%d] %s is STALE "
                                        "(fingerprint mismatch) — regenerating.",
                                        i + 1, len(segments), out_file.name)
                                else:
                                    stats["skipped"] += 1
                                    continue
                            if dry_run:
                                logger.info("    [%d/%d] -> %s (dry)", i+1, len(segments), out_file.name)
                                continue
                            todo.append((i, seg, stem, out_file))

                        def _one(i, seg, stem, out_file) -> str:
                            """Process one segment; returns 'processed'|'error'."""
                            t0 = time.time()
                            try:
                                logger.info("    [%d/%d] Processing %s  (video=%s, seg=%d)...",
                                            i+1, len(segments), out_file.name,
                                            seg.video_id, seg.segment_id)
                                logger.debug("    horizon=%s  video_path=%s",
                                             horizon, seg.video_path)
                                cache = ThinkingCache.open(
                                    cache_root, cache_method, model, dataset, stem,
                                    video_id=seg.video_id, segment_id=seg.segment_id,
                                    horizon=horizon, vlm_model=model,
                                )

                                # Dual-cache: when a secondary label is
                                # configured, open a second cache for the
                                # pipeline's own writes (anticipation-native)
                                # and pass the primary as detection_cache.
                                # rollout_spec goes only into the cache the
                                # forecast reads it from — never into the
                                # (read-only) detection cache.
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
                                    _write_rollout_spec(secondary_cache, cfg_m, seg, ts_spec)
                                    extra_kwargs["detection_cache"] = cache
                                    extra_kwargs["cache"] = secondary_cache
                                else:
                                    _write_rollout_spec(cache, cfg_m, seg, ts_spec)
                                    extra_kwargs["cache"] = cache

                                pred = run_fn(
                                    runner, cfg_m, dataset, seg.video_path,
                                    seg.video_id, seg.segment_id, horizon,
                                    **extra_kwargs,
                                )
                                # Skip writing broken predictions so
                                # skip_existing won't mask them on retry.
                                if getattr(pred, "mode", "") == "parse_error":
                                    logger.error("    [%d/%d] Parse error for %s — not written.",
                                                 i+1, len(segments), out_file.name)
                                    return "error"
                                with open(out_file, "w", encoding="utf-8") as f:
                                    json.dump(pred.to_dict(), f, indent=2, ensure_ascii=False)
                                if cfg.cache.enabled and cfg.cache.persist:
                                    cache.persist()
                                    if secondary_cache is not None:
                                        secondary_cache.persist()
                                elapsed = time.time() - t0
                                logger.info("    [%d/%d] Finished %s (%.1fs)",
                                            i+1, len(segments), out_file.name, elapsed)
                                return "processed"
                            except Exception as exc:
                                logger.error("    [%d/%d] ERROR %s: %s",
                                             i+1, len(segments), out_file.name, exc,
                                             exc_info=True)
                                return "error"

                        workers = cfg.parallel.num_workers
                        if workers > 1 and todo:
                            # Concurrent workers require the micro-batching
                            # gateway (vLLM only) so the engine sees batches
                            # and is never called from two threads at once.
                            if not runner.enable_concurrency(
                                cfg.parallel.batch_window_ms,
                                cfg.parallel.max_batch,
                            ):
                                workers = 1

                        if workers > 1 and todo:
                            logger.info("  Running %d segments with %d workers "
                                        "(batched vLLM inference).", len(todo), workers)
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
    logger.info("  DONE  processed=%d skipped=%d stale_regenerated=%d errors=%d",
                stats["processed"], stats["skipped"], stats["stale"],
                stats["errors"])
    logger.info("=" * 72)


def base_arg_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", required=True, help="Path to anticipation config YAML.")
    p.add_argument("--models", default=None, help="Comma-separated model keys (override).")
    p.add_argument("--datasets", default=None, help="Comma-separated datasets (override).")
    p.add_argument("--shard", default=None, help="'id/total' for distributed runs.")
    p.add_argument("--max-segments", type=int, default=None, help="Limit segments per dataset.")
    p.add_argument("--dry-run", action="store_true", help="Plan only; no model calls.")
    p.add_argument("--regenerate-stale", action="store_true",
                   help="Force skip_existing_policy=fingerprint: existing "
                        "outputs whose provenance fingerprint mismatches the "
                        "current prompts+config (or that predate "
                        "fingerprinting) are regenerated instead of skipped.")
    return p
