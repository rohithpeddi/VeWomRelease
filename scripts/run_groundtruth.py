"""
Generate post-PNR GROUND TRUTH via OpenRouter multimodal models.

Feeds the COMPLETE segment video (as frames) to an OpenRouter model
(e.g. MiniMax M3) and writes one ``GlobalPrediction`` JSON per segment with the
post-PNR **description**, **interactions @ 1/3 s**, and **scene graphs @ 1/3 s**
— the ground truth used to score the event / interaction / scene-graph
anticipation tasks.

Loops over ``models × datasets × segments``. Output layout mirrors the
predictors::

    <output_dir>/<model_slug>/<dataset>/<video_id>[_segN].json

Requires an OpenRouter API key in the environment::

    PowerShell:  $env:OPENROUTER_API_KEY = '<your_openrouter_api_key>'
    bash:        export OPENROUTER_API_KEY=<your_openrouter_api_key>

Run (from the UTD machine)::

    python scripts/run_groundtruth.py --config configs/anticipation/groundtruth_utd.yaml
    python scripts/run_groundtruth.py --config configs/anticipation/groundtruth_utd.yaml \
        --models minimax/minimax-m3 --datasets oops --max-segments 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from configs import set_config_path                                     # noqa: E402
from anticipation.common.log_setup import setup_logging                 # noqa: E402
from anticipation.common.timestamp_spec import load_spec_if_exists      # noqa: E402
from anticipation.groundtruth.config import GroundTruthConfig           # noqa: E402
from anticipation.groundtruth.openrouter_client import OpenRouterClient # noqa: E402
from anticipation.groundtruth.pipeline import groundtruth_pipeline as gp  # noqa: E402
from anticipation.groundtruth.segment_iter import collect_full_segments  # noqa: E402

import logging                                                          # noqa: E402

# Log under the ``anticipation`` namespace so setup_logging's handlers apply.
logger = logging.getLogger("anticipation.groundtruth.run")


def _slug(model: str) -> str:
    """OpenRouter model id → filesystem-safe folder name."""
    return model.replace("/", "__").replace(":", "_")


def _out_stem(seg) -> str:
    stem = seg.video_id
    if seg.segment_id != 0:
        stem += f"_seg{seg.segment_id}"
    return stem


def _shard(items, shard):
    if not shard:
        return items
    sid, total = shard
    return [x for i, x in enumerate(items) if i % total == sid]


def main() -> None:
    p = argparse.ArgumentParser(description="Generate post-PNR ground truth via OpenRouter.")
    p.add_argument("--config", required=True, help="Path to a groundtruth config YAML.")
    p.add_argument("--models", default=None, help="Comma-separated OpenRouter model ids (override).")
    p.add_argument("--datasets", default=None, help="Comma-separated datasets (override).")
    p.add_argument("--shard", default=None, help="'id/total' for distributed runs.")
    p.add_argument("--max-segments", type=int, default=None, help="Limit segments per dataset.")
    p.add_argument("--dry-run", action="store_true", help="Plan only; no API calls.")
    args = p.parse_args()

    set_config_path(args.config)
    cfg = GroundTruthConfig.load()

    models = args.models.split(",") if args.models else cfg.models
    datasets = args.datasets.split(",") if args.datasets else cfg.datasets
    dry_run = args.dry_run or cfg.dry_run
    shard = cfg.shard_tuple() if args.shard is None else (
        (int(args.shard.split("/")[0]), int(args.shard.split("/")[1]))
    )
    max_segments = args.max_segments if args.max_segments is not None else cfg.max_segments

    out_root = cfg.output_root()
    log_file = setup_logging(out_root, run_name="groundtruth")

    if not models:
        raise SystemExit(
            "No models configured. Set scripts.groundtruth.provider.models "
            "in the config or pass --models."
        )

    prompts = gp._load_prompts()
    client = None if dry_run else OpenRouterClient(cfg.provider)

    logger.info("=" * 72)
    logger.info("  Ground-Truth Generation (OpenRouter)")
    logger.info("  models=%s", models)
    logger.info("  datasets=%s  output=%s  dry_run=%s  shard=%s",
                datasets, out_root, dry_run, shard)
    logger.info("  log_file=%s", log_file)
    logger.info("=" * 72)

    stats = {"processed": 0, "skipped": 0, "errors": 0}

    for model in models:
        for dataset in datasets:
            segments = _shard(collect_full_segments(cfg, dataset), shard)
            if max_segments:
                segments = segments[:max_segments]
            out_dir = out_root / _slug(model) / dataset
            out_dir.mkdir(parents=True, exist_ok=True)
            logger.info("  %s/%s: %d segments", _slug(model), dataset, len(segments))

            # Shared post-PNR timestamps (align GT with predictions).
            ts_spec = (
                load_spec_if_exists(cfg.timestamp_spec_dir(), dataset)
                if cfg.timestamps.use else None
            )
            if ts_spec is not None:
                logger.info("  timestamp spec loaded: %d segments (%s)",
                            len(ts_spec), cfg.timestamp_spec_dir())
            elif cfg.timestamps.use:
                logger.warning(
                    "  NO TIMESTAMP SPEC found (timestamps.use=true, "
                    "spec_dir=%s) — GT will derive its own window and may NOT "
                    "align with the predictors' timestamps. Set "
                    "scripts.groundtruth.timestamps.spec_dir to the "
                    "anticipation timestamp_specs directory.",
                    cfg.timestamp_spec_dir(),
                )
            else:
                logger.info("  no timestamp spec — deriving window from horizon policy")

            for i, seg in enumerate(segments):
                out_file = out_dir / f"{_out_stem(seg)}.json"
                if cfg.skip_existing and out_file.exists():
                    stats["skipped"] += 1
                    continue
                if dry_run:
                    logger.info("    [%d/%d] -> %s (dry)", i + 1, len(segments), out_file.name)
                    continue

                t0 = time.time()
                try:
                    logger.info("    [%d/%d] %s (video=%s seg=%d)...",
                                i + 1, len(segments), out_file.name,
                                seg.video_id, seg.segment_id)
                    seg_spec = ts_spec.get(seg.video_id, seg.segment_id) if ts_spec else None
                    # Per-segment raw-response cache: re-runs re-bill only the
                    # calls that failed, not the whole segment.
                    raw_dir = out_dir / "_raw" / _out_stem(seg)
                    pred = gp.run_segment(client, cfg, model, seg, prompts,
                                          seg_spec=seg_spec, raw_cache_dir=raw_dir)
                    if getattr(pred, "mode", "") == "parse_error":
                        stats["errors"] += 1
                        logger.error("    [%d/%d] Parse error for %s — not written "
                                     "(successful chunks cached under %s).",
                                     i + 1, len(segments), out_file.name, raw_dir)
                        continue
                    with open(out_file, "w", encoding="utf-8") as f:
                        json.dump(pred.to_dict(), f, indent=2, ensure_ascii=False)
                    stats["processed"] += 1
                    logger.info("    [%d/%d] Finished %s (%.1fs)",
                                i + 1, len(segments), out_file.name, time.time() - t0)
                except Exception as exc:
                    stats["errors"] += 1
                    logger.error("    [%d/%d] ERROR %s: %s",
                                 i + 1, len(segments), out_file.name, exc, exc_info=True)

    logger.info("=" * 72)
    logger.info("  DONE  processed=%d skipped=%d errors=%d",
                stats["processed"], stats["skipped"], stats["errors"])
    logger.info("=" * 72)


if __name__ == "__main__":
    main()
