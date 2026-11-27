"""
run_module_scores — compact per-module matching scores for video pairs.

Instead of retaining the complete per-video tool outputs, this computes one
matching score per perception module (optical flow, scene flow, point
tracks, pose, objects, scene graph, ...) for every matched
(original, generated) pair and writes a single compact JSON. Optionally
prunes the heavy raw artifacts (per-frame depth ``.npy``, CLIP feature
matrices, mask RLEs, viz PNGs) afterwards.

Pair discovery, temporal alignment and metric implementations are shared
with ``evaluation.run_scoring`` — this is a per-module regrouping of the
same paired metrics, not a new metric family.

Usage::

    # Open-source scheme (suffix-partitioned, same cache dir):
    python -m evaluation.run_module_scores \\
        --original-cache ~/VideoWorldOODCache/oops \\
        --generated-cache ~/VideoWorldOODCache/oops \\
        --setting zero_shot \\
        --segments-root /data/.../segments/oops \\
        --gen-fps 16 \\
        --output module_scores_oops_zero_shot.json

    # After scoring, free the heavy artifacts of the generated caches:
    python -m evaluation.run_module_scores ... --prune generated

``--prune generated`` prunes only the generated-side cache dirs;
``--prune all`` also prunes the originals. Prune originals only when no
further setting/iteration will be scored against them, and never before
the tool pipeline (steps 4/13 need depth_maps) or full axis scoring
(axis B needs clip_features) has finished.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from configs import set_config_path
from evaluation.run_scoring import discover_pairs
from evaluation.scoring import cache_io
from evaluation.scoring.aggregate import load_weights
from evaluation.scoring.common import safe_mean
from evaluation.scoring.context import build_context
from evaluation.scoring.module_scores import compute_module_scores, prune_heavy_artifacts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _aggregate(pair_reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Mean module score across pairs (None-safe)."""
    values: Dict[str, List[float]] = defaultdict(list)
    for rep in pair_reports:
        for module, entry in rep.get("modules", {}).items():
            score = entry.get("score")
            if isinstance(score, (int, float)):
                values[module].append(float(score))
    return {
        "num_pairs": len(pair_reports),
        "mean_module_scores": {m: safe_mean(v) for m, v in sorted(values.items())},
        "num_scored": {m: len(v) for m, v in sorted(values.items())},
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Per-module matching scores for (original, generated) video pairs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--original-cache", type=Path, required=True,
                        help="Cache dir holding the original videos' per-video cache folders.")
    parser.add_argument("--generated-cache", type=Path, required=True,
                        help="Cache dir holding the generated videos' per-video cache folders.")
    parser.add_argument("--setting", type=str, default="",
                        help="Generation setting label (zero_shot | textual_anticipation | ...).")
    parser.add_argument("--output", type=str, required=True,
                        help="Output JSON path for the module scores report.")
    parser.add_argument("--segments-root", type=Path, default=None,
                        help="Segments root containing <segment>/metadata.json "
                             "(pnr_frame_relative + fps for temporal alignment).")
    parser.add_argument("--gen-fps", type=float, default=16.0,
                        help="Generation fps (Wan: 16, LTX: 24; closed models vary).")
    parser.add_argument("--iteration", type=int, default=None,
                        help="Select the single generated cache to score (open-source _gen_<N> suffix).")
    parser.add_argument("--weights", type=Path,
                        default=Path("configs/evaluation/scoring_weights.yaml"),
                        help="Scoring weights YAML — only metric_params are used here.")
    parser.add_argument("--video-ids", nargs="*", default=None,
                        help="Only score segments whose stem contains one of these substrings.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Score at most N pairs.")
    parser.add_argument("--no-details", action="store_true",
                        help="Write only per-module scores, omit per-metric detail entries.")
    parser.add_argument("--prune", choices=("none", "generated", "all"), default="none",
                        help="After scoring, delete heavy raw artifacts (depth_maps/, "
                             "clip_features/, viz/, mask RLEs) from the scored cache dirs. "
                             "'generated' prunes only the generated side; 'all' also prunes "
                             "originals. IRREVERSIBLE — see module docstring for caveats.")
    parser.add_argument("--config", type=str, default=None,
                        help="Evaluation config YAML override.")
    args = parser.parse_args(argv)
    # Pre-rename arm names ("cinematic") -> "baseline"; input dirs fall back
    # to their pre-rename spelling (configs/setting_aliases.py).
    from configs.setting_aliases import apply_cli_aliases
    apply_cli_aliases(args)

    if args.config:
        set_config_path(args.config)

    for path, name in ((args.original_cache, "original"), (args.generated_cache, "generated")):
        if not path.exists():
            logger.error("%s cache not found: %s", name, path)
            return 1

    weights = load_weights(args.weights)
    metric_params = dict(weights.get("metric_params", {}))

    try:
        pairs = discover_pairs(
            args.original_cache, args.generated_cache, args.iteration,
        )
    except ValueError as e:
        logger.error("%s", e)
        return 1
    if args.video_ids:
        pairs = [
            (o, g) for o, g in pairs
            if any(sub in cache_io.stem_of(o) for sub in args.video_ids)
        ]
    if args.limit:
        pairs = pairs[: args.limit]

    logger.info("Matched %d (original, generated) pairs.", len(pairs))
    if not pairs:
        logger.error("No matching video pairs found — check cache dirs and suffixes.")
        return 1

    pair_reports: List[Dict[str, Any]] = []
    for orig_id, gen_id in pairs:
        stem = cache_io.stem_of(orig_id)
        logger.info("Module scores: %s  (%s <-> %s)", stem, orig_id, gen_id)
        seg_meta = cache_io.load_segment_metadata(args.segments_root, stem)
        ctx = build_context(
            stem=stem,
            orig_dir=args.original_cache / orig_id,
            gen_dir=args.generated_cache / gen_id,
            seg_meta=seg_meta,
            gen_fps=args.gen_fps,
            params=metric_params,
            setting=args.setting,
        )
        try:
            modules = compute_module_scores(ctx, include_details=not args.no_details)
        except Exception:
            logger.exception("Module scoring failed for %s — skipping.", stem)
            continue
        pair_reports.append({
            "stem": stem,
            "original_video_id": orig_id,
            "generated_video_id": gen_id,
            "alignment": {
                "pnr_frame": ctx.align.pnr_frame,
                "orig_fps": ctx.align.orig_fps,
                "gen_fps": ctx.align.gen_fps,
                "num_aligned_frames": len(ctx.align.pairs),
                "exact": ctx.align.exact,
            },
            "modules": modules,
        })

    aggregate = _aggregate(pair_reports)
    payload = {
        "setting": args.setting,
        "original_cache": str(args.original_cache),
        "generated_cache": str(args.generated_cache),
        "gen_fps": args.gen_fps,
        "aggregate": aggregate,
        "pairs": pair_reports,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    logger.info("Module scores written to %s", out_path)

    # -- Optional pruning of heavy artifacts (only for successfully scored pairs)
    if args.prune != "none":
        scored = {(r["original_video_id"], r["generated_video_id"]) for r in pair_reports}
        freed = 0
        for orig_id, gen_id in scored:
            freed += prune_heavy_artifacts(args.generated_cache / gen_id)
            if args.prune == "all":
                freed += prune_heavy_artifacts(args.original_cache / orig_id)
        logger.info("Pruned heavy artifacts: %.1f MB freed across %d pair(s).",
                    freed / 1e6, len(scored))

    logger.info("=" * 64)
    logger.info("MODULE SCORE SUMMARY — setting=%s  pairs=%d",
                args.setting, len(pair_reports))
    for module, value in (aggregate.get("mean_module_scores") or {}).items():
        n = aggregate.get("num_scored", {}).get(module, 0)
        logger.info("  %-20s %s  (n=%d)",
                    module, f"{value:.4f}" if value is not None else "  n/a", n)
    logger.info("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
