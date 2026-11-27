"""
run_scoring — score generated continuations against original videos (axes A–I).

Consumes per-video tool caches produced by ``evaluation.run_tools`` for the
original videos and one generation setting, matches video pairs by segment
stem, and writes a per-video + aggregate scores JSON.

Usage::

    # Open-source scheme (suffix-partitioned, same cache dir):
    python -m evaluation.run_scoring \\
        --original-cache ~/VideoWorldOODCache/oops \\
        --generated-cache ~/VideoWorldOODCache/oops \\
        --setting zero_shot \\
        --segments-root /data/.../segments/oops \\
        --gen-fps 16 \\
        --output scores_oops_zero_shot.json

    # Closed-source scheme (setting/model-partitioned generated caches):
    python -m evaluation.run_scoring \\
        --original-cache /data/.../ClosedVideoWorldOODCache/oops \\
        --generated-cache /data/.../ClosedVideoWorldOODCache/textual_anticipation/wan2.7/oops \\
        --setting textual_anticipation \\
        --anticipation-dir outputs/anticipation/textual/oops \\
        --segments-root /data/.../segments/oops \\
        --output scores_oops_wan27_textual.json

When ``--original-cache`` and ``--generated-cache`` point at the same
directory, originals are the ``*_original`` cache dirs and generated the
``*_gen_<iter>`` dirs (open-source suffix scheme). Scoring is explicitly
single-generation-per-stem: use ``--iteration N`` to select one iteration
when multiple generated caches exist. Otherwise every cache dir on each
side participates and matching is by segment stem.

See setup/METRICS.md for metric definitions and setup/RUN_METRICS.md for
the full workflow.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from configs import set_config_path
from evaluation.scoring import cache_io
from evaluation.scoring.aggregate import load_weights, score_video_pair
from evaluation.scoring.anchors import (
    VALID_ROLES as ANCHOR_ROLES,
    anchors_sha256,
    load_anchors,
    summarise_anchoring,
)
from evaluation.scoring.common import safe_mean
from evaluation.scoring.context import build_context
from evaluation.run_setting_comparison import cluster_of

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent

# Version of the score-report contract: bump on any change to how axes,
# headlines, coverage or gating are computed (weights CONTENT is tracked
# separately via provenance.weights_sha256). Comparison tools refuse to
# mix reports with different schema versions.
SCORE_SCHEMA_VERSION = "4.0"


def _provenance(
    weights_path: Path, anchors_path: Optional[Path] = None
) -> Dict[str, Any]:
    """Reproducibility stamp for every scores JSON: what code and what
    weights produced these numbers. A report whose git_sha is missing or
    whose git_dirty is true cannot be tied to a commit — treat its
    numbers as preliminary."""
    prov: Dict[str, Any] = {
        "scored_at_utc": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
    }
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=str(_REPO_ROOT), timeout=10,
        )
        if r.returncode == 0:
            prov["git_sha"] = r.stdout.strip()
        r = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True,
            text=True, cwd=str(_REPO_ROOT), timeout=10,
        )
        if r.returncode == 0:
            prov["git_dirty"] = bool(r.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        if weights_path and Path(weights_path).exists():
            prov["weights_sha256"] = hashlib.sha256(
                Path(weights_path).read_bytes()
            ).hexdigest()
    except OSError:
        pass
    # Anchored and unanchored reports are on different scales; the
    # anchors content hash is part of the comparison compat key.
    prov["anchors_sha256"] = anchors_sha256(anchors_path)
    return prov


# ---------------------------------------------------------------------------
# Pair discovery
# ---------------------------------------------------------------------------


def discover_pairs(
    original_cache: Path,
    generated_cache: Path,
    iteration: Optional[int],
) -> List[Tuple[str, str]]:
    """One ``(original_id, generated_id)`` pair per segment stem.

    Multiple generated caches for the same stem are rejected rather than
    silently collapsed. Select exactly one open-source cache generation
    with ``iteration``.
    """
    same_root = original_cache.resolve() == generated_cache.resolve()
    orig_ids = cache_io.discover_videos(original_cache)
    gen_ids = cache_io.discover_videos(generated_cache)

    if same_root:
        originals = [v for v in orig_ids if v.endswith("_original")]
        if iteration is not None:
            generated = [v for v in gen_ids if v.endswith(f"_gen_{iteration}")]
        else:
            generated = [v for v in gen_ids if "_gen_" in v]
    else:
        originals = [v for v in orig_ids if v.endswith("_original")] or orig_ids
        generated = [v for v in gen_ids if not v.endswith("_original")]

    gens_by_stem: Dict[str, List[str]] = defaultdict(list)
    for generated_id in generated:
        gens_by_stem[cache_io.stem_of(generated_id)].append(generated_id)
    duplicates = {
        stem: ids for stem, ids in gens_by_stem.items() if len(ids) > 1
    }
    if duplicates:
        examples = ", ".join(
            f"{stem} ({len(ids)})"
            for stem, ids in sorted(duplicates.items())[:5]
        )
        hint = (
            " Pass --iteration N to select one _gen_N cache."
            if same_root and iteration is None
            else ""
        )
        raise ValueError(
            "Single-generation scoring requires exactly one generated "
            f"cache per stem; found duplicates: {examples}.{hint}"
        )

    return cache_io.match_pairs(originals, generated)


def mismatch_pairs(
    pairs: List[Tuple[str, str]], shift: int = 1
) -> List[Tuple[str, str]]:
    """Re-pair every original with the generated cache of ANOTHER stem.

    Anchor role ``floor_mismatch``: the generated video of a different
    segment carries no information about this original's future, so its
    score is the unrelated-content floor. Partners are taken ``shift``
    positions along the stem-sorted list, advancing further when the
    candidate comes from the same source video (``cluster_of``) so the
    floor is not measured against a sibling segment of the same clip.
    """
    n = len(pairs)
    if n < 2:
        return []
    ordered = sorted(pairs, key=lambda p: cache_io.stem_of(p[0]))
    out: List[Tuple[str, str]] = []
    for i, (orig_id, _) in enumerate(ordered):
        own = cluster_of(cache_io.stem_of(orig_id))
        for k in range(max(1, shift), max(1, shift) + n - 1):
            cand = ordered[(i + k) % n]
            if cand[0] == orig_id:
                continue
            if cluster_of(cache_io.stem_of(cand[0])) != own:
                out.append((orig_id, cand[1]))
                break
        else:
            logger.warning("No cross-cluster mismatch partner for %s — "
                           "excluded from the floor.", orig_id)
    return out


# ---------------------------------------------------------------------------
# Aggregation over videos
# ---------------------------------------------------------------------------


def _aggregate_reports(reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    axis_values: Dict[str, List[float]] = defaultdict(list)
    headline_values: Dict[str, List[float]] = defaultdict(list)
    metric_values: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    axis_cov_values: Dict[str, List[float]] = defaultdict(list)
    gate_counts: Dict[str, int] = defaultdict(int)

    for rep in reports:
        for axis, score in rep.get("axis_scores", {}).items():
            if score is not None:
                axis_values[axis].append(score)
        for name, value in rep.get("headlines", {}).items():
            if isinstance(value, (int, float)):
                headline_values[name].append(float(value))
        for axis, metrics in rep.get("axes", {}).items():
            for mname, entry in metrics.items():
                if isinstance(entry, dict) and entry.get("score") is not None:
                    metric_values[axis][mname].append(float(entry["score"]))
        for axis, cov in (rep.get("axis_coverage") or {}).items():
            if isinstance(cov, (int, float)):
                axis_cov_values[axis].append(float(cov))
        for axis in (rep.get("gated_axes") or {}):
            gate_counts[axis] += 1

    return {
        "num_videos": len(reports),
        "mean_headlines": {k: safe_mean(v) for k, v in headline_values.items()},
        # Each mean has its own denominator (a pair contributes only when
        # the value is non-None) — report the n so means over 55 pairs
        # and means over 66 pairs are not read as the same population.
        "headline_n": {k: len(v) for k, v in sorted(headline_values.items())},
        "mean_axis_scores": {k: safe_mean(v) for k, v in sorted(axis_values.items())},
        "axis_n": {k: len(v) for k, v in sorted(axis_values.items())},
        "mean_axis_coverage": {
            k: safe_mean(v) for k, v in sorted(axis_cov_values.items())
        },
        "gated_axis_counts": dict(sorted(gate_counts.items())),
        "mean_metric_scores": {
            axis: {m: safe_mean(v) for m, v in sorted(metrics.items())}
            for axis, metrics in sorted(metric_values.items())
        },
        "metric_n": {
            axis: {m: len(v) for m, v in sorted(metrics.items())}
            for axis, metrics in sorted(metric_values.items())
        },
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score generated continuations vs originals (axes A-I).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--original-cache", type=Path, required=True,
                        help="Cache dir holding the original videos' per-video cache folders.")
    parser.add_argument("--generated-cache", type=Path, required=True,
                        help="Cache dir holding the generated videos' per-video cache folders.")
    parser.add_argument("--setting", type=str, default="",
                        help="Generation setting label (zero_shot | textual_anticipation | ...).")
    parser.add_argument("--output", type=str, required=True,
                        help="Output JSON path for the scores report.")
    parser.add_argument("--segments-root", type=Path, default=None,
                        help="Segments root containing <segment>/metadata.json "
                             "(pnr_frame_relative + fps for temporal alignment).")
    parser.add_argument("--anticipation-dir", type=Path, default=None,
                        help="Dir with <segment>_anticipation.json prompt files (axis F).")
    parser.add_argument("--gen-fps", type=float, default=16.0,
                        help="FALLBACK generation fps, used only when the "
                             "generated cache has no alignment.json "
                             "(Wan: 16, LTX: 24; closed models vary).")
    parser.add_argument("--comparison-mode", type=str, default=None,
                        choices=["future_only", "full_video"],
                        help="FALLBACK comparison mode for pairs without an "
                             "alignment.json: future_only compares the "
                             "generated future vs post-PNR original "
                             "(open-source models); full_video compares "
                             "whole videos (closed models). Cache-side "
                             "alignment.json always wins.")
    parser.add_argument("--require-exact", action="store_true",
                        help="Skip pairs whose alignment is not exact "
                             "(missing alignment.json / inferred fields).")
    parser.add_argument("--iteration", type=int, default=None,
                        help="Select the single generated cache to score "
                             "(open-source _gen_<N> suffix). Required when "
                             "more than one iteration exists for a stem.")
    parser.add_argument("--weights", type=Path,
                        default=Path("configs/evaluation/scoring_weights.yaml"),
                        help="Scoring weights YAML (missing file → built-in defaults).")
    parser.add_argument("--video-ids", nargs="*", default=None,
                        help="Only score segments whose stem contains one of these substrings.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Score at most N pairs.")
    parser.add_argument("--use-clip-text", action="store_true",
                        help="Use the CLIP text encoder for axis F (needs GPU + weights); "
                             "default falls back to lexical caption matching.")
    parser.add_argument("--config", type=str, default=None,
                        help="Evaluation config YAML (needed with --use-clip-text to "
                             "resolve model_dir).")
    parser.add_argument("--future-window-skip-frames", type=int, default=0,
                        help="Exclude the first N GENERATED frames after the "
                             "PNR position from the compared window (e.g. "
                             "the first generation chunk, so inference-time "
                             "plugins that act only across chunk boundaries "
                             "are scored where they can act). Added to "
                             "--future-window-skip-s.")
    parser.add_argument("--future-window-skip-s", type=float, default=0.0,
                        help="Same as --future-window-skip-frames, in "
                             "seconds on the generated clock.")
    parser.add_argument("--anchors", type=Path, default=None,
                        help="Anchors JSON from scripts/build_anchors.py: "
                             "renormalise every metric between the "
                             "segment's measured floor and ceiling before "
                             "aggregation (evaluation/scoring/anchors.py).")
    parser.add_argument("--anchor-role", type=str, default=None,
                        choices=list(ANCHOR_ROLES),
                        help="Score an ANCHOR cell (never pass --anchors "
                             "with this): ceiling = re-encoded original, "
                             "floor_frozen = frozen context frame (both "
                             "built by scripts/build_anchor_videos.py and "
                             "cached like any generation), floor_mismatch "
                             "= every original paired with another stem's "
                             "generated cache from --generated-cache.")
    parser.add_argument("--mismatch-shift", type=int, default=1,
                        help="floor_mismatch: partner offset along the "
                             "stem-sorted list (advanced past same-source "
                             "siblings automatically).")
    args = parser.parse_args(argv)
    # Pre-rename arm names ("cinematic") -> "baseline"; input dirs fall back
    # to their pre-rename spelling (configs/setting_aliases.py).
    from configs.setting_aliases import apply_cli_aliases
    apply_cli_aliases(args)

    if args.anchors is not None and args.anchor_role:
        parser.error("--anchors cannot be combined with --anchor-role "
                     "(anchor cells are scored raw).")
    if args.future_window_skip_frames < 0 or args.future_window_skip_s < 0:
        parser.error("window skip must be non-negative")

    if args.config:
        set_config_path(args.config)

    for path, name in ((args.original_cache, "original"), (args.generated_cache, "generated")):
        if not path.exists():
            logger.error("%s cache not found: %s", name, path)
            return 1

    weights = load_weights(args.weights)
    if args.use_clip_text:
        weights.setdefault("metric_params", {})["use_clip_text"] = True
    anchors: Optional[Dict[str, Any]] = None
    if args.anchors is not None:
        try:
            anchors = load_anchors(args.anchors)
        except (OSError, ValueError, json.JSONDecodeError) as e:
            logger.error("Cannot load anchors %s: %s", args.anchors, e)
            return 1
        logger.info("Anchoring against %s (%d stems, roles %s).",
                    args.anchors, anchors.get("num_stems", 0),
                    sorted(anchors.get("roles", {})))

    try:
        pairs = discover_pairs(args.original_cache, args.generated_cache, args.iteration)
    except ValueError as e:
        logger.error("%s", e)
        return 1
    if args.video_ids:
        pairs = [
            (o, g) for o, g in pairs
            if any(sub in cache_io.stem_of(o) for sub in args.video_ids)
        ]
    if args.anchor_role == "floor_mismatch":
        pairs = mismatch_pairs(pairs, args.mismatch_shift)
        logger.info("floor_mismatch: %d cross-stem pairs.", len(pairs))
    if args.limit:
        pairs = pairs[: args.limit]
    logger.info("Matched %d (original, generated) pairs.", len(pairs))
    if not pairs:
        logger.error("No matching video pairs found — check cache dirs and suffixes.")
        return 1

    reports: List[Dict[str, Any]] = []
    skipped_inexact = 0
    skipped_short_window = 0
    modes_seen = set()
    failed_stems: List[str] = []
    window_skip = (args.future_window_skip_frames, args.future_window_skip_s)
    for orig_id, gen_id in pairs:
        stem = cache_io.stem_of(orig_id)
        logger.info("Scoring %s  (%s <-> %s)", stem, orig_id, gen_id)
        seg_meta = cache_io.load_segment_metadata(args.segments_root, stem)
        prompts = cache_io.load_anticipation_prompts(args.anticipation_dir, stem)
        gen_dir = args.generated_cache / gen_id
        align_meta = cache_io.load_alignment_meta(gen_dir)
        if args.anchor_role == "floor_mismatch" and align_meta:
            # The partner's sidecar describes ITS segment: keep only the
            # generation-side facts (mode, prepended context, fps); the
            # PNR and original fps must come from THIS stem's metadata.
            align_meta = {
                k: v for k, v in align_meta.items()
                if k not in ("pnr_frame_relative", "orig_fps", "stem")
            }
            align_meta["source"] = "floor_mismatch"
        if not align_meta and args.comparison_mode:
            # CLI fallback: full_video is exact by construction
            # (gen_start=0 by definition); future_only without a sidecar
            # has an unknown context offset.
            align_meta = {
                "comparison_mode": args.comparison_mode,
                "gen_start": 0,
                "exact": args.comparison_mode == "full_video",
                "source": "cli_fallback",
            }
        ctx = build_context(
            stem=stem,
            orig_dir=args.original_cache / orig_id,
            gen_dir=gen_dir,
            seg_meta=seg_meta,
            gen_fps=args.gen_fps,
            params=dict(weights.get("metric_params", {})),
            prompts=prompts,
            setting=args.setting,
            align_meta=align_meta or None,
            window_skip_gen_frames=window_skip[0],
            window_skip_s=window_skip[1],
        )
        if args.require_exact and not ctx.align.exact:
            logger.warning("Skipping %s: alignment not exact "
                           "(--require-exact).", stem)
            skipped_inexact += 1
            continue
        if ctx.align.window_skip_gen > 0 and not ctx.align.pairs:
            logger.warning("Skipping %s: no generated frames past the "
                           "window skip (%d frames).", stem,
                           ctx.align.window_skip_gen)
            skipped_short_window += 1
            continue
        modes_seen.add(ctx.align.mode)
        if len(modes_seen) > 1:
            logger.error(
                "Mixed comparison modes in one scoring run (%s) — scores "
                "are not comparable across modes. Score open-source and "
                "closed-model outputs in separate runs.",
                sorted(modes_seen),
            )
            return 1
        try:
            rep = score_video_pair(ctx, weights, anchors=anchors)
            rep["generated_id"] = gen_id
            reports.append(rep)
        except Exception:
            logger.exception("Scoring failed for %s — skipping.", stem)
            failed_stems.append(stem)

    aggregate = _aggregate_reports(reports)
    n_exact = sum(
        1 for r in reports if (r.get("alignment") or {}).get("exact")
    )
    aggregate["exact_alignment_fraction"] = (
        n_exact / len(reports) if reports else None
    )
    if anchors is not None:
        aggregate["anchoring"] = summarise_anchoring(reports)
    payload = {
        "setting": args.setting,
        "original_cache": str(args.original_cache),
        "generated_cache": str(args.generated_cache),
        "gen_fps": args.gen_fps,
        "comparison_mode": sorted(modes_seen)[0] if modes_seen else None,
        # Compared-window contract — part of the comparison compat key.
        "window": {
            "skip_gen_frames": args.future_window_skip_frames,
            "skip_s": args.future_window_skip_s,
        },
        "anchor_role": args.anchor_role,
        "anchors_file": str(args.anchors) if args.anchors else None,
        "skipped_inexact": skipped_inexact,
        "skipped_short_window": skipped_short_window,
        # Pairs dropped by a scoring exception — previously invisible in
        # the payload, so a cell could silently lose stems.
        "scoring_failures": len(failed_stems),
        "failed_stems": failed_stems,
        "weights_file": str(args.weights),
        "scorer_schema_version": SCORE_SCHEMA_VERSION,
        "provenance": _provenance(args.weights, args.anchors),
        "generation_protocol": {
            "samples_per_stem": 1,
            "selected_iteration": args.iteration,
        },
        "aggregate": aggregate,
        "videos": reports,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    logger.info("Scores written to %s", out_path)

    logger.info("=" * 64)
    logger.info("SCORING SUMMARY — setting=%s  videos=%d", args.setting, len(reports))
    for name, value in (aggregate.get("mean_headlines") or {}).items():
        if value is not None:
            logger.info("  %-24s %.4f", name, value)
    for axis, value in (aggregate.get("mean_axis_scores") or {}).items():
        if value is not None:
            logger.info("  axis %-19s %.4f", axis, value)
    logger.info("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
