"""
Aggregation — metric → axis → headline composition with YAML weights.

Axis scores are weighted means over applicable metrics. Missing evidence
invalidates a score by default; explicitly not-applicable metrics are
excluded. coverage.allow_partial enables exploratory renormalisation.

Headlines:
- ``fidelity``     — how closely the generation matches what actually
  happened (paired axes: B, C, D, E, H_paired, I).
- ``plausibility`` — is the generation a coherent video at all
  (reference-free axes: A, G, H_internal).
- ``composite``    — weighted blend of the two.
Axis F is reported as a diagnostic, outside both headlines, because it
scores the text conditioning rather than the video itself.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

from evaluation.scoring import (
    axis_a_quality,
    axis_b_semantic,
    axis_c_entity,
    axis_d_dynamics,
    axis_e_relational,
    axis_f_text,
    axis_j_pixel,
    axis_k_vjepa,
    axis_l_consistency,
)
from evaluation.scoring.alignment import MODE_FULL_VIDEO, slice_facts_post_pnr
from evaluation.scoring.anchors import apply_anchors, headline_jnd
from evaluation.scoring.axes_ghi import compute_ghi
from evaluation.scoring.common import safe_mean
from evaluation.scoring.context import VideoPairContext
from evaluation.scoring.skill_sweeper import SWEEP_TOOLS

logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS: Dict[str, Any] = {
    "metric_params": {
        "clip_divergence_tau": 0.80,
        "divergence_patience": 3,
        "caption_stride": 8,
        "center_error_norm": 0.25,
        "pose_kp_conf_min": 0.3,
        "pose_error_norm": 0.5,
        "tau_event_s": 1.0,
        "contact_onset_tolerance_s": 0.5,
        "instance_iou_floor": 0.1,
        "ade_scale": 0.1,
        "pose_pck_thresh": 0.1,
        "boundary_lpips_tau": 0.2,
        "boundary_change_tau": 0.05,
        "use_clip_text": False,
        "clip_text_sim_range": [0.10, 0.35],
        "max_pairs": 40,
        "max_triples": 30,
        "max_screens_per_object": 2,
    },
    "axis_metric_weights": {
        "A": {"quality_absolute": 0.5, "quality_retention": 0.5},
        "B": {
            "clip_trajectory_similarity": 0.35,
            "divergence_horizon": 0.25,
            "video_caption_agreement": 0.20,
            "frame_caption_agreement": 0.10,
            "action_keyword_overlap": 0.10,
            # New anticipation metrics — reported but unweighted by
            # default; scoring_weights_v2.yaml enables them.
            "clip_horizon_auc": 0.0,
        },
        "C": {
            "object_presence_f1": 0.30,
            "geometric_agreement": 0.25,
            "visibility_agreement": 0.15,
            "material_agreement": 0.15,
            "size_3d_agreement": 0.15,
            "instance_iou": 0.0,
            "count_mae": 0.0,
        },
        "D": {
            "track_similarity": 0.20,
            "flow_consistency": 0.20,
            "scene_flow_agreement": 0.15,
            "motion_profile_correlation": 0.15,
            "global_motion_ratio": 0.10,
            "camera_agreement": 0.10,
            "pose_fidelity": 0.10,
            "ade_2d": 0.0,
            "fde_2d": 0.0,
            "flow_angular_error": 0.0,
            "flow_magnitude_ratio": 0.0,
            "scene_flow_epe": 0.0,
            "scene_flow_angular": 0.0,
            "speed_mae": 0.0,
            "accel_mae": 0.0,
            "jerk_ratio": 0.0,
            "path_length_ratio": 0.0,
            "camera_rotation_geodesic": 0.0,
            "pose_pck": 0.0,
            "pose_oks": 0.0,
        },
        "E": {
            "scene_graph_triple_f1": 0.30,
            "scene_graph_vlm_f1": 0.10,
            "rcc8_frame_agreement": 0.25,
            "contact_event_score": 0.35,
            "contact_precision": 0.0,
            "contact_f1": 0.0,
            "contact_duration_iou": 0.0,
            "event_order_score": 0.0,
        },
        "F": {
            "prompt_adherence_gen": 0.50,
            "prompt_correctness_orig": 0.25,
            "conditioning_realisation": 0.25,
        },
        "G": {
            "permanence_occlusion": 0.5,
            "continuity_conservation": 0.5,
        },
        "H_internal": {
            "rcc8_composition_consistency": 0.4,
            "cng_transition_legality": 0.6,
        },
        "H_paired": {
            "rcc8_trajectory_similarity": 1.0,
        },
        "I": {
            "verdict_agreement": 0.45,
            "depth_ordering_concordance": 0.15,
            "topology_forecast_agreement": 0.15,
            "material_consistency": 0.25,
        },
        # Axis J (pixel/perceptual, from the optional step-20 cache).
        # Reported but excluded from headlines by default — enable via
        # scoring_weights_v2.yaml.
        "J": {
            "lpips_future": 0.35,
            "ssim_future": 0.20,
            "tlp_ratio": 0.15,
            "boundary_lpips": 0.20,
            "boundary_change": 0.10,
        },
        # Axis K (V-JEPA 2 embedding distance, from the optional step-21
        # cache). Reported but excluded from headlines by default —
        # enable via scoring_weights_v2.yaml.
        "K": {
            "vjepa2_similarity": 0.5,
            "vjepa2_global_distance": 0.3,
            "vjepa2_horizon_auc": 0.2,
        },
        # Axis L (long-range self-consistency, original-normalised).
        # Reported but excluded from headlines by default — enable via
        # scoring_weights_v3_ablation.yaml. This is the axis that sees
        # what the inference-time plugins change (identity drift, chunk
        # boundary snaps, flicker) without rewarding static output.
        "L": {
            "clip_longrange_drift_match": 0.4,
            "clip_adjacent_jump_match": 0.3,
            "vjepa2_longrange_drift_match": 0.3,
        },
    },
    "headline_axis_weights": {
        "fidelity": {"B": 0.25, "C": 0.20, "D": 0.20, "E": 0.15, "H_paired": 0.05, "I": 0.15, "J": 0.0, "K": 0.0, "L": 0.0},
        "plausibility": {"A": 0.40, "G": 0.40, "H_internal": 0.20},
    },
    "composite": {"fidelity": 0.5, "plausibility": 0.5},
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_weights(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load scoring weights, deep-merged over the built-in defaults."""
    if path is None:
        return DEFAULT_WEIGHTS
    path = Path(path)
    if not path.exists():
        logger.warning("Weights file %s not found — using defaults.", path)
        return DEFAULT_WEIGHTS
    with open(path, "r", encoding="utf-8") as f:
        override = yaml.safe_load(f) or {}
    return _deep_merge(DEFAULT_WEIGHTS, override)


def _axis_score(
    metrics: Dict[str, Any], metric_weights: Dict[str, float],
    require_complete: bool = True,
) -> Tuple[Optional[float], Optional[float]]:
    """Weighted mean of the available metric scores (None-safe).

    Returns ``(score, coverage)`` where coverage is the fraction of the
    axis's intended (nonzero) weight that was actually available. Two
    pairs with the same nominal axis score can rest on very different
    effective weight vectors — coverage makes that visible, and lets a
    ``coverage.min_axis`` threshold gate scores built on too little.
    """
    num, den = 0.0, 0.0
    total = sum(float(w) for name, w in metric_weights.items()
                if float(w) > 0 and metrics.get(name, {}).get("status") != "not_applicable")
    for name, weight in metric_weights.items():
        if weight <= 0:
            continue
        entry = metrics.get(name)
        if not isinstance(entry, dict):
            continue
        score = entry.get("score")
        if entry.get("status") in ("not_applicable", "missing", "failed"):
            continue
        if score is None or not math.isfinite(float(score)):
            continue
        if float(entry.get("evidence_coverage", 1.0)) < 1.0 - 1e-9 and require_complete:
            continue
        num += float(weight) * float(score)
        den += float(weight)
    if den <= 0:
        return None, (0.0 if total > 0 else None)
    coverage = den / total if total > 0 else None
    return (None if require_complete and den < total - 1e-9 else num / den), coverage


def _headline(
    axis_scores: Dict[str, Optional[float]], axis_weights: Dict[str, float],
    require_complete: bool = True,
) -> Tuple[Optional[float], Optional[float]]:
    """Weighted mean over available axes; returns (score, coverage)."""
    num, den = 0.0, 0.0
    total = sum(float(w) for w in axis_weights.values() if float(w) > 0)
    for axis, weight in axis_weights.items():
        if weight <= 0:
            continue
        s = axis_scores.get(axis)
        if s is None or not math.isfinite(float(s)):
            continue
        num += float(weight) * s
        den += float(weight)
    if den <= 0:
        return None, (0.0 if total > 0 else None)
    coverage = den / total if total > 0 else None
    return (None if require_complete and den < total - 1e-9 else num / den), coverage


def score_video_pair(
    ctx: VideoPairContext,
    weights: Dict[str, Any],
    anchors: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute all axes and headlines for one (original, generated) pair.

    With ``anchors`` (see ``evaluation.scoring.anchors``) every metric
    score is renormalised between the segment's measured floor and
    ceiling BEFORE axes and headlines are formed; raw scores are kept
    per metric under ``raw_score`` and the per-axis tie thresholds are
    reported under ``anchoring.axis_jnd``.
    """
    ctx.params = {**weights.get("metric_params", {}), **ctx.params}

    axes: Dict[str, Dict[str, Any]] = {}
    axes["A"] = axis_a_quality.compute(ctx)
    axes["B"] = axis_b_semantic.compute(ctx)
    axes["C"] = axis_c_entity.compute(ctx)
    axes["D"] = axis_d_dynamics.compute(ctx)
    axes["E"] = axis_e_relational.compute(ctx)
    axes["F"] = axis_f_text.compute(ctx)
    axes["J"] = axis_j_pixel.compute(ctx)
    axes["K"] = axis_k_vjepa.compute(ctx)
    axes["L"] = axis_l_consistency.compute(ctx)

    # Axes G/H/I: skill sweeper over the original facts. In future_only
    # mode BOTH bundles are sliced to the compared window: the original
    # to its post-PNR frames, the generated past its prepended context
    # frames (``gen_start``), each re-keyed from 0. Without the generated
    # slice, G/H/I are partly scored on conditioning frames that are
    # byte-identical across generation variants, and the paired H/I
    # trajectories are offset by the whole context length. In full_video
    # mode (closed models) the full bundle is compared against the full
    # generated bundle.
    # Facts come through the context memo — axes A-F already loaded most
    # of these caches, so no cache file is parsed twice.
    orig_facts = {tool: ctx.orig(tool) for tool in SWEEP_TOOLS}
    gen_facts = {tool: ctx.gen(tool) for tool in SWEEP_TOOLS}
    orig_facts = slice_facts_post_pnr(orig_facts, *ctx.align.frame_bounds("orig"))
    gen_facts = slice_facts_post_pnr(gen_facts, *ctx.align.frame_bounds("gen"))
    ghi = compute_ghi(orig_facts, gen_facts, sweep_params=ctx.params)
    axes["G"] = ghi["G"]
    axes["H_internal"] = {
        k: v for k, v in ghi["H"].items() if v.get("_headline") == "internal"
    }
    axes["H_paired"] = {
        k: v for k, v in ghi["H"].items() if v.get("_headline") == "paired"
    }
    axes["I"] = ghi["I"]

    # -- Anchoring (floor/ceiling renormalisation per metric) ---------------
    anchoring: Dict[str, Any] = {"applied": False}
    if anchors:
        anchoring = apply_anchors(
            axes, ctx.stem, anchors,
            weights.get("axis_metric_weights", {}),
            weights.get("anchoring", {}),
        )

    # -- Pair-integrity checks (and optional strict gating) -----------------
    interval_match = ctx.frame_interval_match()
    if interval_match is False:
        logger.warning(
            "%s: original and generated caches were built with different "
            "frame_interval values — paired frame metrics are unreliable. "
            "Rebuild one side with the matching --frame-skip.",
            ctx.stem,
        )

    geometry_match = ctx.geometry_match()
    if geometry_match is False:
        logger.warning(
            "%s: original %s and generated %s resolutions differ — every "
            "pixel-space paired metric (axes C/D/J and pose/track/flow "
            "comparisons) is unreliable. Conform the generated videos "
            "(scripts/conform_generated_videos.py) and re-extract before "
            "trusting these scores.",
            ctx.stem, ctx.geometry("orig"), ctx.geometry("gen"),
        )

    # With strict_pair_checks enabled (scoring_weights_v3_ablation.yaml),
    # a failed check INVALIDATES the affected axes instead of warning:
    # geometry mismatch kills the pixel-space paired axes (C/D/J);
    # frame-interval mismatch kills the frame-index-paired axes (C/D).
    # Values: false/absent = warn only; true = gate on a KNOWN mismatch;
    # "require" = fail closed — gate unless the check is explicitly True
    # (missing metadata means the mismatch cannot be ruled out, which is
    # not good enough for publication numbers).
    strict = weights.get("strict_pair_checks", {}) or {}

    def _gate_reason(setting: Any, match: Optional[bool], name: str) -> Optional[str]:
        if not setting:
            return None
        if match is False:
            return f"{name} mismatch between sides"
        if match is None and str(setting).lower() == "require":
            return f"{name} unknown (metadata missing) — fail closed"
        return None

    gated_axes: Dict[str, str] = {}
    geo_reason = _gate_reason(strict.get("geometry"), geometry_match,
                              "geometry")
    if geo_reason:
        for ax in ("C", "D", "J"):
            gated_axes[ax] = geo_reason
    int_reason = _gate_reason(strict.get("frame_interval"), interval_match,
                              "frame_interval")
    if int_reason:
        for ax in ("C", "D"):
            gated_axes.setdefault(ax, int_reason)

    coverage_cfg = weights.get("coverage", {}) or {}
    min_axis_cov = float(coverage_cfg.get("min_axis", 0.0) or 0.0)
    min_headline_cov = float(coverage_cfg.get("min_headline", 0.0) or 0.0)
    require_complete = not coverage_cfg.get("allow_partial", False)

    axis_weights = weights.get("axis_metric_weights", {})
    axis_scores: Dict[str, Optional[float]] = {}
    axis_coverage: Dict[str, Optional[float]] = {}
    for axis, metrics in axes.items():
        if axis in gated_axes:
            axis_scores[axis] = None
            axis_coverage[axis] = 0.0
            continue
        score, cov = _axis_score(metrics, axis_weights.get(axis, {}), require_complete)
        if require_complete and cov is not None and cov < 1.0 - 1e-9:
            gated_axes[axis] = "incomplete applicable metric evidence"
        if score is not None and cov is not None and cov < min_axis_cov:
            gated_axes[axis] = (
                f"coverage {cov:.2f} < min_axis {min_axis_cov:.2f}"
            )
            score = None
        axis_scores[axis] = score
        axis_coverage[axis] = cov

    headline_weights = weights.get("headline_axis_weights", {})
    fidelity, fid_cov = _headline(
        axis_scores, headline_weights.get("fidelity", {}), require_complete
    )
    plausibility, plaus_cov = _headline(
        axis_scores, headline_weights.get("plausibility", {}), require_complete
    )
    gated_headlines: Dict[str, str] = {}
    if require_complete:
        for name, cov in (("fidelity", fid_cov), ("plausibility", plaus_cov)):
            if cov is not None and cov < 1.0 - 1e-9:
                gated_headlines[name] = "incomplete axis evidence"
    if fidelity is not None and fid_cov is not None \
            and fid_cov < min_headline_cov:
        gated_headlines["fidelity"] = (
            f"coverage {fid_cov:.2f} < min_headline {min_headline_cov:.2f}"
        )
        fidelity = None
    if plausibility is not None and plaus_cov is not None \
            and plaus_cov < min_headline_cov:
        gated_headlines["plausibility"] = (
            f"coverage {plaus_cov:.2f} < min_headline {min_headline_cov:.2f}"
        )
        plausibility = None
    comp_w = weights.get("composite", {"fidelity": 0.5, "plausibility": 0.5})
    if fidelity is None or plausibility is None:
        # Fallback: composite = the surviving headline. With
        # coverage.require_both_headlines (publication mode) the pair
        # gets no composite instead — a composite that silently equals
        # plausibility (usually the higher headline) inflates the mean
        # of exactly the pairs with the least evidence.
        if require_complete or coverage_cfg.get("require_both_headlines"):
            composite = None
            gated_headlines.setdefault(
                "composite", "one headline missing (require_both_headlines)"
            )
        else:
            composite = safe_mean(
                [s for s in (fidelity, plausibility) if s is not None]
            )
    else:
        composite = (
            comp_w.get("fidelity", 0.5) * fidelity
            + comp_w.get("plausibility", 0.5) * plausibility
        )

    divergence = axes["B"].get("divergence_horizon", {})

    if anchoring.get("applied"):
        anchoring["headline_jnd"] = headline_jnd(
            anchoring.get("axis_jnd", {}), headline_weights, comp_w,
        )

    return {
        "stem": ctx.stem,
        "setting": ctx.setting,
        "alignment": {
            "mode": ctx.align.mode,
            "pnr_frame": ctx.align.pnr_frame,
            "gen_start": ctx.align.gen_start,
            "window_skip_gen": ctx.align.window_skip_gen,
            "window_start_gen": ctx.align.window_start_gen,
            "window_start_orig": ctx.align.orig_compare_start,
            "orig_fps": ctx.align.orig_fps,
            "gen_fps": ctx.align.gen_fps,
            "num_aligned_frames": len(ctx.align.pairs),
            "coverage_s": round(ctx.align.coverage_s, 3),
            "exact": ctx.align.exact,
            "frame_interval_match": interval_match,
            "geometry_match": geometry_match,
        },
        "axis_scores": axis_scores,
        "axis_coverage": {
            k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in axis_coverage.items()
        },
        "headline_coverage": {
            "fidelity": round(fid_cov, 4) if fid_cov is not None else None,
            "plausibility": (
                round(plaus_cov, 4) if plaus_cov is not None else None
            ),
        },
        "gated_axes": gated_axes,
        "gated_headlines": gated_headlines,
        "headlines": {
            "fidelity": fidelity,
            "plausibility": plausibility,
            "composite": composite,
            "divergence_horizon_s": divergence.get("horizon_s"),
        },
        "axes": axes,
        "anchoring": anchoring,
        "sweep_stats": ghi.get("_sweep_stats", {}),
    }
