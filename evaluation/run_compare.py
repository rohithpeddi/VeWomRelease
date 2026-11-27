"""
run_compare — Object-centric comparison between original and composite videos.

Loads cached tool outputs from two separate pipeline runs (original vs
composite videos), matches objects by label, and computes per-object
similarity scores based on point tracks and optical flow profiles.

Usage::

    # Compare original vs composite video tool outputs
    python -m evaluation.run_compare \\
        --original-cache ~/.cache/video_eval/original \\
        --composite-cache ~/.cache/video_eval/composite \\
        --output comparison_report.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from configs import set_config_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# =========================================================================
# Scoring Functions
# =========================================================================


def compute_track_similarity(
    orig_tracks: Dict[str, Any],
    comp_tracks: Dict[str, Any],
    image_diagonal: float = 1000.0,
    orig_indices: Optional[np.ndarray] = None,
    comp_indices: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute per-object track similarity between original and composite.

    ``orig_indices``/``comp_indices`` are equal-length row-index arrays
    (from ``evaluation.scoring.alignment.pair_index_arrays``) selecting the
    temporally aligned timesteps of each series. Without them both arrays
    are compared head-aligned from index 0 (legacy behavior — only valid
    when both videos start at the same event).

    Returns a dict ``{label: score}`` where score ∈ [0, 1].
    """
    scores: Dict[str, float] = {}

    orig_objects = orig_tracks.get("object_tracks", {})
    comp_objects = comp_tracks.get("object_tracks", {})

    common_labels = set(orig_objects.keys()) & set(comp_objects.keys())

    for label in common_labels:
        orig = orig_objects[label]
        comp = comp_objects[label]

        orig_pts = np.array(orig.get("tracks", []))   # (T, N, 2)
        comp_pts = np.array(comp.get("tracks", []))   # (T, N, 2)
        orig_vis = np.array(orig.get("visibility", []))  # (T, N)
        comp_vis = np.array(comp.get("visibility", []))  # (T, N)

        if orig_pts.size == 0 or comp_pts.size == 0:
            scores[label] = 0.0
            continue

        N = min(orig_pts.shape[1], comp_pts.shape[1])
        if orig_indices is not None and comp_indices is not None:
            o_idx = np.asarray(orig_indices, dtype=int)
            c_idx = np.asarray(comp_indices, dtype=int)
            mask = (o_idx < orig_pts.shape[0]) & (c_idx < comp_pts.shape[0])
            o_idx, c_idx = o_idx[mask], c_idx[mask]
            if o_idx.size == 0:
                scores[label] = 0.0
                continue
            orig_pts = orig_pts[o_idx][:, :N, :]
            comp_pts = comp_pts[c_idx][:, :N, :]
            orig_vis = orig_vis[o_idx][:, :N] if orig_vis.size else orig_vis
            comp_vis = comp_vis[c_idx][:, :N] if comp_vis.size else comp_vis
        else:
            # Align frame counts (head-aligned legacy path)
            T = min(orig_pts.shape[0], comp_pts.shape[0])
            orig_pts = orig_pts[:T, :N, :]
            comp_pts = comp_pts[:T, :N, :]
            orig_vis = orig_vis[:T, :N]
            comp_vis = comp_vis[:T, :N]

        # Compute RMSE where both are visible
        both_visible = orig_vis.astype(bool) & comp_vis.astype(bool)
        if not both_visible.any():
            scores[label] = 0.0
            continue

        diffs = orig_pts - comp_pts  # (T, N, 2)
        dists = np.linalg.norm(diffs, axis=2)  # (T, N)
        rmse = float(np.sqrt(np.mean(dists[both_visible] ** 2)))

        # Normalize by image diagonal
        score = max(0.0, 1.0 - (rmse / image_diagonal))
        scores[label] = round(score, 4)

    return scores


def compute_flow_consistency(
    orig_flows: Dict[str, Any],
    comp_flows: Dict[str, Any],
    pair_map_fn: Optional[Any] = None,
    orig_period_s: float = 1.0,
    comp_period_s: float = 1.0,
) -> Dict[str, float]:
    """Compute per-object flow consistency between original and composite.

    ``pair_map_fn`` maps the two ``pair_idx`` lists onto temporally aligned
    entry positions: ``pair_map_fn(orig_pair_idx, comp_pair_idx) ->
    [(i_orig, i_comp), ...]`` (see
    ``evaluation.scoring.alignment.align_flow_pairs``). Without it, entries
    are matched by raw ``pair_idx`` equality (legacy behavior — only valid
    when both videos start at the same event).

    Returns a dict ``{label: score}`` where score ∈ [0, 1].
    """
    scores: Dict[str, float] = {}

    orig_objects = orig_flows.get("object_flows", {})
    comp_objects = comp_flows.get("object_flows", {})

    common_labels = set(orig_objects.keys()) & set(comp_objects.keys())

    for label in common_labels:
        orig = orig_objects[label]
        comp = comp_objects[label]

        orig_series = orig.get("flow_time_series", [])
        comp_series = comp.get("flow_time_series", [])

        if not orig_series or not comp_series:
            scores[label] = 0.0
            continue

        if pair_map_fn is not None:
            matched = pair_map_fn(
                [e.get("pair_idx", i) for i, e in enumerate(orig_series)],
                [e.get("pair_idx", i) for i, e in enumerate(comp_series)],
            )
            entry_pairs = [
                (orig_series[i], comp_series[j]) for i, j in matched
            ]
        else:
            # Match by raw pair_idx (legacy)
            orig_by_pair = {e["pair_idx"]: e for e in orig_series}
            comp_by_pair = {e["pair_idx"]: e for e in comp_series}
            common_pairs = set(orig_by_pair.keys()) & set(comp_by_pair.keys())
            entry_pairs = [
                (orig_by_pair[k], comp_by_pair[k])
                for k in sorted(common_pairs)
            ]

        if not entry_pairs:
            scores[label] = 0.0
            continue

        mag_ratios: List[float] = []
        dir_sims: List[float] = []

        for o, c in entry_pairs:

            o_mag = o["mean_magnitude"] / orig_period_s
            c_mag = c["mean_magnitude"] / comp_period_s

            # Magnitude ratio: min/max (1.0 = identical)
            if max(o_mag, c_mag) > 0:
                mag_ratios.append(min(o_mag, c_mag) / max(o_mag, c_mag))
            else:
                mag_ratios.append(1.0)

            # Direction cosine similarity
            o_flow = np.array(o["mean_flow"])
            c_flow = np.array(c["mean_flow"])
            o_norm = np.linalg.norm(o_flow)
            c_norm = np.linalg.norm(c_flow)

            if o_norm > 0 and c_norm > 0:
                cos_sim = float(np.dot(o_flow, c_flow) / (o_norm * c_norm))
                dir_sims.append(max(0.0, (cos_sim + 1.0) / 2.0))
            else:
                dir_sims.append(1.0 if o_norm == c_norm == 0 else 0.0)

        avg_mag = sum(mag_ratios) / len(mag_ratios) if mag_ratios else 0.0
        avg_dir = sum(dir_sims) / len(dir_sims) if dir_sims else 0.0
        scores[label] = round((avg_mag + avg_dir) / 2.0, 4)

    return scores


def compute_visibility_agreement(
    orig_tracks: Dict[str, Any],
    comp_tracks: Dict[str, Any],
) -> Dict[str, float]:
    """Compute per-object visibility agreement score.

    Returns a dict ``{label: score}`` where score ∈ [0, 1].
    """
    scores: Dict[str, float] = {}

    orig_objects = orig_tracks.get("object_tracks", {})
    comp_objects = comp_tracks.get("object_tracks", {})

    common_labels = set(orig_objects.keys()) & set(comp_objects.keys())

    for label in common_labels:
        orig_vis = np.array(orig_objects[label].get("visibility", []))
        comp_vis = np.array(comp_objects[label].get("visibility", []))

        if orig_vis.size == 0 or comp_vis.size == 0:
            scores[label] = 0.0
            continue

        T = min(orig_vis.shape[0], comp_vis.shape[0])
        N = min(orig_vis.shape[1], comp_vis.shape[1]) if orig_vis.ndim > 1 else 1

        orig_vis = orig_vis[:T, :N] if orig_vis.ndim > 1 else orig_vis[:T]
        comp_vis = comp_vis[:T, :N] if comp_vis.ndim > 1 else comp_vis[:T]

        agreement = (orig_vis.astype(bool) == comp_vis.astype(bool))
        scores[label] = round(float(np.mean(agreement)), 4)

    return scores


def find_divergence_frames(
    orig_tracks: Dict[str, Any],
    comp_tracks: Dict[str, Any],
    label: str,
    threshold: float = 20.0,
) -> List[int]:
    """Find frames where track RMSE exceeds a threshold for a given object."""
    orig_pts = np.array(orig_tracks.get("object_tracks", {}).get(label, {}).get("tracks", []))
    comp_pts = np.array(comp_tracks.get("object_tracks", {}).get(label, {}).get("tracks", []))

    if orig_pts.size == 0 or comp_pts.size == 0:
        return []

    T = min(orig_pts.shape[0], comp_pts.shape[0])
    N = min(orig_pts.shape[1], comp_pts.shape[1])

    orig_pts = orig_pts[:T, :N, :]
    comp_pts = comp_pts[:T, :N, :]

    per_frame_rmse = np.sqrt(np.mean(
        np.linalg.norm(orig_pts - comp_pts, axis=2) ** 2, axis=1,
    ))

    return [int(t) for t in range(T) if per_frame_rmse[t] > threshold]


def compute_track_rmse(
    orig_tracks: Dict[str, Any],
    comp_tracks: Dict[str, Any],
    label: str,
) -> float:
    """Compute overall track RMSE for a given object."""
    orig_pts = np.array(orig_tracks.get("object_tracks", {}).get(label, {}).get("tracks", []))
    comp_pts = np.array(comp_tracks.get("object_tracks", {}).get(label, {}).get("tracks", []))

    if orig_pts.size == 0 or comp_pts.size == 0:
        return float("inf")

    T = min(orig_pts.shape[0], comp_pts.shape[0])
    N = min(orig_pts.shape[1], comp_pts.shape[1])

    orig_pts = orig_pts[:T, :N, :]
    comp_pts = comp_pts[:T, :N, :]

    dists = np.linalg.norm(orig_pts - comp_pts, axis=2)
    return float(np.sqrt(np.mean(dists ** 2)))


def severity_from_score(score: float) -> str:
    """Classify a combined score into severity level."""
    if score < 0.5:
        return "CRITICAL"
    elif score < 0.75:
        return "WARNING"
    return "GOOD"


# =========================================================================
# Cache Loading
# =========================================================================


def _discover_video_ids(cache_dir: Path) -> List[str]:
    """Find all video IDs in a cache directory."""
    if not cache_dir.exists():
        return []
    return sorted([
        d.name for d in cache_dir.iterdir()
        if d.is_dir() and (d / "object_detector.json").exists()
    ])


def _load_tool_cache(cache_dir: Path, video_id: str, tool_name: str) -> Dict[str, Any]:
    """Load a tool's cached output for a video."""
    cache_file = cache_dir / video_id / f"{tool_name}.json"
    if not cache_file.exists():
        return {}
    with open(cache_file, "r", encoding="utf-8") as f:
        wrapper = json.load(f)
    return wrapper.get("data", {})


def _match_video_pairs(
    original_ids: List[str],
    composite_ids: List[str],
) -> List[Tuple[str, str]]:
    """Match video IDs between original and composite by stem name.

    Video IDs are formatted as ``{stem}_{hash}``. We match by stem.
    """
    def _stem(vid: str) -> str:
        # Remove the last _hash part
        parts = vid.rsplit("_", 1)
        return parts[0] if len(parts) > 1 else vid

    orig_by_stem = {_stem(v): v for v in original_ids}
    comp_by_stem = {_stem(v): v for v in composite_ids}

    pairs = []
    for stem in sorted(set(orig_by_stem.keys()) & set(comp_by_stem.keys())):
        pairs.append((orig_by_stem[stem], comp_by_stem[stem]))

    return pairs


# =========================================================================
# Main Comparison Logic
# =========================================================================


def compare_video_pair(
    orig_cache_dir: Path,
    comp_cache_dir: Path,
    orig_video_id: str,
    comp_video_id: str,
) -> Dict[str, Any]:
    """Compare a single video pair and produce per-object scores."""

    # Load tool outputs
    orig_pt = _load_tool_cache(orig_cache_dir, orig_video_id, "point_tracker")
    comp_pt = _load_tool_cache(comp_cache_dir, comp_video_id, "point_tracker")
    orig_flow = _load_tool_cache(orig_cache_dir, orig_video_id, "optical_flow_estimator")
    comp_flow = _load_tool_cache(comp_cache_dir, comp_video_id, "optical_flow_estimator")

    # Compute per-object scores
    track_scores = compute_track_similarity(orig_pt, comp_pt)
    flow_scores = compute_flow_consistency(orig_flow, comp_flow)
    vis_scores = compute_visibility_agreement(orig_pt, comp_pt)

    # Merge into per-object results
    all_labels: Set[str] = set(track_scores.keys()) | set(flow_scores.keys())
    object_scores: Dict[str, Dict[str, Any]] = {}

    for label in sorted(all_labels):
        ts = track_scores.get(label, 0.0)
        fc = flow_scores.get(label, 0.0)
        va = vis_scores.get(label, 0.0)
        combined = 0.5 * ts + 0.5 * fc

        rmse = compute_track_rmse(orig_pt, comp_pt, label)
        div_frames = find_divergence_frames(orig_pt, comp_pt, label)
        severity = severity_from_score(combined)

        # Build evidence summary
        evidence_parts = []
        if ts > 0:
            evidence_parts.append(f"track_similarity={ts:.2f}")
        if fc > 0:
            evidence_parts.append(f"flow_consistency={fc:.2f}")
        if rmse < float("inf"):
            evidence_parts.append(f"track_rmse={rmse:.1f}px")
        if div_frames:
            evidence_parts.append(f"divergence at frames {div_frames[:5]}")

        object_scores[label] = {
            "track_similarity": ts,
            "flow_consistency": fc,
            "visibility_agreement": va,
            "combined_score": round(combined, 4),
            "severity": severity,
            "track_rmse": round(rmse, 2) if rmse < float("inf") else None,
            "divergence_frames": div_frames[:10],
            "evidence_summary": ". ".join(evidence_parts) if evidence_parts else "No data.",
        }

    # Video-level aggregate
    if object_scores:
        video_score = sum(
            o["combined_score"] for o in object_scores.values()
        ) / len(object_scores)
    else:
        video_score = 0.0

    severity_counts = {"CRITICAL": 0, "WARNING": 0, "GOOD": 0}
    for obj in object_scores.values():
        severity_counts[obj["severity"]] += 1

    # Extract stem name
    stem = orig_video_id.rsplit("_", 1)[0]

    return {
        "video_name": stem,
        "original_video_id": orig_video_id,
        "composite_video_id": comp_video_id,
        "object_scores": object_scores,
        "video_score": round(video_score, 4),
        "severity_counts": severity_counts,
    }


def run_comparison(
    original_cache: Path,
    composite_cache: Path,
    output_file: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the full comparison between original and composite videos."""

    orig_ids = _discover_video_ids(original_cache)
    comp_ids = _discover_video_ids(composite_cache)

    logger.info("Original videos: %d", len(orig_ids))
    logger.info("Composite videos: %d", len(comp_ids))

    pairs = _match_video_pairs(orig_ids, comp_ids)
    logger.info("Matched pairs: %d", len(pairs))

    if not pairs:
        logger.error("No matching video pairs found.")
        return {"video_pairs": [], "aggregate_summary": {}}

    video_pairs: List[Dict[str, Any]] = []
    for orig_id, comp_id in pairs:
        logger.info("Comparing: %s ↔ %s", orig_id, comp_id)
        result = compare_video_pair(
            original_cache, composite_cache, orig_id, comp_id,
        )
        video_pairs.append(result)

    # Aggregate summary
    total = len(video_pairs)
    mean_score = sum(vp["video_score"] for vp in video_pairs) / total if total else 0

    agg_severity = {"CRITICAL": 0, "WARNING": 0, "GOOD": 0}
    worst_objects: List[Dict[str, Any]] = []

    for vp in video_pairs:
        for sev, count in vp["severity_counts"].items():
            agg_severity[sev] += count
        for label, obj in vp["object_scores"].items():
            worst_objects.append({
                "video": vp["video_name"],
                "object": label,
                "score": obj["combined_score"],
            })

    # Sort worst objects by score ascending, keep top 20
    worst_objects.sort(key=lambda x: x["score"])
    worst_objects = worst_objects[:20]

    report = {
        "video_pairs": video_pairs,
        "aggregate_summary": {
            "total_pairs": total,
            "mean_video_score": round(mean_score, 4),
            "object_score_distribution": agg_severity,
            "worst_objects": worst_objects,
        },
    }

    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)
        logger.info("Comparison report saved to %s", output_file)

    # Print summary
    logger.info("=" * 60)
    logger.info("COMPARISON SUMMARY")
    logger.info("=" * 60)
    logger.info("Total video pairs:    %d", total)
    logger.info("Mean video score:     %.3f", mean_score)
    logger.info("Object severity:      CRITICAL=%d  WARNING=%d  GOOD=%d",
                agg_severity["CRITICAL"], agg_severity["WARNING"], agg_severity["GOOD"])

    return report


# =========================================================================
# CLI
# =========================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Compare original vs composite video tool outputs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--original-cache",
        type=Path,
        required=True,
        help="Cache directory for original video tool outputs.",
    )
    parser.add_argument(
        "--composite-cache",
        type=Path,
        required=True,
        help="Cache directory for composite video tool outputs.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file for comparison report.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help=(
            "Path to evaluation config YAML (e.g. configs/evaluation/evaluation_utd.yaml "
            "or configs/evaluation/evaluation_pragya.yaml). Overrides auto-detection."
        ),
    )
    args = parser.parse_args()

    # Apply explicit config override before any config access
    if args.config:
        set_config_path(args.config)

    if not args.original_cache.exists():
        logger.error("Original cache not found: %s", args.original_cache)
        sys.exit(1)
    if not args.composite_cache.exists():
        logger.error("Composite cache not found: %s", args.composite_cache)
        sys.exit(1)

    run_comparison(args.original_cache, args.composite_cache, args.output)


if __name__ == "__main__":
    main()
