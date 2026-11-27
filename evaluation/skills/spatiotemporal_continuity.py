"""
Skill S9: Spatiotemporal Continuity (No Teleportation).

Verifies trajectory continuity via speed bounds. Derives positions
from object_tracker trajectories, corroborated by point_tracker
sub-pixel tracks and optical_flow_estimator per-object flow magnitudes.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

from evaluation.skills.base_skill import BaseSkill, SkillInput, SkillResult


def _distance(a: List[float], b: List[float]) -> float:
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))


class SpatiotemporalContinuitySkill(BaseSkill):
    """S9: detect teleportation / discontinuous trajectories."""

    @property
    def name(self) -> str:
        return "spatiotemporal_continuity"

    @property
    def description(self) -> str:
        return (
            "Verifies that an object moves through continuous 3D space "
            "without instantaneous jumps. Detects teleportation by "
            "checking if consecutive displacements exceed a plausible "
            "speed bound. Corroborates with point tracker sub-pixel "
            "trajectories and optical flow magnitudes."
        )

    @property
    def required_tools(self) -> List[str]:
        return [
            "object_detector", "object_tracker", "motion_estimator",
            "point_tracker", "optical_flow_estimator",
        ]

    def evaluate(self, skill_input: SkillInput) -> SkillResult:
        params = skill_input.parameters
        if "object" not in params:
            raise KeyError("Required parameter 'object' is missing from skill input.")
        obj = params["object"]
        max_speed = params.get("max_plausible_speed", 100.0)

        # Derive positions from tracker
        if "object_tracker" not in skill_input.facts:
            raise KeyError("Required tool output 'object_tracker' is missing from facts.")
        positions = self._get_positions_from_tracker(obj, skill_input.facts)

        if len(positions) < 2:
            raise ValueError(
                "Insufficient position data for '%s': need at least 2 positions, got %d."
                % (obj, len(positions))
            )

        # Check consecutive displacements (primary: tracker-based)
        teleportations = []
        max_observed_speed = 0.0

        for i in range(1, len(positions)):
            p0 = positions[i - 1]
            p1 = positions[i]
            dt = p1["frame"] - p0["frame"]
            if dt <= 0:
                continue
            dist = _distance(p0["position"], p1["position"])
            speed = dist / dt

            if speed > max_observed_speed:
                max_observed_speed = speed

            if speed > max_speed:
                teleportations.append({
                    "from_frame": p0["frame"],
                    "to_frame": p1["frame"],
                    "distance": round(dist, 2),
                    "speed": round(speed, 2),
                })

        # Secondary: corroborate with point_tracker sub-pixel analysis
        pt_evidence = self._check_point_tracker(obj, skill_input.facts, max_speed)

        # Tertiary: corroborate with optical flow magnitude spikes
        flow_evidence = self._check_optical_flow(obj, skill_input.facts, max_speed)

        # Combine signals: any source detecting teleportation flags it
        is_continuous = (
            len(teleportations) == 0
            and not pt_evidence.get("has_teleportation", False)
            and not flow_evidence.get("has_spike", False)
        )

        return SkillResult(
            skill_name=self.name,
            execution_status="success",
            physics_verdict="consistent" if is_continuous else "violated",
            answer=is_continuous,
            explanation=(
                f"{obj} {'moves continuously' if is_continuous else f'has teleportation(s) detected'} "
                f"(max speed={max_observed_speed:.1f}, threshold={max_speed:.1f})."
            ),
            confidence=0.95,
            evidence={
                "is_continuous": is_continuous,
                "num_teleportations": len(teleportations),
                "teleportations": teleportations[:5],
                "max_observed_speed": max_observed_speed,
                "num_positions": len(positions),
                "point_tracker_evidence": pt_evidence,
                "optical_flow_evidence": flow_evidence,
                "source": "tool",
            },
        )

    @staticmethod
    def _get_positions_from_tracker(obj: str, facts: Dict[str, Any]) -> List[Dict]:
        tracker = facts.get("object_tracker", {})
        tracks = tracker.get("tracks", {})
        for tid, track in tracks.items():
            if track.get("label") == obj:
                trajectory = track.get("trajectory", [])
                return [
                    {"frame": t["frame"], "position": t["center"]}
                    for t in trajectory
                    if t.get("visible", True) and t.get("center")
                ]
        return []

    @staticmethod
    def _check_point_tracker(
        obj: str, facts: Dict[str, Any], max_speed: float,
    ) -> Dict[str, Any]:
        """Check point_tracker for sub-pixel displacement spikes."""
        pt_data = facts.get("point_tracker", {})
        obj_tracks = pt_data.get("object_tracks", {}).get(obj)
        if not obj_tracks:
            return {"available": False}

        mean_disps = obj_tracks.get("mean_displacement_per_frame", [])
        if not mean_disps:
            return {"available": True, "has_teleportation": False}

        max_disp = max(mean_disps)
        spike_frames = [
            i for i, d in enumerate(mean_disps) if d > max_speed
        ]
        return {
            "available": True,
            "has_teleportation": len(spike_frames) > 0,
            "max_displacement": round(max_disp, 2),
            "spike_frames": spike_frames[:5],
        }

    @staticmethod
    def _check_optical_flow(
        obj: str, facts: Dict[str, Any], max_speed: float,
    ) -> Dict[str, Any]:
        """Check optical_flow_estimator for magnitude spikes."""
        flow_data = facts.get("optical_flow_estimator", {})
        obj_flows = flow_data.get("object_flows", {}).get(obj)
        if not obj_flows:
            return {"available": False}

        series = obj_flows.get("flow_time_series", [])
        if not series:
            return {"available": True, "has_spike": False}

        magnitudes = [entry["mean_magnitude"] for entry in series]
        max_mag = max(magnitudes)

        # A spike is a sudden jump > 3x the median magnitude
        import statistics
        median_mag = statistics.median(magnitudes) if magnitudes else 0
        spike_threshold = max(max_speed, median_mag * 3.0)
        spike_pairs = [
            entry["pair_idx"] for entry in series
            if entry["mean_magnitude"] > spike_threshold
        ]

        return {
            "available": True,
            "has_spike": len(spike_pairs) > 0,
            "max_magnitude": round(max_mag, 2),
            "median_magnitude": round(median_mag, 2),
            "spike_pairs": spike_pairs[:5],
        }

