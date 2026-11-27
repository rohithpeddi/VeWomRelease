"""
Skill S8: Object Permanence (Hidden Existence).

Verifies that an object continues to exist when occluded. Derives
evidence from object_tracker tracks, corroborated by point_tracker
visibility within the object's region during occlusion.
"""

from __future__ import annotations

from typing import Any, Dict, List

from evaluation.skills.base_skill import BaseSkill, SkillInput, SkillResult


class ObjectPermanenceSkill(BaseSkill):
    """S8: verify object permanence during occlusion."""

    @property
    def name(self) -> str:
        return "object_permanence"

    @property
    def description(self) -> str:
        return (
            "Verifies that an object continues to exist when fully "
            "occluded by another object. Checks visibility flags, "
            "occlusion intervals, and reappearance consistency."
        )

    @property
    def required_tools(self) -> List[str]:
        return ["object_detector", "spatial_relation", "object_tracker", "point_tracker"]

    def evaluate(self, skill_input: SkillInput) -> SkillResult:
        params = skill_input.parameters
        if "object" not in params:
            raise KeyError("Required parameter 'object' is missing from skill input.")
        obj = params["object"]
        occluder = params.get("occluder", "")

        if "object_tracker" not in skill_input.facts:
            raise KeyError("Required tool output 'object_tracker' is missing from facts.")
        tracker = skill_input.facts["object_tracker"]
        if "tracks" not in tracker:
            raise KeyError("'tracks' is missing from object_tracker output.")
        tracks = tracker["tracks"]
        occlusion_events = tracker.get("occlusion_events", [])

        # Find the track for the queried object
        obj_track = None
        for tid, track in tracks.items():
            if track.get("label") == obj:
                obj_track = track
                break

        if obj_track is None:
            return self.insufficient_data(f"No track found for '{obj}'.")

        visible_frames = set(obj_track.get("frames_visible", []))
        occluded_frames = set(obj_track.get("frames_occluded", []))
        first_seen = obj_track.get("first_seen", 0)
        last_seen = obj_track.get("last_seen", 0)

        # Find occlusion events for this object
        obj_occlusions = [
            e for e in occlusion_events
            if e.get("track_id") == obj or tracks.get(e.get("track_id"), {}).get("label") == obj
        ]

        # Determine permanence from evidence, not assumption
        if not occluded_frames:
            return SkillResult(
                skill_name=self.name,
                execution_status="success",
                physics_verdict="consistent",
                answer=True,
                explanation=f"{obj} is never fully occluded — permanence trivially holds.",
                confidence=0.95,
                evidence={"visible_frames": len(visible_frames), "occluded_frames": 0},
            )

        # Check reappearance after occlusion
        max_occluded = max(occluded_frames)
        reappears = last_seen > max_occluded

        if reappears:
            return SkillResult(
                skill_name=self.name,
                execution_status="success",
                physics_verdict="consistent",
                answer=True,
                explanation=(
                    f"{obj} is occluded for {len(occluded_frames)} frames "
                    f"and reappears at frame {last_seen} — "
                    f"object permanence confirmed."
                ),
                confidence=0.95,
                evidence={
                    "visible_frames": len(visible_frames),
                    "occluded_frames": len(occluded_frames),
                    "reappears": True,
                    "last_seen": last_seen,
                },
            )
        else:
            # Object does NOT reappear — check point_tracker for persistence
            pt_evidence = self._check_point_persistence(obj, skill_input.facts, occluded_frames)

            if pt_evidence.get("points_persist", False):
                # Points still visible even though SAM3 lost the object
                return SkillResult(
                    skill_name=self.name,
                    execution_status="success",
                    physics_verdict="consistent",
                    answer=True,
                    explanation=(
                        f"{obj} is not re-detected by SAM3 after frame {max_occluded}, "
                        f"but {pt_evidence['visible_points']}/{pt_evidence['total_points']} "
                        f"point tracks remain visible — object likely persists."
                    ),
                    confidence=0.7,
                    evidence={
                        "visible_frames": len(visible_frames),
                        "occluded_frames": len(occluded_frames),
                        "reappears": False,
                        "point_tracker_evidence": pt_evidence,
                    },
                )

            # Neither tracker nor points show persistence
            return SkillResult(
                skill_name=self.name,
                execution_status="success",
                physics_verdict="violated",
                answer=False,
                explanation=(
                    f"{obj} is occluded at frame {max_occluded} and does "
                    f"NOT reappear. In a physically correct world, the "
                    f"object should persist behind {occluder or 'the occluder'}."
                ),
                confidence=0.8,
                evidence={
                    "visible_frames": len(visible_frames),
                    "occluded_frames": len(occluded_frames),
                    "reappears": False,
                    "occlusion_events": obj_occlusions,
                    "point_tracker_evidence": pt_evidence,
                },
            )

    @staticmethod
    def _check_point_persistence(
        obj: str, facts: Dict[str, Any], occluded_frames: set,
    ) -> Dict[str, Any]:
        """Check if point_tracker points remain visible during occlusion."""
        pt_data = facts.get("point_tracker", {})
        obj_tracks = pt_data.get("object_tracks", {}).get(obj)
        if not obj_tracks:
            return {"available": False, "points_persist": False}

        vis_counts = obj_tracks.get("visible_point_count_per_frame", [])
        total_points = obj_tracks.get("num_points", 0)
        if not vis_counts or total_points == 0:
            return {"available": True, "points_persist": False, "total_points": 0}

        # Check average visibility during occluded frames
        occ_vis = [
            vis_counts[f] for f in sorted(occluded_frames)
            if f < len(vis_counts)
        ]
        if not occ_vis:
            return {"available": True, "points_persist": False, "total_points": total_points}

        avg_visible = sum(occ_vis) / len(occ_vis)
        # If >30% of points remain visible during occlusion, object persists
        persist = avg_visible > (total_points * 0.3)

        return {
            "available": True,
            "points_persist": persist,
            "visible_points": int(avg_visible),
            "total_points": total_points,
            "occlusion_visibility_ratio": round(avg_visible / total_points, 2),
        }
