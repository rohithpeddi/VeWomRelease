"""
ThinkingCache — a per-video reasoning blackboard shared by the detection and
anticipation pipelines.

Modelled on an LLM's scratchpad / "thinking mode": as each stage runs it records
both its structured output (a **slot**) and the free-form reasoning that produced
it (a **thought**). Early Detection writes scene/rules/mishap/boundary; the
Anticipation pipeline reads the condensed :meth:`essence` (plus scene/rules) to
forecast *the specific failure*, then writes its own event/interaction/scene_graph
slots back.

The cache is persisted as one JSON file per video at::

    {cache_root}/thinking/{dataset}/{stem}.json

where ``stem`` matches the prediction output stem (``{video_id}[_seg{N}][_{horizon}]``).
When ``cache_root`` is ``None`` the cache is in-memory only (``persist`` is a no-op),
so callers can disable on-disk caching without branching.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

#: Roles for thought-log entries (the verbs of the pipelines).
THOUGHT_ROLES = ("perceive", "detect", "plan", "observe", "reflect")


class ThinkingCache:
    """Per-video slots + append-only thought log, optionally persisted to disk."""

    def __init__(
        self,
        path: Optional[Path],
        video_id: str = "",
        segment_id: int = 0,
        dataset: str = "",
        horizon: str = "",
        vlm_model: str = "",
        data: Optional[Dict[str, Any]] = None,
    ):
        self.path = path
        if data is not None:
            self._data = data
        else:
            self._data = {
                "video_id": video_id,
                "segment_id": segment_id,
                "dataset": dataset,
                "horizon": horizon,
                "vlm_model": vlm_model,
                "slots": {},
                "thoughts": [],
            }

    # ── construction ────────────────────────────────────────────────
    @classmethod
    def open(
        cls,
        cache_root: Optional[Path | str],
        method: str,
        model: str,
        dataset: str,
        stem: str,
        video_id: str = "",
        segment_id: int = 0,
        horizon: str = "",
        vlm_model: str = "",
    ) -> "ThinkingCache":
        """Open (or create) the cache for one video.

        Loads an existing file when present so a later pipeline (anticipation)
        sees what an earlier one (detection) wrote. ``cache_root=None`` →
        in-memory only.

        The cache is stored at
        ``{cache_root}/thinking/{method}/{model}/{dataset}/{stem}.json``
        so each mode × model combination has its own namespace.
        """
        if cache_root is None:
            return cls(None, video_id, segment_id, dataset, horizon, vlm_model)

        path = Path(cache_root) / "thinking" / method / model / dataset / f"{stem}.json"
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return cls(path, data=data)
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("ThinkingCache: failed to read %s (%s); recreating.",
                               path, exc)
        return cls(path, video_id, segment_id, dataset, horizon, vlm_model)

    # ── slots ───────────────────────────────────────────────────────
    def write_slot(
        self,
        name: str,
        value: Any,
        confidence: Optional[float] = None,
        stage: Optional[str] = None,
    ) -> None:
        """Store a structured output under ``name`` (overwrites)."""
        self._data["slots"][name] = {
            "value": value,
            "confidence": confidence,
            "stage": stage,
        }

    def read_slot(self, name: str, default: Any = None) -> Any:
        """Return the *value* stored under ``name`` (or ``default``)."""
        slot = self._data["slots"].get(name)
        return slot["value"] if slot else default

    def delete_slot(self, name: str) -> None:
        """Remove a slot when its source data is no longer available."""
        self._data["slots"].pop(name, None)

    def slot_meta(self, name: str) -> Optional[Dict[str, Any]]:
        """Return the full ``{value, confidence, stage}`` wrapper, or ``None``."""
        return self._data["slots"].get(name)

    def has(self, name: str) -> bool:
        return name in self._data["slots"]

    # ── thoughts ────────────────────────────────────────────────────
    def append_thought(
        self,
        stage: str,
        role: str,
        content: Any,
        confidence: Optional[float] = None,
    ) -> None:
        """Append one reasoning step to the chronological thought log."""
        if role not in THOUGHT_ROLES:
            logger.debug("ThinkingCache: unusual thought role '%s'", role)
        self._data["thoughts"].append({
            "order": len(self._data["thoughts"]),
            "stage": stage,
            "role": role,
            "content": content,
            "confidence": confidence,
        })

    @property
    def thoughts(self) -> List[Dict[str, Any]]:
        return list(self._data["thoughts"])

    # ── essence (detection → anticipation handoff) ──────────────────
    def essence(self) -> Dict[str, Any]:
        """Condensed detection summary that the anticipation levels condition on."""
        mishap = self.read_slot("mishap", {}) or {}
        return {
            "will_fail": mishap.get("will_fail"),
            "mishap_type": mishap.get("mishap_type", ""),
            "anticipated_outcome": (
                mishap.get("mishap_description")
                or mishap.get("anticipated_outcome", "")
            ),
            "violated_rules": self.read_slot("violated_rules", []) or [],
            "consequence": self.read_slot("consequence", "") or "",
        }

    def has_detection(self) -> bool:
        """True once detection has populated a usable ``mishap`` slot.

        Only ``mishap`` (the failure assessment) is required: zero-shot
        detection never writes a ``scene`` slot, so scene presence cannot be
        a gate here.  Staged (agent) detection additionally writes ``scene``;
        when it is absent the anticipation levels degrade to
        ``(no scene perception)`` context — a warning is logged so agent
        runs missing s1 output are visible.
        """
        if not self.has("mishap"):
            return False
        mishap = self.read_slot("mishap", {})
        if not isinstance(mishap, dict) or not mishap:
            return False
        if not self.has("scene"):
            logger.debug(
                "ThinkingCache: mishap present but no 'scene' slot for %s — "
                "anticipation will run without scene context (expected for "
                "zero-shot caches).", self._data.get("video_id", "?"),
            )
        return True

    # ── serialization ───────────────────────────────────────────────
    def to_dict(self) -> Dict[str, Any]:
        return dict(self._data)

    def stage_context_summary(self) -> Dict[str, Any]:
        """Compact view for embedding in ``GlobalPrediction.stage_context``."""
        return {
            "slots": {
                k: {"confidence": v.get("confidence"), "stage": v.get("stage")}
                for k, v in self._data["slots"].items()
            },
            "n_thoughts": len(self._data["thoughts"]),
        }

    def persist(self) -> None:
        """Write the cache JSON (no-op when in-memory only)."""
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2, ensure_ascii=False, default=str)
