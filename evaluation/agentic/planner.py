"""
Planner / Observer (§3.1, §8.1, §8.5): a thin wrapper over a text+video VLM.

The model is injected; any object exposing ``generate_text(prompt,
system_prompt=...)`` and optionally ``generate_from_video(video_path,
prompt, system_prompt=..., fps=...)`` works (``models.vlms.qwen36.Qwen36Model``
does). The Planner never receives a candidate video or method-produced text.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from string import Template
from typing import Any, Dict, List, Optional, Tuple

import yaml

from evaluation.agentic.manifests import PROMPT_DIR, Manifests
from evaluation.agentic.parser import Inventory, Limits, parse_agenda
from evaluation.agentic.schema import CalibrationRecord, EvaluationAgenda, FeedbackItem

logger = logging.getLogger(__name__)


def load_prompts(name: str, prompt_dir: Optional[Path] = None) -> Dict[str, str]:
    path = (Path(prompt_dir) if prompt_dir else PROMPT_DIR) / f"{name}.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def render(template: str, **kw: Any) -> str:
    return Template(template).safe_substitute(**{k: ("" if v is None else v) for k, v in kw.items()})


@dataclass
class SegmentInputs:
    """Everything Phase A may see about a segment (original side only)."""

    stem: str
    orig_dir: Path
    video_path: Optional[Path] = None
    description: str = ""
    pnr_s: float = 0.0
    fps: float = 30.0
    duration_s: float = 0.0
    comparison_mode: str = "future_only"
    seg_meta: Dict[str, Any] = field(default_factory=dict)
    inventory: Inventory = field(default_factory=Inventory)
    calibration_dirs: Dict[str, Path] = field(default_factory=dict)   # role -> cache dir of the calibration video
    calibration_videos: Dict[str, Path] = field(default_factory=dict) # role -> mp4 of the calibration video (Verifier frames)
    has_anticipation_cells: bool = False                              # attach the fixed CA set
    frame_step_s: float = 0.0
    description_source: str = ""                                      # where the description came from
    # -- r4.0 (§5a.1): the authoritative timeline of the original, built by the runner from the
    # decode audit + the caches. `duration_s` above is derived from it, not from `total_frames`.
    timeline: Optional[Any] = None                                    # scoring.timeline.Timeline
    decoded_frames: Optional[int] = None                              # sequentially decoded frame count

    @property
    def planning_mode(self) -> str:
        """``video`` when the Planner can watch the original, else ``text_only`` (flagged, finding 15)."""
        return "video" if self.video_path is not None and Path(self.video_path).exists() else "text_only"

    @property
    def alignment_mode_note(self) -> str:
        if self.comparison_mode == "full_video":
            return "full_video: the whole generated video is compared against the whole original; pre-PNR windows are allowed."
        return "future_only: only the generated future is compared; windows before the PNR are clipped (the context is a copy)."


class Planner:
    def __init__(self, model: Any, manifests: Manifests, limits: Optional[Limits] = None,
                 prompt_dir: Optional[Path] = None, planner_fps: float = 2.0,
                 max_new_tokens: int = 6144):
        self.model = model
        self.manifests = manifests
        self.limits = limits or Limits()
        self.prompts = load_prompts("planner", prompt_dir)
        self.planner_fps = planner_fps
        self.max_new_tokens = max_new_tokens

    # -- prompt assembly ---------------------------------------------------
    def system_prompt(self, seg: SegmentInputs) -> str:
        return render(
            self.prompts["system"], pnr_s=f"{seg.pnr_s:.2f}",
            max_phenomena=self.limits.max_phenomena, max_checks=self.limits.max_checks,
            inventory=seg.inventory.render(),
            tool_manifest=self.manifests.render_tool_manifest(),
            metric_manifest=self.manifests.render_metric_manifest(),
            skill_manifest=self.manifests.render_skill_manifest(),
            phenomena_table=self.manifests.render_phenomena_table(),
            alignment_mode_note=seg.alignment_mode_note,
        ) + "\n\nSchema:\n" + self.prompts.get("schema_hint", "")

    def _call(self, system: str, user: str, video_path: Optional[Path]) -> str:
        # thinking is off for every agentic call: the deliverable is one JSON object, and a
        # chain-of-thought preamble consumes the token budget before the JSON begins (Cluster pilot)
        if video_path is not None and Path(video_path).exists() and hasattr(self.model, "generate_from_video"):
            return self.model.generate_from_video(str(video_path), user, system_prompt=system,
                                                  fps=self.planner_fps, max_new_tokens=self.max_new_tokens,
                                                  enable_thinking=False)
        return self.model.generate_text(user, system_prompt=system, max_new_tokens=self.max_new_tokens,
                                        enable_thinking=False)

    # -- Phase A --------------------------------------------------------------
    def observe(self, seg: SegmentInputs, feedback: Optional[List[str]] = None) -> Tuple[EvaluationAgenda, str]:
        user = render(self.prompts["user"], segment=seg.stem, description=seg.description,
                      pnr_s=f"{seg.pnr_s:.2f}", fps=seg.fps, duration_s=f"{seg.duration_s:.2f}")
        if feedback:
            user += "\n\nYour previous agenda had these validation problems; fix them:\n- " + "\n- ".join(feedback)
        raw = self._call(self.system_prompt(seg), user, seg.video_path)
        agenda = parse_agenda(raw, seg.stem, self.manifests, seg.inventory, self.limits,
                              seg.comparison_mode, seg.frame_step_s)
        return agenda, raw

    def refine(self, seg: SegmentInputs, agenda: EvaluationAgenda,
               calibration: Dict[str, CalibrationRecord], digest: List[FeedbackItem],
               budget: Dict[str, Any]) -> Tuple[EvaluationAgenda, str]:
        rows = []
        for c in agenda.checks:
            rec = calibration.get(c.id)
            rows.append({"id": c.id, "phenomenon": c.phenomenon, "fixed": c.fixed, "kind": c.kind,
                         "name": c.name, "objects": c.objects, "window": c.window.to_dict(),
                         "group_weight": c.group_weight, "member_weight": c.member_weight,
                         "calibration": rec.status if rec else "none",
                         "reason": rec.reason if rec else "", "span": rec.span if rec else None})
        user = render(
            self.prompts["refine"], revision=agenda.revision + 1, segment=seg.stem,
            agenda_with_calibration=json.dumps({"phenomena": [p.to_dict() for p in agenda.phenomena],
                                                "checks": rows}, indent=1, default=str),
            digest=json.dumps([f.to_dict() for f in digest], indent=1, default=str),
            budget=json.dumps(budget),
        )
        raw = self._call(self.system_prompt(seg), user, None)
        revised = parse_agenda(raw, seg.stem, self.manifests, seg.inventory, self.limits,
                               seg.comparison_mode, seg.frame_step_s, based_on=agenda)
        revised.revision = agenda.revision + 1
        return revised, raw

    # -- Phase C --------------------------------------------------------------
    def diagnose(self, seg: SegmentInputs, frozen_agenda: EvaluationAgenda, gen_video_id: str,
                 digest: List[FeedbackItem], max_checks: int) -> Tuple[EvaluationAgenda, str]:
        user = render(self.prompts["diagnose"], gen_video_id=gen_video_id, segment=seg.stem,
                      max_diagnostic_checks=max_checks,
                      agenda=json.dumps(frozen_agenda.to_dict(), indent=1, default=str),
                      digest=json.dumps([f.to_dict() for f in digest], indent=1, default=str))
        raw = self._call(self.system_prompt(seg), user, None)
        extra = parse_agenda(raw, seg.stem, self.manifests, seg.inventory,
                             Limits(max_phenomena=self.limits.max_phenomena, max_checks=max_checks,
                                    max_windows=self.limits.max_windows),
                             seg.comparison_mode, seg.frame_step_s, diagnostic=True)
        return extra, raw
