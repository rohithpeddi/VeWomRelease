"""
Reflector / Verifier (§3.2, §8.2–8.4, §8.6): two-stage protocol.

Stage 1 is blind: no numbers, no roles, A/B evidence ids, randomised
display order, stage-1 confidence. Stage 2 reconciles the observation with
the deterministic ``CheckResult``. The Verifier never produces a number and
never edits the agenda.
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from evaluation.agentic import evidence as ev
from evaluation.agentic.manifests import PROMPT_DIR, Manifests
from evaluation.agentic.parser import parse_finding, parse_observation
from evaluation.agentic.planner import load_prompts, render
from evaluation.agentic.schema import (
    FEEDBACK_TYPES_PHASE_A, FEEDBACK_TYPES_PHASE_B, FEEDBACK_TYPES_PHASE_C,
    CalibrationRecord, Check, CheckFinding, CheckResult, Observation,
)

logger = logging.getLogger(__name__)


def _tool_guide() -> str:
    try:
        from configs.prompts import load_prompt_config
        return str(load_prompt_config("anticipation/tool_guide").get("tool_guide", ""))
    except Exception:  # noqa: BLE001 — the guide is a nicety, not a dependency
        return ""


def outcome_conflicts(outcome: str, verdict: str) -> bool:
    """Does the Verifier's blind outcome reading contradict the code verdict? (advisory, §5.6.5)"""
    if not outcome or not verdict or outcome == "unclear":
        return False
    if verdict == "same_event":
        return outcome in ("different", "stalled")
    if verdict == "different_outcome":
        return outcome == "same"
    return False


class Verifier:
    def __init__(self, model: Any, manifests: Manifests, prompt_dir: Optional[Path] = None,
                 seed: Optional[int] = None, max_new_tokens: int = 1024):
        self.model = model
        self.manifests = manifests
        self.prompts = load_prompts("verifier", prompt_dir)
        try:                                  # §5.8: inquiry prompts live beside, not inside, evaluator_version
            self.prompts.update(load_prompts("inquiry/inquiry", prompt_dir))
        except FileNotFoundError:
            pass
        self.rng = random.Random(seed)
        self.max_new_tokens = max_new_tokens
        self.tool_guide = _tool_guide()

    def _call(self, user: str, image_path: Optional[Path] = None) -> str:
        """One model call; thinking off (the answer is a short JSON object, §3.2) and a fixed token budget."""
        system = self.prompts["system"]
        if image_path is not None and Path(image_path).exists() and hasattr(self.model, "generate_from_image"):
            return self.model.generate_from_image(str(image_path), user, system_prompt=system,
                                                  max_new_tokens=self.max_new_tokens, enable_thinking=False)
        return self.model.generate_text(user, system_prompt=system, max_new_tokens=self.max_new_tokens,
                                        enable_thinking=False)

    # -- stage 1 --------------------------------------------------------------
    def observe_blind(self, check: Check, records_orig: Sequence[ev.EvidenceRecord],
                      records_gen: Sequence[ev.EvidenceRecord], window_s: Tuple[Any, Any],
                      context_s: Tuple[Any, Any], image_path: Optional[Path] = None,
                      display_order: Optional[str] = None) -> Tuple[Observation, Set[str], Dict[str, str]]:
        order = display_order or ev.random_display_order(self.rng)
        a, b, mapping = ev.blind(records_orig, records_gen, order)
        shown = ev.shown_eids(a, b)
        level_note = ("This is a SEMANTIC check: it compares the whole future of both sides, and the two sides "
                      "may run at different speeds. Judge what happens and in what order, not when."
                      if check.is_semantic else
                      "The frames of the two sides are matched by physical moment; the sides may have been "
                      "time-warped to line up, so compare what is shown, not the clock.")
        # §5.6.5 / review 8: the outcome question. A continuation can look right frame by frame and
        # still never arrive: state whether side A reaches the same END STATE as side B.
        outcome_q = ("Then answer the OUTCOME question: by the end of the shown window, does side A reach the "
                     "same end state as side B (\"same\"), a different end state (\"different\"), or does one side "
                     "stall, freeze or hover without completing the action (\"stalled\")? Use \"unclear\" only when "
                     "the frames do not show the end."
                     if check.is_semantic else "Set \"outcome\" to \"unclear\" for this check.")
        user = render(
            self.prompts["stage1_blind"], check_id=check.id, kind=check.kind, name=check.name,
            objects=json.dumps(check.objects), start_s=window_s[0], end_s=window_s[1],
            ctx_start_s=context_s[0], ctx_end_s=context_s[1], rationale=check.rationale or "(none given)",
            facts_a=ev.render_records(a), facts_b=ev.render_records(b), tool_guide=self.tool_guide,
            level=check.level or "dynamics", level_note=level_note, outcome_question=outcome_q,
        )
        raw = self._call(user, image_path)
        obs = parse_observation(raw, check.id, shown, mapping, order)
        return obs, shown, mapping

    # -- stage 2 --------------------------------------------------------------
    def reconcile(self, check: Check, observation: Observation, result: CheckResult,
                  shown_real: Set[str], semantic_note: str = "", verdict: str = "") -> CheckFinding:
        """Stage 2. ``semantic_note`` (§5.6.5) tells the model the semantic verdict and tempo for
        level-S checks and for detail checks executed under the warp; it is context, never a score.
        ``verdict`` lets the finding record when the blind outcome reading contradicts the code verdict."""
        side_a_role = "generated video" if observation.display_order == "gen_left" else "original video"
        obs_payload = dict(observation.sides)
        if observation.outcome:
            obs_payload["outcome_reading"] = observation.outcome
        user = render(
            self.prompts["stage2_reconcile"], check_id=check.id,
            observation=json.dumps(obs_payload, default=str), side_a_role=side_a_role,
            value=result.value, anchored=result.anchored, floor=result.floor, ceiling=result.ceiling,
            status=result.status, status_reason=result.reason, timing_error_s=result.timing_error_s,
            order_reversed=result.order_reversed, semantic_note=semantic_note or "(none)",
        )
        raw = self._call(user)
        finding = parse_finding(raw, check.id, observation, shown_real, FEEDBACK_TYPES_PHASE_B, "candidate")
        finding.reconciliation["outcome_reading"] = observation.outcome
        finding.reconciliation["outcome_conflict"] = outcome_conflicts(observation.outcome, verdict)
        return finding

    # -- ++ inquiry (§5.8) ------------------------------------------------------
    def inquire(self, state: Dict[str, Any], looks: List[Dict[str, Any]], facts: Dict[str, str],
                round_index: int = 0, rounds_left: int = 1, can_look: bool = True) -> str:
        """One inquiry turn: the candidate's semantic state, earlier looks and any facts asked for;
        the model answers with typed actions. Returns the raw text (parsed by ``inquiry``)."""
        user = render(
            self.prompts["inquiry_round"], state=json.dumps(state, default=str),
            looks=json.dumps(looks, default=str) if looks else "(none yet)",
            facts="\n".join(f"### {k}\n{v}" for k, v in facts.items()) if facts else "(none requested)",
            round_index=round_index, rounds_left=rounds_left,
            look_note=("You may request ONE look_again." if can_look else "The look budget is spent: do not request look_again."),
        )
        return self._call(user)

    def look(self, image_path: Path, start_frac: float, end_frac: float, n_frames: int,
             crops: bool = False) -> Dict[str, Any]:
        """The outcome question over a fresh blind grid (A/B order randomised by the caller)."""
        crop_note = ("Each side shows two tiles per row: the whole frame and, beside it, a crop of the main actor "
                     "(grey when the actor was not tracked in that frame). Judge the actor's end state from the crops "
                     "and the scene from the frames." if crops else
                     "Each side shows one tile per row: the whole frame.")
        user = render(self.prompts["inquiry_look"], start_pct=int(round(100 * start_frac)),
                      end_pct=int(round(100 * end_frac)), n_frames=n_frames, crop_note=crop_note)
        raw = self._call(user, image_path)
        try:
            from evaluation.agentic.parser import extract_json
            data = extract_json(raw)
        except Exception:  # noqa: BLE001
            return {"outcome": "unclear", "confidence": None, "note": "unparseable", "raw": str(raw)[:400]}
        return {"outcome": str(data.get("outcome", "unclear")).lower(), "confidence": data.get("confidence"),
                "note": str(data.get("note", ""))[:400]}

    # -- Phase A anchor review ----------------------------------------------
    def review_anchor(self, segment: str, check: Check, observation: Observation,
                      record: CalibrationRecord, shown_real: Set[str],
                      floor_records: Optional[Dict[str, Sequence[ev.EvidenceRecord]]] = None,
                      image_path: Optional[Path] = None) -> CheckFinding:
        calibration = record.to_dict()
        if floor_records:
            calibration["floor_evidence"] = {role: ev.render_records(recs, max_chars=1500)
                                             for role, recs in floor_records.items()}
            shown_real = set(shown_real) | {r.eid for recs in floor_records.values() for r in recs}
        user = render(
            self.prompts["anchor_review"], segment=segment, check_id=check.id, kind=check.kind,
            name=check.name, objects=json.dumps(check.objects),
            calibration=json.dumps(calibration, default=str),
            observation=json.dumps(observation.sides, default=str),
        )
        raw = self._call(user, image_path)
        finding = parse_finding(raw, check.id, observation, shown_real, FEEDBACK_TYPES_PHASE_A, "task")
        finding.feedback = [f for f in finding.feedback if f.scope == "task"]   # candidate items cannot exist here
        return finding

    # -- Phase C --------------------------------------------------------------
    def candidate_feedback(self, segment: str, gen_video_id: str, report: Dict[str, Any],
                           shown_real: Set[str]) -> CheckFinding:
        user = render(self.prompts["diagnostic_feedback"], segment=segment, gen_video_id=gen_video_id,
                      report=json.dumps(report, default=str)[:20000])
        raw = self._call(user)
        return parse_finding(raw, "diagnostic", None, shown_real, FEEDBACK_TYPES_PHASE_C, "candidate")
