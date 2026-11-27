"""The ++ inquiry loop (setup/AGENTIC_EVALUATION.md §5.8, r3.19 / r3.20).

A bounded second look after the base report: typed actions only, fallbacks pre-declared in the frozen
agenda (mass 0, never voting, never observed), a code-owned variant verdict whose Verifier tie-break needs
two agreeing looks and survives the blind stage-1 readings by weighted majority, demotion of a decided
verdict a confirmed reading contradicts, dissent promotions, actor crops and decodable-range clamping.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pytest

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evaluation.agentic import evidence as ev
from evaluation.agentic import inquiry as inq
from evaluation.agentic.controller import AgenticConfig
from evaluation.agentic.freeze import with_fixed
from evaluation.agentic.manifests import load_manifests
from evaluation.agentic.schema import (
    SEM_DIFFERENT_OUTCOME, SEM_SAME_EVENT, SEM_UNDECIDABLE, CheckResult, EvaluationAgenda, SemanticVerdict,
    TempoEstimate,
)
from evaluation.agentic.semantic import semantic_checks
from evaluation.tests.test_agentic_controller import (
    FakeModel, TinyFrameSource, candidate, make_controller, make_executor, make_segment,
)


class InquiryModel(FakeModel):
    """FakeModel plus canned inquiry turns: ``script`` = action lists per round; ``looks`` = outcome
    answers per look (the last one repeats); ``stage1_outcome`` is put into every stage-1 answer."""

    def __init__(self, script: List[List[Dict]], looks=(("same", 0.9),), stage1_outcome: str = "", agenda_dict=None):
        super().__init__(agenda_dict)
        self.script, self.looks, self.stage1_outcome = script, list(looks), stage1_outcome
        self.inquiry_prompts: List[str] = []
        self.look_prompts: List[str] = []

    def generate_text(self, prompt, system_prompt=None, **kw):
        if "INQUIRY round" in prompt:
            self.inquiry_prompts.append(prompt)
            idx = min(len(self.inquiry_prompts) - 1, len(self.script) - 1)
            return json.dumps({"reasoning": "canned", "actions": self.script[idx]})
        if "Compare the END STATES" in prompt:
            self.look_prompts.append(prompt)
            o, c = self.looks[min(len(self.look_prompts) - 1, len(self.looks) - 1)]
            return json.dumps({"outcome": o, "confidence": c, "note": "n"})
        raw = super().generate_text(prompt, system_prompt, **kw)
        if self.stage1_outcome and "Describe what happens on side A" in prompt:
            d = json.loads(raw)
            d["outcome"] = self.stage1_outcome
            return json.dumps(d)
        return raw


# undecidable under the fixture's anchors: ceiling 0.95, floors 0.10 / 0.30 -> anchored 0.41 sits between
# the v2 thresholds (t_diff 0.285, t_same 0.62)
MID = {"ceiling": 0.95, "floor_frozen": 0.10, "floor_mismatch": 0.30, "good": 0.45, "bad": 0.15}
HIGH = {"ceiling": 0.95, "floor_frozen": 0.10, "floor_mismatch": 0.30, "good": 0.90, "bad": 0.15}


def _run(tmp_path, script, values=None, looks=(("same", 0.9),), stage1="", executor=None, inquiry=True, frames=True):
    model = InquiryModel(script, looks=looks, stage1_outcome=stage1)
    ctrl, model, layout = make_controller(tmp_path, model=model, values=values or MID)
    if executor is not None:
        ctrl.execute = executor
    if frames:
        ctrl.frame_source_factory = lambda o, g, d: TinyFrameSource(Path(d))
    ctrl.cfg.inquiry_enabled = inquiry
    seg = make_segment(tmp_path)
    frozen = ctrl.build_agenda(seg)
    assert not frozen.failed
    report = ctrl.evaluate_candidate(frozen, seg, candidate(tmp_path, "good"))
    return ctrl, model, frozen, report


class TestFallbacksInTheAgenda:
    def test_fallbacks_are_fixed_massless_and_never_vote(self):
        m = load_manifests(_REPO / "configs" / "evaluation")
        agenda = with_fixed(EvaluationAgenda(segment="s"), m)
        fbs = [c for c in agenda.checks if c.is_fallback]
        assert {c.id for c in fbs} == {"fb_vjepa2_global", "fb_relation_transitions_scene", "fb_end_state_relations_scene"}
        assert all(c.fixed and c.is_semantic and c.weight_in_phenomenon == 0.0 and c.fallback_for for c in fbs)
        assert not any(c.is_fallback for c in semantic_checks(agenda.checks))
        assert all(c.params.get("scene_only") for c in fbs if c.metric.endswith("_f1"))

    def test_inquiry_is_an_execution_option_not_a_version(self):
        m = load_manifests(_REPO / "configs" / "evaluation")
        assert AgenticConfig(inquiry_enabled=True).evaluator_version(m) == AgenticConfig().evaluator_version(m)
        assert AgenticConfig(inquiry_enabled=True).execution_options()["inquiry_enabled"] is True


class TestLoop:
    def test_tie_break_needs_two_agreeing_looks_and_leaves_the_base_untouched(self, tmp_path):
        script = [[{"action": "look_again", "start_frac": 0.5, "end_frac": 1.0, "frames": 4}],
                  [{"action": "stop", "outcome": "same", "confidence": 0.9, "note": "lands"}]]
        _, model, frozen, with_inq = _run(tmp_path / "a", script)
        _, _, _, without = _run(tmp_path / "b", script, inquiry=False)
        assert with_inq.semantic["verdict"] == SEM_UNDECIDABLE and without.semantic["verdict"] == SEM_UNDECIDABLE
        assert with_inq.constructs["reference_fidelity"].to_dict() == without.constructs["reference_fidelity"].to_dict()
        assert without.inquiry == {} and without.variants == {}
        rec = with_inq.inquiry
        assert "undecidable" in rec["triggered"]
        assert len(rec["looks"]) == 2 and rec["looks"][1].get("auto") is True        # the confirmation look
        assert rec["looks"][0]["salt"] != rec["looks"][1]["salt"]
        assert all(l["image"] for l in rec["looks"]) and rec["looks"][0]["crops"] > 0   # actor crops rendered
        assert rec["confirmed_reading"] == "same"
        assert rec["verdict_base"] == SEM_UNDECIDABLE and rec["verdict_pp"] == SEM_SAME_EVENT
        assert rec["verdict_source"] == "verifier_inquiry"
        assert rec["verifier_calls"] == 4                                             # 2 rounds + 2 looks
        pp = with_inq.variants["pp"]
        assert pp["semantic"]["verdict"] == SEM_SAME_EVENT and pp["verdict_source"] == "verifier_inquiry"
        assert pp["inquiry_version"].startswith("inq_") and pp["confirmed_reading"] == "same"
        assert not any(l.get("semantic_undecided") for l in pp["levels"].values())
        assert len(model.look_prompts) == 2 and "crop of the main actor" in model.look_prompts[0]

    def test_one_look_or_disagreeing_looks_never_break_a_tie(self, tmp_path):
        script = [[{"action": "stop", "outcome": "same", "confidence": 0.9, "note": "sure"}]]
        _, _, _, rep = _run(tmp_path / "a", script, looks=(("same", 0.9), ("different", 0.9)))
        assert rep.inquiry["verdict_pp"] == SEM_UNDECIDABLE and rep.inquiry["verdict_source"] == "code"
        assert rep.inquiry["confirmed_reading"] == "" and len(rep.inquiry["looks"]) == 2
        _, _, _, rep2 = _run(tmp_path / "b", script, frames=False)                   # no frames: no looks at all
        assert rep2.inquiry["verdict_pp"] == SEM_UNDECIDABLE and rep2.inquiry["verdict_source"] == "code"
        assert all(l.get("note") == "frames_unavailable" for l in rep2.inquiry["looks"])

    def test_stage1_weighted_majority_can_block(self, tmp_path):
        script = [[{"action": "stop", "outcome": "same", "confidence": 0.9}]]
        _, _, _, rep = _run(tmp_path, script, stage1="different")     # every blind reading says different at 0.7
        assert rep.inquiry["confirmed_reading"] == "same"
        assert rep.inquiry["verdict_pp"] == SEM_UNDECIDABLE and "weighted majority" in rep.inquiry["reason"]

    def test_confirmed_contradiction_demotes_a_decided_verdict(self, tmp_path):
        # base same_event (0.90 everywhere); the blind readings say stalled -> outcome_conflict triggers;
        # two looks confirm stalled -> the variant demotes to undecidable, never to different_outcome
        script = [[{"action": "stop", "outcome": "stalled", "confidence": 0.9, "note": "hovers"}]]
        _, _, _, rep = _run(tmp_path, script, values=HIGH, looks=(("stalled", 0.85),), stage1="stalled")
        assert rep.semantic["verdict"] == SEM_SAME_EVENT
        assert "outcome_conflict" in rep.inquiry["triggered"]
        assert rep.inquiry["verdict_pp"] == SEM_UNDECIDABLE and rep.inquiry["verdict_source"] == "verifier_inquiry"
        assert "demoted" in rep.inquiry["reason"]
        assert rep.variants["pp"]["semantic"]["verdict"] == SEM_UNDECIDABLE
        assert rep.constructs["reference_fidelity"].to_dict() != {} and rep.semantic["verdict"] == SEM_SAME_EVENT

    def test_no_trigger_means_no_loop(self, tmp_path):
        script = [[{"action": "stop", "outcome": "different", "confidence": 0.9}]]
        _, model, _, rep = _run(tmp_path, script, values=HIGH)
        assert rep.semantic["verdict"] == SEM_SAME_EVENT
        assert rep.inquiry["triggered"] == [] and rep.inquiry["reason"] == "no trigger"
        assert model.inquiry_prompts == [] and rep.variants["pp"]["semantic"]["verdict"] == SEM_SAME_EVENT

    def test_promotion_scores_the_primary_mass_with_the_fallback(self, tmp_path):
        base_exec = make_executor(MID)

        def executor(ctx, check, record, manifests, raw_ok=False):
            if check.id == "fixed_event_onset" and "good" in ctx.gen_dir.name:
                return CheckResult.unresolved(check, "label_vocabulary_mismatch: ['person'] absent")
            return base_exec(ctx, check, record, manifests, raw_ok)

        script = [[{"action": "requery", "check": "fixed_event_onset", "with": "fb_vjepa2_global"},
                   {"action": "requery", "check": "fixed_event_onset", "with": "fixed_clip_dtw"},   # not a fallback
                   {"action": "stop", "outcome": "unclear", "confidence": 0.5}]]
        _, model, frozen, rep = _run(tmp_path, script, executor=executor)
        assert "measurement_problem_with_fallback" in rep.inquiry["triggered"]
        assert rep.inquiry["promotions"] == {"fixed_event_onset": "fb_vjepa2_global"}
        assert rep.inquiry["promotion_reasons"]["fixed_event_onset"].startswith("unresolved:")
        acts = rep.inquiry["rounds"][0]["actions"]
        assert [a["accepted"] for a in acts] == [True, False, True]
        base_rf = rep.constructs["reference_fidelity"]
        pp_rf = rep.variants["pp"]["constructs"]["reference_fidelity"]
        assert base_rf.unresolved_mass > 0 and pp_rf["unresolved_mass"] < base_rf.unresolved_mass
        assert pp_rf["lower"] > base_rf.lower
        assert "fb_vjepa2_global" not in {e["spec"]["id"] for e in rep.checks if e.get("finding")}
        assert rep.semantic["scores"].get("fb_vjepa2_global") is None

    def test_dissent_alone_does_not_replace_a_primary(self, tmp_path):
        """r4.0 §5a.6: a primary is replaced for a demonstrated measurement problem, not for
        disagreeing. On OOPS 6369 the dissenting checks were the two that read the ACTOR, and
        their scene-wide fallbacks answer a question about the rest of the room instead."""
        base_exec = make_executor(HIGH)
        low = {"fixed_relation_transitions", "fixed_end_state_relations", "fixed_event_onset"}

        def executor(ctx, check, record, manifests, raw_ok=False):
            res = base_exec(ctx, check, record, manifests, raw_ok)
            if check.id in low and "good" in ctx.gen_dir.name:
                res.value = 0.15
                res.anchored = 0.06
            return res

        script = [[{"action": "requery", "check": "fixed_relation_transitions", "with": "fb_relation_transitions_scene"},
                   {"action": "stop", "outcome": "unclear", "confidence": 0.3}]]
        _, model, frozen, rep = _run(tmp_path, script, values=HIGH, executor=executor)
        assert rep.semantic["verdict"] == SEM_UNDECIDABLE
        assert "dissent_with_fallback" not in rep.inquiry["triggered"]
        assert rep.inquiry["eligibility"] == {}                       # nothing was eligible
        assert rep.inquiry["promotions"] == {}                        # so the requery was refused
        acts = rep.inquiry["rounds"][0]["actions"]
        assert acts[0]["accepted"] is False and "not an eligible fallback" in acts[0]["why"]
        # the base verdict stands: the loop widened nothing and invented nothing
        assert rep.variants["pp"]["semantic"]["verdict"] == SEM_UNDECIDABLE

    def test_dissent_promotions_remain_available_behind_the_flag(self, tmp_path):
        """The r3.20 rule is still implemented; r4.0 turns it off by default."""
        from evaluation.agentic.inquiry import eligible_promotions
        from evaluation.agentic.schema import EvaluationAgenda, FrozenAgenda, ST_OBSERVED, Check, CheckResult
        from evaluation.agentic.semantic import semantic_verdict

        primary = Check(id="p", phenomenon="sc", construct="reference_fidelity", metric="event_onset_f1",
                        axis="E", level="semantic", alignment_policy="set", min_samples=1)
        other = Check(id="o", phenomenon="sc", construct="reference_fidelity", metric="clip_trajectory_dtw",
                      axis="B", level="semantic", alignment_policy="dtw", min_samples=1)
        other2 = Check(id="o2", phenomenon="sc", construct="reference_fidelity", metric="end_state_clip_similarity",
                       axis="B", level="semantic", alignment_policy="set", min_samples=1)
        fb = Check(id="fb", phenomenon="sc", construct="reference_fidelity", metric="vjepa2_global_distance",
                   axis="K", level="semantic", alignment_policy="set", role="fallback", fallback_for="p")
        agenda = EvaluationAgenda(segment="s")
        agenda.checks = [primary, other, other2, fb]
        frozen = FrozenAgenda(agenda=agenda, scored_check_ids=["p", "o", "o2", "fb"])

        def obs(cid, v):
            return CheckResult(check_id=cid, status=ST_OBSERVED, value=v, anchored=v, samples=20)

        results = {"p": obs("p", 0.05), "o": obs("o", 0.95), "o2": obs("o2", 0.95), "fb": obs("fb", 0.9)}
        verdict = semantic_verdict([primary, other, other2], results, {})
        assert eligible_promotions(frozen, results, [], verdict, dissent=False, cfg={}) == {}
        got = eligible_promotions(frozen, results, [], verdict, dissent=True, cfg={})
        assert got["p"]["reason"] == "dissent" and got["p"]["fallbacks"] == ["fb"]

    def test_ask_returns_result_detail(self, tmp_path):
        script = [[{"action": "ask", "checks": ["fixed_relation_transitions"]}],
                  [{"action": "stop", "outcome": "unclear", "confidence": 0.1}]]
        _, model, _, rep = _run(tmp_path, script)
        assert "### fixed_relation_transitions" in model.inquiry_prompts[1]
        assert "result: status=" in model.inquiry_prompts[1]


class TestVariantVerdictRule:
    class F:
        calibration: Dict = {}

    def _v(self, stop, stage1, looks, cfg=None, tempo=None):
        return inq.variant_verdict([], {}, {}, self.F(), {"min_s_checks": 2}, True, tempo, stop, stage1,
                                   cfg or inq._DEFAULT_CFG, looks=looks)

    def test_two_confident_looks_confirm(self):
        looks = [{"outcome": "same", "confidence": 0.8}, {"outcome": "same", "confidence": 0.75}]
        out, source, why, confirmed = self._v({"outcome": "same", "confidence": 0.9}, {}, looks)
        assert out.verdict == SEM_SAME_EVENT and source == "verifier_inquiry" and confirmed == "same"

    def test_stalled_and_different_agree_on_the_verdict(self):
        looks = [{"outcome": "stalled", "confidence": 0.8}, {"outcome": "different", "confidence": 0.9}]
        out, source, _, confirmed = self._v({}, {}, looks)
        assert out.verdict == SEM_DIFFERENT_OUTCOME and source == "verifier_inquiry" and confirmed == "different"

    def test_stop_contradicting_the_looks_blocks(self):
        looks = [{"outcome": "same", "confidence": 0.8}, {"outcome": "same", "confidence": 0.9}]
        out, source, why, confirmed = self._v({"outcome": "different", "confidence": 0.9}, {}, looks)
        assert out.verdict == SEM_UNDECIDABLE and source == "code" and confirmed == "" and "contradicts" in why

    def test_weighted_majority_rule(self):
        looks = [{"outcome": "same", "confidence": 0.8}, {"outcome": "same", "confidence": 0.9}]
        s1 = {"c1": ("different", 0.3), "c2": ("same", 0.9)}
        out, source, _, _ = self._v({}, s1, looks)
        assert out.verdict == SEM_SAME_EVENT
        s2 = {"c1": ("different", 0.9), "c2": ("same", 0.3)}
        out, source, why, _ = self._v({}, s2, looks)
        assert out.verdict == SEM_UNDECIDABLE and "weighted majority" in why
        out, _, why, _ = self._v({}, s1, looks, cfg={**inq._DEFAULT_CFG, "stage1_rule": "unanimous"})
        assert out.verdict == SEM_UNDECIDABLE and "disagree" in why

    def test_out_of_range_tempo_blocks_same_event(self):
        looks = [{"outcome": "same", "confidence": 0.8}, {"outcome": "same", "confidence": 0.9}]
        out, _, why, _ = self._v({}, {}, looks, tempo=TempoEstimate(status="out_of_range", reason="ratio 3.3"))
        assert out.verdict == SEM_UNDECIDABLE and "tempo" in why

    def test_actions_parse_leniently(self):
        acts, why = inq._parse_actions('```json\n{"reasoning": "r", "actions": [{"action": "STOP", "outcome": "same"}, {"nope": 1}]}\n```')
        assert acts == [{"action": "stop", "outcome": "same"}] and why == "r"
        assert inq._parse_actions("not json")[0] == []

    def test_dissent_detection(self):
        v = SemanticVerdict(scores={"a": 0.9, "b": 0.9, "c": 0.9, "d": 0.1, "e": 0.45},
                            check_thresholds={k: {"tau_same": 0.6, "tau_diff": 0.3, "source": "floors"} for k in "abcde"})
        assert inq.dissenting(v) == ["d"]                              # e does not vote; d is outvoted 3:0


class TestEvidenceHelpers:
    def test_max_decodable_clamps_to_what_the_source_serves(self, tmp_path):
        class Truncated(TinyFrameSource):
            def frame(self, side, i):
                return None if (side == "gen" and i > 40) else super().frame(side, i)
        src = Truncated(tmp_path / "f")
        assert ev.max_decodable(src, "gen", 100) == 40 and ev.max_decodable(src, "orig", 100) == 100
        assert ev.max_decodable(src, "gen", 10) == 10

        class Nothing(TinyFrameSource):
            def frame(self, side, i):
                return None
        assert ev.max_decodable(Nothing(tmp_path / "g"), "gen", 50) == -1

    def test_actor_box_and_crop_grid(self, tmp_path):
        tracker = {"tracks": {"man_1": {"label": "man", "trajectory": [{"frame": 10, "bbox": [100, 50, 160, 200]},
                                                                        {"frame": 11, "bbox": [102, 50, 170, 200]}]},
                              "cup_0": {"label": "cup", "trajectory": [{"frame": 10, "bbox": [0, 0, 5, 5]}]}}}
        assert ev.actor_box(tracker, ["person"], 12) == [102, 50, 170, 200]          # largest within tolerance
        assert ev.actor_box(tracker, ["person"], 40) is None
        src = TinyFrameSource(tmp_path / "f")
        rows = [(src.frame("orig", 1), [100, 50, 160, 200], src.frame("gen", 1), None)]
        out = ev.evidence_grid_with_crops(rows, "orig_left", tmp_path / "grid.jpg", {"orig": (640, 360), "gen": (640, 360)}, tile=32)
        from PIL import Image
        img = Image.open(out)
        assert img.width == 4 * 32 and img.height == 32


class TestSequentialFrameSource:
    def test_frames_decode_in_any_order_and_the_end_is_reachable(self, tmp_path):
        import cv2
        import numpy as np

        n, w, h = 30, 48, 32
        path = tmp_path / "v.mp4"
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (w, h))
        for f in range(n):
            img = np.full((h, w, 3), 20, dtype=np.uint8)
            img[:, : min(w, f + 1)] = (0, 0, 255)
            vw.write(img)
        vw.release()
        src = ev.VideoFrameSource(path, path, tmp_path / "frames")
        assert src.available
        assert src.frame("gen", 29) is not None                     # the last frame, reached by grabbing
        assert src.frame("gen", 5) is not None                      # earlier: reopen, no seek
        assert src.frame("gen", 29) is not None                     # cached
        assert src.frame("gen", 60) is None and src.frame("gen", 45) is None
        assert src.last_decodable("orig", 100) == 29 and src.last_decodable("orig", 10) == 10
        assert ev.max_decodable(src, "orig", 100) == 29
