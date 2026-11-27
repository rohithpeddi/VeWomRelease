"""End-to-end control flow with a fake VLM on synthetic caches: Phase A freeze, Phase B scoring,
deferred CA, provisional constructs, fingerprint-validated reuse, multimodal evidence, fallback baseline,
one-to-many candidate discovery and cell-grouped aggregation."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import pytest

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evaluation.agentic import evidence as ev
from evaluation.agentic.calibration import anchor_value
from evaluation.agentic.controller import (
    AgenticConfig, CandidateInputs, Controller, EvidenceProvider, RefineConfig, fingerprint_dir,
)
from evaluation.agentic.manifests import load_manifests
from evaluation.agentic.parser import Inventory, Limits
from evaluation.agentic.planner import Planner, SegmentInputs
from evaluation.agentic.schema import (
    CA, CAL_CEILING_VALIDATED, CAL_DEFERRED, CAL_DISCRIMINATES, PP, RF, ST_OBSERVED, ST_UNAVAILABLE,
    ST_UNRESOLVED, VQ, CheckResult, FrozenAgenda,
)
from evaluation.agentic.storage import Layout, read_json
from evaluation.agentic.verifier import Verifier
from evaluation.run_agentic_scoring import aggregate, match_candidates, mismatch_partner
from evaluation.scoring.aggregate import load_weights
from evaluation.tests.agentic_fixtures import Scene, write_cache
from evaluation.tests.test_agentic_contracts import sample_agenda_dict


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------


class FakeModel:
    """Returns canned JSON keyed on the prompt; records every call, including image calls."""

    def __init__(self, agenda_dict=None):
        self.agenda = agenda_dict or sample_agenda_dict()
        self.calls: List[Dict[str, str]] = []
        self.image_calls: List[Dict[str, str]] = []

    def generate_text(self, prompt, system_prompt=None, **kw):
        self.calls.append({"prompt": prompt, "system": system_prompt or ""})
        if "Produce the agenda now" in prompt or "Revise the agenda" in prompt:
            return "<think>ok</think>\n```json\n" + json.dumps(self.agenda) + "\n```"
        if "Describe what happens on side A" in prompt:
            eids_a = [l.split("]")[0][1:] for l in prompt.splitlines() if l.startswith("[A:")]
            eids_b = [l.split("]")[0][1:] for l in prompt.splitlines() if l.startswith("[B:")]
            return json.dumps({"sides": {"A": {"summary": "a", "cites": eids_a[:1]},
                                         "B": {"summary": "b", "cites": eids_b[:1]}},
                               "instance_match": "matched", "confidence": 0.7})
        if "Is this result consistent" in prompt:
            return json.dumps({"agreement": "agree", "mechanism": None, "note": "fine",
                               "verdict_reading": "pass", "confidence": 0.8, "feedback": []})
        if "reviewing the evaluation agenda" in prompt:
            return json.dumps({"feedback": []})
        if "DIAGNOSTIC" in prompt:
            return json.dumps({"segment": "s", "phenomena": [], "checks": []})
        if "diagnostic pass" in prompt:
            return json.dumps({"feedback": []})
        return "{}"

    def generate_from_video(self, video_path, prompt, system_prompt=None, **kw):
        return self.generate_text(prompt, system_prompt)

    def generate_from_image(self, image_path, prompt, system_prompt=None, **kw):
        self.image_calls.append({"image": str(image_path), "prompt": prompt})
        return self.generate_text(prompt, system_prompt)


def make_executor(values: Dict[str, float]):
    """values: substring of the candidate cache dir name -> raw value; matching/samples come from the real context."""

    def execute(ctx, check, record, manifests, raw_ok=False):
        name = ctx.gen_dir.name
        value = None
        for key, v in values.items():
            if key in name:
                value = v
        if value is None:
            return CheckResult.unavailable(check, "missing_cache:gen")
        if check.construct == CA and ctx.text is None:
            return CheckResult.unavailable(check, "missing_text")
        res = CheckResult(check_id=check.id, check_hash=check.hash, samples=max(ctx.samples, 10),
                          samples_source="fake", match_outcome=ctx.match_outcome, scope_level=ctx.scope_level,
                          sides_present={"orig": True, "gen": True})
        if check.kind == "skill":
            verdict = "consistent" if value >= 0.5 else "violated"
            res.value = 1.0 if verdict == "consistent" else 0.0
            res.detail = {"verdict": verdict, "agreement": True, "instance_present": True}
        else:
            res.value = value
        if record is not None:
            res.floor, res.ceiling = record.floor_value, record.ceiling
            res.provisional = record.status == CAL_CEILING_VALIDATED
            res.anchored = anchor_value(res.value, record, 0.02)
        elif raw_ok:
            res.raw = True
        return res

    return execute


def fake_evidence(ctx, check, display_order=None, out_dir=None):
    ro = [ev.record("orig", "contact_detector", ["person_3", "ground"], 0.63, "onset")]
    rg = [ev.record("gen", "object_tracker", ["person_3"], 0.9, "track")]
    return ro, rg, None


class TinyFrameSource(ev.FrameSource):
    """Writes solid-colour frames: original red, generated blue — so the grid order can be checked."""

    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)

    @property
    def available(self) -> bool:
        return True

    def frame(self, side: str, frame_index: int) -> Optional[Path]:
        from PIL import Image
        p = self.out_dir / side / f"{frame_index}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            Image.new("RGB", (32, 32), (255, 0, 0) if side == "orig" else (0, 0, 255)).save(p)
        return p


def make_segment(tmp_path: Path, with_ca=False, scene: Optional[Scene] = None) -> SegmentInputs:
    sc = scene or Scene(tmp_path / "cache")
    orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False)
    cal = {
        "ceiling": sc.video("seg_ceiling", sc.default_tracks(generated=True)),
        "floor_frozen": sc.video("seg_floor_frozen", sc.default_tracks(generated=True, shift=40.0)),
        "floor_mismatch": sc.video("seg_floor_mismatch", sc.default_tracks(generated=True, shift=80.0)),
    }
    inv = Inventory.from_lists(["person", "skateboard", "railing", "ground"],
                               {"person_3": "person", "skateboard_1": "skateboard", "railing_0": "railing", "ground_0": "ground"})
    return SegmentInputs(stem="oops_1234_seg0", orig_dir=orig, description="grind", pnr_s=1.0, fps=sc.fps,
                         duration_s=sc.n_orig / sc.fps, seg_meta=sc.seg_meta, inventory=inv,
                         calibration_dirs=cal, has_anticipation_cells=with_ca)


def make_controller(tmp_path, model=None, values=None, verifier=True, refine_rounds=0, weights=None,
                    evidence=fake_evidence, comparison_mode=None):
    manifests = load_manifests()
    cfg = AgenticConfig(refine=RefineConfig(max_refine_rounds=refine_rounds), verifier_enabled=verifier, seed=0,
                        gen_fps=30.0, weights=weights or {}, comparison_mode=comparison_mode)
    layout = Layout(tmp_path / "out", cfg.evaluator_version(manifests))
    model = model or FakeModel()
    planner = Planner(model, manifests, Limits())
    ver = Verifier(model, manifests, seed=0) if verifier else None
    values = values or {"ceiling": 0.95, "floor_frozen": 0.10, "floor_mismatch": 0.30, "good": 0.80, "bad": 0.15}
    ctrl = Controller(cfg, manifests, layout, planner, ver, execute=make_executor(values), evidence_provider=evidence)
    return ctrl, model, layout


def candidate(tmp_path, name, text=None, scene: Optional[Scene] = None, setting="zero_shot"):
    sc = scene or Scene(tmp_path / "cache")
    d = sc.video(f"gen_{name}", sc.default_tracks(generated=True))
    return CandidateInputs(gen_video_id=f"gen_{name}", gen_dir=d, anticipation_text=text, setting=setting)


# ---------------------------------------------------------------------------
# Phase A
# ---------------------------------------------------------------------------


class TestPhaseA:
    def test_freeze_has_records_for_fixed_checks_and_pp_vq_are_provisional(self, tmp_path):
        ctrl, model, layout = make_controller(tmp_path)
        seg = make_segment(tmp_path)
        frozen = ctrl.build_agenda(seg)
        assert not frozen.failed
        fixed = [c for c in frozen.agenda.checks if c.fixed]
        assert fixed and all(c.id in frozen.calibration for c in fixed)
        for c in frozen.agenda.checks:
            rec = frozen.calibration[c.id]
            if c.construct == RF:
                assert rec.status == CAL_DISCRIMINATES, (c.id, rec)
            elif c.construct in (PP, VQ):
                assert rec.status == CAL_CEILING_VALIDATED, (c.id, rec)
        assert frozen.masses[PP].provisional and frozen.masses[VQ].provisional and not frozen.masses[RF].provisional
        assert frozen.fingerprints["orig"] and frozen.capabilities["has_ca"] is False
        assert frozen.capabilities["planning_mode"] == "text_only"
        assert layout.find_frozen(seg.stem) is not None

    def test_planner_never_sees_candidate_or_text(self, tmp_path):
        ctrl, model, _ = make_controller(tmp_path)
        seg = make_segment(tmp_path, with_ca=True)
        ctrl.build_agenda(seg)
        planner_calls = [c for c in model.calls if "Produce the agenda now" in c["prompt"]]
        assert planner_calls
        for c in planner_calls:
            assert "gen_" not in c["prompt"] and "anticipat" not in c["prompt"].lower()

    def test_deferred_ca_not_executed_in_phase_a(self, tmp_path):
        ctrl, model, _ = make_controller(tmp_path)
        seg = make_segment(tmp_path, with_ca=True)
        frozen = ctrl.build_agenda(seg)
        ca = [c for c in frozen.agenda.checks if c.construct == CA]
        assert ca
        for c in ca:
            assert frozen.calibration[c.id].status == CAL_DEFERRED
            assert frozen.calibration[c.id].ceiling is None
            assert c.id in frozen.scored_check_ids
        assert frozen.capabilities["has_ca"] is True

    def test_usable_predicate_no_refine_on_provisional(self, tmp_path):
        ctrl, model, _ = make_controller(tmp_path, refine_rounds=2)
        seg = make_segment(tmp_path)
        ctrl.build_agenda(seg)
        digest = read_json(ctrl.layout.digest_path(seg.stem, 0))
        assert digest["trigger"] is None
        assert not any("Revise the agenda" in c["prompt"] for c in model.calls)

    def test_dead_mass_triggers_refine_but_agenda_kept_when_unchanged(self, tmp_path):
        ctrl, model, _ = make_controller(tmp_path, refine_rounds=2,
                                         values={"ceiling": 0.95, "floor_frozen": 0.95, "floor_mismatch": 0.95, "good": 0.8})
        seg = make_segment(tmp_path)
        frozen = ctrl.build_agenda(seg)
        digest = read_json(ctrl.layout.digest_path(seg.stem, 0))
        assert digest["trigger"] and digest["trigger"].startswith(("dead_mass", "thin_agenda"))
        assert sum(1 for c in model.calls if "Revise the agenda" in c["prompt"]) == 1
        assert not frozen.failed and frozen.masses[RF].unmeasurable > 0

    def test_invalid_agenda_fails_after_retry(self, tmp_path):
        bad = sample_agenda_dict()
        bad["phenomena"][0]["weight"] = 0.9
        ctrl, model, _ = make_controller(tmp_path, model=FakeModel(bad))
        frozen = ctrl.build_agenda(make_segment(tmp_path))
        assert frozen.failed and "agenda invalid" in frozen.reason
        assert sum(1 for c in model.calls if "Produce the agenda now" in c["prompt"]) == 1 + ctrl.cfg.planner_retries

    def test_frozen_reuse_validates_fingerprints_and_capabilities(self, tmp_path):
        ctrl, _, _ = make_controller(tmp_path)
        seg = make_segment(tmp_path)
        frozen = ctrl.build_agenda(seg)
        loaded = ctrl.load_frozen(seg.stem, seg)
        assert loaded is not None and loaded.agenda_sha256 == frozen.agenda_sha256
        # a textual cell needs CA checks the frozen agenda lacks -> not reusable (finding 9)
        seg_ca = make_segment(tmp_path, with_ca=True)
        assert ctrl.load_frozen(seg.stem, seg_ca) is None
        # the original cache changed -> not reusable
        p = seg.orig_dir / "object_detector.json"
        data = json.loads(p.read_text()); data["metadata"]["touched"] = True
        time.sleep(0.01); p.write_text(json.dumps(data)); os.utime(p, None)
        assert fingerprint_dir(seg.orig_dir) != frozen.fingerprints["orig"]
        assert ctrl.load_frozen(seg.stem, seg) is None
        # a different evaluator version -> not reusable
        other, _, _ = make_controller(tmp_path, weights={"metric_params": {"center_error_norm": 0.5}})
        assert other.load_frozen(seg.stem) is None


# ---------------------------------------------------------------------------
# Phase B
# ---------------------------------------------------------------------------


class TestPhaseB:
    def test_same_agenda_for_every_candidate_and_scores_separate(self, tmp_path):
        ctrl, _, layout = make_controller(tmp_path)
        seg = make_segment(tmp_path)
        frozen = ctrl.build_agenda(seg)
        good = ctrl.evaluate_candidate(frozen, seg, candidate(tmp_path, "good"))
        bad = ctrl.evaluate_candidate(frozen, seg, candidate(tmp_path, "bad"))
        assert good.agenda_sha256 == bad.agenda_sha256 == frozen.agenda_sha256
        assert good.constructs[RF].lower > bad.constructs[RF].lower
        assert good.constructs[RF].coverage == pytest.approx(1.0)
        assert good.constructs[RF].lower == pytest.approx((0.8 - 0.1) / (0.95 - 0.1))
        assert good.constructs[PP].provisional and good.constructs[VQ].provisional
        assert good.constructs[CA].absent and good.ca_calibration_sha is None
        assert good.cell == "zero_shot|unknown" and good.alignment["mode"] == "future_only"
        statuses = {e["spec"]["id"]: e["result"]["status"] for e in good.checks if e["result"]}
        assert all(s == ST_OBSERVED for s in statuses.values()), statuses
        assert layout.report_path(seg.stem, "gen_good", frozen.agenda_sha256).exists()

    def test_deferred_ca_calibrated_per_candidate(self, tmp_path):
        ctrl, _, layout = make_controller(tmp_path)
        seg = make_segment(tmp_path, with_ca=True)
        frozen = ctrl.build_agenda(seg)
        with_text = ctrl.evaluate_candidate(frozen, seg, candidate(tmp_path, "good", text="the person lands"))
        assert with_text.ca_calibration_sha is not None
        assert layout.ca_calibration_path(seg.stem, "gen_good", frozen.agenda_sha256).exists()
        assert not with_text.constructs[CA].absent and with_text.constructs[CA].coverage == pytest.approx(1.0)
        no_text = ctrl.evaluate_candidate(frozen, seg, candidate(tmp_path, "bad"))
        assert no_text.ca_calibration_sha is None
        reasons = {(e["result"] or {}).get("reason") for e in no_text.checks if e["spec"]["construct"] == CA}
        assert reasons == {"missing_text"} and no_text.constructs[CA].no_evidence
        assert with_text.agenda_sha256 == no_text.agenda_sha256

    def test_text_on_an_agenda_without_ca_is_refused(self, tmp_path):
        ctrl, _, _ = make_controller(tmp_path)
        seg = make_segment(tmp_path)
        frozen = ctrl.build_agenda(seg)
        with pytest.raises(ValueError):
            ctrl.evaluate_candidate(frozen, seg, candidate(tmp_path, "good", text="t"))

    def test_deferred_collapsed_span_is_unresolved(self, tmp_path):
        ctrl, _, _ = make_controller(tmp_path, values={"ceiling": 0.95, "floor_frozen": 0.1, "floor_mismatch": 0.95, "good": 0.8})
        seg = make_segment(tmp_path, with_ca=True)
        frozen = ctrl.build_agenda(seg)
        rep = ctrl.evaluate_candidate(frozen, seg, candidate(tmp_path, "good", text="t"))
        ca_entries = [e for e in rep.checks if e["spec"]["construct"] == CA]
        assert {e["result"]["status"] for e in ca_entries} == {ST_UNRESOLVED}
        assert {e["result"]["reason"] for e in ca_entries} == {"collapsed_span_candidate"}

    def test_verifier_blind_and_advisory(self, tmp_path):
        ctrl, model, _ = make_controller(tmp_path)
        seg = make_segment(tmp_path)
        frozen = ctrl.build_agenda(seg)
        rep = ctrl.evaluate_candidate(frozen, seg, candidate(tmp_path, "good"))
        stage1 = [c["prompt"] for c in model.calls if "Describe what happens on side A" in c["prompt"]]
        assert stage1
        for p in stage1:
            assert "orig:" not in p and "gen:" not in p and "anchored=" not in p
        finding = next(e["finding"] for e in rep.checks if e["finding"])
        assert "score" not in finding and finding["observation"]["confidence_stage1"] == 0.7
        result_eids = next(e["result"]["evidence_eids"] for e in rep.checks if e["result"] and e["result"]["evidence_eids"])
        assert result_eids                                     # populated from the provider (follow-up gap)

    def test_default_evidence_provider_sends_frames_in_ab_order(self, tmp_path):
        from PIL import Image
        provider = EvidenceProvider(TinyFrameSource(tmp_path / "frames"), n_frames=3)
        ctrl, model, layout = make_controller(tmp_path, evidence=provider)
        seg = make_segment(tmp_path)
        frozen = ctrl.build_agenda(seg)
        rep = ctrl.evaluate_candidate(frozen, seg, candidate(tmp_path, "good"))
        assert rep.visual_evidence and model.image_calls
        grid = Path(model.image_calls[0]["image"])
        assert grid.exists()
        img = Image.open(grid).convert("RGB")
        left, right = img.getpixel((5, 5)), img.getpixel((img.width - 5, 5))
        # side A (left) is the generated (blue) video iff display order is gen_left
        order = "gen_left" if grid.stem.endswith("gen_left") else "orig_left"
        assert (left[2] > 200) == (order == "gen_left") and (right[0] > 200) == (order == "gen_left")
        prompt = model.image_calls[0]["prompt"]
        assert "[A:frame:" in prompt and "[B:frame:" in prompt

    def test_numbers_identical_with_verifier_off(self, tmp_path):
        seg = make_segment(tmp_path)
        ctrl_on, _, _ = make_controller(tmp_path, verifier=True)
        frozen = ctrl_on.build_agenda(seg)
        on = ctrl_on.evaluate_candidate(frozen, seg, candidate(tmp_path, "good"))
        ctrl_off, _, _ = make_controller(tmp_path / "off", verifier=False)
        off = ctrl_off.evaluate_candidate(frozen, seg, candidate(tmp_path, "good"))
        for k in on.constructs:
            assert on.constructs[k].interval == off.constructs[k].interval

    def test_comparison_mode_override_reaches_alignment(self, tmp_path):
        ctrl, _, _ = make_controller(tmp_path, comparison_mode="full_video")
        seg = make_segment(tmp_path)
        frozen = ctrl.build_agenda(seg)
        rep = ctrl.evaluate_candidate(frozen, seg, candidate(tmp_path, "good"))
        assert rep.alignment["mode"] == "full_video" and rep.comparison_mode == "full_video"

    def test_fallback_computes_full_axes_baseline(self, tmp_path):
        ctrl, _, _ = make_controller(tmp_path, weights=load_weights(None))
        seg = make_segment(tmp_path)
        rep = ctrl.fallback(seg, candidate(tmp_path, "good"), "agenda invalid")
        assert rep.fallback and "scored_full_axes" in rep.reason
        assert "axes" in rep.baseline or "fidelity" in rep.baseline or "headlines" in rep.baseline
        with pytest.raises(ValueError):
            ctrl.evaluate_candidate(FrozenAgenda.failed_for(seg.stem, "x"), seg, candidate(tmp_path, "good"))


# ---------------------------------------------------------------------------
# runner helpers
# ---------------------------------------------------------------------------


class TestRunnerHelpers:
    def test_one_to_many_candidate_matching(self):
        origs = ["s_a1b2c3d4_original", "t_a1b2c3d4_original"]
        gens = ["s_a1b2c3d4_gen_0", "s_a1b2c3d4_gen_1", "t_a1b2c3d4_gen_0", "u_a1b2c3d4_gen_0"]
        out, counts = match_candidates(origs, gens)
        assert out["s_a1b2c3d4_original"] == ["s_a1b2c3d4_gen_0", "s_a1b2c3d4_gen_1"]
        assert counts["generated_paired"] == 3 and counts["generated_unpaired"] == 1

    def test_mismatch_partner_comes_from_the_bank_not_the_candidate_pool(self, tmp_path):
        """r4.0 §5a.3: the partner is a function of the segment and the frozen bank universe."""
        from evaluation.agentic.calibration_bank import CalibrationBank

        bank = CalibrationBank(universe=["a_seg0", "a_seg1", "b_seg0"])
        dirs = {"a_seg0": tmp_path / "a0", "a_seg1": tmp_path / "a1", "b_seg0": tmp_path / "b0"}
        path, prov = mismatch_partner("a_seg0", bank, dirs)
        assert path == tmp_path / "b0" and prov["partner"] == "b_seg0"      # skips the sibling a_seg1
        # the same answer whatever else is being scored alongside it
        assert mismatch_partner("a_seg0", bank, dirs)[0] == path
        # and an empty bank is a published gap, not a substitution
        path2, prov2 = mismatch_partner("a_seg0", CalibrationBank(), dirs)
        assert path2 is None and prov2["source"] == "missing"


class TestAggregate:
    def _rep(self, seg, gen, version="ev_1", sha="a", anchors="x", adj=None, lower=0.5, cell="zero_shot", cs=None):
        return {"segment": seg, "gen_video_id": gen, "evaluator_version": version, "agenda_sha256": sha,
                "anchors_sha256": anchors, "adjudications_sha256": adj, "cell": cell,
                "constructs": cs or {"reference_fidelity": {"construct": "reference_fidelity", "planned": 1.0,
                                                            "lower": lower, "upper": lower, "coverage": 1.0}}}

    def test_dataset_level_refuses_mixed_versions(self):
        with pytest.raises(SystemExit):
            aggregate([self._rep("s1", "g1"), self._rep("s1", "g2", version="ev_2")], [])

    def test_segment_level_drops_mixed_agenda_or_anchor_hashes(self):
        out = aggregate([self._rep("s1", "g1", sha="a"), self._rep("s1", "g2", sha="b"),
                         self._rep("s2", "g1", anchors="x"), self._rep("s2", "g2", anchors="y"),
                         self._rep("s3", "g1"), self._rep("s3", "g2")], [])
        assert set(out["dropped_stems"]) == {"s1", "s2"} and out["n_reports"] == 2
        assert "agenda_sha256" in out["dropped_stems"]["s1"] and "anchors_sha256" in out["dropped_stems"]["s2"]

    def test_cells_common_segments_and_pairwise(self):
        reps = [self._rep("s1", "g1", cell="zero_shot", lower=0.8), self._rep("s2", "g1", cell="zero_shot", lower=0.8),
                self._rep("s1", "g2", cell="textual|m1", lower=0.2), self._rep("s3", "g2", cell="textual|m1", lower=0.2)]
        out = aggregate(reps, [])
        assert out["cells"] == ["textual|m1", "zero_shot"] and out["common_population"]["reference_fidelity"] == ["s1"]
        pw = out["pairwise_on_common_population"]["textual|m1 vs zero_shot"]["reference_fidelity"]
        assert pw == {"B": 1}
        zs = out["summary_by_cell"]["zero_shot"]["constructs"]["reference_fidelity"]
        assert zs["common_population"]["lower_bound"]["n"] == 1 and zs["all_rows_descriptive"]["n"] == 2

    def test_conditioning_never_compared_across_cells(self):
        cs = {"conditioning_adherence": {"construct": "conditioning_adherence", "planned": 1.0, "lower": 0.9, "upper": 0.9, "coverage": 1.0}}
        reps = [self._rep("s1", "g1", cell="textual|m1", cs=cs), self._rep("s1", "g2", cell="textual|m2", cs=cs)]
        out = aggregate(reps, [])
        assert out["pairwise_on_common_population"]["textual|m1 vs textual|m2"] == {}
