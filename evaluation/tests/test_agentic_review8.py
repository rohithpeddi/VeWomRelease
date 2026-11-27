"""Regression tests for review 8 (setup/AGENTIC_EVALUATION.md §5.6.1, §5.6.3, §5.6.5; §9a ninth table).

The 8714 case: a generation that hovers upside-down for its whole future was preferred over one that
lands, because the semantic level used SET metrics (recall of pairs / relations present anywhere in a
future) that a frozen or hovering clip satisfies, rewarded long cluttered futures, dropped the actual
collision (two instances of one class), split "man" / "people" / "player" into different labels and
let a static CLIP trajectory pass. The fixes: change-based metrics (onsets, transitions, end state),
F1 with the generated future capped at orig_future x tempo, canonical labels, focal weighting, a CLIP
stasis penalty, and a blind OUTCOME question for the Verifier.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evaluation.agentic.context import build_check_context, independent_side_pairs
from evaluation.agentic.controller import Controller
from evaluation.agentic.executor import execute_check
from evaluation.agentic.manifests import load_manifests
from evaluation.agentic.parser import Inventory, parse_observation
from evaluation.agentic.planner import SegmentInputs
from evaluation.agentic.schema import (
    CAL_DISCRIMINATES, LEVEL_SEMANTIC, RF, SEM_DIFFERENT_OUTCOME, SEM_SAME_EVENT, ST_NOT_COMPARABLE, ST_OBSERVED, ST_UNRESOLVED,
    TEMPO_ESTIMATED, CalibrationRecord, Check, EvaluationAgenda, Phenomenon, TempoEstimate, Window,
)
from evaluation.agentic.status_rules import apply_status
from evaluation.agentic.tempo import event_anchors
from evaluation.agentic.verifier import outcome_conflicts
from evaluation.scoring.alignment import AlignmentSpec
from evaluation.scoring.common import canonical_label
from evaluation.scoring.context import build_context
from evaluation.tests.agentic_fixtures import Scene, write_cache
from evaluation.tests.test_agentic_semantic import (
    ORIG_EDGES, ORIG_EVENTS, _cand, _clip, _contacts, _graphs, _map_edges, _map_events, real_controller,
    semantic_scene, tracks_at_tempo,
)


@pytest.fixture(scope="module")
def manifests():
    return load_manifests()


# ---------------------------------------------------------------------------
# canonical labels
# ---------------------------------------------------------------------------


class TestCanonicalLabels:
    def test_person_words_collapse_and_aliases_apply(self):
        for raw in ("man", "Man_18", "people", "beach volleyball player", "young woman", "skateboarder_2", "kid"):
            assert canonical_label(raw) == "person", raw
        assert canonical_label("cell phone") == "phone" and canonical_label("couch") == "sofa"
        assert canonical_label("volleyball_net") == "volleyball net"
        assert canonical_label("") == ""

    def test_tempo_anchors_keep_distinct_instances_of_one_class(self, tmp_path):
        """man_18 vs man_20 colliding IS the event (8714): the anchor must not be dropped as a self-pair."""
        sc = Scene(tmp_path / "cache")
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False,
                        extra={"contact_detector": _contacts(sc.n_orig, [(["man_18", "man_20"], 48, 60)])})
        gen = sc.video("gen_x", sc.default_tracks(generated=True),
                       extra={"contact_detector": _contacts(sc.n_gen, [(["person_1", "people_3"], 28, 40)])})
        anchors = event_anchors(build_context("s", orig, gen, sc.seg_meta, sc.fps))
        assert anchors == [(pytest.approx(0.6), pytest.approx(0.6))]
        # the literal same key is still degenerate
        same = sc.video("gen_same_key", sc.default_tracks(generated=True),
                        extra={"contact_detector": _contacts(sc.n_gen, [(["man_18", "man_18"], 28, 40)])})
        assert event_anchors(build_context("s", orig, same, sc.seg_meta, sc.fps)) == []


# ---------------------------------------------------------------------------
# the hover candidate: what the old set metrics rewarded and the new ones do not
# ---------------------------------------------------------------------------


def _hover_tracks(sc: Scene):
    """Same objects as the original, frozen at the PNR pose for the whole future."""
    return tracks_at_tempo(sc, 1e9)          # displacement ~0


def hover_scene(tmp_path: Path):
    """original (person lands on ground, skateboard reaches railing) vs a landing candidate at 1x and a
    hover candidate whose contacts and relations stay exactly as at the PNR for a LONGER future."""
    sc = Scene(tmp_path / "cache")
    fps = sc.fps
    orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False,
                    extra={"contact_detector": _contacts(sc.n_orig, ORIG_EVENTS),
                           "scene_graph_builder": _graphs(sc.n_orig, ORIG_EDGES)})
    _clip(orig, sc.n_orig, lambda f: (f - sc.pnr) / fps)
    landing = sc.video("gen_landing", tracks_at_tempo(sc, 1.0),
                       extra={"contact_detector": _contacts(sc.n_gen, _map_events(sc, 1.0)),
                              "scene_graph_builder": _graphs(sc.n_gen, _map_edges(sc, 1.0))})
    _clip(landing, sc.n_gen, lambda f: (f - sc.gen_start) / fps)
    # the hover: the PNR contacts persist (carried over), the pre-PNR relation persists, nothing changes,
    # and a longer future (200 frames) full of extra detector pairs
    hover_sc = Scene(tmp_path / "cache", n_gen=200)
    carried = [(["person_3", "ground_0"], 0, 199), (["skateboard_1", "railing_0"], 0, 199)]
    clutter = [([f"chair_{k}", f"table_{k}"], 20 + k, 40 + k) for k in range(12)]
    hover = hover_sc.video("gen_hover", _hover_tracks(hover_sc),
                           extra={"contact_detector": _contacts(200, carried + clutter),
                                  "scene_graph_builder": _graphs(200, [(("person", "above", "ground"), 0, 200),
                                                                        (("skateboard", "near", "railing"), 0, 200)])})
    _clip(hover, 200, lambda f: 0.0, frozen=True)
    return sc, orig, landing, hover


def _run_metric(sc, orig, gen_dir, metric, axis, tools, manifests, params=None):
    base = build_context("oops_1234_seg0", orig, gen_dir, sc.seg_meta, sc.fps)
    check = Check(id="c", phenomenon="p", construct=RF, metric=metric, axis=axis, scope="set" if axis == "E" else "global",
                  window=Window(start_s=None, full=True), temporal_support="whole_clip", tools=tools,
                  min_samples=1, level=LEVEL_SEMANTIC, alignment_policy="set", params=dict(params or {}))
    rec = CalibrationRecord(check_id="c", check_hash=check.hash, status=CAL_DISCRIMINATES, ceiling=1.0, floor_value=0.0,
                            selected_floor="floor_mismatch", span=1.0)
    return apply_status(check, execute_check(build_check_context(base, check), check, rec, manifests))


class TestHoverVersusLanding:
    def test_old_set_recall_could_not_tell_them_apart(self, tmp_path, manifests):
        sc, orig, landing, hover = hover_scene(tmp_path)
        a = _run_metric(sc, orig, landing, "event_set_recall", "E", ["contact_detector"], manifests)
        b = _run_metric(sc, orig, hover, "event_set_recall", "E", ["contact_detector"], manifests)
        assert a.value == pytest.approx(1.0) and b.value == pytest.approx(1.0)      # the 8714 failure mode

    def test_onset_f1_rewards_the_landing_and_zeroes_the_hover(self, tmp_path, manifests):
        sc, orig, landing, hover = hover_scene(tmp_path)
        a = _run_metric(sc, orig, landing, "event_onset_f1", "E", ["contact_detector"], manifests)
        b = _run_metric(sc, orig, hover, "event_onset_f1", "E", ["contact_detector"], manifests)
        assert a.status == ST_OBSERVED and a.value == pytest.approx(1.0), (a.reason, a.detail)
        assert b.status == ST_OBSERVED and b.value == pytest.approx(0.0), (b.reason, b.detail)
        # without focal labels only person-touching pairs count; the clutter is never counted either way
        assert b.detail["missing_pairs"] == ["ground__person"]
        assert b.detail["pair_filter"] == "person_or_focal" and not b.detail["extra_pairs"]

    def test_transition_and_end_state_f1_separate_them(self, tmp_path, manifests):
        sc, orig, landing, hover = hover_scene(tmp_path)
        for metric in ("relation_transition_f1", "end_state_relation_f1"):
            a = _run_metric(sc, orig, landing, metric, "E", ["scene_graph_builder"], manifests)
            b = _run_metric(sc, orig, hover, metric, "E", ["scene_graph_builder"], manifests)
            assert a.status == ST_OBSERVED and a.value == pytest.approx(1.0), (metric, a.reason, a.detail)
            assert b.status == ST_OBSERVED and b.value < 0.35, (metric, b.value, b.detail)
        old = _run_metric(sc, orig, hover, "scene_graph_set_f1", "E", ["scene_graph_builder"], manifests)
        assert old.value > 0.3                                                       # the set metric was lenient

    def test_clip_stasis_penalty_and_end_state_similarity(self, tmp_path, manifests):
        sc, orig, landing, hover = hover_scene(tmp_path)
        a = _run_metric(sc, orig, landing, "clip_trajectory_dtw", "B", ["clip_extractor"], manifests)
        assert a.status == ST_OBSERVED and a.value > 0.97 and a.detail["stasis_ratio"] == pytest.approx(1.0, abs=0.05)
        b = _run_metric(sc, orig, hover, "clip_trajectory_dtw", "B", ["clip_extractor"], manifests)
        assert b.value is None or b.value < 0.1, (b.status, b.reason, b.detail)      # a frozen trajectory earns nothing
        e_a = _run_metric(sc, orig, landing, "end_state_clip_similarity", "B", ["clip_extractor"], manifests)
        e_b = _run_metric(sc, orig, hover, "end_state_clip_similarity", "B", ["clip_extractor"], manifests)
        assert e_a.status == ST_OBSERVED and e_a.value > 0.95
        assert e_b.status == ST_OBSERVED and e_b.value < e_a.value - 0.3, (e_b.value, e_b.detail)

    def test_focal_weighting_changes_the_score(self, tmp_path, manifests):
        """A candidate that lands the skateboard but not the person: the same set difference costs more
        when the person is the focal actor than when the skateboard is."""
        sc, orig, landing, hover = hover_scene(tmp_path)
        # reproduces skateboard--railing, and the person touches the railing instead of the ground:
        # the person IS in its inventory (so the vocabulary gate stays out of it) but the onset is wrong
        # the original: the person touches the ground AND the railing; the candidate only the railing.
        # Both pairs involve the person, so both are in scope whatever the focal label — only the
        # WEIGHTS change, which isolates the effect of focal weighting from that of the pair filter.
        two_pairs = [(["person_3", "ground_0"], 48, 60), (["person_3", "railing_0"], 60, 70)]
        orig2 = sc.video("seg_orig2", sc.default_tracks(generated=False), generated=False,
                         extra={"contact_detector": _contacts(sc.n_orig, two_pairs)})
        # the candidate keeps touching the ground from the window start (carried over, so not an onset)
        # and reaches the railing: every class is in its inventory, only the onset set differs
        half = sc.video("gen_half", tracks_at_tempo(sc, 1.0),
                        extra={"contact_detector": _contacts(sc.n_gen, [(["person_3", "ground_0"], 0, sc.n_gen - 1)]
                                                             + _map_events(sc, 1.0, events=two_pairs[1:]))})
        plain = _run_metric(sc, orig2, half, "event_onset_f1", "E", ["contact_detector"], manifests)
        assert plain.value == pytest.approx(2 / 3), plain.detail            # P=1, R=1/2
        f_ground = _run_metric(sc, orig2, half, "event_onset_f1", "E", ["contact_detector"], manifests,
                               params={"focal_labels": ["ground"]})
        f_railing = _run_metric(sc, orig2, half, "event_onset_f1", "E", ["contact_detector"], manifests,
                                params={"focal_labels": ["railing"]})
        assert f_ground.detail["focal_labels"] == ["ground"] and f_railing.detail["focal_labels"] == ["railing"]
        assert f_ground.value == pytest.approx(0.4)          # the MISSED pair weighs 3: wo=4, wg=wi=1
        assert f_railing.value == pytest.approx(6 / 7)       # the matched pair weighs 3: wo=4, wg=wi=3
        assert f_ground.value < plain.value < f_railing.value

    def test_a_missing_label_vocabulary_is_unavailable_not_zero(self, tmp_path, manifests):
        """OOPS 8714: wan2.7's caches had no `person` at all, so every person pair was "missing" and the
        landing generation scored 0.0 while a hovering one scored 0.4. A class the detector never sought
        is missing evidence; a genuinely different scene is still a zero."""
        sc, orig, landing, hover = hover_scene(tmp_path)
        # same scene (ground, railing, skateboard) but the detector found no person
        no_person = sc.video("gen_no_person", tracks_at_tempo(sc, 1.0),
                             extra={"contact_detector": _contacts(sc.n_gen, _map_events(
                                 sc, 1.0, events=[(["skateboard_1", "railing_0"], 60, 66),
                                                  (["skateboard_1", "ground_0"], 48, 60)]))})
        r = _run_metric(sc, orig, no_person, "event_onset_f1", "E", ["contact_detector"], manifests,
                        params={"focal_labels": ["person"]})
        assert r.value is None and r.status == ST_UNRESOLVED, (r.status, r.value)
        assert "label_vocabulary_mismatch" in (r.reason or ""), r.reason
        # a different scene shares no inventory: scored, and scored zero
        other = sc.video("gen_other_scene", tracks_at_tempo(sc, 1.0),
                         extra={"contact_detector": _contacts(sc.n_gen, _map_events(
                             sc, 1.0, events=[(["cup_0", "table_0"], 48, 60), (["cup_1", "table_0"], 60, 70)]))})
        z = _run_metric(sc, orig, other, "event_onset_f1", "E", ["contact_detector"], manifests,
                        params={"focal_labels": ["person"]})
        assert z.status == ST_OBSERVED and z.value == pytest.approx(0.0), (z.status, z.value, z.reason)


# ---------------------------------------------------------------------------
# generated future capped at orig_future x tempo (§5.6.3)
# ---------------------------------------------------------------------------


class TestTempoCap:
    def test_frame_bounds_honour_the_cap_only_under_independent_bounds(self):
        spec = AlignmentSpec(pnr_frame=30, orig_fps=30.0, gen_fps=30.0, orig_num_frames=120, gen_num_frames=200, gen_start=10)
        spec.independent_bounds = True
        assert spec.frame_bounds("gen") == (10, 200) and spec.frame_bounds("orig") == (30, 120)
        spec.gen_future_cap_s = 3.0 * 1.2
        assert spec.frame_bounds("gen") == (10, 10 + 108) and spec.frame_bounds("orig") == (30, 120)
        assert independent_side_pairs(spec)[-1][1] < 10 + 108
        spec.independent_bounds = False
        assert spec.frame_bounds("gen")[1] <= 10 + 90                              # the common window, cap ignored

    def test_extra_future_does_not_buy_onset_f1(self, tmp_path, manifests):
        """The generation lands like the original, then goes on to a busy second act: with the cap the
        second act is outside the compared future; without it the extra pairs cost precision."""
        sc, orig, landing, _ = hover_scene(tmp_path)
        long_sc = Scene(tmp_path / "cache", n_gen=220)
        second_act = [(["person_3", "railing_0"], 130, 150), (["person_3", "chair_0"], 160, 180),
                      (["skateboard_1", "person_3"], 170, 190)]
        long = long_sc.video("gen_long", tracks_at_tempo(long_sc, 1.0),
                             extra={"contact_detector": _contacts(220, _map_events(sc, 1.0) + second_act)})
        base = build_context("oops_1234_seg0", orig, long, sc.seg_meta, sc.fps)
        check = Check(id="c", phenomenon="p", construct=RF, metric="event_onset_f1", axis="E", scope="set",
                      window=Window(start_s=None, full=True), temporal_support="whole_clip", tools=["contact_detector"],
                      min_samples=1, level=LEVEL_SEMANTIC, alignment_policy="set")
        rec = CalibrationRecord(check_id="c", check_hash=check.hash, status=CAL_DISCRIMINATES, ceiling=1.0, floor_value=0.0, span=1.0)
        uncapped = apply_status(check, execute_check(build_check_context(base, check), check, rec, manifests))
        base.align.gen_future_cap_s = Controller._gen_future_cap(base, TempoEstimate(status=TEMPO_ESTIMATED, ratio=1.0))
        assert base.align.gen_future_cap_s == pytest.approx(3.0)
        capped = apply_status(check, execute_check(build_check_context(base, check), check, rec, manifests))
        assert uncapped.value < 1.0 and uncapped.detail["extra_pairs"]
        assert capped.value == pytest.approx(1.0) and not capped.detail["extra_pairs"]

    def test_no_cap_without_a_usable_tempo(self, tmp_path):
        sc, orig, landing, _ = hover_scene(tmp_path)
        base = build_context("oops_1234_seg0", orig, landing, sc.seg_meta, sc.fps)
        assert Controller._gen_future_cap(base, TempoEstimate(status="out_of_range", ratio=6.0)) is None
        assert Controller._gen_future_cap(base, TempoEstimate(status="none")) is None
        assert Controller._gen_future_cap(base, TempoEstimate(status=TEMPO_ESTIMATED, ratio=2.0)) == pytest.approx(6.0)


# ---------------------------------------------------------------------------
# Verifier outcome question (§5.6.5)
# ---------------------------------------------------------------------------


class TestOutcomeQuestion:
    def test_observation_parses_the_outcome_and_rejects_junk(self):
        raw = json.dumps({"sides": {"A": {"summary": "a", "cites": ["A:1"]}, "B": {"summary": "b", "cites": ["B:1"]}},
                          "instance_match": "matched", "outcome": "Stalled", "confidence": 0.7})
        obs = parse_observation(raw, "c", {"A:1", "B:1"}, {"A:1": "orig:1", "B:1": "gen:1"}, "orig_left")
        assert obs.outcome == "stalled"
        raw2 = raw.replace('"Stalled"', '"maybe"')
        assert parse_observation(raw2, "c", {"A:1", "B:1"}, {"A:1": "orig:1", "B:1": "gen:1"}, "orig_left").outcome in ("", "unclear")

    def test_conflict_rule(self):
        assert outcome_conflicts("stalled", SEM_SAME_EVENT) and outcome_conflicts("different", SEM_SAME_EVENT)
        assert outcome_conflicts("same", SEM_DIFFERENT_OUTCOME)
        assert not outcome_conflicts("same", SEM_SAME_EVENT) and not outcome_conflicts("unclear", SEM_SAME_EVENT)
        assert not outcome_conflicts("stalled", "undecidable") and not outcome_conflicts("", SEM_SAME_EVENT)

    def test_prompt_asks_the_end_state_question_and_the_report_counts_conflicts(self, tmp_path):
        sc, seg, cands = semantic_scene(tmp_path)
        ctrl, model, _ = real_controller(tmp_path, verifier=True)
        # the fake model answers "stalled" on semantic checks: the code verdict is same_event -> every one conflicts
        orig_generate = model.generate_text

        def answer(prompt, system_prompt=None, **kw):
            out = orig_generate(prompt, system_prompt, **kw)
            if "Describe what happens on side A" in prompt and "SEMANTIC check" in prompt:
                d = json.loads(out)
                d["outcome"] = "stalled"
                return json.dumps(d)
            return out

        model.generate_text = answer
        frozen = ctrl.build_agenda(seg)
        rep = ctrl.evaluate_candidate(frozen, seg, _cand("same", cands["same"]))
        assert rep.semantic["verdict"] == SEM_SAME_EVENT
        stage1 = [c["prompt"] for c in model.calls if "Describe what happens on side A" in c["prompt"]]
        sem_prompts = [p for p in stage1 if "SEMANTIC check" in p]
        assert sem_prompts and all("same end state" in p for p in sem_prompts)
        assert all('Set "outcome" to "unclear"' in p for p in stage1 if "SEMANTIC check" not in p)
        n_sem_findings = sum(1 for e in rep.checks if e["result"] and e["result"]["level"] == LEVEL_SEMANTIC
                             and e.get("finding"))
        assert rep.outcome_conflicts > 0 and rep.outcome_conflicts <= max(n_sem_findings, rep.outcome_conflicts)
        stage2 = [c["prompt"] for c in model.calls if "Is this result consistent" in c["prompt"]]
        assert any("outcome_reading" in p and "stalled" in p for p in stage2)


# ---------------------------------------------------------------------------
# controller wiring: tempo before the semantic level, cap applied, focal labels attached
# ---------------------------------------------------------------------------


class TestControllerWiring:
    def test_focal_labels_come_from_the_planner_rf_subjects(self):
        agenda = EvaluationAgenda(segment="s", phenomena=[
            Phenomenon(id="p1", type="loss_of_support", construct=RF, subjects=["man_3", "skateboard_1"], weight=1.0),
            Phenomenon(id="p2", type="object_permanence", construct="physical_plausibility", subjects=["cup_0"], weight=1.0),
            Phenomenon(id="sc", type="semantic_correspondence", construct=RF, subjects=["railing_0"], weight=1.0, fixed=True)])
        inv = Inventory.from_lists(["man", "skateboard", "cup"], {"man_3": "man", "skateboard_1": "skateboard", "cup_0": "cup"})
        seg = SegmentInputs(stem="s", orig_dir=Path("."), description="", pnr_s=1.0, fps=30.0, duration_s=4.0,
                            seg_meta={}, inventory=inv)
        assert Controller.focal_labels(agenda, seg) == ["person", "skateboard"]      # PP and fixed subjects excluded

    def test_semantic_checks_carry_the_focal_labels_and_the_cap(self, tmp_path):
        sc, seg, cands = semantic_scene(tmp_path)
        ctrl, _, layout = real_controller(tmp_path)
        frozen = ctrl.build_agenda(seg)
        sem = [c for c in frozen.agenda.checks if c.is_semantic and not c.is_fallback]   # scene-only fallbacks carry none
        assert sem and all(c.params.get("focal_labels") == ["person"] for c in sem)   # p1's subject is person_3
        rep = ctrl.evaluate_candidate(frozen, seg, _cand("fast", cands["fast"]))
        assert rep.tempo["status"] == TEMPO_ESTIMATED and rep.tempo["ratio"] == pytest.approx(0.5, abs=0.1)
        assert rep.semantic["verdict"] == SEM_SAME_EVENT, rep.semantic
        by_id = {e["spec"]["id"]: e["result"] for e in rep.checks if e["result"]}
        onset = by_id["fixed_event_onset"]
        assert onset["status"] == ST_OBSERVED and onset["value"] == pytest.approx(1.0)
        assert onset["detail"]["focal_labels"] == ["person"]
        # the generated future compared by the semantic level is capped at 3 s x 0.5 = 1.5 s
        assert onset["detail"].get("gen_window_s") is None or onset["detail"]["gen_window_s"] <= 1.6

    def test_tempo_is_estimated_before_the_semantic_level(self, tmp_path, monkeypatch):
        import evaluation.agentic.controller as ctl
        order: List[str] = []
        real_tempo = ctl.estimate_tempo
        real_verdict = ctl.semantic_verdict

        def spy_tempo(base, cfg):
            order.append("tempo")
            return real_tempo(base, cfg)

        def spy_verdict(*a, **k):
            order.append("semantic")
            return real_verdict(*a, **k)

        monkeypatch.setattr(ctl, "estimate_tempo", spy_tempo)
        monkeypatch.setattr(ctl, "semantic_verdict", spy_verdict)
        sc, seg, cands = semantic_scene(tmp_path)
        ctrl, _, _ = real_controller(tmp_path)
        frozen = ctrl.build_agenda(seg)
        order.clear()
        ctrl.evaluate_candidate(frozen, seg, _cand("slow", cands["slow"]))
        assert order[:2] == ["tempo", "semantic"]

    def test_hover_candidate_forfeits_detail_end_to_end(self, tmp_path):
        """The 8714 ordering: the landing reads same_event, the hover reads different_outcome and its
        RF detail is forfeited, so its RF interval sits below the landing's."""
        sc, seg, cands = semantic_scene(tmp_path)
        _, orig, landing, hover = hover_scene(tmp_path / "h")
        ctrl, _, _ = real_controller(tmp_path)
        frozen = ctrl.build_agenda(seg)
        assert frozen.capabilities["semantic_gate"]["calibrated"]
        land = ctrl.evaluate_candidate(frozen, seg, _cand("landing", landing))
        hov = ctrl.evaluate_candidate(frozen, seg, _cand("hover", hover))
        assert land.semantic["verdict"] == SEM_SAME_EVENT, land.semantic
        assert hov.semantic["verdict"] == SEM_DIFFERENT_OUTCOME, hov.semantic
        assert hov.constructs[RF].not_comparable_mass == pytest.approx(0.7)
        assert hov.constructs[RF].upper < land.constructs[RF].lower
