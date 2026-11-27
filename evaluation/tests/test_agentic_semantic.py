"""Regression tests for the semantic-first / tempo design (setup/AGENTIC_EVALUATION.md §5.6, plan row P7).

Synthetic caches only; the real executor and axis modules run on them. The three §5.6.6 validation
corruptions are exercised in-process: speed change (same_event, tempo recovered, warped scores stable,
strict scores degrade), event reordering (order fails, set recall passes) and outcome swap
(different_outcome -> RF detail forfeited as ``not_comparable``, PP still runs).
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

from evaluation.agentic.context import build_check_context
from evaluation.agentic.controller import AgenticConfig, CandidateInputs, Controller, RefineConfig
from evaluation.agentic.executor import execute_check
from evaluation.agentic.freeze import with_fixed
from evaluation.agentic.manifests import load_manifests
from evaluation.agentic.parser import Inventory, Limits, parse_agenda
from evaluation.agentic.planner import Planner, SegmentInputs
from evaluation.agentic.schema import (
    CAL_DISCRIMINATES, LEVELS, LEVEL_APPEARANCE, LEVEL_DYNAMICS, LEVEL_SEMANTIC, PP, RF, SEM_DIFFERENT_OUTCOME,
    SEM_SAME_EVENT, SEM_UNDECIDABLE, ST_NOT_COMPARABLE, ST_OBSERVED, ST_UNRESOLVED, TEMPO_ESTIMATED,
    TEMPO_OUT_OF_RANGE, WARPABLE_POLICIES, CalibrationRecord, Check, CheckResult, ConstructMasses, EvaluationAgenda,
    FrozenAgenda, Phenomenon, TempoEstimate, Window,
)
from evaluation.agentic.scoring import check_terms, level_rollup, score_construct
from evaluation.agentic.semantic import apply_tempo, gate_calibration, semantic_verdict
from evaluation.agentic.status_rules import STATUS_RULES_VERSION, apply_status
from evaluation.agentic.storage import Layout, read_json
from evaluation.agentic.tempo import estimate_tempo, event_anchors, merge_anchors
from evaluation.agentic.verifier import Verifier
from evaluation.scoring.alignment import AlignmentSpec, dtw_path
from evaluation.scoring.context import build_context
from evaluation.tests.agentic_fixtures import Scene, Tracks, static_box, write_cache
from evaluation.tests.test_agentic_controller import FakeModel, fake_evidence


@pytest.fixture(scope="module")
def manifests():
    return load_manifests()


# ---------------------------------------------------------------------------
# synthetic "semantic" caches: CLIP trajectory, contacts, scene graphs
# ---------------------------------------------------------------------------

THETA = np.pi / 3.0          # radians per original second: the future rotates by pi over 3 s


def _feat(t_orig_s: float, phase: float = 0.0, dim: int = 8) -> np.ndarray:
    """A unit vector rotating with original time; a non-zero ``phase`` selects an ORTHOGONAL plane
    (a different future shares no direction with the original's trajectory)."""
    v = np.zeros(dim)
    k = 0 if phase == 0.0 else 2
    v[k], v[k + 1] = np.cos(phase + THETA * t_orig_s), np.sin(phase + THETA * t_orig_s)
    return v


def _clip(video_dir: Path, n_frames: int, t_of_frame, phase: float = 0.0, frozen: bool = False) -> None:
    feats = np.stack([_feat(0.0 if frozen else t_of_frame(f), phase) for f in range(n_frames)]).astype(np.float32)
    sub = video_dir / "clip_features"
    sub.mkdir(parents=True, exist_ok=True)
    np.save(sub / "features.npy", feats)
    write_cache(video_dir, "clip_extractor", {"num_frames": n_frames, "frame_interval": 1, "embed_dim": feats.shape[1]})


def _contacts(n_frames: int, events: List[Tuple[List[str], int, int]]) -> Dict:
    return {"num_frames": n_frames, "frame_contacts": {str(f): {} for f in range(n_frames)},
            "contact_events": [{"pair": pair, "start_frame": s, "end_frame": e, "duration_frames": e - s + 1}
                               for pair, s, e in events]}


def _graphs(n_frames: int, spans: List[Tuple[Tuple[str, str, str], int, int]]) -> Dict:
    fg = {}
    for f in range(n_frames):
        edges = [{"source_label": s, "relation": r, "target_label": t} for (s, r, t), a, b in spans if a <= f < b]
        fg[str(f)] = {"edges": edges}
    return {"num_frames": n_frames, "frame_graphs": fg}


ORIG_EVENTS = [(["person_3", "ground_0"], 48, 60), (["skateboard_1", "railing_0"], 60, 66)]     # 0.6 s and 1.0 s
ORIG_EDGES = [(("person", "above", "ground"), 30, 60), (("person", "on", "ground"), 60, 120),
              (("skateboard", "near", "railing"), 60, 120), (("skateboard", "under", "person"), 66, 120)]


def _map_events(sc: Scene, ratio: float, events=ORIG_EVENTS, swap_order: bool = False):
    """Original events mapped into a generated video whose tempo is ``ratio`` x slower."""
    out = []
    for pair, s, e in events:
        gs = sc.gen_start + int(round((s - sc.pnr) * ratio))
        ge = sc.gen_start + int(round((e - sc.pnr) * ratio))
        if ge < sc.n_gen:
            out.append((pair, gs, ge))
    if swap_order and len(out) == 2:
        (p0, s0, e0), (p1, s1, e1) = out
        out = [(p1, s0, e0), (p0, s1, e1)]
    return out


def _map_edges(sc: Scene, ratio: float, edges=ORIG_EDGES):
    out = []
    for e, a, b in edges:
        ga = sc.gen_start + int(round((a - sc.pnr) * ratio))
        gb = min(sc.n_gen, sc.gen_start + int(round((b - sc.pnr) * ratio)))
        if ga < sc.n_gen:
            out.append((e, ga, gb))
    return out


def tracks_at_tempo(sc: Scene, ratio: float, shift: float = 0.0) -> Tracks:
    """The original's future played ``ratio`` x slower on the generated clock (same objects)."""
    frames = sc.gen_frames()

    def d(f):  # displacement in original frames
        return max(0.0, (f - sc.gen_start) / ratio)

    return {
        "person_3": ("person", {f: [100 + shift + 2.0 * d(f), 50 + 3.0 * d(f), 160 + shift + 2.0 * d(f), 200 + 3.0 * d(f)]
                                for f in frames}),
        "skateboard_1": ("skateboard", {f: [110 + shift + 1.0 * d(f), 190, 150 + shift + 1.0 * d(f), 230] for f in frames}),
        "railing_0": ("railing", static_box(300, 150, 120, frames)),
        "ground_0": ("ground", static_box(0, 300, 640, frames)),
    }


def semantic_scene(tmp_path: Path):
    """original + ceiling + two floors + candidates: same, slow (2x), fast (0.5x), reordered, different."""
    sc = Scene(tmp_path / "cache")
    fps = sc.fps
    orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False,
                    extra={"contact_detector": _contacts(sc.n_orig, ORIG_EVENTS),
                           "scene_graph_builder": _graphs(sc.n_orig, ORIG_EDGES)})
    _clip(orig, sc.n_orig, lambda f: (f - sc.pnr) / fps)

    def gen(name: str, ratio: float, *, phase=0.0, frozen=False, tracks=None, events=None, edges=None, swap=False):
        d = sc.video(name, tracks if tracks is not None else tracks_at_tempo(sc, ratio),
                     extra={"contact_detector": _contacts(sc.n_gen, events if events is not None
                                                          else _map_events(sc, ratio, swap_order=swap)),
                            "scene_graph_builder": _graphs(sc.n_gen, edges if edges is not None else _map_edges(sc, ratio))})
        _clip(d, sc.n_gen, lambda f: (f - sc.gen_start) / (fps * ratio), phase=phase, frozen=frozen)
        return d

    cal = {
        "ceiling": gen("seg_ceiling", 1.0),
        "floor_frozen": gen("seg_floor_frozen", 1.0, frozen=True, tracks=sc.default_tracks(generated=True, shift=40.0),
                            events=[], edges=[(("person", "above", "ground"), 0, sc.n_gen)]),
        "floor_mismatch": gen("seg_floor_mismatch", 1.0, phase=np.pi, tracks=sc.default_tracks(generated=True, shift=80.0),
                              events=[(["cup_0", "table_0"], 20, 30)], edges=[(("cup", "on", "table"), 0, sc.n_gen)]),
    }
    cands = {
        "same": gen("gen_same", 1.0),
        "slow": gen("gen_slow", 2.0),
        "fast": gen("gen_fast", 0.5),
        "reordered": gen("gen_reordered", 1.0, swap=True),
        "different": gen("gen_different", 1.0, phase=np.pi, tracks=sc.default_tracks(generated=True, shift=80.0),
                         events=[(["cup_0", "table_0"], 20, 30)], edges=[(("cup", "on", "table"), 0, sc.n_gen)]),
        "crawl": gen("gen_crawl", 6.0),          # 6x slower: beyond the tempo cap
    }
    inv = Inventory.from_lists(["person", "skateboard", "railing", "ground"],
                               {"person_3": "person", "skateboard_1": "skateboard", "railing_0": "railing", "ground_0": "ground"})
    seg = SegmentInputs(stem="oops_1234_seg0", orig_dir=orig, description="grind", pnr_s=1.0, fps=fps,
                        duration_s=sc.n_orig / fps, seg_meta=sc.seg_meta, inventory=inv, calibration_dirs=cal)
    return sc, seg, cands


def appearance_agenda():
    """One RF phenomenon with two appearance checks on person_3, one PP skill check."""
    return {
        "segment": "oops_1234_seg0",
        "phenomena": [
            {"id": "p1", "type": "loss_of_support", "construct": "reference_fidelity", "subjects": ["person_3"],
             "onset_s": 0.0, "duration_s": 1.2, "weight": 1.0, "essential": False},
            {"id": "p3", "type": "object_permanence", "construct": "physical_plausibility", "subjects": ["skateboard_1"],
             "onset_s": 0.3, "duration_s": 2.0, "weight": 1.0, "essential": False},
        ],
        "checks": [
            {"id": "c_iou", "phenomenon": "p1", "construct": "reference_fidelity", "kind": "metric", "metric": "instance_iou",
             "scope": "instance", "objects": [["person_3"]], "window": {"start_s": 0.3, "end_s": 1.2},
             "dependency_group": "object_detector:person_3", "group_weight": 1.0, "member_weight": 0.5,
             "tools": ["object_detector", "object_tracker"]},
            {"id": "c_geo", "phenomenon": "p1", "construct": "reference_fidelity", "kind": "metric", "metric": "geometric_agreement",
             "scope": "instance", "objects": [["person_3"]], "window": {"start_s": 0.3, "end_s": 1.2},
             "dependency_group": "object_detector:person_3", "group_weight": 1.0, "member_weight": 0.5,
             "tools": ["object_detector", "object_tracker"]},
            {"id": "c3", "phenomenon": "p3", "construct": "physical_plausibility", "kind": "skill", "skill": "object_permanence",
             "skill_mode": "candidate_verdict", "scope": "instance", "params": {"object": "skateboard_1", "occluder": "person_3"},
             "window": {"start_s": 0.0, "end_s": 2.0}, "dependency_group": "object_tracker:skateboard_1",
             "group_weight": 1.0, "member_weight": 1.0, "tools": ["object_tracker", "point_tracker"]},
        ],
        "planner_confidence": 0.8,
    }


def real_controller(tmp_path, verifier=False):
    manifests = load_manifests()
    cfg = AgenticConfig(refine=RefineConfig(max_refine_rounds=0), verifier_enabled=verifier, seed=0, gen_fps=30.0)
    layout = Layout(tmp_path / "out", cfg.evaluator_version(manifests))
    model = FakeModel(appearance_agenda())
    planner = Planner(model, manifests, Limits())
    ver = Verifier(model, manifests, seed=0) if verifier else None
    ctrl = Controller(cfg, manifests, layout, planner, ver, evidence_provider=fake_evidence)
    return ctrl, model, layout


def _cand(name: str, d: Path) -> CandidateInputs:
    return CandidateInputs(gen_video_id=f"gen_{name}", gen_dir=d, setting="zero_shot", generator="synthetic")


# ---------------------------------------------------------------------------
# warp arithmetic (§5.6.3)
# ---------------------------------------------------------------------------


class TestWarp:
    def _spec(self, knots=None):
        spec = AlignmentSpec(pnr_frame=30, orig_fps=30.0, gen_fps=30.0, orig_num_frames=120, gen_num_frames=100,
                             gen_start=10)
        spec.pairs = spec.pairs_for(spec.window_start_gen, None)
        return spec.with_warp(knots) if knots else spec

    def test_identity_without_knots(self):
        spec = self._spec()
        assert not spec.warped
        assert spec.seconds_to_gen_frame(1.0) == 40 and spec.gen_to_orig(40) == 60
        assert spec.gen_time_s(40) == pytest.approx(1.0)

    def test_two_x_slower_generation_maps_original_seconds_onto_twice_the_frames(self):
        spec = self._spec([(0.0, 0.0), (1.5, 3.0)])           # 1.5 s of the original take 3 s in the generation
        assert spec.warped
        assert spec.seconds_to_gen_frame(1.0) == 10 + 60                       # w(1.0) = 2.0 s -> 60 frames
        assert spec.gen_to_orig(70) == 30 + 30                                  # back through the inverse warp
        assert spec.gen_time_s(70) == pytest.approx(1.0)                        # reported on the ORIGINAL clock
        assert spec.gen_time_native_s(70) == pytest.approx(2.0)
        # pairs are warp-matched and monotone; every generated frame maps to half the original advance
        pairs = spec.pairs
        assert pairs[0] == (30, 10)
        assert all(pairs[k][0] <= pairs[k + 1][0] and pairs[k][1] < pairs[k + 1][1] for k in range(len(pairs) - 1))
        assert {g: o for o, g in pairs}[10 + 60] == 60

    def test_windowed_under_warp_is_the_warped_window(self):
        spec = self._spec([(0.0, 0.0), (1.5, 3.0)])
        w = spec.windowed(spec.seconds_to_gen_frame(0.5), spec.seconds_to_gen_frame(1.0) + 1)
        assert w.warped and w.scored_start_gen == 40 and w.scored_end_gen == 71
        assert w.frame_bounds("orig") == (45, 60)                               # 0.5..1.0 s of the original
        assert w.frame_bounds("gen") == (40, 71)                                # 1.0..2.0 s of the generation

    def test_extrapolation_continues_the_local_tempo(self):
        spec = self._spec([(0.0, 0.0), (1.0, 2.0)])
        assert spec.warp_orig_to_gen_s(2.0) == pytest.approx(4.0)
        assert spec.warp_gen_to_orig_s(5.0) == pytest.approx(2.5)


class TestDTW:
    def test_identical_series_follow_the_diagonal_at_zero_cost(self):
        a = np.stack([_feat(t) for t in np.linspace(0, 3, 30)])
        path, cost = dtw_path(1.0 - a @ a.T)
        assert cost == pytest.approx(0.0, abs=1e-9)
        assert path[0] == (0, 0) and path[-1] == (29, 29) and all(i == j for i, j in path)

    def test_open_end_lets_a_slower_series_stop_early_on_the_other_side(self):
        a = np.stack([_feat(t) for t in np.linspace(0, 3, 90, endpoint=False)])          # 3 s of content
        b = np.stack([_feat(t) for t in np.linspace(0, 1.5, 90, endpoint=False)])        # the first 1.5 s, twice as slow
        path, cost = dtw_path(1.0 - a @ b.T)
        assert cost < 0.01
        assert path[-1][1] == 89 and 40 <= path[-1][0] <= 48        # consumes b, stops half-way through a
        assert (path[-1][1] - path[0][1]) / (path[-1][0] - path[0][0]) == pytest.approx(2.0, rel=0.1)


# ---------------------------------------------------------------------------
# tempo estimate (§5.6.2)
# ---------------------------------------------------------------------------


class TestTempoEstimate:
    def _base(self, sc, seg, gen_dir):
        return build_context(seg.stem, seg.orig_dir, gen_dir, sc.seg_meta, sc.fps)

    def test_same_tempo_is_one_and_slow_is_two(self, tmp_path, manifests):
        sc, seg, cands = semantic_scene(tmp_path)
        cfg = manifests.tempo_cfg()
        same = estimate_tempo(self._base(sc, seg, cands["same"]), cfg)
        assert same.status == TEMPO_ESTIMATED and same.ratio == pytest.approx(1.0, abs=0.1)
        assert same.cost < 0.02 and same.sha256 and len(same.knots) >= 2
        slow = estimate_tempo(self._base(sc, seg, cands["slow"]), cfg)
        assert slow.status == TEMPO_ESTIMATED and slow.ratio == pytest.approx(2.0, abs=0.2), slow
        assert slow.gap_s < 0.1                                    # a uniform slowdown is linear
        assert len(slow.anchors) == 2                              # both contacts matched by pair, chronologically
        fast = estimate_tempo(self._base(sc, seg, cands["fast"]), cfg)
        assert fast.status == TEMPO_ESTIMATED and fast.ratio == pytest.approx(0.5, abs=0.1), fast

    def test_beyond_the_cap_is_out_of_range_and_frozen_has_no_usable_warp(self, tmp_path, manifests):
        sc, seg, cands = semantic_scene(tmp_path)
        cfg = manifests.tempo_cfg()
        crawl = estimate_tempo(self._base(sc, seg, cands["crawl"]), cfg)
        assert crawl.status == TEMPO_OUT_OF_RANGE and crawl.ratio is not None and crawl.ratio > cfg["max_ratio"]
        assert not crawl.usable
        frozen = estimate_tempo(self._base(sc, seg, seg.calibration_dirs["floor_frozen"]), cfg)
        assert not frozen.usable

    def test_no_features_and_no_events_is_none(self, tmp_path, manifests):
        sc = Scene(tmp_path / "cache")
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False)
        gen = sc.video("gen_plain", sc.default_tracks(generated=True))
        est = estimate_tempo(build_context("s", orig, gen, sc.seg_meta, sc.fps), manifests.tempo_cfg())
        assert est.status == "none" and est.ratio is None and not est.usable

    def test_anchors_override_dtw_knots_but_stay_monotone(self):
        knots = [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (1.5, 1.5), (2.0, 2.0)]
        merged = merge_anchors(knots, [(1.0, 1.4), (0.9, 1.3)])
        assert (1.0, 1.4) in merged
        assert all(merged[k][0] < merged[k + 1][0] and merged[k][1] < merged[k + 1][1] for k in range(len(merged) - 1))

    def test_event_anchors_are_pair_matched_and_chronological(self, tmp_path):
        sc, seg, cands = semantic_scene(tmp_path)
        anchors = event_anchors(self._base(sc, seg, cands["slow"]))
        assert anchors == [(pytest.approx(0.6), pytest.approx(1.2)), (pytest.approx(1.0), pytest.approx(2.0))]


# ---------------------------------------------------------------------------
# verdict rule (§5.6.1) and gate calibration (§5.6.6)
# ---------------------------------------------------------------------------


def _sem_checks(n):
    return [Check(id=f"s{i}", phenomenon="semantic_correspondence", construct=RF, metric="event_set_recall", axis="E",
                  level=LEVEL_SEMANTIC, alignment_policy="set") for i in range(n)]


def _obs(check, score):
    return CheckResult(check_id=check.id, check_hash=check.hash, value=score, anchored=score, status=ST_OBSERVED)


class TestVerdictRule:
    # the r3.18 per-CHECK rule, pinned: it is still selectable, but `semantic_rules_v3` (majority
    # over EVIDENCE SOURCES, §5a.6) is the default and is covered in test_agentic_v4.py
    cfg = {"rules_version": "semantic_rules_v2", "tau_same": 0.6, "tau_diff": 0.3,
           "min_agree": 0.6, "min_s_checks": 2}

    def test_same_different_and_undecidable(self):
        cs = _sem_checks(3)
        v = semantic_verdict(cs, {c.id: _obs(c, s) for c, s in zip(cs, (0.9, 0.7, 0.2))}, self.cfg)
        assert v.verdict == SEM_SAME_EVENT and v.n_observed == 3 and v.n_same == 2
        v = semantic_verdict(cs, {c.id: _obs(c, s) for c, s in zip(cs, (0.1, 0.0, 0.8))}, self.cfg)
        assert v.verdict == SEM_DIFFERENT_OUTCOME
        v = semantic_verdict(cs, {c.id: _obs(c, s) for c, s in zip(cs, (0.5, 0.45, 0.9))}, self.cfg)
        assert v.verdict == SEM_UNDECIDABLE and "disagree" in v.reason

    def test_too_few_observed_is_undecidable_and_unobserved_never_counts(self):
        cs = _sem_checks(3)
        res = {cs[0].id: _obs(cs[0], 0.0), cs[1].id: CheckResult.unresolved(cs[1], "insufficient_samples")}
        v = semantic_verdict(cs, res, self.cfg)
        assert v.verdict == SEM_UNDECIDABLE and v.n_observed == 1 and v.scores[cs[1].id] is None

    def test_uncalibrated_gate_never_gates(self):
        cs = _sem_checks(2)
        v = semantic_verdict(cs, {c.id: _obs(c, 0.0) for c in cs}, self.cfg, gate_calibrated=False)
        assert v.verdict == SEM_DIFFERENT_OUTCOME and not v.gates and "uncalibrated" in v.reason

    def test_out_of_range_tempo_overrides_only_same_event(self):
        cs = _sem_checks(2)
        same = semantic_verdict(cs, {c.id: _obs(c, 0.9) for c in cs}, self.cfg)
        out = TempoEstimate(status=TEMPO_OUT_OF_RANGE, ratio=5.0, reason="ratio 5.00 outside [1/3, 3]")
        assert apply_tempo(same, out).verdict == SEM_UNDECIDABLE and same.forced_by_tempo
        diff = semantic_verdict(cs, {c.id: _obs(c, 0.0) for c in cs}, self.cfg)
        assert apply_tempo(diff, out).verdict == SEM_DIFFERENT_OUTCOME

    def test_gate_calibration_rule(self):
        cs = _sem_checks(2)
        same = semantic_verdict(cs, {c.id: _obs(c, 0.9) for c in cs}, self.cfg)
        diff = semantic_verdict(cs, {c.id: _obs(c, 0.0) for c in cs}, self.cfg)
        und = semantic_verdict(cs, {}, self.cfg)
        assert gate_calibration(same, {"floor_frozen": und, "floor_mismatch": diff})[0]
        assert not gate_calibration(same, {"floor_frozen": und, "floor_mismatch": und})[0]
        assert not gate_calibration(same, {"floor_frozen": same, "floor_mismatch": diff})[0]
        assert not gate_calibration(diff, {"floor_mismatch": diff})[0]
        assert not gate_calibration(same, {})[0]


# ---------------------------------------------------------------------------
# scoring: not_comparable mass (§5.6.4) and level roll-ups (§5.6.7)
# ---------------------------------------------------------------------------


def _frozen_two_levels():
    sem = Check(id="s", phenomenon="sc", construct=RF, metric="event_set_recall", axis="E", level=LEVEL_SEMANTIC,
                group_weight=1.0, member_weight=1.0)
    det = Check(id="d", phenomenon="p", construct=RF, metric="instance_iou", axis="C", level=LEVEL_APPEARANCE,
                group_weight=1.0, member_weight=1.0)
    agenda = EvaluationAgenda(segment="s", phenomena=[
        Phenomenon(id="sc", type="semantic_correspondence", construct=RF, weight=1.0, fixed=True, effective_weight=0.3),
        Phenomenon(id="p", type="x", construct=RF, weight=1.0, effective_weight=0.7)], checks=[sem, det])
    calib = {c.id: CalibrationRecord(check_id=c.id, check_hash=c.hash, status=CAL_DISCRIMINATES, ceiling=1.0,
                                     floor_value=0.0, span=1.0) for c in (sem, det)}
    return FrozenAgenda(agenda=agenda, calibration=calib, scored_check_ids=["s", "d"],
                        masses={RF: ConstructMasses(construct=RF, planned=1.0)}), sem, det


class TestForfeitedMass:
    def test_not_comparable_is_zero_in_both_bounds_and_covered(self):
        frozen, sem, det = _frozen_two_levels()
        results = {"s": _obs(sem, 0.1), "d": CheckResult.not_comparable(det)}
        terms = check_terms(frozen, results)
        assert terms["d"]["nc"] == pytest.approx(0.7) and terms["d"]["unr"] == 0 and terms["d"]["una"] == 0
        cs = score_construct(frozen, results, RF, terms)
        assert cs.not_comparable_mass == pytest.approx(0.7) and cs.N == pytest.approx(0.7)
        assert cs.lower == pytest.approx(0.03) and cs.upper == pytest.approx(0.03)   # forfeited: never counted as 1
        assert cs.coverage == pytest.approx(1.0)                                         # measured, not missing
        assert cs.levels["semantic"]["status"] == "observed" and cs.levels["appearance"]["status"] == "not_comparable"
        assert cs.levels["dynamics"]["status"] == "not_planned"

    def test_unresolved_still_widens_where_not_comparable_does_not(self):
        frozen, sem, det = _frozen_two_levels()
        cs_unr = score_construct(frozen, {"s": _obs(sem, 0.1), "d": CheckResult.unresolved(det, "x")}, RF)
        cs_nc = score_construct(frozen, {"s": _obs(sem, 0.1), "d": CheckResult.not_comparable(det)}, RF)
        assert cs_unr.upper == pytest.approx(0.73) and cs_nc.upper == pytest.approx(0.03)
        assert cs_unr.coverage == pytest.approx(0.3) and cs_nc.coverage == pytest.approx(1.0)

    def test_status_rules_pass_not_comparable_through(self):
        assert STATUS_RULES_VERSION == "status_rules_v4"
        _, _, det = _frozen_two_levels()
        res = apply_status(det, CheckResult.not_comparable(det))
        assert res.status == ST_NOT_COMPARABLE and res.reason == SEM_DIFFERENT_OUTCOME and res.verdict == ""


# ---------------------------------------------------------------------------
# contracts: levels and policies are authoritative
# ---------------------------------------------------------------------------


class TestLevelContracts:
    def test_every_metric_has_a_level_and_rf_detail_metrics_are_warpable(self, manifests):
        for m in manifests.metrics.values():
            assert m.level in LEVELS, m.name
            if m.construct == RF and m.plannable:
                if m.level == LEVEL_SEMANTIC:
                    assert m.alignment_policy in ("set", "dtw") and m.whole_clip, m.name
                else:
                    assert m.alignment_policy in WARPABLE_POLICIES, m.name
        assert {m.name for m in manifests.metrics.values() if m.level == LEVEL_SEMANTIC} >= {
            "video_caption_agreement", "event_set_recall", "scene_graph_set_f1", "clip_trajectory_dtw", "vjepa2_global_distance"}

    def test_fixed_semantic_level_reserves_mass_and_planner_cannot_change_levels(self, manifests):
        inv = Inventory.from_lists(["person"], {"person_3": "person"})
        d = appearance_agenda()
        d["checks"][0]["level"] = "semantic"                       # a Planner cannot promote a detail check
        agenda = with_fixed(parse_agenda(d, "s", manifests, inv), manifests)
        c = agenda.check_by_id("c_iou")
        assert c.level == LEVEL_APPEARANCE and c.alignment_policy == "warp" and c.warpable and c.gated_by_semantics
        assert any("level" in w and "override" in w for w in agenda.warnings)
        sem = [c for c in agenda.checks if c.is_semantic]
        assert sem and all(c.fixed and c.construct == RF and not c.warpable for c in sem)
        assert manifests.always_on_construct(RF)["fixed_mass"] == pytest.approx(0.30)
        skill = agenda.check_by_id("c3")
        assert skill.level == LEVEL_DYNAMICS and not skill.gated_by_semantics      # PP is never gated

    def test_level_is_part_of_the_check_hash(self):
        a = Check(id="c", phenomenon="p", construct=RF, metric="instance_iou", level=LEVEL_APPEARANCE)
        b = Check(id="c", phenomenon="p", construct=RF, metric="instance_iou", level=LEVEL_SEMANTIC)
        assert a.hash != b.hash

    def test_validation_corruptions_include_the_three_new_ones_and_stay_disjoint(self, manifests):
        v = manifests.validation_corruptions()
        assert {"speed_change", "event_reordering", "outcome_swap"} <= v
        assert not (v & manifests.calibration_corruptions())


# ---------------------------------------------------------------------------
# the semantic metrics are tempo-free
# ---------------------------------------------------------------------------


class TestSemanticMetrics:
    def _run(self, sc, seg, gen_dir, metric, axis, tools, manifests, unit_min=1):
        base = build_context(seg.stem, seg.orig_dir, gen_dir, sc.seg_meta, sc.fps)
        check = Check(id="c", phenomenon="p", construct=RF, metric=metric, axis=axis, scope="set" if axis == "E" else "global",
                      window=Window(start_s=None, full=True), temporal_support="whole_clip", tools=tools,
                      min_samples=unit_min, level=LEVEL_SEMANTIC, alignment_policy="set")
        rec = CalibrationRecord(check_id="c", check_hash=check.hash, status=CAL_DISCRIMINATES, ceiling=1.0, floor_value=0.0,
                                selected_floor="floor_mismatch", span=1.0)
        return apply_status(check, execute_check(build_check_context(base, check), check, rec, manifests))

    def test_event_set_recall_ignores_tempo_and_order_but_not_missing_contacts(self, tmp_path, manifests):
        sc, seg, cands = semantic_scene(tmp_path)
        for name in ("same", "slow", "fast", "reordered"):
            r = self._run(sc, seg, cands[name], "event_set_recall", "E", ["contact_detector"], manifests)
            assert r.status == ST_OBSERVED and r.value == pytest.approx(1.0), (name, r.reason, r.detail)
        r = self._run(sc, seg, cands["different"], "event_set_recall", "E", ["contact_detector"], manifests)
        assert r.status == ST_OBSERVED and r.value == pytest.approx(0.0) and r.detail["missing_pairs"]

    def test_scene_graph_set_f1_and_clip_dtw_are_tempo_free(self, tmp_path, manifests):
        sc, seg, cands = semantic_scene(tmp_path)
        for name in ("same", "slow", "fast"):
            g = self._run(sc, seg, cands[name], "scene_graph_set_f1", "E", ["scene_graph_builder"], manifests)
            assert g.status == ST_OBSERVED and g.value == pytest.approx(1.0), (name, g.reason)
            c = self._run(sc, seg, cands[name], "clip_trajectory_dtw", "B", ["clip_extractor"], manifests)
            assert c.status == ST_OBSERVED and c.value > 0.97, (name, c.reason, c.detail)
        c = self._run(sc, seg, cands["slow"], "clip_trajectory_dtw", "B", ["clip_extractor"], manifests)
        assert c.detail["strict_mean_cosine"] < c.value - 0.2            # the strict alignment is the tempo diagnostic
        d = self._run(sc, seg, cands["different"], "clip_trajectory_dtw", "B", ["clip_extractor"], manifests)
        assert d.status == ST_OBSERVED and d.value < 0.1
        f = self._run(sc, seg, seg.calibration_dirs["floor_frozen"], "clip_trajectory_dtw", "B", ["clip_extractor"], manifests)
        assert f.status == ST_UNRESOLVED and f.reason.startswith("path_tempo_out_of_range")   # a frozen frame cannot "match" one instant


# ---------------------------------------------------------------------------
# controller: level order, gate, warp — end to end with the real executor
# ---------------------------------------------------------------------------


class TestControllerLevels:
    def test_gate_calibrates_on_the_calibration_videos(self, tmp_path):
        sc, seg, cands = semantic_scene(tmp_path)
        ctrl, _, _ = real_controller(tmp_path)
        frozen = ctrl.build_agenda(seg)
        assert not frozen.failed
        gate = frozen.capabilities["semantic_gate"]
        assert gate["calibrated"], gate["reason"]
        assert gate["ceiling"]["verdict"] == SEM_SAME_EVENT
        assert gate["floors"]["floor_mismatch"]["verdict"] == SEM_DIFFERENT_OUTCOME
        assert gate["floors"]["floor_frozen"]["verdict"] != SEM_SAME_EVENT
        sem_ids = set(gate["semantic_checks"])
        assert {"fixed_event_onset", "fixed_relation_transitions", "fixed_end_state_relations", "fixed_clip_dtw"} <= sem_ids
        for cid in ("fixed_event_onset", "fixed_relation_transitions", "fixed_end_state_relations", "fixed_clip_dtw"):
            assert frozen.calibration[cid].status == CAL_DISCRIMINATES, (cid, frozen.calibration[cid])
        # review 8: a frozen frame has no onsets, no transitions and the PNR's end state -> the gate can fire on it
        assert gate["floors"]["floor_frozen"]["verdict"] == SEM_DIFFERENT_OUTCOME
        assert "semantic_rules" in ctrl.cfg.effective_config()

    def test_speed_change_same_event_warp_applied_scores_stable(self, tmp_path):
        sc, seg, cands = semantic_scene(tmp_path)
        ctrl, _, layout = real_controller(tmp_path)
        frozen = ctrl.build_agenda(seg)
        same = ctrl.evaluate_candidate(frozen, seg, _cand("same", cands["same"]))
        slow = ctrl.evaluate_candidate(frozen, seg, _cand("slow", cands["slow"]))
        for rep, ratio in ((same, 1.0), (slow, 2.0)):
            assert rep.semantic["verdict"] == SEM_SAME_EVENT, rep.semantic
            assert rep.tempo["status"] == TEMPO_ESTIMATED and rep.tempo["ratio"] == pytest.approx(ratio, abs=0.2)
        by_id = {e["spec"]["id"]: e["result"] for e in slow.checks if e["result"]}
        iou = by_id["c_iou"]
        assert iou["status"] == ST_OBSERVED and iou["warped"] and iou["level"] == LEVEL_APPEARANCE
        assert iou["tempo_ratio"] == pytest.approx(slow.tempo["ratio"]) and not iou["semantic_undecided"]
        assert iou["anchored"] > 0.85, iou
        # the same check on the same candidate WITHOUT the warp: the strict alignment compares the wrong moments
        check = frozen.agenda.check_by_id("c_iou")
        strict, _ = ctrl._run(seg, cands["slow"], check, frozen.record(check))
        assert strict.anchored is not None and strict.anchored < iou["anchored"] - 0.3, strict.anchored
        # semantic checks are never warped; PP is executed and never gated
        assert not by_id["fixed_event_onset"]["warped"] and by_id["fixed_event_onset"]["level"] == LEVEL_SEMANTIC
        assert by_id["c3"]["status"] != ST_NOT_COMPARABLE
        rf = slow.constructs[RF]
        assert rf.not_comparable_mass == 0.0 and rf.levels["appearance"]["warped"]
        assert layout.semantic_path(seg.stem, "gen_slow", frozen.agenda_sha256).exists()
        assert read_json(layout.tempo_path(seg.stem, "gen_slow", frozen.agenda_sha256))["ratio"] == pytest.approx(2.0, abs=0.2)
        # the same generation at tempo 1 and at tempo 2 earn (almost) the same appearance score
        iou_same = {e["spec"]["id"]: e["result"] for e in same.checks if e["result"]}["c_iou"]
        assert abs(iou_same["anchored"] - iou["anchored"]) < 0.1

    def test_outcome_swap_forfeits_detail_and_keeps_pp(self, tmp_path):
        sc, seg, cands = semantic_scene(tmp_path)
        ctrl, _, _ = real_controller(tmp_path)
        frozen = ctrl.build_agenda(seg)
        rep = ctrl.evaluate_candidate(frozen, seg, _cand("different", cands["different"]))
        assert rep.semantic["verdict"] == SEM_DIFFERENT_OUTCOME and rep.semantic["gate_calibrated"]
        by_id = {e["spec"]["id"]: e["result"] for e in rep.checks if e["result"]}
        for cid in ("c_iou", "c_geo"):
            assert by_id[cid]["status"] == ST_NOT_COMPARABLE and by_id[cid]["reason"] == SEM_DIFFERENT_OUTCOME
            assert by_id[cid]["value"] is None                                  # never executed
        assert by_id["c3"]["status"] != ST_NOT_COMPARABLE                        # PP still runs
        rf = rep.constructs[RF]
        assert rf.not_comparable_mass == pytest.approx(0.7)
        assert rf.lower == pytest.approx(0.0) and rf.upper < 0.2                  # forfeited mass is 0 in BOTH bounds
        assert rf.coverage > 0.85                                                # and it is covered, not missing
        assert rf.levels["appearance"]["status"] == "not_comparable"
        assert rf.levels["semantic"]["status"] in ("observed", "partially_observed")

    def test_crawl_never_arrives_out_of_range_tempo_and_no_warp(self, tmp_path):
        """A 6x crawl covers half a second of the original inside a 3 s future: no contact begins, no
        relation changes, the end state is the PNR's. Since review 8 that is a stalled continuation
        (different_outcome), not the same event at another tempo; the tempo is out of range and no warp
        is used. (The same_event -> undecidable override itself is unit-tested in TestVerdictRule.)"""
        sc, seg, cands = semantic_scene(tmp_path)
        ctrl, _, _ = real_controller(tmp_path)
        frozen = ctrl.build_agenda(seg)
        rep = ctrl.evaluate_candidate(frozen, seg, _cand("crawl", cands["crawl"]))
        assert rep.tempo["status"] == TEMPO_OUT_OF_RANGE
        assert rep.semantic["verdict"] == SEM_DIFFERENT_OUTCOME, rep.semantic
        by_id = {e["spec"]["id"]: e["result"] for e in rep.checks if e["result"]}
        assert by_id["c_iou"]["status"] == ST_NOT_COMPARABLE
        assert not by_id["c_iou"]["warped"]                                       # no warp is used out of range
        assert by_id["c3"]["status"] != ST_NOT_COMPARABLE                         # PP still runs
        assert rep.constructs[RF].not_comparable_mass == pytest.approx(0.7)

    def test_uncalibrated_gate_never_forfeits(self, tmp_path):
        """Without semantic caches on the floors the gate cannot be trusted: nothing is forfeited, all flagged."""
        sc = Scene(tmp_path / "cache")
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False,
                        extra={"contact_detector": _contacts(sc.n_orig, ORIG_EVENTS)})
        cal = {"ceiling": sc.video("seg_ceiling", sc.default_tracks(generated=True),
                                   extra={"contact_detector": _contacts(sc.n_gen, _map_events(sc, 1.0))}),
               "floor_frozen": sc.video("seg_floor_frozen", sc.default_tracks(generated=True, shift=40.0)),
               "floor_mismatch": sc.video("seg_floor_mismatch", sc.default_tracks(generated=True, shift=80.0))}
        inv = Inventory.from_lists(["person", "skateboard", "railing", "ground"],
                                   {"person_3": "person", "skateboard_1": "skateboard", "railing_0": "railing", "ground_0": "ground"})
        seg = SegmentInputs(stem="oops_1234_seg0", orig_dir=orig, description="grind", pnr_s=1.0, fps=sc.fps,
                            duration_s=sc.n_orig / sc.fps, seg_meta=sc.seg_meta, inventory=inv, calibration_dirs=cal)
        ctrl, _, _ = real_controller(tmp_path)
        frozen = ctrl.build_agenda(seg)
        assert not frozen.capabilities["semantic_gate"]["calibrated"]
        bad = sc.video("gen_bad", sc.default_tracks(generated=True, shift=80.0),
                       extra={"contact_detector": _contacts(sc.n_gen, [(["cup_0", "table_0"], 20, 30)])})
        rep = ctrl.evaluate_candidate(frozen, seg, _cand("bad", bad))
        assert not rep.semantic["gate_calibrated"]
        by_id = {e["spec"]["id"]: e["result"] for e in rep.checks if e["result"]}
        assert by_id["c_iou"]["status"] != ST_NOT_COMPARABLE and by_id["c_iou"]["semantic_undecided"]
        assert rep.constructs[RF].not_comparable_mass == 0.0

    def test_verifier_gets_the_verdict_after_the_semantic_level(self, tmp_path):
        sc, seg, cands = semantic_scene(tmp_path)
        ctrl, model, _ = real_controller(tmp_path, verifier=True)
        frozen = ctrl.build_agenda(seg)
        ctrl.evaluate_candidate(frozen, seg, _cand("slow", cands["slow"]))
        stage2 = [c["prompt"] for c in model.calls if "Is this result consistent" in c["prompt"]]
        assert stage2 and all("verdict=same_event" in p and "ratio=" in p for p in stage2)
        stage1 = [c["prompt"] for c in model.calls if "Describe what happens on side A" in c["prompt"]]
        assert any("SEMANTIC check" in p for p in stage1) and any("time-warped" in p for p in stage1)
        # stage 2 of a semantic check is only asked once the verdict exists: it never sees a pending verdict
        assert not any("verdict=None" in p or "(none)" in p for p in stage2)


class TestAggregateDescriptives:
    def test_cells_report_verdict_shares_and_tempo(self):
        from evaluation.run_agentic_scoring import aggregate
        cs = {"reference_fidelity": {"construct": "reference_fidelity", "planned": 1.0, "lower": 0.5, "upper": 0.6,
                                     "coverage": 1.0, "not_comparable_mass": 0.7}}
        rows = [{"segment": "s1", "gen_video_id": "g1", "evaluator_version": "v", "agenda_sha256": "a", "anchors_sha256": "b",
                 "adjudications_sha256": None, "cell": "zs|m", "constructs": cs,
                 "semantic": {"verdict": "different_outcome"}, "tempo": {"status": "estimated", "ratio": 1.8}},
                {"segment": "s2", "gen_video_id": "g2", "evaluator_version": "v", "agenda_sha256": "a2", "anchors_sha256": "b",
                 "adjudications_sha256": None, "cell": "zs|m", "constructs": cs,
                 "semantic": {"verdict": "same_event"}, "tempo": {"status": "out_of_range", "ratio": 5.0}}]
        out = aggregate(rows)
        cell = out["summary_by_cell"]["zs|m"]
        assert cell["semantic_verdicts"] == {"different_outcome": 1, "same_event": 1}
        assert cell["tempo_ratio"] == {"n": 1, "mean": 1.8, "min": 1.8, "max": 1.8}
        assert cell["not_comparable_mass_rf_mean"] == pytest.approx(0.7)
