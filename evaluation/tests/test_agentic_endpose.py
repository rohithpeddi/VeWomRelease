"""End-pose agreement (setup/AGENTIC_EVALUATION.md §5.6.1, r3.21).

The outcome of OOPS 8714 is "the man ends flat on the sand". A continuation that lands him on his
feet matches every contact onset, relation set and CLIP similarity — and is not the same event. The
tracked actor's box says so: upright is tall and narrow, fallen is short, wide and low in the frame.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evaluation.agentic.context import build_check_context
from evaluation.agentic.executor import execute_check
from evaluation.agentic.freeze import with_fixed
from evaluation.agentic.manifests import load_manifests
from evaluation.agentic.schema import (
    CAL_DISCRIMINATES, RF, CalibrationRecord, Check, EvaluationAgenda, Window,
)
from evaluation.agentic.status_rules import apply_status
from evaluation.scoring import axis_e_relational as E
from evaluation.scoring.context import build_context
from evaluation.tests.agentic_fixtures import Scene, Tracks, static_box

W, H = 640, 360


@pytest.fixture(scope="module")
def manifests():
    return load_manifests(_REPO / "configs" / "evaluation")


@pytest.fixture(scope="module")
def end_pose_check(manifests):
    """A Planner-named check (r3.21: plannable, deliberately NOT in the fixed set)."""
    spec = manifests.metric("end_pose_agreement")
    return Check(id="c_end_pose", phenomenon="p1", construct=RF, kind="metric", axis=spec.axis,
                 metric="end_pose_agreement", scope=spec.scope, window=Window(full=True),
                 temporal_support=spec.temporal_support, min_samples=spec.min_samples,
                 alignment_policy=spec.alignment_policy, level=spec.level, tools=list(spec.needs),
                 params={"focal_labels": ["person"]})


def _upright(f: int) -> List[float]:
    return [300, 100, 340, 260]                      # 40 x 160: tall and narrow, feet at 0.72 H


def _flat(f: int) -> List[float]:
    return [280, 300, 440, 340]                      # 160 x 40: wide and low, on the ground


def _person(frames, fall_at=None, box=None) -> Tracks:
    """A person track: upright until ``fall_at``, flat after it (or always ``box``)."""
    boxes = {}
    for f in frames:
        if box is not None:
            boxes[f] = list(box)
        elif fall_at is not None and f >= fall_at:
            boxes[f] = _flat(f)
        else:
            boxes[f] = _upright(f)
    return {"person_1": ("person", boxes)}


def _scene(tmp_path, name, orig_tracks, gen_tracks):
    sc = Scene(tmp_path / name, n_orig=120, fps=30.0, pnr=30, gen_start=10, n_gen=100)
    orig = sc.video("orig", orig_tracks, generated=False)
    gen = sc.video("gen", gen_tracks, generated=True)
    return sc, build_context("s", orig, gen, sc.seg_meta, sc.fps)


def _score(tmp_path, name, orig_tracks, gen_tracks, check) -> Dict:
    _, base = _scene(tmp_path, name, orig_tracks, gen_tracks)
    ctx = build_check_context(base, check)
    return E.compute(ctx)["end_pose_agreement"]


class TestEndPose:
    def test_same_ending_posture_scores_high(self, tmp_path, end_pose_check):
        m = _score(tmp_path, "same", _person(range(120), fall_at=80), _person(range(100), fall_at=60), end_pose_check)
        assert m["score"] == pytest.approx(1.0, abs=1e-6)
        assert m["orig_posture"] == "flat" and m["gen_posture"] == "flat"
        assert m["num_objects"] == 1 and m["focal"] == ["person"]

    def test_the_8714_case_a_landing_is_not_a_fall(self, tmp_path, end_pose_check):
        """The original's actor ends flat; the generation's ends upright."""
        m = _score(tmp_path, "landing", _person(range(120), fall_at=80), _person(range(100), box=_upright(0)),
                   end_pose_check)
        assert m["score"] < 0.2, m
        assert m["orig_posture"] == "flat" and m["gen_posture"] == "upright"
        f = m["per_feature"]
        assert f["log_aspect"]["delta"] > 2.5 and f["log_aspect"]["agreement"] < 0.01
        assert f["center_y_frac"]["orig"] > f["center_y_frac"]["gen"]          # the fallen actor is lower

    def test_a_fall_is_matched_whenever_it_happened(self, tmp_path, end_pose_check):
        """Tempo-free: the fall may come at 40 % or at 95 % of the generated future — what counts is
        that it ended on the ground. A continuation that never falls does not."""
        early = _score(tmp_path, "early", _person(range(120), fall_at=80), _person(range(100), fall_at=40), end_pose_check)
        late = _score(tmp_path, "late", _person(range(120), fall_at=80), _person(range(100), fall_at=95), end_pose_check)
        never = _score(tmp_path, "never", _person(range(120), fall_at=80), _person(range(100), box=_upright(0)), end_pose_check)
        assert early["score"] == pytest.approx(1.0, abs=1e-6)
        assert late["score"] == pytest.approx(1.0, abs=1e-6)
        assert never["score"] < 0.2
        assert early["orig_tail_samples"] == 6 and early["gen_tail_samples"] == 6        # 0.2 s at 30 fps

    def test_partial_disagreement_is_graded(self, tmp_path, end_pose_check):
        crouch = {"person_1": ("person", {f: [300, 180, 380, 260] for f in range(100)})}    # 80x80, compact
        m = _score(tmp_path, "crouch", _person(range(120), fall_at=80), crouch, end_pose_check)
        assert 0.2 < m["score"] < 0.8, m
        assert m["gen_posture"] == "compact"

    def test_missing_actor_on_the_generated_side_is_missing_evidence(self, tmp_path, end_pose_check):
        # the scene corresponds (same other labels) but the generated tracker never found a person
        orig = {**_person(range(120), fall_at=80), "truck_0": ("truck", static_box(0, 0, 200, range(120)))}
        gen = {"truck_0": ("truck", static_box(0, 0, 200, range(100)))}
        m = _score(tmp_path, "novocab", orig, gen, end_pose_check)
        assert m["score"] is None and m["status"] == "missing"
        assert "label_vocabulary_mismatch" in m["reason"]

    def test_missing_actor_on_the_original_side_is_missing_evidence(self, tmp_path, end_pose_check):
        orig = {"truck_0": ("truck", static_box(0, 0, 200, range(120)))}
        m = _score(tmp_path, "noorig", orig, _person(range(100), fall_at=60), end_pose_check)
        assert m["score"] is None and m["status"] == "missing" and "original" in m["reason"]

    def test_the_largest_focal_track_is_the_actor(self, tmp_path, end_pose_check):
        crowd = {**_person(range(120), fall_at=80),
                 "person_9": ("person", static_box(10, 10, 20, range(120)))}      # a tiny bystander
        m = _score(tmp_path, "crowd", crowd, _person(range(100), fall_at=60), end_pose_check)
        assert m["orig_track"] == "person_1" and m["score"] == pytest.approx(1.0, abs=1e-6)

    def test_posture_labels(self):
        assert E.posture({"log_aspect": -1.4}) == "upright"
        assert E.posture({"log_aspect": 1.4}) == "flat"
        assert E.posture({"log_aspect": 0.0}) == "compact"
        assert E.posture(None) == "unknown"


class TestWiring:
    def test_it_is_plannable_and_semantic_but_not_in_the_fixed_set(self, manifests):
        """r3.21: measured on the real caches, the check cannot hold a stable actor identity on a
        crowd (OOPS 8714 ceiling 0.32, i.e. the original re-encoded picks a different person) and no
        person is tracked at all on 4 of the 5 pilot segments. It stays in the vocabulary for the
        Planner to name where one instance is unambiguous; calibration drops it where it is not."""
        spec = manifests.metric("end_pose_agreement")
        assert spec.level == "semantic" and spec.construct == RF and spec.plannable
        assert spec.needs == ["object_tracker"] and spec.sample_unit == "objects"
        agenda = with_fixed(EvaluationAgenda(segment="s"), manifests)
        assert not any(c.metric == "end_pose_agreement" for c in agenda.checks)
        sem = [c for c in agenda.checks if c.is_semantic and not c.is_fallback]
        assert sum(c.weight_in_phenomenon for c in sem) == pytest.approx(1.0)

    def test_it_executes_and_could_be_scored(self, tmp_path, manifests, end_pose_check):
        _, base = _scene(tmp_path, "exec", _person(range(120), fall_at=80), _person(range(100), box=_upright(0)))
        rec = CalibrationRecord(check_id=end_pose_check.id, check_hash=end_pose_check.hash,
                                status=CAL_DISCRIMINATES, ceiling=1.0, floor_value=0.0, span=1.0)
        res = apply_status(end_pose_check, execute_check(build_check_context(base, end_pose_check),
                                                         end_pose_check, rec, manifests))
        assert res.status == "observed" and res.value < 0.2 and res.samples == 1
        assert res.detail["sample_unit"] == "objects" and res.detail["gen_posture"] == "upright"
