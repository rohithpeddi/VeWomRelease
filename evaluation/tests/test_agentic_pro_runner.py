"""
Runner-level integration: the invariants asserted through ``ProRunner``, not around it (§13.5).

The record-level fixtures in ``test_pro_invariants.py`` construct degraded records by hand.  That
proves the arithmetic is monotone; it does not prove the PIPELINE is, because record CREATION sits
between the evidence and the arithmetic and can quietly repair what was deleted — which is
exactly where the r0.3 defects lived (an unread window became ``known_empty``, an empty component
became ``not_applicable``, a bank with no model reported a confident zero floor).

These tests therefore write real cache FILES, delete them, and run the whole thing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from evaluation.agentic_pro.execution import ExecutionProfile
from evaluation.agentic_pro.participants import match_participants
from evaluation.agentic_pro.runner import ProConfig, ProRunner, build_view
from evaluation.agentic_pro.taxonomy import CATEGORIES as CATEGORIES_ALL
from evaluation.agentic_pro.taxonomy import load_config

CFG = load_config()

FPS = 30.0
N = 60


# ---------------------------------------------------------------------------------------------
# a real cache tree on disk
# ---------------------------------------------------------------------------------------------


def _write(dirp: Path, tool: str, data: Dict[str, Any]) -> None:
    dirp.mkdir(parents=True, exist_ok=True)
    (dirp / f"{tool}.json").write_text(json.dumps(
        {"data": data, "metadata": {"frame_interval": 1, "width": 640, "height": 480, "fps": FPS}}),
        encoding="utf-8")


def make_caches(dirp: Path, n: int = N, *, shift: float = 0.0) -> Path:
    """A minimal but REALISTIC cache set: the frame-keyed maps the timeline is built from."""
    tracks = {}
    for tid, label, box in (("person_4", "person", [200, 50, 320, 400]),
                            ("bottle_1", "bottle", [300, 100, 340, 200]),
                            ("bowl_1", "bowl", [400, 250, 470, 300]),
                            ("table_1", "table", [0, 300, 640, 480])):
        traj = []
        for f in range(n):
            b = list(box)
            if tid == "bottle_1":
                b = [b[0] + f * shift, b[1], b[2] + f * shift, b[3]]
            traj.append({"frame": f, "bbox": b, "visible": True})
        tracks[tid] = {"label": label, "trajectory": traj}
    _write(dirp, "object_tracker", {"tracks": tracks, "num_frames": n, "num_frames_sampled": n})
    _write(dirp, "object_detector", {"num_frames": n, "num_frames_sampled": n})
    _write(dirp, "contact_detector", {
        "contact_events": [{"pair": ["person_4", "bottle_1"], "start_frame": 5, "end_frame": 40},
                           {"pair": ["bottle_1", "bowl_1"], "start_frame": 20, "end_frame": 35}],
        "frame_contacts": {str(f): ([{"pair": ["person_4", "bottle_1"]}] if 5 <= f <= 40 else [])
                           for f in range(n)}})
    _write(dirp, "spatial_relation", {"frame_relations": {
        str(f): ([{"source_label": "bottle", "relation": "above", "target_label": "bowl"}]
                 if f >= 18 else []) for f in range(n)}})
    _write(dirp, "scene_graph_builder", {"frame_graphs": {
        str(f): {"edges": [{"source_label": "bottle", "relation": "above", "target_label": "bowl"}]}
        for f in range(n)}})
    _write(dirp, "depth_estimator", {"frame_depths": {
        str(f): {"depth_range": [0, 1],
                 "object_depths": {"bottle_1": 0.4, "bowl_1": 0.5, "table_1": 0.9, "person_4": 0.3}}
        for f in range(n)}})
    _write(dirp, "instance_appearance", {"tracks": {
        "bottle_1": {"frames": list(range(n)), "lab_mean": [[50, 10, 10] for _ in range(n)],
                     "hue_hist": [[0.5, 0.5] for _ in range(n)]}}, "frame_luma": {}})
    _write(dirp, "optical_flow_estimator",
           {"frame_flow": {str(f): {"mean_magnitude": 0.1} for f in range(n)}})
    _write(dirp, "vitpose_poses",
           {"poses": {str(f): [{"keypoints": [[250, 200, 0.9]] * 17}] for f in range(n)}})
    _write(dirp, "motion_estimator", {"frames": list(range(n))})
    return dirp


# ---------------------------------------------------------------------------------------------
# a fake model
# ---------------------------------------------------------------------------------------------


class FakeModel:
    """Answers every prompt plausibly, or is told to fail.

    ``mode='malformed'`` returns prose, which is what a real model does when it ignores the JSON
    instruction; ``mode='silent'`` returns an empty object, which is what the parser produces from
    a truncated response.
    """

    def __init__(self, mode: str = "ok"):
        self.mode = mode
        self.calls: List[str] = []

    def generate_text(self, user: str, **kw: Any) -> str:
        return self._answer(user)

    def generate_from_image(self, image: str, user: str, **kw: Any) -> str:
        return self._answer(user)

    def _answer(self, user: str) -> str:
        low = user.lower()
        self.calls.append(low[:40])
        if self.mode == "malformed":
            return "I am not going to answer in JSON."
        if self.mode == "silent":
            return "{}"
        if "complete, correct or reject" in low:
            return json.dumps({"interactions": [
                {"verb": "pour", "primary_object": {"track": "bottle_1"},
                 "destination": {"track": "bowl_1"}, "actor": {"track": "person_4"},
                 "final_state": "milk in bowl", "cites": [], "confidence": 0.8}],
                "no_interaction": False})
        if "taxonomy of physical anomalies" in low:
            return json.dumps({"proposals": []})
        if "someone claims a physical anomaly" in low:
            return json.dumps({"observation": "o", "mechanism": "none", "entities": ["bottle_1"],
                               "cites": [], "confidence": 0.5})
        if "describe in one sentence" in low:
            return json.dumps({"description": "the person pours", "boundaries": [], "links": []})
        if "for each question" in low:
            return json.dumps({"answers": []})
        return json.dumps({"explanation": "they differ", "reason": "different_action", "cites": []})


# ---------------------------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def tree(tmp_path: Path) -> Dict[str, Path]:
    root = tmp_path / "caches"
    return {"orig": make_caches(root / "original" / "seg_x"),
            "gen": make_caches(root / "gen" / "g1", n=48, shift=0.5),
            "bank": make_caches(root / "bank" / "b1"),
            "out": tmp_path / "out"}


def build(tree: Dict[str, Path], *, model: Optional[Any] = None, replay: bool = False,
          overrides: Optional[Dict[str, Any]] = None) -> ProRunner:
    profile = ExecutionProfile.load(overrides=overrides or {})
    cfg = ProConfig(cache_root=tree["out"], model_key="", gen_fps=FPS, orig_fps=FPS, replay=replay)
    runner = ProRunner(cfg, profile, model)
    # no video files exist in a fixture, so no grid can be rendered; the visual gate would make
    # every confirmation `unavailable`, which is correct in production and uninformative here
    runner.require_grid = False
    return runner


def run_all(tree: Dict[str, Path], runner: ProRunner, *, bank: bool = True) -> Dict[str, Any]:
    cfg = runner.cfg
    orig = build_view(cfg, "seg_x", "original", tree["orig"], "original", 0, 0.0)
    banks = [build_view(cfg, "seg_x", "b1", tree["bank"], "original", 0, 0.0)] if bank else []
    pset, thr = runner.bootstrap("seg_x", orig, banks)
    if banks:
        thr = runner.annotate_bank("seg_x", banks, pset, thr)
    orec = runner.process_video("seg_x", orig, pset, thr)
    runner.write_video("seg_x", orec)
    gen = build_view(cfg, "seg_x", "g1", tree["gen"], "generated", 0, 0.0)
    return runner.run_pair("seg_x", orec, gen, pset, thr)


def head(report: Dict[str, Any], key: str) -> Optional[float]:
    for block in ("per_video", "per_pair"):
        v = (report.get(block) or {}).get(key)
        if isinstance(v, dict):
            return v.get("headline")
    return None


# ---------------------------------------------------------------------------------------------
# the pipeline runs
# ---------------------------------------------------------------------------------------------


def test_the_pipeline_runs_end_to_end_and_writes_the_declared_layout(tree):
    runner = build(tree, model=FakeModel())
    report = run_all(tree, runner)
    assert report["video_id"] == "g1"
    lay = runner.layout
    for path in (lay.anomalies_path("seg_x", "g1"), lay.interactions_path("seg_x", "g1"),
                 lay.events_path("seg_x", "g1"), lay.links_path("seg_x", "g1"),
                 lay.plausibility_path("seg_x", "g1"), lay.diff_path("seg_x", "g1"),
                 lay.report_path("seg_x", "g1"), lay.thresholds_path("seg_x"),
                 lay.participants_path("seg_x")):
        assert path.exists(), path
    assert report["constructs_combined"] is False
    assert "physical_plausibility" in report and "reference_fidelity" in report


# ---------------------------------------------------------------------------------------------
# missing evidence, through the whole pipeline
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("tool", ["contact_detector", "depth_estimator", "spatial_relation"])
def test_deleting_a_cache_widens_the_interval_and_never_improves_a_headline(tree, tool):
    """Delete a cache FILE and re-run record creation: the pipeline must not repair the gap.

    This is the check §13.5 promised and the record-level fixture could not make: between the
    deleted file and the arithmetic sit rule evaluation, windowing, event segmentation and the
    exposure, and any of them could turn an absence into a clean observation.
    """
    base = run_all(tree, build(tree, model=FakeModel()))

    degraded_tree = dict(tree)
    degraded_tree["out"] = tree["out"].parent / "out_degraded"
    (tree["gen"] / f"{tool}.json").unlink()
    degraded = run_all(degraded_tree, build(degraded_tree, model=FakeModel()))

    for key in ("anomaly_quality", "plausibility_rate", "semantic_fidelity", "interaction_f1"):
        a, b = head(base, key), head(degraded, key)
        if a is None or b is None:
            continue
        assert b <= a + 1e-9, f"deleting {tool} raised {key} from {a} to {b}"


def test_deleting_a_cache_lowers_the_coverage_of_the_categories_that_needed_it(tree):
    """Anomaly coverage is per CATEGORY: losing contact must widen C4, which needs it."""
    base = run_all(tree, build(tree, model=FakeModel()))
    c4_before = (base["per_video"]["exposure"]["C4"])["coverage"]

    degraded_tree = dict(tree)
    degraded_tree["out"] = tree["out"].parent / "out_c4"
    (tree["gen"] / "contact_detector.json").unlink()
    degraded = run_all(degraded_tree, build(degraded_tree, model=FakeModel()))
    c4_after = (degraded["per_video"]["exposure"]["C4"])["coverage"]

    assert c4_after < c4_before, "C4 rules need contact; losing it must show as lost coverage"
    assert degraded["per_video"]["rate_gen"]["C4"]["upper"] >= \
        base["per_video"]["rate_gen"]["C4"]["upper"] - 1e-9


# ---------------------------------------------------------------------------------------------
# a judge that does not answer
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["malformed", "silent"])
def test_a_model_that_does_not_answer_leaves_windows_unresolved_not_empty(tree, mode):
    """"The judge did not answer" must never be recorded as "nothing happened" (§8.2)."""
    runner = build(tree, model=FakeModel(mode))
    run_all(tree, runner)
    windows = [json.loads(l) for l in
               runner.layout.windows_path("seg_x", "g1").read_text(encoding="utf-8").splitlines()]
    assert windows, "windows are always recorded, answered or not"
    assert all(not w["known_empty"] for w in windows)
    assert all(w["evidence_status"] != "observed" for w in windows)


def test_an_unanswered_run_does_not_score_better_than_an_answered_one(tree):
    answered = run_all(tree, build(tree, model=FakeModel()))
    silent_tree = dict(tree)
    silent_tree["out"] = tree["out"].parent / "out_silent"
    silent = run_all(silent_tree, build(silent_tree, model=FakeModel("silent")))
    for key in ("semantic_fidelity", "interaction_f1"):
        a, b = head(answered, key), head(silent, key)
        if a is None or b is None:
            continue
        assert b <= a + 1e-9, f"a silent judge raised {key} from {a} to {b}"


# ---------------------------------------------------------------------------------------------
# missing images
# ---------------------------------------------------------------------------------------------


def test_without_frames_confirmation_reports_unavailable_rather_than_answering_from_text(tree):
    """§3.5 asks a visual question; with no decodable frames the honest answer is "unavailable"."""
    runner = build(tree, model=FakeModel())
    runner.require_grid = True                    # production default
    run_all(tree, runner)
    payload = json.loads(runner.layout.anomalies_path("seg_x", "g1").read_text(encoding="utf-8"))
    confirmed = [r for r in payload["records"] if r["status"] == "confirmed"]
    assert not confirmed, "no grid could be rendered, so nothing may be confirmed"
    unavailable = [r for r in payload["records"] if "grid" in (r.get("unobservable_reason") or "")]
    assert unavailable or not payload["records"], "the unavailability must be stated in the record"


# ---------------------------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------------------------


def test_a_bank_annotated_without_the_model_reports_unknown_floors_and_scores_nothing(tree):
    """r0.3 produced a confident zero floor here without having measured anything."""
    runner = build(tree, model=None)
    cfg = runner.cfg
    orig = build_view(cfg, "seg_x", "original", tree["orig"], "original", 0, 0.0)
    banks = [build_view(cfg, "seg_x", "b1", tree["bank"], "original", 0, 0.0)]
    pset, thr = runner.bootstrap("seg_x", orig, banks)
    thr = runner.annotate_bank("seg_x", banks, pset, thr)
    assert all(not f.measured for f in thr.floors.values())
    assert not any(thr.scorable(c) for c in ("C1", "C4", "C7"))


def test_the_frozen_entity_weights_are_shared_by_both_sides(tree):
    """``E_total`` must be a property of the region and the frozen entity set (§8.1)."""
    runner = build(tree, model=FakeModel())
    cfg = runner.cfg
    orig = build_view(cfg, "seg_x", "original", tree["orig"], "original", 0, 0.0)
    pset, thr = runner.bootstrap("seg_x", orig, [])
    assert thr.entity_weights, "Phase 0 must freeze the exposure universe"
    gen = build_view(cfg, "seg_x", "g1", tree["gen"], "generated", 0, 0.0)
    a = runner.build_exposures(orig, thr.entity_weights)
    b = runner.build_exposures(gen, thr.entity_weights)
    assert set(a["C1"].entity_weight) == set(b["C1"].entity_weight)


# ---------------------------------------------------------------------------------------------
# caps, early termination, replay
# ---------------------------------------------------------------------------------------------


def test_cap_exhaustion_is_recorded_and_never_favourable(tree):
    base = run_all(tree, build(tree, model=FakeModel()))
    capped_tree = dict(tree)
    capped_tree["out"] = tree["out"].parent / "out_capped"
    runner = build(capped_tree, model=FakeModel(),
                   overrides={"caps.l4.max_rubrics": 0, "caps.l1.max_candidates": 0})
    capped = run_all(capped_tree, runner)
    for key in ("anomaly_quality", "plausibility_rate", "semantic_fidelity"):
        a, b = head(base, key), head(capped, key)
        if a is None or b is None:
            continue
        assert b <= a + 1e-9, f"a tighter cap raised {key} from {a} to {b}"


def test_a_generation_that_ends_early_is_marked_and_its_missing_spans_are_observed_absences(tree):
    short = make_caches(tree["out"].parent / "short" / "g2", n=20)
    runner = build(tree, model=FakeModel())
    cfg = runner.cfg
    orig = build_view(cfg, "seg_x", "original", tree["orig"], "original", 0, 0.0)
    pset, thr = runner.bootstrap("seg_x", orig, [])
    orec = runner.process_video("seg_x", orig, pset, thr)
    runner.write_video("seg_x", orec)
    gen = build_view(cfg, "seg_x", "g2", short, "generated", 0, 0.0)
    runner.run_pair("seg_x", orec, gen, pset, thr)
    diff = json.loads(runner.layout.diff_path("seg_x", "g2").read_text(encoding="utf-8"))
    missing = diff["interactions"]["missing"]
    # whatever the original did after the generation stopped is an OBSERVED absence, never unknown
    assert all(m["evidence_status"] == "observed" for m in missing)


def test_replay_loads_records_and_rescores_without_overwriting_them(tree):
    runner = build(tree, model=FakeModel())
    run_all(tree, runner)
    anomalies = runner.layout.anomalies_path("seg_x", "g1")
    before = anomalies.read_text(encoding="utf-8")
    mtime = anomalies.stat().st_mtime_ns

    replay = build(tree, model=None, replay=True)
    cfg = replay.cfg
    orig = build_view(cfg, "seg_x", "original", tree["orig"], "original", 0, 0.0)
    pset, thr = replay.bootstrap("seg_x", orig, [])
    orec = replay.process_video("seg_x", orig, pset, thr)
    assert orec.loaded
    gen = build_view(cfg, "seg_x", "g1", tree["gen"], "generated", 0, 0.0)
    report = replay.run_pair("seg_x", orec, gen, pset, thr)

    assert anomalies.read_text(encoding="utf-8") == before, "a replay must not rewrite its evidence"
    assert anomalies.stat().st_mtime_ns == mtime
    assert report["video_id"] == "g1"


def test_replay_without_a_frozen_phase_0_refuses_to_compute_one(tree):
    """A replay reuses the calibration of the run it replays; recomputing it (with no model)
    would replace measured floors with unknown ones and change score eligibility."""
    replay = build(tree, model=None, replay=True)
    cfg = replay.cfg
    orig = build_view(cfg, "seg_x", "original", tree["orig"], "original", 0, 0.0)
    with pytest.raises(FileNotFoundError):
        replay.bootstrap("seg_x", orig, [])


def test_replay_without_records_refuses_rather_than_inventing_them(tree):
    """Phase 0 is frozen but the per-video records are not: a replay still refuses."""
    runner = build(tree, model=FakeModel())
    cfg = runner.cfg
    orig = build_view(cfg, "seg_x", "original", tree["orig"], "original", 0, 0.0)
    runner.bootstrap("seg_x", orig, [])           # writes participants.json + thresholds.json

    replay = build(tree, model=None, replay=True)
    orig2 = build_view(replay.cfg, "seg_x", "original", tree["orig"], "original", 0, 0.0)
    pset, thr = replay.bootstrap("seg_x", orig2, [])
    with pytest.raises(FileNotFoundError):
        replay.process_video("seg_x", orig2, pset, thr)


def test_replay_refuses_to_re_annotate_the_calibration_bank(tree):
    runner = build(tree, model=FakeModel())
    cfg = runner.cfg
    orig = build_view(cfg, "seg_x", "original", tree["orig"], "original", 0, 0.0)
    banks = [build_view(cfg, "seg_x", "b1", tree["bank"], "original", 0, 0.0)]
    pset, thr = runner.bootstrap("seg_x", orig, banks)

    replay = build(tree, model=None, replay=True)
    with pytest.raises(RuntimeError):
        replay.annotate_bank("seg_x", banks, pset, thr)


# ---------------------------------------------------------------------------------------------
# versioning
# ---------------------------------------------------------------------------------------------


def test_the_evaluator_version_covers_pro_code(tmp_path):
    """Editing `scores.py` must change the evaluator's identity (§0.2 rule 6)."""
    from evaluation.agentic_pro.runner import pro_implementation_files, pro_implementation_sha256
    files = {p.name for p in pro_implementation_files()}
    assert "scores.py" in files and "comparison.py" in files and "run_agentic_pro.py" in files
    assert pro_implementation_sha256() != "none"


# ---------------------------------------------------------------------------------------------
# r0.5 regressions — through the runner
# ---------------------------------------------------------------------------------------------


def _posture_caches(dirp: Path, n: int = N, *, upright: bool = True) -> Path:
    """The same scene with the actor either upright (tall box) or flat (wide box)."""
    make_caches(dirp, n=n)
    box = [200, 50, 320, 400] if upright else [100, 350, 500, 420]
    payload = json.loads((dirp / "object_tracker.json").read_text(encoding="utf-8"))
    payload["data"]["tracks"]["person_4"]["trajectory"] = [
        {"frame": f, "bbox": list(box), "visible": True} for f in range(n)]
    (dirp / "object_tracker.json").write_text(json.dumps(payload), encoding="utf-8")
    return dirp


def test_the_generated_posture_is_observed_on_the_generation_not_inherited(tmp_path):
    """The frozen spec says what the ORIGINAL's actor did; reusing its `end_posture` for a
    generation credits the generation with a resulting state nobody observed there."""
    orig = _posture_caches(tmp_path / "o", upright=True)
    flat = _posture_caches(tmp_path / "g_flat", upright=False)
    runner = build({"out": tmp_path / "out"}, model=FakeModel())
    cfg = runner.cfg

    ov = build_view(cfg, "seg_x", "original", orig, "original", 0, 0.0)
    pset, _thr = runner.bootstrap("seg_x", ov, [])
    gv = build_view(cfg, "seg_x", "g_flat", flat, "generated", 0, 0.0)

    o_posture, o_matched = runner._observed_actor(ov, pset)
    g_posture, _g_matched = runner._observed_actor(gv, pset)
    assert o_matched
    assert g_posture != o_posture, "the generated actor is flat; the original's is upright"


def test_a_generation_without_the_actor_reports_an_unknown_posture(tmp_path):
    """No pose evidence on the generated side must not inherit `has_posture=True` from the spec."""
    orig = _posture_caches(tmp_path / "o", upright=True)
    gen = make_caches(tmp_path / "g")
    payload = json.loads((gen / "object_tracker.json").read_text(encoding="utf-8"))
    payload["data"]["tracks"].pop("person_4")            # the actor is not in this video
    (gen / "object_tracker.json").write_text(json.dumps(payload), encoding="utf-8")

    runner = build({"out": tmp_path / "out"}, model=FakeModel())
    ov = build_view(runner.cfg, "seg_x", "original", orig, "original", 0, 0.0)
    pset, _thr = runner.bootstrap("seg_x", ov, [])
    gv = build_view(runner.cfg, "seg_x", "g", gen, "generated", 0, 0.0)

    posture, matched = runner._observed_actor(gv, pset)
    assert posture == "unknown" and matched is False


def test_a_bank_whose_frames_cannot_be_read_is_not_a_measurement(tree):
    """A model object existing is not a measurement: with no decodable frames every look is
    unavailable, every candidate stays unresolved, and a zero floor would have measured nothing."""
    runner = build(tree, model=FakeModel())
    runner.require_grid = True                    # production default; no video files exist here
    cfg = runner.cfg
    orig = build_view(cfg, "seg_x", "original", tree["orig"], "original", 0, 0.0)
    banks = [build_view(cfg, "seg_x", "b1", tree["bank"], "original", 0, 0.0)]
    pset, thr = runner.bootstrap("seg_x", orig, banks)
    thr = runner.annotate_bank("seg_x", banks, pset, thr)

    cov = thr.calibration_coverage
    if cov["n_candidates"]:
        assert cov["n_settled"] == 0, "no grid could be rendered, so nothing could settle"
        assert cov["measured"] is False
        assert not any(thr.scorable(c) for c in ("C1", "C4", "C7"))


def test_the_bank_runs_the_same_proposers_as_a_candidate(tree):
    """A floor that measures half the annotator is not this annotator's floor: the bank must see
    the MLLM window scan too, not only the tool rules."""
    runner = build(tree, model=FakeModel())
    cfg = runner.cfg
    orig = build_view(cfg, "seg_x", "original", tree["orig"], "original", 0, 0.0)
    banks = [build_view(cfg, "seg_x", "b1", tree["bank"], "original", 0, 0.0)]
    pset, thr = runner.bootstrap("seg_x", orig, banks)
    runner.model.model.calls.clear()
    runner.annotate_bank("seg_x", banks, pset, thr)
    assert any("window" in c or "taxonomy" in c for c in runner.model.model.calls), \
        "the bank must be scanned by the MLLM proposer, not only by the tool rules"


def test_calibration_coverage_is_recorded_so_a_reader_can_tell_measured_from_assumed(tree):
    runner = build(tree, model=FakeModel())
    cfg = runner.cfg
    orig = build_view(cfg, "seg_x", "original", tree["orig"], "original", 0, 0.0)
    banks = [build_view(cfg, "seg_x", "b1", tree["bank"], "original", 0, 0.0)]
    pset, thr = runner.bootstrap("seg_x", orig, banks)
    thr = runner.annotate_bank("seg_x", banks, pset, thr)
    cov = thr.calibration_coverage
    assert set(cov) >= {"n_candidates", "n_settled", "observed_exposure", "measured"}
    assert "calibration_coverage" in thr.to_dict()


class MalformedButValidJSON(FakeModel):
    """Answers in well-formed JSON that does not answer the question.

    This is the realistic failure: a model that has learned to emit JSON but drifts from the
    schema.  It parses, so `extract_json` is happy; only a schema check catches it.
    """

    def _answer(self, user: str) -> str:
        low = user.lower()
        self.calls.append(low[:40])
        if "complete, correct or reject" in low:
            return json.dumps({"no_interaction": False})       # asserts interactions, lists none
        return json.dumps({"interactions": [42, "pour"]})      # a list of non-objects


def test_well_formed_json_that_does_not_answer_is_unresolved_not_an_empty_second(tree):
    runner = build(tree, model=MalformedButValidJSON())
    run_all(tree, runner)
    windows = [json.loads(l) for l in
               runner.layout.windows_path("seg_x", "g1").read_text(encoding="utf-8").splitlines()]
    assert windows
    assert all(not w["known_empty"] for w in windows)
    assert all(w["evidence_status"] != "observed" for w in windows)
    assert any("did not answer" in (w.get("unobservable_reason") or "") for w in windows)


def test_declared_interactions_that_all_fail_to_parse_are_unresolved(tree):
    """"I saw three interactions" plus three unusable entries is a rejected answer, not a quiet
    second; recording it as `known_empty` credits the window with an observation nobody made."""
    class DeclaresJunk(FakeModel):
        def _answer(self, user: str) -> str:
            if "complete, correct or reject" in user.lower():
                return json.dumps({"interactions": [{"verb": "pour"}] , "no_interaction": False})
            return FakeModel._answer(self, user)

    runner = build(tree, model=DeclaresJunk())
    run_all(tree, runner)
    windows = [json.loads(l) for l in
               runner.layout.windows_path("seg_x", "g1").read_text(encoding="utf-8").splitlines()]
    # the tuple has no primary object and no cites, so it is ungrounded but still RECORDED;
    # what must not happen is the window reading as an observed empty second
    for w in windows:
        assert not w["known_empty"]


def test_a_silent_scan_with_no_frames_certifies_nothing(tree):
    """The r0.5 hole: a silent model, no frames and zero tool proposals gave `measured=True` and
    every category scorable — a completely blind run certified as clean."""
    runner = build(tree, model=FakeModel("silent"))
    runner.require_grid = True                    # no video files exist in a fixture
    cfg = runner.cfg
    orig = build_view(cfg, "seg_x", "original", tree["orig"], "original", 0, 0.0)
    banks = [build_view(cfg, "seg_x", "b1", tree["bank"], "original", 0, 0.0)]
    pset, thr = runner.bootstrap("seg_x", orig, banks)
    thr = runner.annotate_bank("seg_x", banks, pset, thr)

    assert thr.calibration_coverage["scan_looked"] is False
    assert not any(thr.scorable(c) for c in CATEGORIES_ALL)
    assert all(not f.measured for f in thr.floors.values())


def test_calibration_validity_is_recorded_per_category(tree):
    runner = build(tree, model=FakeModel())
    cfg = runner.cfg
    orig = build_view(cfg, "seg_x", "original", tree["orig"], "original", 0, 0.0)
    banks = [build_view(cfg, "seg_x", "b1", tree["bank"], "original", 0, 0.0)]
    pset, thr = runner.bootstrap("seg_x", orig, banks)
    thr = runner.annotate_bank("seg_x", banks, pset, thr)

    per_cat = thr.calibration_coverage["per_category"]
    assert set(per_cat) == set(CATEGORIES_ALL)
    for c, row in per_cat.items():
        assert set(row) >= {"tool_looked", "mllm_proposable", "raised", "settled", "measured"}
        # a category is measured only when every proposer that can raise it actually looked
        if row["measured"]:
            # every proposer that can raise this category must have looked, and at least one must
            # exist — a category no proposer examined has no floor at all
            assert row["has_tool_rules"] or row["mllm_proposable"]
            assert (not row["has_tool_rules"]) or row["tool_looked"]
            assert (not row["mllm_proposable"]) or thr.calibration_coverage["scan_looked"]


def test_c5_is_never_certified_by_the_bank(tree):
    """C5 is raised by the L4 pre-checks over L3 links; Phase 0 runs L1 only, so no proposer
    examines C5 on the bank and its floor is always unknown."""
    runner = build(tree, model=FakeModel())
    cfg = runner.cfg
    orig = build_view(cfg, "seg_x", "original", tree["orig"], "original", 0, 0.0)
    banks = [build_view(cfg, "seg_x", "b1", tree["bank"], "original", 0, 0.0)]
    pset, thr = runner.bootstrap("seg_x", orig, banks)
    thr = runner.annotate_bank("seg_x", banks, pset, thr)
    row = thr.calibration_coverage["per_category"]["C5"]
    assert row["has_tool_rules"] is False and row["mllm_proposable"] is False
    assert row["measured"] is False
    assert not thr.scorable("C5")


def test_an_invented_track_does_not_dilute_the_generated_anomaly_rates(tree, tmp_path):
    """Through the runner: the generated exposure denominator must equal the original's."""
    runner = build(tree, model=FakeModel())
    cfg = runner.cfg
    orig = build_view(cfg, "seg_x", "original", tree["orig"], "original", 0, 0.0)
    pset, thr = runner.bootstrap("seg_x", orig, [])

    # a generation whose tracker invented an extra object
    extra = make_caches(tmp_path / "g_extra", n=N)
    payload = json.loads((extra / "object_tracker.json").read_text(encoding="utf-8"))
    payload["data"]["tracks"]["ghost_9"] = {
        "label": "ghost", "trajectory": [{"frame": f, "bbox": [10, 10, 60, 60], "visible": True}
                                         for f in range(N)]}
    (extra / "object_tracker.json").write_text(json.dumps(payload), encoding="utf-8")

    base = make_caches(tmp_path / "g_base", n=N)          # the SAME clip without the extra track
    plain = build_view(cfg, "seg_x", "g1", base, "generated", 0, 0.0)
    invented = build_view(cfg, "seg_x", "g2", extra, "generated", 0, 0.0)
    a = runner.build_exposures(plain, thr.entity_weights,
                               matches=match_participants(pset, plain.cache("object_tracker"),
                                                          plain.annotatable))
    b = runner.build_exposures(invented, thr.entity_weights,
                               matches=match_participants(pset, invented.cache("object_tracker"),
                                                          invented.annotatable))
    assert b["C1"].E_total == pytest.approx(a["C1"].E_total), \
        "inventing an object must not move the denominator"
    assert b["C1"].additional, "the invented object is still recorded, on its own row"
