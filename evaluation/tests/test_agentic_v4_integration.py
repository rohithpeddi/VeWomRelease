"""
Integration regressions for the r4.0 review findings (§5a), against PRODUCER cache schemas.

``test_agentic_v4.py`` asserts each component in isolation; every finding of the r4.0 review was
in the *connection* between a component and the execution path, which unit tests could not see.
These tests therefore use the shapes the tools actually write (``evaluation/tools/*.py``) and run
through the real Controller, and each one reproduces a counterexample from that review:

1  identity does not control scoring      an actor check is refused when the identity is unresolved,
                                          and pinned to the frozen actor when it is not
2  decoded timelines only for originals    a candidate and an anchor get a MEASURED length too
3  correcting a timeline reuses anchors     adding --timelines rebuilds the agenda
4  camera schemas / units                   producer-shaped flow and depth are readable; a 2x zoom
                                            is explained instead of confirmed
5  relations lose direction                 `box above person` does not match `person above box`
6  end posture over the whole future        eight upright frames then two flat ones end FLAT
7  partner changes with cache availability  removing the partner's cache reports a gap
8  weights identity                         identical marker files, different weights -> different ids
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evaluation.agentic import identity as ident
from evaluation.agentic import outcome as outc
from evaluation.agentic.calibration_bank import CalibrationBank
from evaluation.agentic.controller import CandidateInputs
from evaluation.agentic.schema import ST_OBSERVED, ST_UNAVAILABLE, ST_UNRESOLVED
from evaluation.run_agentic_scoring import mismatch_partner
from evaluation.scoring import artefact_corroboration as corr
from evaluation.tests.agentic_fixtures import Scene, moving_box, static_box, write_cache
from evaluation.tests.test_agentic_controller import make_controller, make_segment


# ==========================================================================
# producer-shaped caches (evaluation/tools/*.py)
# ==========================================================================


def write_optical_flow(video_dir: Path, magnitudes: List[float], frame_interval: int = 1) -> None:
    """``optical_flow_estimator``: a ``global_flow_time_series`` of ``{pair_idx, mean_magnitude}``.

    NOT ``frame_flows`` and not a frame-keyed map — the shape the first draft expected does not
    exist anywhere in the repo.
    """
    write_cache(video_dir, "optical_flow_estimator", {
        "num_pairs": len(magnitudes), "num_objects": 0, "object_flows": {},
        "global_flow_time_series": [{"pair_idx": i, "mean_magnitude": float(m)}
                                    for i, m in enumerate(magnitudes)],
        "global_flow_stats": {"mean_magnitude": float(sum(magnitudes) / max(1, len(magnitudes))),
                              "max_magnitude": float(max(magnitudes or [0.0]))},
    }, meta={"frame_interval": frame_interval, "width": 640, "height": 360})


def write_depth(video_dir: Path, depth_by_frame: Dict[int, float], with_poses: bool = True) -> None:
    """``depth_estimator``: ``frame_depths[f] = {depth_range, object_depths{obj: {median_depth}}}``.

    There is no frame-level ``median_depth``; it is nested under every object.
    """
    frame_depths = {
        str(f): {"depth_range": [d * 0.5, d * 1.5],
                 "object_depths": {"man": {"label": "man", "detection_index": 0,
                                           "mean_depth": d, "median_depth": d, "bbox_center_depth": d}}}
        for f, d in sorted(depth_by_frame.items())
    }
    data: Dict[str, Any] = {"num_frames": len(frame_depths), "frame_depths": frame_depths}
    if with_poses:
        data["camera_poses"] = {str(f): [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, float(i) * 0.1], [0, 0, 0, 1.0]]
                                for i, f in enumerate(sorted(depth_by_frame))}
    write_cache(video_dir, "depth_estimator", data, meta={"frame_interval": 1})


# ==========================================================================
# finding 4 — camera schemas and units, end to end through axis M
# ==========================================================================


def test_camera_track_reads_the_real_flow_and_depth_schemas(tmp_path: Path):
    from evaluation.tests.agentic_fixtures import detector_and_tracker

    d = tmp_path / "gen"
    detector_and_tracker(d, 8, {"man_1": ("man", moving_box(50, 50, 40, 5, range(8)))})
    write_optical_flow(d, [2.0, 2.0, 40.0, 2.0, 2.0, 2.0, 2.0])
    write_depth(d, {f: (10.0 if f < 4 else 5.0) for f in range(8)})

    flow = json.loads((d / "optical_flow_estimator.json").read_text())["data"]
    depth = json.loads((d / "depth_estimator.json").read_text())["data"]
    cam = corr.camera_track(None, flow, depth, flow_interval=1, diagonal=734.0)

    assert cam.known, cam.to_dict()
    assert "global_flow_time_series" in cam.source and "frame_depths" in cam.source
    # the scene halves its distance between frames 3 and 4: apparent size doubles
    assert cam.scale_between(3, 4) == pytest.approx(math.log(2.0), abs=1e-6)
    # 40 px of global flow on a 734 px diagonal
    assert cam.shift_between(2, 3) == pytest.approx(40.0 / 734.0, abs=1e-6)


def test_motion_estimator_is_not_a_camera_source(tmp_path: Path):
    """It records per-object motion only — reading it as camera motion was a fiction."""
    motion = {"fps": 30.0, "object_motion": {"man": {"label": "man", "velocities": [[1, 1]],
                                                     "mean_speed": 1.0}}}
    cam = corr.camera_track(motion, {}, {})
    assert not cam.known
    assert any("motion_estimator" in n for n in cam.notes)


def test_a_benign_zoom_is_explained_not_confirmed():
    """The review's counterexample: a 2x zoom makes an object's AREA 4x, not 2x."""
    cam = corr.CameraTrack(scale={5: math.log(2.0)}, source="test")
    verdict = corr.corroborate_shape(math.log(4.0), 4, 5, cam)
    assert verdict.cls == corr.EXPLAINED and not corr.counted(verdict.cls, corr.STRICT_BOTH)
    # a genuine deformation of the same magnitude with a still camera still fires
    still = corr.CameraTrack(scale={5: 0.0}, source="test")
    assert corr.corroborate_shape(math.log(4.0), 4, 5, still).cls == corr.CONFIRMED


def test_axis_m_uses_the_frame_diagonal_and_the_flow_stride(tmp_path: Path):
    from evaluation.scoring import axis_m_artefacts as axm
    from evaluation.scoring.alignment import build_alignment
    from evaluation.scoring.context import VideoPairContext
    from evaluation.tests.agentic_fixtures import detector_and_tracker

    gen = tmp_path / "gen"
    tracks = {"ball_1": ("ball", moving_box(60, 100, 30, 4, range(0, 20)))}
    for i in range(4):
        tracks[f"box_{i}"] = ("box", static_box(100 + 40 * i, 200, 30, range(60)))
    detector_and_tracker(gen, 60, tracks)
    write_optical_flow(gen, [3.0] * 59, frame_interval=2)
    write_depth(gen, {f: 10.0 for f in range(60)})
    align = build_alignment({"fps": 16.0, "pnr_frame_relative": 0, "total_frames": 60}, 60, 60, 16.0, {})
    ctx = VideoPairContext(stem="s", orig_dir=gen, gen_dir=gen, align=align, params={})
    out = axm.compute(ctx)
    cam = out["shape_stability"]["camera"]
    assert cam["known"] and cam["n_shift"] > 0, cam
    assert out["motion_smoothness"]["camera"]["known"]


# ==========================================================================
# findings 1, 2, 3 — identity and timelines through the real Controller
# ==========================================================================


#: values the fixture's fake executor returns per cache directory: the ceiling high, one floor
#: low, so the checks calibrate as `discriminates` and reach the scored set
CAL_VALUES = {"ceiling": 0.95, "floor_frozen": 0.1, "floor_mismatch": 0.95, "good": 0.8, "nop": 0.8}


def _scene_with_actor(tmp_path: Path):
    """An original + a candidate whose caches carry a clear, moving person."""
    sc = Scene(tmp_path / "cache")
    seg = make_segment(tmp_path, scene=sc)
    return sc, seg


def test_identity_is_resolved_before_execution_and_reported_as_enforced(tmp_path: Path):
    sc, seg = _scene_with_actor(tmp_path)
    ctrl, _, _ = make_controller(tmp_path, values=CAL_VALUES)
    frozen = ctrl.build_agenda(seg)
    assert not frozen.failed
    gen = sc.video("seg_good_gen_0", sc.default_tracks(generated=True))
    rep = ctrl.evaluate_candidate(frozen, seg, CandidateInputs(gen_video_id="seg_good_gen_0", gen_dir=gen))

    # the match is the one execution ran under, and the report names what it was enforced on
    assert rep.actor["match"]["status"] == ident.MATCH_MATCHED
    assert "enforced_on" in rep.actor
    # and it is visible on the semantic results, where the ++ loop reads it (§5a.6)
    results = json.loads((ctrl.layout.results_path(seg.stem, "seg_good_gen_0",
                                                   frozen.agenda_sha256)).read_text())
    sem = [r for cid, r in results.items() if (r.get("detail") or {}).get("actor_match")]
    assert sem, "no semantic result carries the actor match"


def test_an_actor_check_is_refused_when_the_identity_is_unresolved(tmp_path: Path):
    """§5a.2: `requires_actor` checks are missing evidence, not a number over the largest track."""
    from evaluation.agentic.schema import Check

    sc, seg = _scene_with_actor(tmp_path)
    ctrl, _, _ = make_controller(tmp_path, values=CAL_VALUES)
    frozen = ctrl.build_agenda(seg)
    assert not frozen.failed

    # an actor-naming check, added to the frozen agenda as the Planner would have
    actor_check = Check(id="planner_end_pose", phenomenon=frozen.agenda.checks[0].phenomenon,
                        construct="reference_fidelity", axis="E", metric="end_pose_agreement",
                        level="semantic", alignment_policy="set", temporal_support="whole_clip",
                        scope="set", requires_actor=True)
    frozen.agenda.checks.append(actor_check)
    frozen.scored_check_ids.append(actor_check.id)
    frozen.calibration[actor_check.id] = frozen.calibration[frozen.agenda.checks[0].id]

    # a candidate with no person at all: the actor cannot be matched
    gen = sc.video("seg_nop_gen_0", {"truck_9": ("truck", static_box(10, 10, 50, range(sc.n_gen)))})
    rep = ctrl.evaluate_candidate(frozen, seg, CandidateInputs(gen_video_id="seg_nop_gen_0", gen_dir=gen))
    results = json.loads((ctrl.layout.results_path(seg.stem, "seg_nop_gen_0",
                                                   frozen.agenda_sha256)).read_text())
    row = results[actor_check.id]
    assert row["status"] == ST_UNRESOLVED
    assert row["reason"].startswith("identity_unresolved:"), row["reason"]
    assert row["score"] is None                      # never a number over a different object


def test_identity_and_outcome_read_normalised_caches(tmp_path: Path):
    """§5a.2: scaled frame keys must be repaired before the actor is chosen, exactly as for metrics."""
    from evaluation.scoring import cache_keys
    from evaluation.tests.agentic_fixtures import detector_and_tracker

    sc, seg = _scene_with_actor(tmp_path)
    ctrl, _, _ = make_controller(tmp_path, values=CAL_VALUES)
    octx = ctrl.original_context(seg)
    assert octx.normalise_frame_keys
    # the context reports what it did per tool — the raw loader has no such record
    octx.orig("object_tracker")
    assert any(k.startswith("orig:") for k in octx.frame_keys_report)


def test_decoded_counts_reach_candidates_and_anchors(tmp_path: Path):
    """§5a.1 finding 2: every side gets a MEASURED length, not only the original."""
    sc, seg = _scene_with_actor(tmp_path)
    records = {
        seg.stem: {"stem": seg.stem, "decoded": 90},
        "seg_ceiling": {"stem": "seg_ceiling", "decoded": 55},
        "seg_good_gen_0": {"stem": "seg_good_gen_0", "decoded": 44},
    }
    ctrl, _, _ = make_controller(tmp_path, values=CAL_VALUES)
    ctrl.timeline_records = records

    gen = sc.video("seg_good_gen_0", sc.default_tracks(generated=True))
    cand_tl = ctrl.timeline_of(gen, kind="generated", seg_meta={}, fps=16.0)
    assert cand_tl.decoded_frames == 44 and cand_tl.source == "decoded"

    anchor = seg.calibration_dirs["ceiling"]
    anchor_tl = ctrl.timeline_of(Path(anchor), kind="anchor:ceiling", seg_meta={}, fps=16.0)
    assert anchor_tl.decoded_frames == 55 and anchor_tl.source == "decoded"


def test_a_corrected_timeline_rebuilds_the_agenda(tmp_path: Path):
    """§5a.1 finding 3: anchors calibrated over the old window must not be reused."""
    import copy

    from evaluation.scoring import timeline as tlm

    sc, seg = _scene_with_actor(tmp_path)
    ctrl, _, _ = make_controller(tmp_path, values=CAL_VALUES)
    frozen = ctrl.build_agenda(seg)
    assert not frozen.failed
    assert ctrl.load_frozen(seg.stem, seg) is not None          # unchanged inputs: reused

    # the same segment, now with a decode record that shortens it
    seg2 = copy.copy(seg)
    seg2.decoded_frames = 60
    seg2.timeline = tlm.build_timeline(Path(seg.orig_dir), video_id=seg.stem, seg_meta=seg.seg_meta,
                                       fps=seg.fps, decoded=60,
                                       pnr_frame=int(round(seg.pnr_s * seg.fps)))
    assert ctrl.load_frozen(seg.stem, seg2) is None, "stale calibration was accepted after a timeline change"


# ==========================================================================
# findings 5 and 6 — outcome direction and terminal posture
# ==========================================================================


def _graphs(edges_per_frame, start: int = 0) -> Dict[str, Any]:
    return {"frame_graphs": {str(start + i): {"edges": [{"source_label": s, "relation": r, "target_label": t}
                                                        for s, r, t in edges]}
                             for i, edges in enumerate(edges_per_frame)}}


def test_a_reversed_relation_does_not_match(tmp_path: Path):
    """§5a.4 finding 5: `person above box` is not satisfied by `box above person`."""
    actor = ident.ActorSpec(status=ident.ACTOR_RESOLVED, track_id="man_1",
                            cues=ident.ActorCues(cls="person"), labels=["person"])
    orig = outc.side_evidence(_graphs([[("man", "above", "box")]] * 8), {}, (0, 8), "person",
                              posture="upright")
    spec = outc.derive_spec(orig, actor, segment="s")
    assert any(p.render() == "person above box" for p in spec.predicates)

    flipped = outc.side_evidence(_graphs([[("box", "above", "man")]] * 8), {}, (0, 8), "person",
                                 posture="upright")
    rep = outc.evaluate(spec, flipped)
    rel = [r for r in rep.results if r.kind == outc.KIND_RELATION]
    assert rel and all(r.status == outc.FAILED for r in rel)
    assert all("OTHER way round" in r.reason for r in rel)


def test_the_actor_is_the_subject_with_the_relation_inverted(tmp_path: Path):
    """Derivation: an edge whose TARGET is the actor is restated actor-first AND inverted."""
    actor = ident.ActorSpec(status=ident.ACTOR_RESOLVED, track_id="man_1",
                            cues=ident.ActorCues(cls="person"), labels=["person"])
    ev = outc.side_evidence(_graphs([[("box", "above", "man")]] * 8), {}, (0, 8), "person",
                            posture="flat")
    spec = outc.derive_spec(ev, actor, segment="s")
    rendered = {p.render() for p in spec.predicates}
    assert "person below box" in rendered            # not "person above box"
    assert "person above box" not in rendered


def test_an_unmatched_actor_makes_every_predicate_unknown():
    """§5a.4 finding 5b: relation and contact predicates are actor-dependent too."""
    actor = ident.ActorSpec(status=ident.ACTOR_RESOLVED, track_id="man_1",
                            cues=ident.ActorCues(cls="person"), labels=["person"])
    orig = outc.side_evidence(_graphs([[("man", "on", "sand")]] * 8),
                              {"contact_events": [{"pair": ["man", "sand"], "start_frame": 4, "end_frame": 7}]},
                              (0, 8), "person", posture="flat")
    spec = outc.derive_spec(orig, actor, segment="s")
    assert spec.predicates

    # same scene, but the actor could not be matched on this candidate
    blind = outc.side_evidence(_graphs([[("man", "on", "sand")]] * 8),
                               {"contact_events": [{"pair": ["man", "sand"], "start_frame": 4, "end_frame": 7}]},
                               (0, 8), "person", actor_matched=False, posture="flat")
    rep = outc.evaluate(spec, blind)
    assert rep.n_matched == 0 and rep.n_failed == 0
    assert rep.n_unknown == len(rep.results)


def test_posture_is_the_ending_not_the_average():
    """§5a.6 finding 6: eight upright frames then two flat ones end FLAT."""
    traj = ([{"frame": f, "bbox": [100, 100, 140, 200], "visible": True} for f in range(8)]
            + [{"frame": f, "bbox": [100, 160, 200, 200], "visible": True} for f in (8, 9)])
    data = {"tracks": {"man_1": {"label": "man", "trajectory": traj}}}
    spec = ident.select_actor(data, (0, 10), ["person"], meta={"width": 640, "height": 360},
                              fps=10.0, tail_s=0.3)
    assert spec.resolved and spec.end_posture == "flat"
    assert spec.end_posture_detail["n_samples"] >= 3
    # the whole-window cue would have said the opposite
    from evaluation.scoring.axis_e_relational import posture as posture_of
    assert posture_of({"log_aspect": spec.cues.log_aspect}) == "upright"


def test_too_little_endpoint_evidence_is_unknown():
    traj = [{"frame": f, "bbox": [100, 100, 140, 200], "visible": True} for f in range(3)]
    tracks = ident.extract_tracks({"tracks": {"m": {"label": "man", "trajectory": traj}}}, 0, 3, 3)
    posture, detail = ident.terminal_posture(tracks[0], 640, 360, fps=30.0, tail_s=0.05, min_samples=5)
    assert posture == "unknown" and "box" in detail["reason"]


# ==========================================================================
# finding 7 — the partner does not move with the disk
# ==========================================================================


def test_removing_the_partners_cache_reports_a_gap_not_another_partner(tmp_path: Path):
    bank = CalibrationBank(universe=["a_seg0", "b_seg0", "c_seg0", "d_seg0"])
    dirs = {s: tmp_path / s for s in ("a_seg0", "b_seg0", "c_seg0", "d_seg0")}
    chosen_path, prov = mismatch_partner("a_seg0", bank, dirs)
    chosen = prov["partner"]
    assert chosen_path is not None and chosen in ("b_seg0", "c_seg0", "d_seg0")

    without = {k: v for k, v in dirs.items() if k != chosen}
    path2, prov2 = mismatch_partner("a_seg0", bank, without)
    assert path2 is None, "a different partner was silently substituted"
    assert prov2["partner"] == chosen and prov2["unavailable_partner"] == chosen
    assert "no cache" in prov2["reason"]


# ==========================================================================
# finding 8 — weights identity and the loader in provenance
# ==========================================================================


def test_identical_markers_with_different_weights_are_different_checkpoints(tmp_path: Path):
    from evaluation.agentic.versioning import model_revision

    for name, size in (("ft_a", 4096), ("ft_b", 8192)):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text('{"architectures": ["Qwen3VLForConditionalGeneration"]}')
        (d / "tokenizer_config.json").write_text("{}")
        (d / "model-00001-of-00001.safetensors").write_bytes(b"\x00" * size)
    a = model_revision("ft_a", str(tmp_path))
    b = model_revision("ft_b", str(tmp_path))
    assert a != b and a.startswith("ft_a@w") and b.startswith("ft_b@w")


def test_an_immutable_snapshot_id_wins(tmp_path: Path):
    from evaluation.agentic.versioning import model_revision

    snap = tmp_path / "models--Qwen--Q" / "snapshots" / "0123456789abcdef0123456789abcdef01234567"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    (snap / "model.safetensors").write_bytes(b"x" * 16)
    assert model_revision("qwen", str(snap)) == "qwen@hf:0123456789ab"


def test_the_model_loader_is_in_the_implementation_digest():
    from evaluation.agentic.versioning import implementation_files

    paths = {str(p).replace("\\", "/") for p in implementation_files()}
    assert any("models/vlms/" in p for p in paths), "the loader is outside the evaluator version"


def test_an_actor_check_calibrates_under_the_same_identity(tmp_path: Path):
    """§5a.2: the ceiling is measured over the frozen actor, or the check is unmeasurable here.

    Calibrating the anchor over "the largest focal track" while scoring the candidate over the
    frozen actor anchors a scale built from two different objects — which is how 8714's
    `end_pose_agreement` ceiling came out at 0.32 in the first place.
    """
    from evaluation.agentic.schema import CAL_UNMEASURABLE, Check

    sc, seg = _scene_with_actor(tmp_path)
    ctrl, _, _ = make_controller(tmp_path, values=CAL_VALUES)
    check = Check(id="cal_end_pose", phenomenon="p_end", construct="reference_fidelity", axis="E",
                  metric="end_pose_agreement", level="semantic", alignment_policy="set",
                  temporal_support="whole_clip", scope="set", requires_actor=True)

    # with a resolvable actor the anchor context is built and pinned on BOTH sides
    ctrl._phase_a_actor = ctrl.resolve_actor(seg, __import__(
        "evaluation.agentic.schema", fromlist=["EvaluationAgenda"]).EvaluationAgenda(segment=seg.stem))
    base = ctrl._anchor_base(seg, Path(seg.calibration_dirs["ceiling"]), check)
    assert base is not None
    assert base.params["actor_track_orig"] == ctrl._phase_a_actor.track_id
    assert base.params["actor_track_gen"]

    # with an unresolved actor the check is unmeasurable on this segment, never calibrated
    ctrl._phase_a_actor = ident.ActorSpec(status=ident.ACTOR_AMBIGUOUS)
    assert ctrl._anchor_base(seg, Path(seg.calibration_dirs["ceiling"]), check) is None
    rec, _ = ctrl.calibrate_check(seg, check)
    assert rec.status == CAL_UNMEASURABLE and rec.reason.startswith("identity_unresolved")
