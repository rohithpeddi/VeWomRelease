"""
Regression tests for the r4.0 reliability layer (setup/AGENTIC_EVALUATION.md §5a).

Each test asserts an acceptance criterion the design section states, on synthetic caches, without
a GPU:

§5a.1 timelines     the authoritative length is MEASURED, the three frame statuses are
                    distinguishable, and the alignment is clipped to the real clip
§5a.2 identity      the actor survives re-encoding, resizing and a sampling change; an ambiguous
                    pick says so instead of choosing
§5a.3 bank          the mismatch partner does not move when the candidate pool does
§5a.4 outcome       predicates are derived, checked, and report matched / failed / unknown apart
§5a.5 corroboration a scene-wide cut is explained away; a witnessed exit is confirmed
§5a.6 sources       correlated checks reading one cache cannot out-vote two independent ones, and
                    dissent alone no longer promotes a fallback
§5a.8 versioning    the evaluator version covers the implementation and the checkpoint
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evaluation.agentic import identity as ident
from evaluation.agentic import outcome as outc
from evaluation.agentic.calibration_bank import CalibrationBank, cluster_of, pool_invariant
from evaluation.agentic.inquiry import eligible_promotions, measurement_problem
from evaluation.agentic.schema import ST_OBSERVED, ST_UNRESOLVED, CalibrationRecord, Check, CheckResult
from evaluation.agentic.semantic import RULES_V2, RULES_V3, semantic_verdict, source_of
from evaluation.agentic.versioning import component_versions, implementation_sha256, model_revision
from evaluation.scoring import artefact_corroboration as corr
from evaluation.scoring import timeline as tlm
from evaluation.tests.agentic_fixtures import detector_and_tracker, moving_box, static_box


# ==========================================================================
# §5a.1 timelines
# ==========================================================================


def _video(dir_: Path, n_frames: int, claimed: int, tracks=None) -> Path:
    """A cache directory whose caches describe ``n_frames`` while claiming ``claimed``."""
    tracks = tracks or {"man_1": ("man", moving_box(10, 10, 40, 3, range(n_frames)))}
    detector_and_tracker(dir_, n_frames, tracks)
    # the writer's claim (metadata.total_frames) is what over-reports, exactly as in the datasets
    payload = json.loads((dir_ / "object_detector.json").read_text())
    payload["data"]["num_frames"] = claimed
    (dir_ / "object_detector.json").write_text(json.dumps(payload))
    return dir_


def test_timeline_prefers_a_measured_length(tmp_path: Path):
    d = _video(tmp_path / "seg", n_frames=74, claimed=115)
    meta = {"fps": 24.0, "total_frames": 115, "pnr_frame_relative": 40}

    from_caches = tlm.build_timeline(d, seg_meta=meta)
    assert from_caches.claimed_frames == 115                 # the claim is kept, not used
    assert from_caches.n_frames == 74 and from_caches.source == tlm.SOURCE_CACHE
    assert from_caches.truncated and any("115" in w for w in from_caches.warnings)

    decoded = tlm.build_timeline(d, seg_meta=meta, decoded=70)
    assert decoded.n_frames == 70 and decoded.source == tlm.SOURCE_DECODED

    # no caches at all: the metadata survives, but the timeline is NOT trusted and says why
    bare = tlm.build_timeline(tmp_path / "empty", seg_meta=meta)
    assert bare.n_frames == 115 and bare.source == tlm.SOURCE_CLAIMED and not bare.trusted


def test_timeline_future_is_the_real_future(tmp_path: Path):
    d = _video(tmp_path / "seg", n_frames=74, claimed=115)
    tl = tlm.build_timeline(d, seg_meta={"fps": 24.0, "total_frames": 115, "pnr_frame_relative": 60})
    # the claim says 55 frames of future (2.3 s); the real clip has 14 (0.58 s) — the OOPS 6369 case
    assert tl.future_frames == 14
    assert tl.future_s == pytest.approx(14 / 24.0, abs=1e-3)
    assert tl.future_s < 1.0                                  # excluded by timeline.min_future_s


def test_frame_status_distinguishes_the_three_cases(tmp_path: Path):
    d = _video(tmp_path / "seg", n_frames=40, claimed=40)
    tl = tlm.build_timeline(d, seg_meta={"fps": 24.0, "total_frames": 40})
    assert tl.frame_status("object_tracker", 10) == tlm.STATUS_PROCESSED
    assert tl.frame_status("object_tracker", 99) == tlm.STATUS_PAST_END
    # a tool that never ran is not evidence of absence
    assert tl.frame_status("contact_detector", 10) == tlm.STATUS_NOT_PROCESSED


def test_clip_alignment_shortens_the_scored_window(tmp_path: Path):
    from evaluation.scoring.alignment import build_alignment

    orig = tlm.build_timeline(_video(tmp_path / "o", 74, 115), seg_meta={"fps": 24.0, "total_frames": 115})
    gen = tlm.build_timeline(_video(tmp_path / "g", 60, 60), seg_meta={"fps": 16.0})
    align = build_alignment({"fps": 24.0, "pnr_frame_relative": 40, "total_frames": 115}, 115, 60, 16.0, {})
    assert align.orig_num_frames == 115
    record = tlm.clip_alignment(align, orig, gen)
    assert align.orig_num_frames == 74 and record["changed"]
    assert record["before"]["orig_num_frames"] == 115


def test_validate_pair_reports_an_unverified_length(tmp_path: Path):
    orig = tlm.build_timeline(None, seg_meta={"fps": 24.0, "total_frames": 115}, video_id="o")
    gen = tlm.build_timeline(_video(tmp_path / "g", 60, 60), seg_meta={"fps": 16.0})
    issues = tlm.validate_pair(orig, gen)
    assert any("unverified metadata" in i for i in issues)


# ==========================================================================
# §5a.2 focal-actor identity
# ==========================================================================


def _crowd(n_frames: int = 40, scale: float = 1.0, step: int = 1) -> Dict[str, Any]:
    """A bystander that is LARGER but static, and a smaller actor that moves."""
    frames = list(range(0, n_frames, step))

    def _s(box_fn):
        return {f: [v * scale for v in b] for f, b in box_fn.items()}

    tracks = {
        "man_18": ("man", _s(static_box(400, 40, 120, frames))),      # big, near the camera, still
        "man_22": ("man", _s(moving_box(20, 60, 70, 6, frames))),     # the actor
        "ball_1": ("ball", _s(moving_box(30, 200, 20, 5, frames))),
    }
    out_tracks = {}
    for key, (label, boxes) in tracks.items():
        traj = [{"frame": f, "bbox": list(b), "visible": True} for f, b in sorted(boxes.items())]
        out_tracks[key] = {"label": label, "trajectory": traj}
    return {"num_frames": n_frames, "tracks": out_tracks}


def test_actor_is_the_moving_focal_track_not_the_biggest():
    spec = ident.select_actor(_crowd(), (0, 40), ["person"], segment="oops_8714_seg0",
                              meta={"width": 640, "height": 360})
    assert spec.status == ident.ACTOR_RESOLVED
    assert spec.track_id == "man_22"                # the 8714 failure was picking the bystander
    assert spec.cues.cls == "person" and spec.margin > 0


def test_actor_survives_reencoding_resizing_and_resampling():
    """The acceptance criterion of §5a.2."""
    spec = ident.select_actor(_crowd(), (0, 40), ["person"], meta={"width": 640, "height": 360})

    reencoded = _crowd()                            # same content, different track ids
    reencoded["tracks"] = {f"{k}_r": v for k, v in reencoded["tracks"].items()}
    m1 = ident.match_actor(spec, reencoded, (0, 40), meta={"width": 640, "height": 360})
    assert m1.matched and m1.track_id == "man_22_r"

    resized = _crowd(scale=2.0)                     # 1280x720 instead of 640x360
    m2 = ident.match_actor(spec, resized, (0, 40), meta={"width": 1280, "height": 720})
    assert m2.matched and m2.track_id == "man_22"

    sampled = _crowd(step=2)                        # every other frame
    m3 = ident.match_actor(spec, sampled, (0, 40), meta={"width": 640, "height": 360})
    assert m3.matched and m3.track_id == "man_22"


def test_two_equally_actor_like_tracks_are_ambiguous_not_a_coin_flip():
    twins = {"num_frames": 30, "tracks": {}}
    for i, x in enumerate((20, 300)):
        boxes = moving_box(x, 60, 70, 5, range(30))
        twins["tracks"][f"man_{i}"] = {"label": "man",
                                       "trajectory": [{"frame": f, "bbox": list(b), "visible": True}
                                                      for f, b in sorted(boxes.items())]}
    spec = ident.select_actor(twins, (0, 30), ["person"], meta={"width": 640, "height": 360})
    assert spec.status == ident.ACTOR_AMBIGUOUS and "margin" in spec.reason
    # and an ambiguous spec never produces a match
    assert ident.match_actor(spec, twins, (0, 30)).status == ident.MATCH_ABSENT


def test_a_missing_class_is_absent_not_the_nearest_object():
    spec = ident.select_actor(_crowd(), (0, 40), ["person"], meta={"width": 640, "height": 360})
    no_people = {"num_frames": 40, "tracks": {
        "truck_1": {"label": "truck", "trajectory": [{"frame": f, "bbox": [0, 0, 100, 100], "visible": True}
                                                     for f in range(40)]}}}
    m = ident.match_actor(spec, no_people, (0, 40))
    assert m.status == ident.MATCH_ABSENT and "person" in m.reason
    assert "person" in ident.required_labels(spec)   # what the vocabulary must contain


# ==========================================================================
# §5a.3 calibration bank
# ==========================================================================


def test_partner_does_not_depend_on_the_candidate_pool():
    bank = CalibrationBank(universe=[f"oops_{i}_seg0" for i in (1, 2, 3, 4, 5)])
    ok, answers = pool_invariant(bank, "oops_1_seg0",
                                 [["oops_1_seg0", "oops_2_seg0"],
                                  ["oops_1_seg0", "oops_5_seg0", "oops_3_seg0"],
                                  ["oops_1_seg0"]])
    assert ok and answers[0] and len(set(answers)) == 1
    assert cluster_of(answers[0]) != cluster_of("oops_1_seg0")


def test_bank_excludes_the_same_source_video_and_reports_a_gap():
    bank = CalibrationBank(universe=["oops_7_seg0", "oops_7_seg1"])
    res = bank.resolve("oops_7_seg0")
    assert not res.ok and "no other source video" in res.reason

    explicit = CalibrationBank(partners={"oops_7_seg0": "oops_7_seg1"})
    assert not explicit.resolve("oops_7_seg0").ok    # same source video: refused, not used

    empty = CalibrationBank()
    assert empty.resolve("oops_1_seg0").source == "missing"


def test_bank_partner_is_stable_under_reordering():
    a = CalibrationBank(universe=["a_seg0", "b_seg0", "c_seg0", "d_seg0"])
    b = CalibrationBank(universe=["d_seg0", "c_seg0", "b_seg0", "a_seg0"])
    assert a.resolve("a_seg0").partner == b.resolve("a_seg0").partner
    assert a.sha256() == b.sha256()


# ==========================================================================
# §5a.4 outcome predicates
# ==========================================================================


def _graphs(edges_per_frame: List[List[tuple]], start: int = 0) -> Dict[str, Any]:
    fg = {}
    for i, edges in enumerate(edges_per_frame):
        fg[str(start + i)] = {"edges": [{"source_label": s, "relation": r, "target_label": t}
                                        for s, r, t in edges]}
    return {"frame_graphs": fg}


def _contacts(pairs, start=5, end=12) -> Dict[str, Any]:
    return {"contact_events": [{"pair": list(p), "start_frame": start, "end_frame": end} for p in pairs]}


def _spec_for_a_fall() -> outc.OutcomeSpec:
    orig = outc.side_evidence(_graphs([[("man", "above", "sand")]] * 6 + [[("man", "on", "sand")]] * 6),
                              _contacts([("man", "sand")]), (0, 12), "person", posture="flat")
    actor = ident.ActorSpec(status=ident.ACTOR_RESOLVED, track_id="man_22",
                            cues=ident.ActorCues(cls="person"), labels=["person"])
    return outc.derive_spec(orig, actor, segment="oops_8714_seg0")


def test_outcome_spec_is_derived_from_the_originals_own_evidence():
    spec = _spec_for_a_fall()
    assert spec.usable and spec.actor == "person"
    resulting = {p.render() for p in spec.of_stage(outc.STAGE_RESULTING)}
    assert "person ends flat" in resulting
    assert any(p.kind == outc.KIND_CONTACT for p in spec.of_stage(outc.STAGE_INTERACTION))
    assert spec.sha256() == _spec_for_a_fall().sha256()          # deterministic


def test_a_landing_fails_the_predicate_that_similarity_cannot_see():
    """The 8714 case: same contacts, same relations, the opposite outcome."""
    spec = _spec_for_a_fall()
    landing = outc.side_evidence(_graphs([[("man", "above", "sand")]] * 6 + [[("man", "on", "sand")]] * 6),
                                 _contacts([("man", "sand")]), (0, 12), "person", posture="upright")
    rep = outc.evaluate(spec, landing, gen_video_id="wan27")
    postures = [r for r in rep.results if r.kind == outc.KIND_POSTURE]
    assert postures and postures[0].status == outc.FAILED
    assert "upright" in postures[0].reason and rep.resulting_failed
    # the contact predicate still matches: that is exactly why a contact metric cannot decide this
    assert any(r.kind == outc.KIND_CONTACT and r.status == outc.MATCHED for r in rep.results)


def test_missing_evidence_is_unknown_never_a_failure():
    spec = _spec_for_a_fall()
    blind = outc.side_evidence({}, {}, (0, 12), "person", actor_matched=False, posture="unknown")
    rep = outc.evaluate(spec, blind)
    assert rep.n_failed == 0 and rep.n_unknown == len(rep.results)
    assert rep.agreement is None                                  # nothing decided, nothing claimed


def test_planner_may_not_invent_a_relation():
    spec = _spec_for_a_fall()
    n = len(spec.predicates)
    outc.add_planner_predicates(spec, [
        {"stage": "resulting", "kind": "relation", "subject": "person", "relation": "teleported_to",
         "object": "sand"},                                        # outside the vocabulary
        {"stage": "resulting", "kind": "posture", "subject": "truck", "value": "flat"},   # not the actor
        {"stage": "resulting", "kind": "relation", "subject": "person", "relation": "next_to",
         "object": "cooler"},                                      # accepted
    ])
    assert len(spec.predicates) == n + 1
    assert sum(1 for w in spec.warnings if "vocabulary" in w or "frozen actor" in w) == 2


# ==========================================================================
# §5a.5 artefact corroboration
# ==========================================================================


def test_a_scene_wide_cut_explains_every_exit():
    spans = [(0, 20)] * 6                              # every track ends at frame 20
    w = corr.scene_witness(spans)
    c = corr.corroborate_exit(20, w, occluded=False)
    assert c.cls == corr.EXPLAINED and not corr.counted(c.cls, corr.STRICT_BOTH)


def test_an_exit_with_witnesses_is_confirmed():
    spans = [(0, 20)] + [(0, 60)] * 5                  # one track ends, the scene runs on
    w = corr.scene_witness(spans)
    c = corr.corroborate_exit(20, w, occluded=False)
    assert c.cls == corr.CONFIRMED and corr.counted(c.cls, corr.STRICT_CONFIRMED_ONLY)


def test_a_zoom_explains_a_size_jump_and_a_pan_explains_a_displacement():
    """Units: ``CameraTrack.scale`` is log LINEAR, the jump is log AREA — area goes as the square.

    The first draft compared the two directly, so a benign 2x zoom (log 2 of camera scale, log 4
    of object area) came out as a CONFIRMED deformation: a false positive on exactly the footage
    the compensation exists for.
    """
    zoom2x = math.log(2.0)
    cam = corr.CameraTrack(scale={5: zoom2x}, shift={5: 0.80}, source="test")
    assert corr.corroborate_shape(2 * zoom2x, 4, 5, cam).cls == corr.EXPLAINED    # the 2x zoom itself
    assert corr.corroborate_shape(zoom2x, 4, 5, cam).cls == corr.CONFIRMED        # half the expected area
    assert corr.corroborate_shape(-0.90, 4, 5, cam).cls == corr.CONFIRMED         # the wrong direction
    assert corr.corroborate_motion(0.70, 4, 5, cam).cls == corr.EXPLAINED
    assert corr.corroborate_motion(2.50, 4, 5, cam).cls == corr.CONFIRMED
    # with no camera evidence nothing is confirmed, and the report says so rather than asserting
    assert corr.corroborate_shape(2.0, 4, 5, corr.CameraTrack()).cls == corr.SUSPECTED


def test_sampling_aware_bounds_grow_with_the_stride():
    assert corr.sampling_scale(1) == 1.0
    assert corr.sampling_scale(4) == pytest.approx(2.0)
    assert corr.sampling_scale(4, {"art_sampling_aware": False}) == 1.0


def test_axis_m_reports_both_scores(tmp_path: Path):
    """A cache-edited floor stays detectable while its corroboration class is reported."""
    from evaluation.scoring import axis_m_artefacts as axm
    from evaluation.scoring.alignment import build_alignment
    from evaluation.scoring.context import VideoPairContext

    gen = tmp_path / "gen"
    # an interior ball that simply stops existing at frame 19, while four boxes run to the end
    tracks = {"ball_1": ("ball", moving_box(60, 100, 30, 4, range(0, 20)))}
    for i in range(4):
        tracks[f"box_{i}"] = ("box", static_box(100 + 40 * i, 200, 30, range(60)))
    detector_and_tracker(gen, 60, tracks)
    align = build_alignment({"fps": 16.0, "pnr_frame_relative": 0, "total_frames": 60}, 60, 60, 16.0, {})
    ctx = VideoPairContext(stem="s", orig_dir=gen, gen_dir=gen, align=align, params={})
    out = axm.compute(ctx)
    exits = out["unexplained_exit_rate"]
    assert exits["score"] is not None and exits["score_confirmed_only"] is not None
    assert exits["corroboration"][corr.CONFIRMED] >= 1           # the four boxes witness the frame
    assert out["unexplained_exit_rate"]["corroboration_policy"]["version"] == corr.CORROBORATION_VERSION


# ==========================================================================
# §5a.6 evidence sources and promotion
# ==========================================================================


def _check(cid: str, metric: str, axis: str = "E") -> Check:
    return Check(id=cid, phenomenon="semantic_correspondence", construct="reference_fidelity",
                 axis=axis, metric=metric, level="semantic", alignment_policy="set",
                 temporal_support="whole_clip", fixed=True)


def _observed(cid: str, score: float, **kw) -> CheckResult:
    return CheckResult(check_id=cid, status=ST_OBSERVED, anchored=score, value=score, **kw)


def _rec(cid: str) -> CalibrationRecord:
    return CalibrationRecord(check_id=cid, check_hash="h", status="discriminates", ceiling=1.0, floor_value=0.0,
                             floors={"floor_frozen": 0.0}, span=1.0)


def test_correlated_checks_do_not_outvote_independent_ones():
    """Three CLIP-derived checks are one measurement, not three (§5a.6)."""
    checks = [_check("c1", "clip_trajectory_dtw", "B"), _check("c2", "end_state_clip_similarity", "B"),
              _check("c3", "clip_trajectory_similarity", "B"), _check("c4", "event_onset_f1", "E"),
              _check("c5", "relation_transition_f1", "E")]
    results = {"c1": _observed("c1", 0.95), "c2": _observed("c2", 0.95), "c3": _observed("c3", 0.95),
               "c4": _observed("c4", 0.05), "c5": _observed("c5", 0.05)}
    records = {c.id: _rec(c.id) for c in checks}

    # v2 counts checks: three CLIP checks reading one cache outvote two independent ones
    v2 = semantic_verdict(checks, results, {"rules_version": RULES_V2}, records=records)
    assert v2.verdict == "same_event" and v2.n_same == 3

    # v3 counts sources: contact and relation are two measurements, CLIP is one
    v3 = semantic_verdict(checks, results, {"rules_version": RULES_V3}, records=records)
    assert v3.source_votes == {"clip": "same", "contact": "different", "relation": "different"}
    assert v3.n_sources_observed == 3 and v3.verdict == "different_outcome"


def test_source_grouping_is_by_evidence_not_by_axis():
    assert source_of(_check("x", "event_onset_f1", "E")) == "contact"
    assert source_of(_check("x", "relation_transition_f1", "E")) == "relation"
    assert source_of(_check("x", "end_state_clip_similarity", "B")) == "clip"
    assert source_of(_check("x", "vjepa2_global_distance", "K")) == "vjepa"
    assert source_of(_check("x", "some_new_metric", "D")) == "axis_d"


def test_one_independent_source_cannot_decide():
    checks = [_check("c1", "clip_trajectory_dtw", "B"), _check("c2", "end_state_clip_similarity", "B")]
    results = {"c1": _observed("c1", 0.95), "c2": _observed("c2", 0.95)}
    v = semantic_verdict(checks, results, {"rules_version": RULES_V3},
                         records={c.id: _rec(c.id) for c in checks})
    assert v.verdict == "undecidable" and "independent evidence source" in v.reason


def test_promotion_needs_a_demonstrated_measurement_problem():
    primary = _check("fixed_event_onset", "event_onset_f1")
    primary.min_samples = 4
    # a vocabulary gap IS a measurement problem
    broken = CheckResult(check_id=primary.id, status=ST_UNRESOLVED,
                         reason="label_vocabulary_mismatch: ['person'] absent from the generated side")
    assert measurement_problem(primary, broken, ["label_vocabulary_mismatch"]).startswith("unresolved:")
    # so is an unresolved identity, and so are too few samples
    ambiguous = _observed(primary.id, 0.5, samples=9)
    ambiguous.detail = {"actor_match": {"status": "ambiguous"}}
    assert "identity_unresolved" in measurement_problem(primary, ambiguous, [])
    thin = _observed(primary.id, 0.5, samples=1)
    assert "insufficient_samples" in measurement_problem(primary, thin, [])
    # merely disagreeing is NOT
    healthy = _observed(primary.id, 0.2, samples=40)
    assert measurement_problem(primary, healthy, []) == ""


def test_dissent_alone_no_longer_promotes_a_fallback():
    from evaluation.agentic.schema import EvaluationAgenda, FrozenAgenda

    primary = _check("fixed_event_onset", "event_onset_f1")
    primary.min_samples = 1
    fb = _check("fb_vjepa2_global", "vjepa2_global_distance", "K")
    fb.role, fb.fallback_for = "fallback", primary.id
    agenda = EvaluationAgenda(segment="s")
    agenda.checks = [primary, fb]
    frozen = FrozenAgenda(agenda=agenda, scored_check_ids=[primary.id, fb.id])
    results = {primary.id: _observed(primary.id, 0.1, samples=30), fb.id: _observed(fb.id, 0.9, samples=30)}

    assert eligible_promotions(frozen, results, [], None, dissent=False, cfg={}) == {}
    broken = {primary.id: CheckResult(check_id=primary.id, status=ST_UNRESOLVED,
                                      reason="label_vocabulary_mismatch: person absent"),
              fb.id: results[fb.id]}
    got = eligible_promotions(frozen, broken, ["label_vocabulary_mismatch"], None, dissent=False, cfg={})
    assert got[primary.id]["fallbacks"] == [fb.id]


# ==========================================================================
# §5a.8 versioning
# ==========================================================================


def test_version_covers_the_implementation_and_the_checkpoint(tmp_path: Path):
    from evaluation.agentic.controller import AgenticConfig
    from evaluation.agentic.manifests import load_manifests

    m = load_manifests()
    base = AgenticConfig(model_revision="qwen38_27b@abc123")
    cfg = base.effective_config()
    assert cfg["implementation"] == implementation_sha256() and cfg["implementation"] != "none"
    assert cfg["model_revision"] == "qwen38_27b@abc123"
    for name, version in component_versions().items():
        assert cfg[name] == version

    # a different checkpoint is a different evaluator, even with identical configuration
    other = AgenticConfig(model_revision="qwen38_27b@def456")
    assert base.evaluator_version(m) != other.evaluator_version(m)


def test_implementation_digest_changes_with_the_code(tmp_path: Path):
    root = tmp_path / "repo"
    (root / "evaluation" / "agentic").mkdir(parents=True)
    f = root / "evaluation" / "agentic" / "metric.py"
    f.write_text("VALUE = 1\n")
    before = implementation_sha256(str(root))
    f.write_text("VALUE = 2\n")                       # the number changes; the config does not
    implementation_sha256.cache_clear()
    assert implementation_sha256(str(root)) != before


def test_model_revision_is_explicit_when_the_checkpoint_is_absent():
    assert model_revision("definitely_not_a_model", str(_REPO)).endswith("@unknown")
