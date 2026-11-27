"""Review 11 (2026-09-18, second GPU pilot): what the corrected evaluator still got wrong.

1. ``event_onset_f1`` was a SET F1 over pair labels: a hover that brushes every object earned 0.93 on
   OOPS 8714 because it names the right pairs at the wrong moments. Onsets are now matched in time
   (generated time divided by the estimated tempo, within ``contact_onset_tolerance_s``).
2. Tempo "event anchors" zipped the i-th raw contact entry of a pair with the i-th on the other side;
   once the frame keys were repaired those flickering entries fell inside the window and dragged the
   warp to 2.4x on OOPS 6369. Anchors now come from merged spans and only from pairs with exactly one
   onset on each side.
3. ``semantic_rules_v1`` applied one pair of thresholds to every check although a check's OTHER floor
   can sit anywhere between 0 and 1 in anchored units; 14/14 cells read undecidable. v2 derives each
   check's thresholds from its own floors and lets a check without headroom abstain.
4. Step 1 discovers a generated video's vocabulary on that video alone, so wan2.7's caches never
   contained a person and every person comparison was "missing". Step 2 can now union the paired
   original's discovered objects into the prompts (``--discovery-union-root``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.agentic.context import build_check_context
from evaluation.agentic.executor import execute_check
from evaluation.agentic.manifests import load_manifests
from evaluation.agentic.schema import (
    CAL_DISCRIMINATES, CAL_UNMEASURABLE, LEVEL_SEMANTIC, RF, SEM_DIFFERENT_OUTCOME, SEM_SAME_EVENT,
    SEM_UNDECIDABLE, ST_OBSERVED, CalibrationRecord, Check, CheckResult, Window,
)
from evaluation.agentic.semantic import SEMANTIC_RULES_VERSION, check_thresholds, semantic_verdict
from evaluation.agentic.status_rules import apply_status
from evaluation.agentic.tempo import estimate_tempo, event_anchors
from evaluation.scoring.context import build_context
from evaluation.tests.agentic_fixtures import Scene
from evaluation.tests.test_agentic_semantic import (
    ORIG_EDGES, ORIG_EVENTS, _clip, _contacts, _graphs, _map_edges, _map_events, semantic_scene, tracks_at_tempo,
)


@pytest.fixture(scope="module")
def manifests():
    return load_manifests()


def _scene(tmp_path: Path):
    sc = Scene(tmp_path / "cache")
    orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False,
                    extra={"contact_detector": _contacts(sc.n_orig, ORIG_EVENTS),
                           "scene_graph_builder": _graphs(sc.n_orig, ORIG_EDGES)})
    _clip(orig, sc.n_orig, lambda f: (f - sc.pnr) / sc.fps)
    return sc, orig


def _gen(sc: Scene, name: str, events, ratio: float = 1.0) -> Path:
    d = sc.video(name, tracks_at_tempo(sc, ratio),
                 extra={"contact_detector": _contacts(sc.n_gen, events),
                        "scene_graph_builder": _graphs(sc.n_gen, _map_edges(sc, ratio))})
    _clip(d, sc.n_gen, lambda f: (f - sc.gen_start) / (sc.fps * ratio))
    return d


def _onset(sc, orig, gen_dir, manifests, estimated_tempo=None, params=None):
    base = build_context("oops_1234_seg0", orig, gen_dir, sc.seg_meta, sc.fps)
    base.align.estimated_tempo = estimated_tempo
    check = Check(id="c", phenomenon="p", construct=RF, metric="event_onset_f1", axis="E", scope="set",
                  window=Window(start_s=None, full=True), temporal_support="whole_clip", tools=["contact_detector"],
                  min_samples=1, level=LEVEL_SEMANTIC, alignment_policy="set", params=dict(params or {}))
    rec = CalibrationRecord(check_id="c", check_hash=check.hash, status=CAL_DISCRIMINATES, ceiling=1.0, floor_value=0.0,
                            selected_floor="floor_mismatch", span=1.0)
    return apply_status(check, execute_check(build_check_context(base, check), check, rec, manifests))


# ---------------------------------------------------------------------------
# 1. onsets are matched in time
# ---------------------------------------------------------------------------


class TestOnsetTiming:
    def test_same_pairs_at_the_wrong_moment_earn_nothing(self, tmp_path, manifests):
        sc, orig = _scene(tmp_path)
        on_time = _gen(sc, "on_time", _map_events(sc, 1.0))
        # every original pair begins touching, but 1.0 s late: the label set is identical, the event is not
        late = _gen(sc, "late", [(p, s + 30, e + 30) for p, s, e in _map_events(sc, 1.0)])
        a = _onset(sc, orig, on_time, manifests)
        b = _onset(sc, orig, late, manifests)
        assert a.status == ST_OBSERVED and a.value == pytest.approx(1.0), (a.reason, a.detail)
        assert b.status == ST_OBSERVED and b.value == pytest.approx(0.0), (b.reason, b.detail)
        assert set(b.detail["gen_onsets"]) == set(a.detail["gen_onsets"])          # same labels ...
        assert b.detail["mistimed_pairs"] and not b.detail["matched_pairs"]          # ... wrong times

    def test_a_slower_generation_matches_only_under_its_estimated_tempo(self, tmp_path, manifests):
        sc, orig = _scene(tmp_path)
        slow = _gen(sc, "slow", _map_events(sc, 2.0), ratio=2.0)          # onsets at 1.2 s and 2.0 s instead of 0.6 / 1.0
        blind = _onset(sc, orig, slow, manifests)
        scaled = _onset(sc, orig, slow, manifests, estimated_tempo=2.0)
        assert blind.value == pytest.approx(0.0), blind.detail["mistimed_pairs"]
        assert scaled.value == pytest.approx(1.0), scaled.detail
        assert scaled.detail["tempo_ratio"] == pytest.approx(2.0)

    def test_precision_still_pays_for_invented_pairs(self, tmp_path, manifests):
        sc, orig = _scene(tmp_path)
        busy = _gen(sc, "busy", _map_events(sc, 1.0) + [(["person_3", "chair_9"], 50, 70)])
        r = _onset(sc, orig, busy, manifests)
        assert 0.0 < r.value < 1.0 and r.detail["extra_pairs"] == ["chair__person"]
        assert r.detail["precision"] < 1.0 and r.detail["recall"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 2. tempo anchors come from unambiguous onsets only
# ---------------------------------------------------------------------------


class TestTempoAnchors:
    def test_a_flickering_pair_contributes_no_anchor(self, tmp_path):
        sc, seg, cands = semantic_scene(tmp_path)
        # the same slow generation, but the person/ground contact flickers on and off
        gs = sc.gen_start
        # three separate spans, further apart than the merge gap (0.2 s): three onsets, not one
        flicker = [(["person_3", "ground_0"], gs + 36 + 14 * k, gs + 39 + 14 * k) for k in range(3)]
        events = [ev for ev in _map_events(sc, 2.0) if ev[0][0] != "person_3"] + flicker
        d = sc.video("flicker", tracks_at_tempo(sc, 2.0),
                     extra={"contact_detector": _contacts(sc.n_gen, events),
                            "scene_graph_builder": _graphs(sc.n_gen, _map_edges(sc, 2.0))})
        _clip(d, sc.n_gen, lambda f: (f - sc.gen_start) / (sc.fps * 2.0))
        base = build_context(seg.stem, seg.orig_dir, d, sc.seg_meta, sc.fps)
        anchors = event_anchors(base)
        assert anchors == [(pytest.approx(1.0), pytest.approx(2.0))]          # only the skateboard/railing onset

    def test_flicker_no_longer_drags_the_tempo(self, tmp_path, manifests):
        sc, seg, cands = semantic_scene(tmp_path)
        gs = sc.gen_start
        # a same-tempo generation whose person/ground contact is reported on every frame from the
        # start: under the old rule its first entry was zipped with the original's real 0.6 s onset
        events = [ev for ev in _map_events(sc, 1.0) if ev[0][0] != "person_3"]
        events += [(["person_3", "ground_0"], gs + k, gs + k) for k in range(0, 80, 2)]
        d = sc.video("dragged", tracks_at_tempo(sc, 1.0),
                     extra={"contact_detector": _contacts(sc.n_gen, events),
                            "scene_graph_builder": _graphs(sc.n_gen, _map_edges(sc, 1.0))})
        _clip(d, sc.n_gen, lambda f: (f - sc.gen_start) / sc.fps)
        est = estimate_tempo(build_context(seg.stem, seg.orig_dir, d, sc.seg_meta, sc.fps), manifests.tempo_cfg())
        assert est.ratio == pytest.approx(1.0, abs=0.1), est
        assert len(est.anchors) <= 1

    def test_carried_over_contacts_are_not_anchors(self, tmp_path):
        sc, seg, cands = semantic_scene(tmp_path)
        base = build_context(seg.stem, seg.orig_dir, seg.calibration_dirs["floor_frozen"], sc.seg_meta, sc.fps)
        assert event_anchors(base) == []


# ---------------------------------------------------------------------------
# 3. semantic_rules_v2: thresholds from each check's own floors
# ---------------------------------------------------------------------------


def _rec(ceiling, floors, selected):
    return CalibrationRecord(check_id="c", check_hash="h", status=CAL_DISCRIMINATES, ceiling=ceiling, floors=dict(floors),
                             floor_value=floors[selected], selected_floor=selected, span=ceiling - floors[selected])


class TestSemanticRulesV2:
    # v2 is pinned here: r4.0 made `semantic_rules_v3` the default (§5a.6), and v2's per-check
    # thresholds — the part this class tests — are unchanged and still used by v3.
    cfg = {"rules_version": "semantic_rules_v2", "tau_same": 0.6, "tau_diff": 0.3, "min_agree": 0.6,
           "min_s_checks": 2, "floor_margin": 0.05, "same_fraction": 0.5, "min_same_band": 0.2}

    def test_version_bumped(self):
        from evaluation.agentic.semantic import RULES_V2, RULES_V3
        assert SEMANTIC_RULES_VERSION == RULES_V3        # r4.0 default
        assert RULES_V2 == "semantic_rules_v2"           # still selectable, and tested here

    def test_thresholds_follow_the_higher_floor(self):
        # clip_trajectory_dtw on OOPS 6369: frozen 0.14 (selected), mismatch 0.49, ceiling 0.99
        ts, td, src = check_thresholds(_rec(0.99, {"floor_frozen": 0.14, "floor_mismatch": 0.49}, "floor_frozen"), self.cfg)
        a_hi = (0.49 - 0.14) / (0.99 - 0.14)
        assert src == "floors" and td == pytest.approx(a_hi + 0.05) and ts == pytest.approx(a_hi + (1 - a_hi) * 0.5)
        # event_onset_f1 on OOPS 8714: mismatch 0 (selected), frozen 0.44, ceiling 0.77
        ts2, td2, _ = check_thresholds(_rec(0.77, {"floor_frozen": 0.44, "floor_mismatch": 0.0}, "floor_mismatch"), self.cfg)
        assert td2 == pytest.approx(0.44 / 0.77 + 0.05) and ts2 > td2

    def test_no_record_or_collapsed_record_keeps_the_global_placeholders(self):
        assert check_thresholds(None, self.cfg) == (0.6, 0.3, "global")
        bad = CalibrationRecord(check_id="c", check_hash="h", status=CAL_UNMEASURABLE, ceiling=1.0, floor_value=0.0)
        assert check_thresholds(bad, self.cfg) == (0.6, 0.3, "global")

    def test_a_floor_on_the_ceiling_means_the_check_cannot_vote(self):
        # end_state_relation_f1 on OOPS 6369: the frozen frame keeps the end state (0.86 anchored)
        ts, td, src = check_thresholds(_rec(1.0, {"floor_frozen": 0.86, "floor_mismatch": 0.0}, "floor_mismatch"), self.cfg)
        assert src == "no_headroom"

    def test_verdict_uses_per_check_thresholds_and_skips_abstainers(self):
        cs = [Check(id=f"s{i}", phenomenon="sc", construct=RF, metric="event_set_recall", axis="E",
                    level=LEVEL_SEMANTIC, alignment_policy="set") for i in range(3)]
        res = {c.id: CheckResult(check_id=c.id, check_hash=c.hash, value=s, anchored=s, status=ST_OBSERVED)
               for c, s in zip(cs, (0.55, 0.55, 0.1))}
        recs = {"s0": _rec(1.0, {"floor_frozen": 0.0, "floor_mismatch": 0.0}, "floor_mismatch"),   # same beyond 0.5
                "s1": _rec(1.0, {"floor_frozen": 0.0, "floor_mismatch": 0.0}, "floor_mismatch"),
                "s2": _rec(1.0, {"floor_frozen": 0.9, "floor_mismatch": 0.0}, "floor_mismatch")}   # no headroom
        v = semantic_verdict(cs, res, self.cfg, records=recs)
        assert v.verdict == SEM_SAME_EVENT and v.n_observed == 2 and v.n_same == 2, v
        assert v.check_thresholds["s2"]["source"] == "no_headroom" and v.scores["s2"] == pytest.approx(0.1)
        # the same scores under v1's global thresholds were "undecidable": 0.55 is below tau_same 0.6
        assert semantic_verdict(cs, res, self.cfg).verdict == SEM_UNDECIDABLE

    def test_the_mismatch_floor_reads_different_under_its_own_thresholds(self):
        # a CLIP check whose mismatch floor sits at 0.41 anchored: under v1 that floor never voted "different"
        cs = [Check(id=f"s{i}", phenomenon="sc", construct=RF, metric="clip_trajectory_dtw", axis="B",
                    level=LEVEL_SEMANTIC, alignment_policy="dtw") for i in range(2)]
        rec = _rec(0.99, {"floor_frozen": 0.14, "floor_mismatch": 0.49}, "floor_frozen")
        a_mismatch = (0.49 - 0.14) / (0.99 - 0.14)
        res = {c.id: CheckResult(check_id=c.id, check_hash=c.hash, value=a_mismatch, anchored=a_mismatch, status=ST_OBSERVED)
               for c in cs}
        assert semantic_verdict(cs, res, self.cfg).verdict == SEM_UNDECIDABLE
        assert semantic_verdict(cs, res, self.cfg, records={c.id: rec for c in cs}).verdict == SEM_DIFFERENT_OUTCOME

    def test_gate_still_calibrates_on_the_calibration_videos(self, tmp_path):
        from evaluation.tests.test_agentic_semantic import real_controller
        sc, seg, cands = semantic_scene(tmp_path)
        ctrl, _, _ = real_controller(tmp_path)
        frozen = ctrl.build_agenda(seg)
        assert not frozen.failed
        gate = frozen.capabilities["semantic_gate"]
        assert gate["calibrated"], gate
        assert gate["rules_version"] == SEMANTIC_RULES_VERSION
        assert all(t["source"] in ("floors", "no_headroom", "global") for t in gate["ceiling"]["check_thresholds"].values())


# ---------------------------------------------------------------------------
# 4. step 2 unions the paired original's discovered vocabulary
# ---------------------------------------------------------------------------


class TestDiscoveryUnion:
    def test_original_vocabulary_is_added_once_per_canonical_class(self, tmp_path, monkeypatch):
        from evaluation.tools.discovery_union import discovery_index as _discovery_index, union_paired_discovery as _union_paired_discovery
        root = tmp_path / "VideoWorldOODCache"
        orig = root / "oops" / "ood_oops_8714_seg0_0p000_3p993_2afaa0db_original"
        orig.mkdir(parents=True)
        (orig / "vlm_discovery.json").write_text(json.dumps({"data": {"objects": ["man", "truck", "cooler", "shoe"]}}))
        gen_video = tmp_path / "ood_oops_8714_seg0_0p000_2p647__ext4s_f7a0b53f.mp4"
        _discovery_index.cache_clear()
        monkeypatch.delenv("VEWOM_DISCOVERY_UNION_ROOT", raising=False)
        assert _union_paired_discovery(gen_video, ["people", "truck"]) == ["people", "truck"]     # off by default
        monkeypatch.setenv("VEWOM_DISCOVERY_UNION_ROOT", str(root))
        out = _union_paired_discovery(gen_video, ["people", "truck"])
        assert out == ["people", "truck", "cooler", "shoe"]        # "man" is already covered by "people"
        other = tmp_path / "ood_oops_9999_seg0_0p000_2p000__ext4s_abcdef01.mp4"
        assert _union_paired_discovery(other, ["object"]) == ["object"]                            # no pair: unchanged
        _discovery_index.cache_clear()

    def test_standing_vocabulary_is_added_to_every_video(self, tmp_path, monkeypatch):
        """The union can only carry over what the original's discovery named, and on four of the five
        pilot segments that was no person either -- `--always-prompts` covers the subject regardless."""
        from evaluation.tools.discovery_union import always_prompts, augment_prompts, discovery_index
        v = tmp_path / "ood_oops_6369_seg0_1p675_4p195__ext4s_7b7395f0.mp4"
        monkeypatch.delenv("VEWOM_ALWAYS_PROMPTS", raising=False)
        assert always_prompts(["barbell"], v) == ["barbell"]                       # off by default
        monkeypatch.setenv("VEWOM_ALWAYS_PROMPTS", "person, hand ,")               # blanks ignored
        assert always_prompts(["barbell"], v) == ["barbell", "person", "hand"]
        assert always_prompts(["man", "hand"], v) == ["man", "hand"]               # canonical: man covers person
        # both mechanisms compose, and neither duplicates a class the other added
        root = tmp_path / "cache"
        orig = root / "oops" / "ood_oops_6369_seg0_1p675_4p796_eb84fda2_original"
        orig.mkdir(parents=True)
        (orig / "vlm_discovery.json").write_text(json.dumps({"data": {"objects": ["barbell", "floor"]}}))
        discovery_index.cache_clear()
        monkeypatch.setenv("VEWOM_DISCOVERY_UNION_ROOT", str(root))
        assert augment_prompts(v, ["basketball"]) == ["basketball", "barbell", "floor", "person", "hand"]
        discovery_index.cache_clear()
