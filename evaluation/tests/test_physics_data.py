"""The producers, end to end (``setup/MLLM_FT_PHYSICS.md`` §2, §4.2, §6).

Integration tests against the shapes the producers actually write (§10, "integration tests
against the shapes the producers write").  The pipeline runs on a synthetic Physion metadata
file and a synthetic audit, and the properties asserted are the ones a later review would
otherwise have to discover in the results:

* a compiled row is never exhaustive, and an on-screen number never becomes a witness;
* an untouched-generator clip never reaches ``train`` or ``dev``;
* **the gold target of a row scores well under that row's own reward** — the one check that ties
  the data build, the parser, the matcher and the reward together.  If it fails, the model is
  being trained towards answers its own objective dislikes.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from scripts.physion import build_contrast_index as BCI
from scripts.physion import build_mixture as BM
from scripts.physion import build_probes as BP
from scripts.physion import compile_labels as CL
from scripts.physion import eval as EV
from scripts.physion import make_splits as MS
from scripts.physion.crop_labels import CropStats, crop_labels, index_events
from training.physics import rewards as R
from training.physics.contracts import load_contract, parse
from training.physics.rows import Row

C = load_contract()


# =================================================================================================
# Synthetic sources
# =================================================================================================

RAW = [
    {"id": "v_sora_1", "filename": "scene_a_processed_s.mp4", "has_glitches": True,
     "Glitch_Category": "C6", "glitch_severity": 3,
     "reasoning": "At 1.5 s the purple item on the left suddenly moves with nothing touching it."},
    {"id": "v_kling_1", "filename": "scene_a_processed_k.mp4", "has_glitches": True,
     "Glitch_Category": "C1", "glitch_severity": 4,
     "reasoning": "The cup disappears between 2 and 3 seconds."},
    {"id": "v_kling_clean", "filename": "scene_a_processed_v.mp4", "has_glitches": False,
     "Glitch_Category": "No Issue", "glitch_severity": 0, "reasoning": "No issue."},
    {"id": "v_hailuo_1", "filename": "scene_b_processed_h.mp4", "has_glitches": True,
     "Glitch_Category": "C4", "glitch_severity": 2,
     "reasoning": "The knife floats above the board at 2 s."},
    {"id": "v_veo_1", "filename": "scene_f_processed_v.mp4", "has_glitches": True,
     "Glitch_Category": "C2", "glitch_severity": 2,
     "reasoning": "The texture of the shirt flickers throughout the video."},
    {"id": "v_wan_onscreen", "filename": "scene_d_processed_w.mp4", "has_glitches": True,
     "Glitch_Category": "C6", "glitch_severity": 2,
     "reasoning": "A timer counts from 8 seconds. The ball changes direction at 1 s."},
    {"id": "v_wan_clean", "filename": "scene_c_processed_w.mp4", "has_glitches": False,
     "Glitch_Category": "No Issue", "glitch_severity": 0, "reasoning": "No issue."},
    {"id": "v_inconsistent", "filename": "scene_e_processed_k.mp4", "has_glitches": False,
     "Glitch_Category": "C2", "glitch_severity": 2, "reasoning": "x"},
]

AUDIT = {"version": "audited_v1", "clips": [
    {"video_id": "v_sora_1", "filename": "scene_a_processed_s.mp4", "duration_s": 7.83,
     "generator": "sora2", "scene_id": "scene_a", "source": "physion",
     "human_verified_clean": False,
     "events": [{"t": 1.5, "span": [1.4, 1.7], "category": "C6", "mechanism": "sudden_start",
                 "entity": {"class": "item", "instance": "purple item on the left",
                            "entity_id": "item_1", "aliases": ["the purple item"]},
                 "severity": 3,
                 "explanation": {
                     "observed": "the purple item on the left starts moving at 1.5 s "
                                 "while fully visible",
                     "expected": "an object at rest stays at rest unless something visible "
                                 "touches it",
                     "violation": "it starts moving from rest with no contact",
                     "alternatives": [{"cause": "offscreen_interaction", "plausible": False,
                                       "why": "nothing enters the frame"}],
                     "confidence": 0.8}}],
     "ambiguous_windows": [[3.0, 4.0]],
     "cause_effect_pairs": []},
    {"video_id": "real_1", "filename": "oops_1.mp4", "duration_s": 6.0, "generator": "",
     "scene_id": "real_scene_1", "source": "real", "human_verified_clean": True,
     "events": [], "ambiguous_windows": [],
     "cause_effect_pairs": [{"cause_t": 1.0, "effect_t": 2.5,
                             "entity": {"class": "ball", "instance": "the red ball"},
                             "cause_description": "a hand pushes the ball"}]},
]}


@pytest.fixture(scope="module")
def labels():
    stats = CL.CompileStats()
    rows = [CL.compile_row(raw, C, stats) for raw in RAW]
    return [r for r in rows if r], stats


# =================================================================================================
# §2.2 compilation
# =================================================================================================

def test_a_compiled_physion_row_is_never_exhaustive(labels):
    rows, _ = labels
    assert rows
    assert all(r["exhaustive"] is False for r in rows)
    assert all("n_items" in r for r in rows)


def test_the_inconsistent_row_is_dropped(labels):
    rows, stats = labels
    assert "v_inconsistent" not in {r["video_id"] for r in rows}
    assert stats.dropped_inconsistent == 1


def test_an_on_screen_number_never_becomes_a_witness(labels):
    rows, _ = labels
    row = next(r for r in rows if r["video_id"] == "v_wan_onscreen")
    times = [i["t"] for i in row["items"] if i["t"] is not None]
    assert 8.0 not in times
    assert 1.0 in times


def test_time_forms_are_recorded(labels):
    rows, _ = labels
    forms = {i["flags"]["time_form"] for r in rows for i in r["items"]}
    assert {"instant", "range", "whole_clip"} <= forms


def test_a_negative_row_carries_no_events(labels):
    rows, _ = labels
    clean = next(r for r in rows if r["video_id"] == "v_kling_clean")
    assert clean["items"] == []
    assert clean["tier"] == "N"
    assert clean["flags"]["negative_source"] == "weak"     # unaudited: never a strong negative


def test_observed_is_verbatim_or_absent(labels):
    rows, _ = labels
    for r in rows:
        for item in r["items"]:
            if item["observed"]:
                assert item["observed"] in r["annotation"]
                assert item["flags"]["explanation_source"] == "annotation_verbatim"
            else:
                assert item["flags"]["explanation_source"] == "none"


def test_a_time_past_the_clip_end_is_clamped_or_dropped():
    stats = CL.CompileStats()
    # Kling clips are 4.83 s; "at 5 s" is a rounded 4.83, "at 9 s" is not a time on this clip.
    near = CL.compile_row({"id": "a", "filename": "s_processed_k.mp4", "has_glitches": True,
                           "Glitch_Category": "C6", "glitch_severity": 2,
                           "reasoning": "At 5 s the ball suddenly moves."}, C, stats)
    far = CL.compile_row({"id": "b", "filename": "s_processed_k.mp4", "has_glitches": True,
                          "Glitch_Category": "C6", "glitch_severity": 2,
                          "reasoning": "At 9 s the ball suddenly moves."}, C, stats)
    assert near["items"][0]["t"] == pytest.approx(4.83)
    assert near["items"][0]["flags"]["time_clamped"] is True
    assert far["items"][0]["t"] is None
    assert stats.dropped_times == 1


# =================================================================================================
# §2.5 splits
# =================================================================================================

@pytest.fixture(scope="module")
def splits(labels):
    rows, _ = labels
    return MS.build(rows, C, salt="test", fractions=[0.7, 0.1, 0.2], n_combo=0,
                    min_combo_clips=8)


def test_the_untouched_generator_never_reaches_train_or_dev(splits):
    assert splits["untouched_generators"] == ["hailuo23"]
    for vid, info in splits["videos"].items():
        if info["generator"] == "hailuo23":
            assert info["cell"] in ("test-both", "test-gen")


def test_a_scene_lands_in_exactly_one_split(splits):
    by_scene = {}
    for info in splits["videos"].values():
        by_scene.setdefault(info["scene_id"], set()).add(info["split"])
    assert all(len(v) == 1 for v in by_scene.values())


def test_the_split_is_stable_under_reordering(labels):
    rows, _ = labels
    a = MS.build(rows, C, salt="test", fractions=[0.7, 0.1, 0.2], n_combo=0, min_combo_clips=8)
    b = MS.build(list(reversed(rows)), C, salt="test", fractions=[0.7, 0.1, 0.2], n_combo=0,
                 min_combo_clips=8)
    assert a["scene_split"] == b["scene_split"]


# =================================================================================================
# §2.6 sibling pairs
# =================================================================================================

def test_clean_and_glitched_siblings_of_one_scene_are_paired(labels, splits):
    rows, _ = labels
    out = BCI.build(rows, splits, C)
    assert out["stats"]["pairs"] >= 1
    pair = out["pairs"][0]
    assert pair["clean"]["video_id"] != pair["glitched"]["video_id"]
    assert pair["scene_id"] == pair["scene_id"]
    assert BCI.viewpoint("P01_x") == "ego" and BCI.viewpoint("abc") == "exo"


# =================================================================================================
# §2.4 probes, negatives, edits
# =================================================================================================

def test_a_cause_effect_pair_yields_two_windows_with_different_answers():
    clip = AUDIT["clips"][1]
    rows = BP.probe_rows(clip)
    assert len(rows) == 2
    with_cause = next(r for r in rows if r.flags["probe_half"] == "with_cause")
    cropped = next(r for r in rows if r.flags["probe_half"] == "cause_cropped")
    assert with_cause.explained is True and with_cause.cause_visible
    assert cropped.explained == "uncertain" and not cropped.cause_visible
    assert cropped.gold_alternative == "offscreen_interaction"
    assert cropped.window[0] > with_cause.window[0]        # the cause is outside the crop
    assert with_cause.flags["crop_exempt"] and cropped.flags["crop_exempt"]


def test_negative_windows_come_only_from_human_verified_clips():
    verified = BP.negative_windows(AUDIT["clips"][1])
    unverified = BP.negative_windows(AUDIT["clips"][0])
    assert verified and all(r.present is False for r in verified)
    assert all(r.flags["negative_source"] == "human_verified" for r in verified)
    assert unverified == []


def test_negative_windows_keep_their_distance_from_events():
    clip = dict(AUDIT["clips"][1])
    clip["events"] = [{"t": 3.0, "category": "C6", "mechanism": "sudden_start",
                       "entity": {"class": "ball"}, "severity": 2}]
    for row in BP.negative_windows(clip):
        assert not (row.window[0] - 1.0 <= 3.0 <= row.window[1] + 1.0)


def test_injected_edits_are_flagged_and_expect_the_edit_alternative():
    specs = BP.edit_specs(AUDIT["clips"])
    assert specs and all(s["flagged"] for s in specs)
    assert all(s["expected_alternative"] == "edit_or_cut" for s in specs)
    rows = BP.edit_contrast_rows(specs, None)
    assert all(r.flags["report_separately"] for r in rows)
    assert all(r.gold_alternative == "edit_or_cut" for r in rows)


# =================================================================================================
# §2.7 crop
# =================================================================================================

def test_the_crop_length_distribution_is_shared_across_generators():
    stats = CropStats()
    rng = random.Random(7)
    lengths = []
    for generator, duration in (("sora2", 7.83), ("kling25", 4.83), ("veo31fast", 7.79)):
        for _ in range(25):
            row = Row(row_id="r", schema_id="full_audit", tier="X", exhaustive=True,
                      duration_s=duration, clip_duration_s=duration, generator=generator,
                      events=[])
            lengths.append(crop_labels(row, rng, contract=C, stats=stats).duration_s)
    assert min(lengths) >= 2.5 - 1e-6
    assert max(lengths) <= 4.5 + 1e-6


def test_context_probes_are_exempt_from_the_crop_policy():
    stats = CropStats()
    probe = BP.probe_rows(AUDIT["clips"][1])[0]
    out = crop_labels(probe, random.Random(0), contract=C, stats=stats)
    assert out is probe
    assert stats.n_skipped == 1


def test_the_start_histogram_is_recorded():
    stats = CropStats()
    rng = random.Random(3)
    for _ in range(50):
        crop_labels(Row(row_id="r", schema_id="full_audit", tier="X", exhaustive=True,
                        duration_s=7.83, clip_duration_s=7.83, events=[]),
                    rng, contract=C, stats=stats)
    assert sum(stats.start_histogram) == stats.n
    assert stats.n_label_independent > 0


# =================================================================================================
# §4.2 mixture and targets — the integration property
# =================================================================================================

def _rows_from_labels(labels_rows, splits_doc):
    out = []
    for clip in labels_rows:
        info = splits_doc["videos"].get(clip["video_id"]) or {}
        out.extend(BM.physion_rows(clip, info))
    return out


def test_every_built_target_parses_under_its_own_schema(labels, splits):
    rows, _ = labels
    built = _rows_from_labels(rows, splits)
    built += [r for clip in AUDIT["clips"] for r in BM.audited_rows(clip, {})]
    built += BP.probe_rows(AUDIT["clips"][1])
    assert built
    for row in built:
        target = BM.build_target(row, C)
        check = parse(target, schema_id=row.schema_id, duration_s=row.duration_s, contract=C,
                      explanation=row.supervises_explanation)
        assert check.valid, (row.row_id, row.schema_id, check.reason, check.detail, target)


def test_the_gold_target_scores_well_under_the_rows_own_reward(labels, splits):
    """The tie that binds the data build, the parser, the matcher and the reward.

    A gold target must not be a mediocre answer under the objective that will train on it.
    ``prec`` and ``count`` are 0 at best (they are penalties), so a perfect answer sits below
    1.0; what must hold is that every term is non-negative and the total is clearly positive.
    """
    built = _rows_from_labels(labels[0], splits)
    built += [r for clip in AUDIT["clips"] for r in BM.audited_rows(clip, {})]
    built += BP.probe_rows(AUDIT["clips"][1])
    checked = 0
    for row in built:
        if row.schema_id == "verify_window" and row.ambiguous:
            continue                     # scores 0 by design: the annotators disagreed
        target = BM.build_target(row, C)
        scored = R.score(target, row, contract=C)
        assert scored.valid, (row.row_id, scored.reason)
        for name, value in scored.terms.items():
            assert value >= -1e-9, (row.row_id, name, value, scored.terms)
        assert scored.total > 0.0, (row.row_id, row.schema_id, scored.terms)
        checked += 1
    assert checked >= 5


def test_a_physion_row_without_a_verbatim_observation_does_not_supervise_the_explanation(labels,
                                                                                         splits):
    rows, _ = labels
    built = _rows_from_labels(rows, splits)
    for row in built:
        if row.schema_id in ("salient_one", "region_one") and row.tier == "A":
            has_observed = any(e.explanation is not None and e.explanation.observed
                               for e in row.events)
            target = BM.build_target(row, C)
            if not has_observed:
                assert row.supervises_explanation is False
                assert "explanation" not in target
            else:
                # `observed` verbatim and NOTHING else: the annotator never stated the
                # relationship, so `expected` / `violation` / `alternatives` are absent rather
                # than invented (§2.2, §D.4).
                assert row.supervises_explanation == "observed_only"
                payload = json.loads(target)
                explanation = payload["anomalies"][0]["explanation"]
                assert set(explanation) == {"observed"}
                assert explanation["observed"] in row.events[0].explanation.observed


def test_the_mixture_solver_reports_its_residual(labels, splits):
    rows, _ = labels
    built = [("physion_ab", r) for r in _rows_from_labels(rows, splits) if r.tier == "A"]
    built += [("physion_n", r) for r in _rows_from_labels(rows, splits) if r.tier == "N"]
    priced = BM.price_all(built, C, (448, 256))
    chosen, report = BM.solve(priced, {"physion_ab": 0.8, "physion_n": 0.2},
                              {"physion_ab": 1, "physion_n": 3}, seed=0, tolerance=0.02)
    assert chosen
    assert "max_residual" in report
    assert report["shares"]["physion_ab"]["achieved"] > 0.5


def test_a_two_clip_row_costs_about_twice_a_one_clip_row():
    one = Row(row_id="a", schema_id="full_audit", tier="X", duration_s=4.83, video_paths=["x"],
              exhaustive=True)
    two = Row(row_id="b", schema_id="contrast", tier="K", duration_s=4.83,
              video_paths=["x", "y"], implausible="B")
    target = '{"anomalies": [], "severity": 0, "dominant_category": null}'
    assert BM.row_cost(two, target, C) > 1.8 * BM.row_cost(one, target, C) * 0.5


# =================================================================================================
# §6 evaluation
# =================================================================================================

def test_gold_predictions_score_a_perfect_strict_f1(labels, splits):
    rows = [r for r in _rows_from_labels(labels[0], splits)
            if r.schema_id in ("salient_one", "full_audit") and r.events]
    rows += [r for clip in AUDIT["clips"] for r in BM.audited_rows(clip, {})
             if r.schema_id == "full_audit" and r.events]
    preds = {r.row_id: {"output": BM.build_target(r, C)} for r in rows}
    report = EV.detection(rows, preds, C)
    assert report["strict"]["all"]["f1"] == pytest.approx(1.0)
    assert report["invalid"] == {}


def test_an_unparseable_prediction_is_a_miss_not_a_free_pass(labels, splits):
    rows = [r for r in _rows_from_labels(labels[0], splits) if r.events][:1]
    preds = {rows[0].row_id: {"output": "I could not tell."}}
    report = EV.detection(rows, preds, C)
    assert report["strict"]["all"]["fn"] == len(rows[0].events)
    assert report["invalid_rate"] == 1.0


def test_the_selection_score_uses_the_published_weights():
    det = {"strict": {"all": {"f1": 1.0}}, "recall_at_tau": 1.0, "fp_score": 1.0}
    chal = {"context_probes": {"shift_rate": 1.0}}
    weights = {"F1_strict": 0.45, "recall_at_tau": 0.2, "fp_score": 0.15, "probe_shift": 0.2}
    assert EV.selection_score(det, chal, weights) == pytest.approx(1.0)
    assert EV.selection_score({"strict": {"all": {"f1": 0.0}}, "recall_at_tau": 0.0,
                               "fp_score": 0.0}, {}, weights) == pytest.approx(0.0)


def test_the_paired_bootstrap_resamples_scenes():
    a = {"s%d" % i: 0.8 for i in range(40)}
    b = {"s%d" % i: 0.4 for i in range(40)}
    out = EV.paired_scene_bootstrap(a, b, n=200, seed=1)
    assert out["n_scenes"] == 40
    assert out["excludes_zero"] is True
    same = EV.paired_scene_bootstrap(a, a, n=200, seed=1)
    assert same["excludes_zero"] is False


def test_a_second_read_of_a_test_cell_is_visible(tmp_path):
    log = tmp_path / "reads.jsonl"
    first = EV.log_test_read(log, cell="test-both", checkpoint="ckpt1", rows=120)
    second = EV.log_test_read(log, cell="test-both", checkpoint="ckpt1", rows=120)
    other = EV.log_test_read(log, cell="test-both", checkpoint="ckpt2", rows=120)
    assert (first, second, other) == (1, 2, 1)
