"""Tests for the repaired confidence machinery.

Pin the review's failure modes:
* one confident step + nine unavailable ones must NOT equal a fully-scored
  sequence (missing values are penalized, not excluded);
* a static repeated graph must not out-score genuine evolution by default
  (consistency is a low-weight regularizer; transition quality checks the
  declared deltas against the actual diffs);
* scene-graph sample agreement is symmetric (contradictory extra triples in
  samples lower the score even when the primary's triples all recur).
"""

import pytest

from anticipation.common import confidence as C


# ── aggregate_sequence_confidence ───────────────────────────────────────

class TestAggregateSequenceConfidence:
    def test_missing_steps_are_penalized_not_excluded(self):
        # 1 confident step + 9 unscored: old code averaged the survivors
        # (→ 0.99); the aggregation must divide by K.
        scores = [0.99] + [None] * 9
        seq, detail = C.aggregate_sequence_confidence(
            scores, [True] * 10, 10, signals_enabled=True)
        assert seq == pytest.approx(0.099, abs=1e-6)
        assert detail["signal_coverage"] == pytest.approx(0.1)

    def test_fully_scored_sequence_unpenalized(self):
        scores = [0.8] * 10
        seq, _ = C.aggregate_sequence_confidence(
            scores, [True] * 10, 10, signals_enabled=True)
        assert seq == pytest.approx(0.8)

    def test_invalid_steps_zero_the_mean(self):
        scores = [0.9, 0.0, 0.9, 0.0]
        seq, detail = C.aggregate_sequence_confidence(
            scores, [True, False, True, False], 4, signals_enabled=True)
        assert seq == pytest.approx(0.45)
        assert detail["content_coverage"] == pytest.approx(0.5)

    def test_consistency_is_low_weight(self):
        # Perfect consistency must not rescue a weakly-scored sequence:
        # 0.75*0.2 + 0.25*1.0 = 0.4 — far from 0.6 (the equal-mean result).
        seq, _ = C.aggregate_sequence_confidence(
            [0.2] * 5, [True] * 5, 5, consistency=1.0, signals_enabled=True)
        assert seq == pytest.approx(0.4)

    def test_frozen_rollout_no_longer_beats_correct_transition(self):
        # The reviewer's probe: equal per-step confidence 0.8.
        # Static graphs: persistence 1.0, transition 1.0, but STATIC →
        # consistency term halved → 0.75*0.8 + 0.25*0.5 = 0.725.
        static_seq, _ = C.aggregate_sequence_confidence(
            [0.8] * 3, [True] * 3, 3, consistency=1.0, transition=1.0,
            signals_enabled=True, static_sequence=True)
        # Correctly declared on→under transition: persistence 0.5 → churn
        # transform maps to 1.0; transition 1.0; not static → 0.85.
        change_seq, _ = C.aggregate_sequence_confidence(
            [0.8] * 3, [True] * 3, 3, consistency=0.5, transition=1.0,
            signals_enabled=True, static_sequence=False)
        assert change_seq == pytest.approx(0.85)
        assert static_seq == pytest.approx(0.725)
        assert change_seq > static_seq

    def test_excessive_churn_still_penalized(self):
        # Persistence far below tau (wild churn) is penalized: 0.1/0.5 = 0.2.
        seq, detail = C.aggregate_sequence_confidence(
            [0.8] * 3, [True] * 3, 3, consistency=0.1,
            signals_enabled=True)
        assert detail["consistency_effective"] == pytest.approx(0.2)
        assert seq == pytest.approx(0.75 * 0.8 + 0.25 * 0.2)

    def test_no_signals_falls_back_to_consistency_times_coverage(self):
        # Churn transform: persistence 0.8 >= tau 0.5 → effective 1.0.
        seq, _ = C.aggregate_sequence_confidence(
            [None] * 4, [True, True, False, False], 4,
            consistency=0.8, signals_enabled=False)
        assert seq == pytest.approx(1.0 * 0.5)

    def test_nothing_available_returns_none(self):
        seq, _ = C.aggregate_sequence_confidence(
            [None] * 3, [True] * 3, 3, signals_enabled=False)
        assert seq is None

    def test_zero_k(self):
        seq, detail = C.aggregate_sequence_confidence([], [], 0)
        assert seq is None
        assert detail["content_coverage"] == 0.0


# ── temporal consistency + transition quality ───────────────────────────

def _g(labels, edges=()):
    return {
        "nodes": [{"id": f"o{i}", "label": lbl} for i, lbl in enumerate(labels)],
        "edges": [{"subject": s, "predicate": p, "object": o}
                  for (s, p, o) in edges],
    }


class TestTemporalConsistency:
    def test_includes_edge_persistence(self):
        # Same nodes, completely churned edges → below 1.0 (node-only Jaccard
        # used to score this 1.0).
        a = _g(["cup", "table"], [("cup", "on", "table")])
        a["nodes"] = [{"id": "cup", "label": "cup"}, {"id": "table", "label": "table"}]
        b = _g(["cup", "table"], [("cup", "under", "table")])
        b["nodes"] = [{"id": "cup", "label": "cup"}, {"id": "table", "label": "table"}]
        score = C.temporal_consistency([a, b])
        assert score == pytest.approx(0.5)  # nodes 1.0, edges 0.0

    def test_short_sequence_returns_none(self):
        assert C.temporal_consistency([_g(["cup"])]) is None


class TestTransitionQuality:
    def test_static_with_no_declared_deltas_is_consistent(self):
        a = _g(["cup"], [("cup", "on", "table")])
        a["nodes"] = [{"id": "cup", "label": "cup"}]
        b = dict(a)
        b = {**a, "edge_deltas": []}
        assert C.transition_quality([a, b]) == pytest.approx(1.0)

    def test_undeclared_change_penalized(self):
        a = {"nodes": [{"id": "cup", "label": "cup"},
                       {"id": "table", "label": "table"}],
             "edges": [{"subject": "cup", "predicate": "on", "object": "table"}]}
        b = {"nodes": a["nodes"],
             "edges": [{"subject": "cup", "predicate": "under", "object": "table"}],
             "edge_deltas": []}  # changed the relation but declared nothing
        assert C.transition_quality([a, b]) == pytest.approx(0.0)

    def test_correctly_declared_change_scores_high(self):
        a = {"nodes": [{"id": "cup", "label": "cup"},
                       {"id": "table", "label": "table"}],
             "edges": [{"subject": "cup", "predicate": "on", "object": "table"}]}
        b = {"nodes": a["nodes"],
             "edges": [],
             "edge_deltas": [{"change": "removed", "subject": "cup",
                              "predicate": "on", "object": "table"}]}
        assert C.transition_quality([a, b]) == pytest.approx(1.0)

    def test_fake_deltas_on_static_graph_penalized(self):
        a = {"nodes": [{"id": "cup", "label": "cup"},
                       {"id": "table", "label": "table"}],
             "edges": [{"subject": "cup", "predicate": "on", "object": "table"}]}
        b = {**a,
             "edge_deltas": [{"change": "added", "subject": "cup",
                              "predicate": "inside", "object": "table"}]}
        assert C.transition_quality([a, b]) == pytest.approx(0.0)


# ── symmetric scene-graph sample agreement ──────────────────────────────

class TestChangedDeltaSemantics:
    def test_changed_matches_predicate_replacement_fully(self):
        # on → under declared as ONE `changed` entry: previously 0.667
        # (recall missed the removed old triple); pair-level matching → 1.0.
        nodes = [{"id": "cup", "label": "cup"}, {"id": "table", "label": "table"}]
        a = {"nodes": nodes,
             "edges": [{"subject": "cup", "predicate": "on", "object": "table"}]}
        b = {"nodes": nodes,
             "edges": [{"subject": "cup", "predicate": "under", "object": "table"}],
             "edge_deltas": [{"change": "changed", "subject": "cup",
                              "predicate": "under", "object": "table"}]}
        assert C.transition_quality([a, b]) == pytest.approx(1.0)

    def test_changed_equivalent_to_removed_plus_added(self):
        nodes = [{"id": "cup", "label": "cup"}, {"id": "table", "label": "table"}]
        a = {"nodes": nodes,
             "edges": [{"subject": "cup", "predicate": "on", "object": "table"}]}
        b_explicit = {"nodes": nodes,
                      "edges": [{"subject": "cup", "predicate": "under",
                                 "object": "table"}],
                      "edge_deltas": [
                          {"change": "removed", "subject": "cup",
                           "predicate": "on", "object": "table"},
                          {"change": "added", "subject": "cup",
                           "predicate": "under", "object": "table"}]}
        assert C.transition_quality([a, b_explicit]) == pytest.approx(1.0)

    def test_fake_changed_on_static_pair_penalized(self):
        nodes = [{"id": "cup", "label": "cup"}, {"id": "table", "label": "table"}]
        a = {"nodes": nodes,
             "edges": [{"subject": "cup", "predicate": "on", "object": "table"}]}
        b = {**a,
             "edge_deltas": [{"change": "changed", "subject": "cup",
                              "predicate": "inside", "object": "table"}]}
        assert C.transition_quality([a, b]) == pytest.approx(0.0)

    def test_removed_declared_as_added_gets_no_credit(self):
        # Direction matters: the edge actually DISAPPEARED but the model
        # declared "added" — previously scored 1.0 via the undirected union.
        nodes = [{"id": "cup", "label": "cup"}, {"id": "table", "label": "table"}]
        a = {"nodes": nodes,
             "edges": [{"subject": "cup", "predicate": "on", "object": "table"}]}
        b = {"nodes": nodes, "edges": [],
             "edge_deltas": [{"change": "added", "subject": "cup",
                              "predicate": "on", "object": "table"}]}
        assert C.transition_quality([a, b]) == pytest.approx(0.0)

    def test_changed_with_wrong_new_predicate_gets_no_credit(self):
        # on → under actually happened, but the model declared the new
        # predicate as "inside" — endpoint agreement alone is insufficient.
        nodes = [{"id": "cup", "label": "cup"}, {"id": "table", "label": "table"}]
        a = {"nodes": nodes,
             "edges": [{"subject": "cup", "predicate": "on", "object": "table"}]}
        b = {"nodes": nodes,
             "edges": [{"subject": "cup", "predicate": "under", "object": "table"}],
             "edge_deltas": [{"change": "changed", "subject": "cup",
                              "predicate": "inside", "object": "table"}]}
        assert C.transition_quality([a, b]) == pytest.approx(0.0)

    def test_one_changed_declaration_covers_only_one_removal(self):
        nodes = [{"id": "cup", "label": "cup"}, {"id": "table", "label": "table"}]
        a = {"nodes": nodes,
             "edges": [{"subject": "cup", "predicate": "on", "object": "table"},
                       {"subject": "cup", "predicate": "near", "object": "table"}]}
        b = {"nodes": nodes,
             "edges": [{"subject": "cup", "predicate": "under", "object": "table"}],
             "edge_deltas": [{"change": "changed", "subject": "cup",
                              "predicate": "under", "object": "table"}]}
        # Addition + one removal are covered: precision=1, recall=2/3.
        assert C.transition_quality([a, b]) == pytest.approx(0.8)


class TestStaticSequenceDetection:
    def _frozen(self, n=3):
        g = {"nodes": [{"id": "cup", "label": "cup"},
                       {"id": "table", "label": "table"}],
             "edges": [{"subject": "cup", "predicate": "on", "object": "table"}],
             "edge_deltas": []}
        return [dict(g) for _ in range(n)]

    def test_frozen_sequence_detected(self):
        assert C.is_static_sequence(self._frozen(3)) is True

    def test_short_sequence_not_static(self):
        assert C.is_static_sequence(self._frozen(2)) is False

    def test_changing_sequence_not_static(self):
        seq = self._frozen(3)
        seq[2] = {"nodes": seq[2]["nodes"],
                  "edges": [{"subject": "cup", "predicate": "under",
                             "object": "table"}]}
        assert C.is_static_sequence(seq) is False

    def test_declared_deltas_break_staticity(self):
        seq = self._frozen(3)
        seq[1] = {**seq[1],
                  "edge_deltas": [{"change": "added", "subject": "cup",
                                   "predicate": "near", "object": "table"}]}
        assert C.is_static_sequence(seq) is False

    def test_empty_frames_not_static(self):
        assert C.is_static_sequence([{}, {}, {}]) is False


class TestSamplingCoverage:
    def test_one_valid_agreeing_sample_out_of_five(self):
        # The reviewer's adversarial case: 4 invalid + 1 agreeing valid
        # sample previously scored 1.0; coverage scaling → 1.0 × 1/5 = 0.2.
        key = "event_prediction"
        primary = {key: {"event": "the person slips"}}
        samples = ([{key: {}}] * 4) + [{key: {"event": "the person slips"}}]
        sc = C.sampling_confidence(primary, samples, [key], requested_k=5)
        assert sc[key]["valid_samples"] == 1
        assert sc[key]["agreement"] == pytest.approx(0.2)

    def test_all_samples_invalid_scores_zero(self):
        key = "event_prediction"
        primary = {key: {"event": "the person slips"}}
        samples = [{key: {}}] * 5
        sc = C.sampling_confidence(primary, samples, [key], requested_k=5)
        assert sc[key]["agreement"] == 0.0

    def test_all_valid_full_agreement_unpenalized(self):
        key = "event_prediction"
        primary = {key: {"event": "the person slips"}}
        samples = [{key: {"event": "the person slips"}}] * 5
        sc = C.sampling_confidence(primary, samples, [key], requested_k=5)
        assert sc[key]["agreement"] == pytest.approx(1.0)

    def test_invalid_primary_gets_none(self):
        key = "event_prediction"
        sc = C.sampling_confidence({key: {}},
                                   [{key: {"event": "x"}}] * 3, [key],
                                   requested_k=3)
        assert sc[key]["agreement"] is None


class TestInteractionSetAgreement:
    KEY = "interaction_anticipation"

    def _sc(self, primary_tuples, sample_tuples_list, k=None):
        primary = {self.KEY: {"interactions": primary_tuples}}
        samples = [{self.KEY: {"interactions": ts}} for ts in sample_tuples_list]
        return C.sampling_confidence(primary, samples, [self.KEY],
                                     requested_k=k or len(samples))

    def test_contradicted_concurrent_tuple_lowers_agreement(self):
        # The reviewer's adversarial case: identical primary tuple but a
        # completely contradictory second tuple previously scored 1.0.
        pour = {"verb": "pour", "primary_object": "milk"}
        spill = {"verb": "spill", "primary_object": "milk",
                 "destination": "table"}
        crash = {"verb": "collide", "primary_object": "car",
                 "destination": "wall"}
        sc = self._sc([pour, spill], [[pour, crash]])
        assert sc[self.KEY]["agreement"] is not None
        assert sc[self.KEY]["agreement"] < 0.8

    def test_identical_sets_score_one(self):
        pour = {"verb": "pour", "primary_object": "milk"}
        spill = {"verb": "spill", "primary_object": "milk"}
        sc = self._sc([pour, spill], [[pour, spill]] * 3)
        assert sc[self.KEY]["agreement"] == pytest.approx(1.0)

    def test_missing_concurrent_tuple_penalized(self):
        pour = {"verb": "pour", "primary_object": "milk"}
        spill = {"verb": "spill", "primary_object": "milk"}
        sc = self._sc([pour, spill], [[pour]])
        # Sample dropped the spill → recall 0.5 vs precision 1.0 → F1 2/3.
        assert sc[self.KEY]["agreement"] == pytest.approx(2 / 3, abs=1e-4)


class TestSceneGraphAgreementSymmetry:
    def _agree(self, primary, samples):
        key = "scene_graph_anticipation"
        sc = C.sampling_confidence({key: primary},
                                   [{key: s} for s in samples], [key])
        return sc[key]["agreement"]

    def test_extra_contradictory_triples_lower_score(self):
        nodes = [{"id": "cup", "label": "cup"}, {"id": "table", "label": "table"},
                 {"id": "floor", "label": "floor"}]
        primary = {"nodes": nodes,
                   "edges": [{"subject": "cup", "predicate": "on", "object": "table"}]}
        # Sample contains the primary triple PLUS a contradictory extra one:
        # the old one-sided recurrence scored this 1.0.
        sample = {"nodes": nodes,
                  "edges": [{"subject": "cup", "predicate": "on", "object": "table"},
                            {"subject": "cup", "predicate": "on", "object": "floor"}]}
        assert self._agree(primary, [sample]) == pytest.approx(0.5)

    def test_identical_graphs_score_one(self):
        g = {"nodes": [{"id": "cup", "label": "cup"},
                       {"id": "table", "label": "table"}],
             "edges": [{"subject": "cup", "predicate": "on", "object": "table"}]}
        assert self._agree(g, [g, g]) == pytest.approx(1.0)
