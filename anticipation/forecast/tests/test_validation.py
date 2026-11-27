"""Tests for the deterministic level-estimate validation layer.

These pin the exact failure the 2026-07 review reproduced: ``{}`` (or a dict
with unrelated keys) must NEVER pass as a valid estimate — it used to reach
the P(True) probe, score ~0.99, and win best-of-iterations selection.
"""

from anticipation.common.validation import (
    coerce_parsed,
    filter_valid_samples,
    heal_estimate,
    heal_scene_graph,
    schema_failure_critique,
    validate_estimate,
)


# ── coerce_parsed (envelope healing only) ───────────────────────────────

class TestCoerceParsed:
    def test_plain_dict_passes_through(self):
        assert coerce_parsed({"event": "x"}, None) == {"event": "x"}

    def test_parse_error_sentinel_rejected(self):
        assert coerce_parsed({"parse_error": True, "raw_response": ""}, None) is None

    def test_bare_array_wrapped_under_list_key(self):
        out = coerce_parsed([{"verb": "pour"}], "interactions")
        assert out == {"interactions": [{"verb": "pour"}]}

    def test_bare_array_without_list_key_rejected(self):
        assert coerce_parsed([{"verb": "pour"}], None) is None

    def test_flat_interaction_tuple_healed(self):
        out = coerce_parsed({"verb": "pour", "primary_object": "cup"},
                            "interactions")
        assert out == {"interactions": [{"verb": "pour", "primary_object": "cup"}]}

    def test_non_json_shapes_rejected(self):
        assert coerce_parsed("text", None) is None
        assert coerce_parsed(None, None) is None

    def test_empty_dict_still_coerces(self):
        # Coercion only heals the envelope — {} is a dict, so it passes here
        # and must be caught by validate_estimate instead.
        assert coerce_parsed({}, None) == {}


# ── validate_estimate ───────────────────────────────────────────────────

class TestValidateEvent:
    def test_empty_dict_invalid(self):
        ok, reason = validate_estimate("event", {})
        assert not ok and reason

    def test_unrelated_keys_invalid(self):
        ok, _ = validate_estimate("event", {"foo": "bar"})
        assert not ok

    def test_blank_event_invalid(self):
        ok, _ = validate_estimate("event", {"event": "   "})
        assert not ok

    def test_valid_event(self):
        ok, reason = validate_estimate("event", {"event": "the person slips"})
        assert ok and reason == ""

    def test_none_invalid(self):
        ok, _ = validate_estimate("event", None)
        assert not ok


class TestValidateInteraction:
    def test_empty_dict_invalid(self):
        ok, _ = validate_estimate("interaction", {})
        assert not ok

    def test_empty_interactions_list_invalid(self):
        ok, _ = validate_estimate("interaction", {"interactions": []})
        assert not ok

    def test_all_blank_tuple_invalid(self):
        est = {"interactions": [{"verb": "", "primary_object": ""}]}
        ok, _ = validate_estimate("interaction", est)
        assert not ok

    def test_valid_interaction(self):
        est = {"interactions": [{"verb": "pour", "primary_object": "milk"}]}
        ok, _ = validate_estimate("interaction", est)
        assert ok

    def test_primary_object_without_verb_invalid(self):
        est = {"interactions": [{"primary_object": "cup"}]}
        ok, reason = validate_estimate("interaction", est)
        assert not ok and "verb" in reason

    def test_verb_without_primary_object_invalid(self):
        est = {"interactions": [{"verb": "pour"}]}
        ok, reason = validate_estimate("interaction", est)
        assert not ok and "primary_object" in reason

    def test_second_tuple_missing_verb_invalid(self):
        est = {"interactions": [
            {"verb": "pour", "primary_object": "milk"},
            {"primary_object": "cup"},
        ]}
        ok, _ = validate_estimate("interaction", est)
        assert not ok


class TestValidateSceneGraph:
    def test_empty_dict_invalid(self):
        ok, _ = validate_estimate("scene_graph", {})
        assert not ok

    def test_no_nodes_invalid(self):
        ok, _ = validate_estimate("scene_graph", {"nodes": [], "edges": []})
        assert not ok

    def test_unlabeled_nodes_invalid(self):
        est = {"nodes": [{"id": "o1"}], "edges": []}
        ok, _ = validate_estimate("scene_graph", est)
        assert not ok

    def test_valid_graph(self):
        est = {"nodes": [{"id": "o1", "label": "cup"},
                         {"id": "o2", "label": "table"}],
               "edges": [{"subject": "o1", "predicate": "on", "object": "o2"}],
               "edge_deltas": [{"change": "added", "subject": "o1",
                                "predicate": "on", "object": "o2"}]}
        ok, reason = validate_estimate("scene_graph", est)
        assert ok, reason

    def test_nodes_without_edges_valid(self):
        est = {"nodes": [{"id": "o1", "label": "cup"}]}
        ok, _ = validate_estimate("scene_graph", est)
        assert ok

    def test_malformed_edges_invalid(self):
        est = {"nodes": [{"id": "o1", "label": "cup"}], "edges": ["on"]}
        ok, _ = validate_estimate("scene_graph", est)
        assert not ok

    def test_dangling_edge_reference_invalid(self):
        est = {"nodes": [{"id": "o1", "label": "cup"}],
               "edges": [{"subject": "o1", "predicate": "on", "object": "o2"}]}
        ok, reason = validate_estimate("scene_graph", est)
        assert not ok and "references no known node" in reason

    def test_edge_endpoints_may_reference_labels(self):
        est = {"nodes": [{"label": "cup"}, {"label": "table"}],
               "edges": [{"subject": "cup", "predicate": "on",
                          "object": "table"}]}
        ok, reason = validate_estimate("scene_graph", est)
        assert ok, reason

    def test_empty_edge_dict_invalid(self):
        est = {"nodes": [{"id": "o1", "label": "cup"}], "edges": [{}]}
        ok, reason = validate_estimate("scene_graph", est)
        assert not ok and "subject" in reason

    def test_edge_deltas_string_invalid(self):
        est = {"nodes": [{"id": "o1", "label": "cup"}],
               "edge_deltas": "oops"}
        ok, reason = validate_estimate("scene_graph", est)
        assert not ok and "edge_deltas" in reason

    def test_edge_delta_bad_operation_invalid(self):
        est = {"nodes": [{"id": "o1", "label": "cup"},
                         {"id": "o2", "label": "table"}],
               "edge_deltas": [{"change": "mutated", "subject": "o1",
                                "predicate": "on", "object": "o2"}]}
        ok, _ = validate_estimate("scene_graph", est)
        assert not ok

    def test_ghost_added_delta_invalid(self):
        est = {"nodes": [{"id": "o1", "label": "cup"},
                         {"id": "o2", "label": "table"}],
               "edge_deltas": [{"change": "added", "subject": "ghost",
                                "predicate": "on", "object": "o2"}]}
        ok, reason = validate_estimate("scene_graph", est)
        assert not ok and "references no known node" in reason

    def test_ghost_changed_delta_invalid(self):
        est = {"nodes": [{"id": "o1", "label": "cup"},
                         {"id": "o2", "label": "table"}],
               "edge_deltas": [{"change": "changed", "subject": "o1",
                                "predicate": "on", "object": "ghost"}]}
        ok, _ = validate_estimate("scene_graph", est)
        assert not ok

    def test_removed_delta_may_reference_departed_object(self):
        # A legitimately removed relation can involve an object that just
        # left the node list — `removed` endpoints stay lenient.
        est = {"nodes": [{"id": "o1", "label": "cup"}],
               "edge_deltas": [{"change": "removed", "subject": "o1",
                                "predicate": "on", "object": "table"}]}
        ok, reason = validate_estimate("scene_graph", est)
        assert ok, reason

    def test_duplicate_node_ids_invalid(self):
        est = {"nodes": [{"id": "o1", "label": "cup"},
                         {"id": "o1", "label": "table"}]}
        ok, reason = validate_estimate("scene_graph", est)
        assert not ok and "duplicate" in reason

    def test_unlabeled_second_node_invalid(self):
        est = {"nodes": [{"id": "o1", "label": "cup"}, {"id": "o2"}]}
        ok, _ = validate_estimate("scene_graph", est)
        assert not ok


# ── filter_valid_samples (sampling-path parity) ─────────────────────────

class TestFilterValidSamples:
    def test_empty_dict_sample_dropped(self):
        assert filter_valid_samples([{}], "event") == []

    def test_parse_error_sample_dropped(self):
        assert filter_valid_samples([{"parse_error": True}], "event") == []

    def test_bare_array_sample_healed_and_kept(self):
        out = filter_valid_samples(
            [[{"verb": "pour", "primary_object": "milk"}]], "interaction")
        assert out == [{"interactions": [{"verb": "pour",
                                          "primary_object": "milk"}]}]

    def test_flat_tuple_sample_healed_and_kept(self):
        out = filter_valid_samples(
            [{"verb": "pour", "primary_object": "milk"}], "interaction")
        assert out == [{"interactions": [{"verb": "pour",
                                          "primary_object": "milk"}]}]

    def test_incomplete_tuple_sample_dropped(self):
        # verb without primary_object no longer passes.
        assert filter_valid_samples([{"verb": "pour"}], "interaction") == []

    def test_off_schema_sample_dropped(self):
        assert filter_valid_samples([{"foo": 1}], "event") == []

    def test_mixed_batch(self):
        samples = [{"event": "a"}, {}, None, {"event": "b"}, "junk"]
        out = filter_valid_samples(samples, "event")
        assert out == [{"event": "a"}, {"event": "b"}]


def test_schema_failure_critique_mentions_level_and_reason():
    msg = schema_failure_critique("event", "missing/empty 'event' string")
    assert "INVALID" in msg and "event" in msg


# ── heal_scene_graph (dangling-endpoint recovery) ───────────────────────

class TestHealSceneGraph:
    def _labels(self, est):
        return {str(n["label"]).lower() for n in est["nodes"]}

    def test_dangling_object_healed_then_valid(self):
        # The core case: model names "floor" in an edge but not in nodes.
        est = {"nodes": [{"id": "o1", "label": "cup"}],
               "edges": [{"subject": "o1", "predicate": "on", "object": "floor"}]}
        assert validate_estimate("scene_graph", est)[0] is False
        healed = heal_scene_graph(est)
        assert "floor" in self._labels(healed)
        assert validate_estimate("scene_graph", healed)[0] is True

    def test_dangling_subject_healed(self):
        est = {"nodes": [{"id": "o1", "label": "table"}],
               "edges": [{"subject": "spoon", "predicate": "on", "object": "o1"}]}
        healed = heal_scene_graph(est)
        assert "spoon" in self._labels(healed)
        assert validate_estimate("scene_graph", healed)[0] is True

    def test_no_nodes_but_edges_healed(self):
        est = {"nodes": [],
               "edges": [{"subject": "cup", "predicate": "on", "object": "table"}]}
        healed = heal_scene_graph(est)
        assert self._labels(healed) == {"cup", "table"}
        assert validate_estimate("scene_graph", healed)[0] is True

    def test_added_delta_endpoint_healed(self):
        est = {"nodes": [{"id": "o1", "label": "cup"}],
               "edge_deltas": [{"change": "added", "subject": "o1",
                                "predicate": "on", "object": "shelf"}]}
        healed = heal_scene_graph(est)
        assert "shelf" in self._labels(healed)
        assert validate_estimate("scene_graph", healed)[0] is True

    def test_changed_delta_endpoint_healed(self):
        est = {"nodes": [{"id": "o1", "label": "cup"}],
               "edge_deltas": [{"change": "changed", "subject": "o1",
                                "predicate": "under", "object": "counter"}]}
        healed = heal_scene_graph(est)
        assert "counter" in self._labels(healed)

    def test_removed_delta_endpoint_NOT_healed(self):
        # A removed relation may name a departed object — do not resurrect it
        # as a present node.
        est = {"nodes": [{"id": "o1", "label": "cup"}],
               "edge_deltas": [{"change": "removed", "subject": "o1",
                                "predicate": "on", "object": "gone"}]}
        healed = heal_scene_graph(est)
        assert "gone" not in self._labels(healed)

    def test_genuinely_empty_not_rescued(self):
        assert heal_scene_graph({}) == {}
        assert validate_estimate("scene_graph", heal_scene_graph({}))[0] is False
        empty = {"nodes": [], "edges": []}
        assert validate_estimate("scene_graph", heal_scene_graph(empty))[0] is False

    def test_predicateless_edge_not_healed(self):
        # A malformed edge (no predicate) is genuine junk — do not paper over
        # it by synthesizing nodes; validation must still reject.
        est = {"nodes": [{"id": "o1", "label": "cup"}],
               "edges": [{"subject": "o1", "object": "floor"}]}
        healed = heal_scene_graph(est)
        assert "floor" not in self._labels(healed)
        assert validate_estimate("scene_graph", healed)[0] is False

    def test_blank_label_node_still_invalid(self):
        est = {"nodes": [{"id": "o1", "label": "cup"}, {"id": "o2", "label": ""}],
               "edges": []}
        assert validate_estimate("scene_graph", heal_scene_graph(est))[0] is False

    def test_idempotent_on_valid_graph(self):
        est = {"nodes": [{"id": "o1", "label": "cup"},
                         {"id": "o2", "label": "table"}],
               "edges": [{"subject": "o1", "predicate": "on", "object": "o2"}]}
        assert heal_scene_graph(est) is est   # unchanged object, no synth

    def test_synth_node_carries_no_geometry(self):
        est = {"nodes": [{"id": "o1", "label": "cup"}],
               "edges": [{"subject": "o1", "predicate": "on", "object": "floor"}]}
        synth = [n for n in heal_scene_graph(est)["nodes"]
                 if n["label"] == "floor"][0]
        assert set(synth) == {"id", "label"}

    def test_name_key_aliased_to_label(self):
        # The observed single-pass failure: model emits nodes keyed 'name'
        # (not 'label') — the whole graph was refused. Alias recovers it.
        est = {"nodes": [{"name": "person in black"}, {"name": "bike"}],
               "edges": [{"subject": "person in black", "predicate": "falls off",
                          "object": "bike"}]}
        assert validate_estimate("scene_graph", est)[0] is False
        healed = heal_scene_graph(est)
        assert {n["label"] for n in healed["nodes"]} == {"person in black", "bike"}
        assert validate_estimate("scene_graph", healed)[0] is True

    def test_name_alias_resolves_edge_endpoints(self):
        est = {"nodes": [{"name": "cup"}, {"name": "table"}],
               "edges": [{"subject": "cup", "predicate": "on", "object": "table"}]}
        assert validate_estimate("scene_graph", heal_scene_graph(est))[0] is True

    def test_explicit_label_wins_over_name(self):
        est = {"nodes": [{"name": "wrong", "label": "cup"}], "edges": []}
        healed = heal_scene_graph(est)
        assert healed["nodes"][0]["label"] == "cup"

    def test_input_not_mutated_by_alias(self):
        est = {"nodes": [{"name": "cup"}], "edges": []}
        heal_scene_graph(est)
        assert "label" not in est["nodes"][0]  # original untouched


class TestHealEstimateDispatch:
    def test_event_and_interaction_identity(self):
        ev = {"event": "x"}
        assert heal_estimate("event", ev) is ev
        it = {"interactions": [{"verb": "pour", "primary_object": "milk"}]}
        assert heal_estimate("interaction", it) is it

    def test_scene_graph_dispatched(self):
        est = {"nodes": [{"id": "o1", "label": "cup"}],
               "edges": [{"subject": "o1", "predicate": "on", "object": "floor"}]}
        healed = heal_estimate("scene_graph", est)
        assert any(n["label"] == "floor" for n in healed["nodes"])

    def test_none_and_non_dict_safe(self):
        assert heal_estimate("scene_graph", None) is None
        assert heal_estimate("scene_graph", "junk") == "junk"


class TestFilterValidSamplesHealsGraphs:
    def test_dangling_endpoint_sample_kept_after_heal(self):
        sample = {"nodes": [{"id": "o1", "label": "cup"}],
                  "edges": [{"subject": "o1", "predicate": "on", "object": "floor"}]}
        out = filter_valid_samples([sample], "scene_graph")
        assert len(out) == 1
        assert any(n["label"] == "floor" for n in out[0]["nodes"])
