"""
Unit tests for the textual-anticipation scorer (v2 fixes).

Each test encodes one of the reviewer's counterexamples and asserts the fixed
behavior.  Runnable with pytest or directly: ``python test_textual_scoring.py``.
Uses the lexical backend so no torch/embeddings are needed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from anticipation.evaluation.textual_scoring import (   # noqa: E402
    TextSimilarity, soft_set_f1, _soft_f1_cell,
    triplet_sim, interaction_tuple_sim, delta_sim,
    edge_triplet, node_id_map, score_interactions, score_scene_graphs,
    score_scene_graphs_dtw,
)
from anticipation.common.schema import GlobalPrediction   # noqa: E402

TS = TextSimilarity(backend="lexical")


def _sg(frames):
    return GlobalPrediction.from_dict({"scene_graph_anticipation": {"frames": frames}})


def _ia(frames):
    return GlobalPrediction.from_dict({"interaction_anticipation": {"frames": frames}})


# ── #1 scene-graph edge id resolution ────────────────────────────────────

def test_edge_id_resolution_matches_across_different_ids():
    """Same triplet, different local ids → still matches (was 0 before fix)."""
    idm = {"a1": "person", "a2": "cup"}
    gidm = {"x9": "person", "x8": "cup"}
    p = edge_triplet({"subject": "a1", "predicate": "holding", "object": "a2"}, idm)
    g = edge_triplet({"subject": "x9", "predicate": "holding", "object": "x8"}, gidm)
    assert p == ("person", "holding", "cup")
    assert g == ("person", "holding", "cup")
    assert triplet_sim(p, g, TS) == 1.0


def test_edge_id_resolution_rejects_role_swap_with_gate():
    """Reversed roles (person↔cup) rejected under gating (was spurious 1.0)."""
    p = edge_triplet({"subject": "o1", "predicate": "holding", "object": "o2"},
                     {"o1": "person", "o2": "cup"})
    g = edge_triplet({"subject": "o1", "predicate": "holding", "object": "o2"},
                     {"o1": "cup", "o2": "person"})   # same ids, swapped meaning
    # Endpoints now differ (person/cup vs cup/person); gate on subject/object
    # kills the match despite the identical predicate.
    assert triplet_sim(p, g, TS, gate=0.5) == 0.0


# ── #2 DTW cardinality-aware cell ─────────────────────────────────────────

def test_dtw_cell_penalizes_hallucinations():
    """1 correct + 20 hallucinated items must not score ~1.0."""
    pair = lambda a, b: 1.0 if a == b else 0.0
    p_items = ["correct"] + [f"junk{i}" for i in range(20)]
    g_items = ["correct"]
    cell = _soft_f1_cell(p_items, g_items, pair)
    assert cell < 0.2, cell            # 2*1/(21+1) ≈ 0.09
    assert _soft_f1_cell(["a"], ["a"], pair) == 1.0
    assert _soft_f1_cell([], [], pair) == 1.0
    assert _soft_f1_cell(["a"], [], pair) == 0.0


# ── #8 field gating ───────────────────────────────────────────────────────

def test_triplet_gate_rejects_wrong_predicate():
    p, g = ("person", "holding", "cup"), ("person", "on", "cup")
    assert triplet_sim(p, g, TS, gate=0.0) >= 0.5      # ungated: endpoints carry it
    assert triplet_sim(p, g, TS, gate=0.5) == 0.0      # gated on predicate


def test_interaction_gate_rejects_wrong_verb():
    p = {"verb": "drop", "primary_object": "glass", "final_state": "broken"}
    g = {"verb": "lift", "primary_object": "glass", "final_state": "broken"}
    assert interaction_tuple_sim(p, g, TS, gate=0.0) >= 0.5
    assert interaction_tuple_sim(p, g, TS, gate=0.5) == 0.0


def test_interaction_gate_rejects_wrong_outcome_fields():
    """Correct verb+object but wrong tool/destination/state/final_state must
    NOT pass under the gate (outcome-compensation finding)."""
    g = {"verb": "pour", "primary_object": "water", "tool_object": "jug",
         "destination": "cup", "state_change_type": "transfer", "final_state": "full"}
    p = {"verb": "pour", "primary_object": "water", "tool_object": "spoon",
         "destination": "floor", "state_change_type": "spill", "final_state": "empty"}
    assert interaction_tuple_sim(p, g, TS, gate=0.0) >= 0.5   # ungated: passes
    assert interaction_tuple_sim(p, g, TS, gate=0.5) == 0.0   # gated: rejected


# ── #9 threshold-aware max-cardinality matching ──────────────────────────

def test_max_cardinality_matching():
    """Two valid matches exist; matcher must find both, not grab one high pair."""
    table = {("A", "X"): 1.0, ("A", "Y"): 0.5, ("B", "X"): 0.5, ("B", "Y"): 0.4}
    res = soft_set_f1(["A", "B"], ["X", "Y"], lambda p, g: table[(p, g)], 0.5)
    assert res["f1"] == 1.0, res       # A-Y + B-X, both ≥ 0.5 → 2 TP


# ── #10 direct full-universe coverage ────────────────────────────────────

def test_direct_penalizes_undercoverage():
    """1 pred frame vs 2 GT frames of the same item → F1 0.5, not 1.0."""
    item = {"verb": "run", "primary_object": "ball"}
    pred = _ia([{"interactions": [item]}])
    gt = _ia([{"interactions": [item]}, {"interactions": [item]}])
    r = score_interactions(pred, gt, TS, 0.5)
    assert abs(r["tuple_f1"] - 0.5) < 1e-9, r["tuple_f1"]
    assert abs(r["coverage"] - 0.5) < 1e-9


# ── #7 DTW excludes jointly-empty padding ────────────────────────────────

def test_dtw_excludes_jointly_empty():
    """3 jointly-empty frames + 1 wrong content frame → score reflects only
    the informative (wrong) frame, not inflated by empty agreements."""
    empty = {"nodes": [], "edges": []}
    predA = {"nodes": [{"id": "o1", "label": "zebra"}],
             "edges": [{"subject": "o1", "predicate": "x", "object": "o1"}]}
    gtA = {"nodes": [{"id": "o1", "label": "person"}],
           "edges": [{"subject": "o1", "predicate": "y", "object": "o1"}]}
    pred = _sg([empty, empty, empty, predA])
    gt = _sg([empty, empty, empty, gtA])
    node = score_scene_graphs_dtw(pred, gt, TS, 0.5)["node"]
    # Only frame 3 is informative; zebra≠person → low, NOT inflated toward 1.0.
    assert node["dtw_similarity"] < 0.5, node["dtw_similarity"]


# ── #3 edge_deltas are scored ─────────────────────────────────────────────

def test_edge_deltas_scored_and_change_exact():
    delta = {"change": "added", "subject": "o1", "predicate": "collides with",
             "object": "o2"}
    frame = {"nodes": [{"id": "o1", "label": "car"}, {"id": "o2", "label": "wall"}],
             "edges": [], "edge_deltas": [delta]}
    r = score_scene_graphs(_sg([frame]), _sg([frame]), TS, 0.5)
    assert r["n_frames_with_deltas"] == 1 and r["delta_f1"] == 1.0
    # wrong change op (added vs removed) must be 0 even WITHOUT gating.
    frame2 = dict(frame, edge_deltas=[dict(delta, change="removed")])
    assert delta_sim(("added", "car", "collides with", "wall"),
                     ("removed", "car", "collides with", "wall"), TS, gate=0.0) == 0.0
    r2 = score_scene_graphs(_sg([frame]), _sg([frame2]), TS, 0.5, gate=0.0)
    assert r2["delta_f1"] == 0.0


def test_delta_affects_overall():
    """Correct nodes+edges but a completely wrong delta must pull overall below 1."""
    from anticipation.evaluation.textual_scoring import score_pair
    base = {"scene_graph_anticipation": {"frames": [{
        "nodes": [{"id": "o1", "label": "car"}, {"id": "o2", "label": "wall"}],
        "edges": [{"subject": "o1", "predicate": "near", "object": "o2"}],
        "edge_deltas": [{"change": "added", "subject": "o1",
                         "predicate": "collides with", "object": "o2"}]}]}}
    import json
    gt = json.loads(json.dumps(base))
    pred = json.loads(json.dumps(base))
    pred["scene_graph_anticipation"]["frames"][0]["edge_deltas"][0]["change"] = "removed"
    r = score_pair(pred, gt, TS, threshold=0.5, tasks=["scene_graph"], eval_setting="direct")
    assert r["scene_graph"]["delta_f1"] == 0.0
    assert r["overall"] is not None and r["overall"] < 1.0, r["overall"]


def test_max_cardinality_fallback_without_scipy():
    """The no-SciPy greedy fallback must also find both valid matches."""
    import sys
    saved = {k: sys.modules.get(k) for k in ("scipy", "scipy.optimize")}
    sys.modules["scipy"] = None
    sys.modules["scipy.optimize"] = None
    try:
        table = {("A", "X"): 1.0, ("A", "Y"): 0.5, ("B", "X"): 0.5, ("B", "Y"): 0.4}
        res = soft_set_f1(["A", "B"], ["X", "Y"], lambda p, g: table[(p, g)], 0.5)
        assert res["f1"] == 1.0, res            # 2 TP even without scipy
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_zero_output_group_appears():
    """A model with zero scored rows must still appear (penalized to 0)."""
    from scripts.evaluate_textual_anticipation import aggregate
    fields = [("overall", ("overall",))]
    rows = [("agent", "good", "oops", "", {"overall": 0.8})]
    universe = {"oops": 2}
    expected = {("agent", "good", "oops", ""), ("zero_shot", "bad", "oops", "")}
    out = aggregate(rows, fields, universe=universe, penalize=True,
                    expected_groups=expected)
    bad = [r for r in out if r["model"] == "bad"]
    assert bad and bad[0]["n_segments"] == 0 and bad[0]["overall"] == 0.0
    assert bad[0]["completion"] == 0.0


def test_dtw_absent_delta_excluded():
    """DTW must NOT reward a fully-absent delta channel as 1.0 (issue #1)."""
    pf = [{"nodes": [{"id": "o1", "label": "zebra"}],
           "edges": [{"subject": "o1", "predicate": "x", "object": "o1"}], "edge_deltas": []}]
    gf = [{"nodes": [{"id": "o1", "label": "person"}],
           "edges": [{"subject": "o1", "predicate": "y", "object": "o1"}], "edge_deltas": []}]
    r = score_scene_graphs_dtw(_sg(pf), _sg(gf), TS, 0.5)
    assert r["delta"] is None, r["delta"]          # absent → excluded, not 1.0
    from anticipation.evaluation.textual_scoring import score_pair
    sp = score_pair({"scene_graph_anticipation": {"frames": pf}},
                    {"scene_graph_anticipation": {"frames": gf}}, TS,
                    tasks=["scene_graph"], eval_setting="dtw")
    # headline = mean(node, triplet) only — not lifted by a phantom delta=1.0
    assert sp["overall"] < 0.3, sp["overall"]


def test_multihorizon_separate_groups():
    """early/mid predictions for one GT stem must not sum past 1.0 (issue #2)."""
    from scripts.evaluate_textual_anticipation import aggregate
    fields = [("overall", ("overall",))]
    rows = [("agent", "m1", "oops", "early", {"overall": 1.0}),
            ("agent", "m1", "oops", "mid", {"overall": 1.0})]
    out = aggregate(rows, fields, universe={"oops": 1}, penalize=True,
                    expected_groups={("agent", "m1", "oops", "early"),
                                     ("agent", "m1", "oops", "mid")})
    assert len(out) == 2                            # separate horizon groups
    for r in out:
        assert r["overall"] == 1.0 and r["overall"] <= 1.0
        assert r["horizon"] in ("early", "mid")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"\nAll {len(fns)} tests passed.")
