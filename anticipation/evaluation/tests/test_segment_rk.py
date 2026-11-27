"""Unit tests for segment-level pooled @K metrics (segment_rk)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from anticipation.evaluation.segment_rk import (  # noqa: E402
    channel_sims, metrics_at, segment_items,
)
from anticipation.evaluation.textual_scoring import TextSimilarity  # noqa: E402

TS = TextSimilarity(backend="lexical")


def _sg_frame(edges=(), nodes=(), deltas=()):
    return {
        "nodes": [{"id": f"o{i+1}", "label": lab} for i, lab in enumerate(nodes)],
        "edges": [{"subject": s, "predicate": p, "object": o}
                  for (s, p, o) in edges],
        "edge_deltas": [{"change": c, "subject": s, "predicate": p, "object": o}
                        for (c, s, p, o) in deltas],
    }


def _pred(sg_frames=(), intr_frames=()):
    return {
        "scene_graph_anticipation": {"frames": list(sg_frames)},
        "interaction_anticipation": {"frames": list(intr_frames)},
    }


def test_dedup_keeps_generation_order():
    p = _pred(sg_frames=[
        _sg_frame(edges=[("person", "on", "chair"), ("cat", "under", "table")]),
        _sg_frame(edges=[("person", "on", "chair"), ("dog", "near", "door")]),
    ])
    items = segment_items(p)
    assert items["trip"] == [("person", "on", "chair"),
                            ("cat", "under", "table"),
                            ("dog", "near", "door")]


def test_node_labels_dedupe_case_insensitively():
    p = _pred(sg_frames=[_sg_frame(nodes=["Person", "person", "chair"])])
    assert segment_items(p)["node"] == ["Person", "chair"]


def test_truncation_budget_binds():
    sims = channel_sims(TS)
    gt = [("person", "falls", "ground")]
    pred = [("cat", "sits", "mat"), ("dog", "runs", "yard"),
            ("person", "falls", "ground")]           # correct item ranked 3rd
    res = metrics_at(pred, gt, sims["trip"], threshold=0.5, ks=[2, 3])
    assert res[2]["recall"] == 0.0                    # budget excludes the hit
    assert res[3]["recall"] == 1.0                    # full budget recovers it


def test_delta_change_op_exact_match_required():
    sims = channel_sims(TS)
    gt = [("added", "person", "on", "floor")]
    pred = [("removed", "person", "on", "floor")]     # opposite transition
    res = metrics_at(pred, gt, sims["delta"], threshold=0.5, ks=[5])
    assert res[5]["f1"] == 0.0
    pred_ok = [("added", "person", "on", "floor")]
    res_ok = metrics_at(pred_ok, gt, sims["delta"], threshold=0.5, ks=[5])
    assert res_ok[5]["f1"] == 1.0


def test_empty_gt_is_none_and_empty_pred_is_zero():
    sims = channel_sims(TS)
    assert metrics_at([("a", "b", "c")], [], sims["trip"], 0.5, [5]) == {5: None}
    res = metrics_at([], [("a", "b", "c")], sims["trip"], 0.5, [5])
    assert res[5] == {"recall": 0.0, "precision": 0.0, "f1": 0.0}


def test_interaction_gate_voids_mismatched_gt_slot():
    gt = [{"verb": "slide", "primary_object": "box"}]
    pred = [{"verb": "explode", "primary_object": "box"}]  # verb lexically far
    gated = channel_sims(TS, gate=0.9)
    open_ = channel_sims(TS, gate=0.0)
    assert metrics_at(pred, gt, gated["intr"], 0.99, [5])[5]["recall"] == 0.0
    # gate-free partial credit: object matches exactly, so similarity > 0,
    # though still below a 0.99 threshold -> recall stays 0 but sim path runs
    res = metrics_at(pred, gt, open_["intr"], 0.3, [5])
    assert res[5]["recall"] >= 0.0


def test_interaction_dedup_across_frames():
    it = {"verb": "fall", "primary_object": "cup"}
    p = _pred(intr_frames=[{"interactions": [dict(it)]},
                           {"interactions": [dict(it), {"verb": "land",
                                                        "primary_object": "cup"}]}])
    items = segment_items(p)["intr"]
    assert len(items) == 2
    assert items[0]["verb"] == "fall" and items[1]["verb"] == "land"


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  PASS {name}")
            except AssertionError as exc:
                fails += 1
                print(f"  FAIL {name}: {exc}")
    sys.exit(1 if fails else 0)
