"""Tests for the scene-graph tool summarizer against the REAL cache schema.

run_tools writes ``data.frame_graphs[frame].{nodes, edges}`` with edges keyed
``source_label``/``relation``/``target_label`` — the summarizer historically
looked only for top-level ``triplets``/``edges`` and silently returned
"No scene-graph triplets available." for every run_tools cache, starving both
the agent tool evidence and the L3 observed baseline of real relations.
"""

from anticipation.common.tools_io import summarize_tool


def _run_tools_cache():
    return {
        "data": {
            "num_frames": 2,
            "frame_graphs": {
                "10": {
                    "nodes": [{"id": 1, "label": "cup"},
                              {"id": 2, "label": "table"}],
                    "edges": [{"source": 1, "target": 2,
                               "source_label": "cup", "target_label": "table",
                               "relation": "on", "type": "contact"},
                              {"source": 1, "target": 2,
                               "source_label": "cup", "target_label": "table",
                               "relation": "near", "type": "spatial"}],
                },
                "12": {
                    "nodes": [{"id": 1, "label": "cup"},
                              {"id": 2, "label": "table"}],
                    "edges": [{"source": 1, "target": 2,
                               "source_label": "cup", "target_label": "table",
                               "relation": "on", "type": "contact"},
                              {"source": 2, "target": 1,
                               "source_label": "table", "target_label": "cup",
                               "relation": "under", "type": "spatial"}],
                },
            },
        },
    }


class TestSceneGraphSummarizer:
    def test_reads_frame_graphs_schema(self):
        out = summarize_tool("scene_graph_builder", _run_tools_cache(), [10, 12])
        assert isinstance(out, list) and out, f"expected triplets, got {out!r}"
        assert {"subject": "cup", "predicate": "on", "object": "table"} in out
        assert {"subject": "table", "predicate": "under", "object": "cup"} in out

    def test_uses_latest_requested_graph_not_window_union(self):
        out = summarize_tool("scene_graph_builder", _run_tools_cache(), [10, 12])
        # The transient "near" relation exists at frame 10 but not frame 12.
        ons = [t for t in out if t["predicate"] == "on"]
        assert len(ons) == 1
        assert not any(t["predicate"] == "near" for t in out)
        assert all(set(t) == {"subject", "predicate", "object"} for t in out)

    def test_missing_target_frames(self):
        out = summarize_tool("scene_graph_builder", _run_tools_cache(), [99])
        assert out == "No scene-graph edges in target frames."

    def test_legacy_flat_cache_still_supported(self):
        legacy = {"data": {"triplets": [{"subject": "a", "predicate": "near",
                                         "object": "b"}]}}
        out = summarize_tool("scene_graph_builder", legacy, [0])
        assert out == [{"subject": "a", "predicate": "near", "object": "b"}]

    def test_empty_cache(self):
        out = summarize_tool("scene_graph_builder", {"data": {}}, [0])
        assert out == "No scene-graph triplets available."
