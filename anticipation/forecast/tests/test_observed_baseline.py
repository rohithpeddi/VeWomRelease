from types import SimpleNamespace

from anticipation.common.cache import ThinkingCache
from anticipation.forecast.pipeline import anticipation_pipeline as pipeline


def _call(cache, detection_cache):
    pipeline._write_observed_baseline(
        SimpleNamespace(), cache, detection_cache,
        "dataset", "video.mp4", "vid", 0,
    )


def test_observed_baseline_rebuilds_when_source_changes(monkeypatch, tmp_path):
    cache = ThinkingCache(None)
    detection = ThinkingCache(None)
    detection.write_slot("scene", {"objects": ["cup", "table"]})
    cache.write_slot("observed_graph", {
        "schema_version": 2,
        "nodes": [{"id": "old", "label": "stale"}],
        "edges": [],
    })
    monkeypatch.setattr(
        pipeline, "_resolve_tool_frames",
        lambda *_args: (tmp_path, [10, 12]),
    )
    relation = {"predicate": "on"}

    def summarize(*_args):
        return {"scene_graph_builder": [{
            "subject": "cup", "predicate": relation["predicate"],
            "object": "table",
        }]}

    monkeypatch.setattr(pipeline.tools_io, "summarize_tools_for_frames", summarize)

    _call(cache, detection)
    first = cache.read_slot("observed_graph")
    assert first["schema_version"] == 3
    assert first["edges"][0]["predicate"] == "on"
    assert first["source_fingerprint"]

    relation["predicate"] = "under"
    _call(cache, detection)
    second = cache.read_slot("observed_graph")
    assert second["edges"][0]["predicate"] == "under"
    assert second["source_fingerprint"] != first["source_fingerprint"]


def test_observed_baseline_removed_when_sources_disappear(monkeypatch):
    cache = ThinkingCache(None)
    detection = ThinkingCache(None)
    cache.write_slot("observed_graph", {
        "schema_version": 3,
        "source_fingerprint": "stale",
        "nodes": [{"id": "o1", "label": "cup"}],
        "edges": [],
    })
    monkeypatch.setattr(pipeline, "_resolve_tool_frames", lambda *_args: None)

    _call(cache, detection)

    assert not cache.has("observed_graph")
