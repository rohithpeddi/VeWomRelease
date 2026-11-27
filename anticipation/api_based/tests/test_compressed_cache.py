"""
Focused tests for the compressed tool cache: corrected summarizers,
serialization contracts, and the driver refresh policy.

Torch-free — runnable on any machine:

    python anticipation/api_based/tests/test_compressed_cache.py
    # or: pytest anticipation/api_based/tests/
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_PROJECT_ROOT))

from anticipation.api_based import tool_summaries                       # noqa: E402
from anticipation.api_based.cache_compressor import (                   # noqa: E402
    EVIDENCE_FILENAME,
    compress_tool_evidence,
    is_complete_evidence_dir,
    load_compressed_evidence,
    load_compressed_evidence_dir,
    write_compressed_evidence,
)
from anticipation.common.tools_io import DISTILLED_MARK                 # noqa: E402


# ── Fixtures: the REAL cache shapes written by evaluation/run_tools.py ──

def _tracker_json():
    """object_tracker cache: data.tracks (run_tools step 2)."""
    return {"data": {"num_frames": 120, "tracks": {
        "1": {"label": "cup", "frames_visible": [100, 110, 115],
              "frames_occluded": [],
              "trajectory": [
                  {"frame": 100, "center": [10, 10], "visible": True},
                  {"frame": 110, "center": [20, 20], "visible": True},
                  {"frame": 115, "center": [40, 40], "visible": True}],
              "first_seen": 100, "last_seen": 115},
        "2": {"label": "ball", "frames_visible": [5, 6],
              "frames_occluded": [110, 111],
              "trajectory": [
                  {"frame": 5, "center": [0, 0], "visible": True},
                  {"frame": 6, "center": [50, 0], "visible": True}],
              "first_seen": 5, "last_seen": 6},
    }}}


def _scene_graph_json():
    """scene_graph_builder cache: data.frame_graphs (run_tools step 6)."""
    def edge(s, r, o):
        return {"source": f"{s}_0", "target": f"{o}_0", "source_label": s,
                "target_label": o, "relation": r, "type": "spatial"}
    return {"data": {"num_frames": 2, "frame_graphs": {
        "110": {"nodes": [], "edges": [edge("cup", "on", "shelf")]},
        "115": {"nodes": [], "edges": [edge("cup", "on", "table"),
                                       edge("person", "holding", "cup")]},
    }}}


def _motion_json():
    """motion_estimator cache: velocities over VISIBLE points, no frames."""
    return {"data": {"fps": 30.0, "object_motion": {
        # cup: visible at 100,110,115 → velocities are the 2 transitions.
        "cup": {"label": "cup", "track_id": "1",
                "positions": [[10, 10], [20, 20], [40, 40]],
                "velocities": [[30.0, 30.0], [120.0, 120.0]],
                "mean_speed": 100.0, "max_speed": 170.0},
        # ball: only moved at frames 5→6 — NOT in the decision window.
        "ball": {"label": "ball", "track_id": "2",
                 "positions": [[0, 0], [50, 0]],
                 "velocities": [[1500.0, 0.0]],
                 "mean_speed": 1500.0, "max_speed": 1500.0},
    }}}


def _write_tool_dir(root: Path) -> Path:
    d = root / "oops" / "vidA_seg1_ab12cd"
    d.mkdir(parents=True)
    (d / "object_tracker.json").write_text(json.dumps(_tracker_json()))
    (d / "scene_graph_builder.json").write_text(json.dumps(_scene_graph_json()))
    (d / "motion_estimator.json").write_text(json.dumps(_motion_json()))
    return d


TARGET = [110, 111, 112, 113, 114, 115]   # decision-point window


# ── Corrected summarizers (review bugs 2, 3, 4) ─────────────────────────

def test_tracker_reads_data_tracks(tmp_path: Path):
    d = _write_tool_dir(tmp_path / "t1")
    res = tool_summaries.summarize_tools_for_frames(
        d, ["object_tracker"], TARGET)["object_tracker"]
    assert res == ["cup", "ball (occluded)"], res     # NOT "No detected objects"


def test_scene_graph_reads_frame_graphs(tmp_path: Path):
    d = _write_tool_dir(tmp_path / "t2")
    res = tool_summaries.summarize_tools_for_frames(
        d, ["scene_graph_builder"], TARGET)["scene_graph_builder"]
    assert res["at_decision_point"] == ["cup on table", "person holding cup"]
    assert res["new_in_window"] == ["cup on table", "person holding cup"]


def test_motion_windowed_by_true_frames(tmp_path: Path):
    d = _write_tool_dir(tmp_path / "t3")
    res = tool_summaries.summarize_tools_for_frames(
        d, ["motion_estimator"], TARGET)["motion_estimator"]
    # cup: only the 110→115 transition overlaps the window — one velocity,
    # not the same last velocity repeated per target frame.
    assert res["cup"] == [[120.0, 120.0]], res
    # ball moved at frames 5→6: must NOT be credited with in-window motion.
    assert "ball" not in res, res
    comp = compress_tool_evidence({"motion_estimator": res})
    assert "cup v=" in comp["motion_estimator"]
    assert "ball" not in comp["motion_estimator"]


def test_motion_all_outside_window_reports_last_seen(tmp_path: Path):
    d = tmp_path / "t4" / "oops" / "vidB_seg0"
    d.mkdir(parents=True)
    tr = _tracker_json()
    del tr["data"]["tracks"]["1"]
    mo = _motion_json()
    del mo["data"]["object_motion"]["cup"]
    (d / "object_tracker.json").write_text(json.dumps(tr))
    (d / "motion_estimator.json").write_text(json.dumps(mo))
    res = tool_summaries.summarize_tools_for_frames(
        d, ["motion_estimator"], TARGET)["motion_estimator"]
    assert isinstance(res, str) and "last seen frame 6" in res, res


# ── Serialization contracts (review bugs 1, 7) ──────────────────────────

def test_store_roundtrip_and_hashed_dir(tmp_path: Path):
    root = tmp_path / "cc1"
    comp = compress_tool_evidence({"object_detector": ["cup", "hand"]})
    write_compressed_evidence(root / "oops" / "vidA_seg1_ab12cd", comp,
                              meta={"video_id": "vidA"})
    loaded = load_compressed_evidence(root, "vidA", dataset="oops", segment_id=1)
    assert loaded == comp
    assert load_compressed_evidence(root, "vidZ", dataset="oops",
                                    segment_id=0) is None


def test_corrupt_or_partial_entries_never_serve_evidence(tmp_path: Path):
    root = tmp_path / "cc2"
    seg = root / "oops" / "vidA_seg1"
    comp = compress_tool_evidence({"object_detector": ["cup"]})
    write_compressed_evidence(seg, comp)
    # Corrupt evidence.json → entry treated as missing (runtime fallback),
    # NOT assembled from the .txt mirror.
    (seg / EVIDENCE_FILENAME).write_text("{ truncated garbage")
    assert load_compressed_evidence_dir(seg) is None
    assert not is_complete_evidence_dir(seg)          # builder must rebuild it
    # Interrupted build: .txt files present, evidence.json never renamed in.
    (seg / EVIDENCE_FILENAME).unlink()
    assert load_compressed_evidence_dir(seg) is None
    assert not is_complete_evidence_dir(seg)
    # Rebuild heals it.
    write_compressed_evidence(seg, comp)
    assert load_compressed_evidence_dir(seg) == comp
    assert is_complete_evidence_dir(seg)
    assert not (seg / (EVIDENCE_FILENAME + ".tmp")).exists()   # atomic rename


def test_driver_refresh_overwrites_stale_slot(tmp_path: Path):
    """Rebuilding the compressed cache must refresh existing ThinkingCaches."""
    from types import SimpleNamespace
    from anticipation.api_based.api_driver import _refresh_tool_evidence
    from anticipation.common.cache import ThinkingCache

    root = tmp_path / "cc3"
    seg_dir = root / "oops" / "vidA_seg1"
    old = compress_tool_evidence({"object_detector": ["cup"]})
    write_compressed_evidence(seg_dir, old)

    cfg = SimpleNamespace(forecast=SimpleNamespace(use_tool_context=True))
    seg = SimpleNamespace(video_id="vidA", segment_id=1)
    cache = ThinkingCache.open(None, "api_anticipation/agent", "m", "oops", "s")

    _refresh_tool_evidence(cache, root, cfg, seg, "oops")
    assert cache.read_slot("tool_evidence") == old

    # Rebuild with different evidence → the slot must be refreshed.
    new = compress_tool_evidence({"object_detector": ["cup", "hand", "table"]})
    write_compressed_evidence(seg_dir, new)
    _refresh_tool_evidence(cache, root, cfg, seg, "oops")
    assert cache.read_slot("tool_evidence") == new

    # Segment absent from the compressed cache → existing slot is kept.
    _refresh_tool_evidence(
        cache, root, cfg, SimpleNamespace(video_id="vidZ", segment_id=0), "oops")
    assert cache.read_slot("tool_evidence") == new

    # use_tool_context off → untouched.
    cache2 = ThinkingCache.open(None, "api_anticipation/agent", "m", "oops", "s2")
    cfg_off = SimpleNamespace(forecast=SimpleNamespace(use_tool_context=False))
    _refresh_tool_evidence(cache2, root, cfg_off, seg, "oops")
    assert not cache2.has("tool_evidence")


def test_compressed_dict_survives_pipeline_machinery(tmp_path: Path):
    """distill idempotence + marker stripping — the injection contract."""
    from anticipation.common import tools_io
    comp = compress_tool_evidence({"object_detector": ["cup"],
                                   "depth_estimator": "cache present."})
    assert comp[DISTILLED_MARK] is True
    assert tools_io.distill_evidence(dict(comp)) == comp
    assert tools_io.compact_evidence(dict(comp), 1000000) == comp
    assert DISTILLED_MARK not in tools_io.evidence_for_prompt(comp)


def main() -> None:
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    with tempfile.TemporaryDirectory() as td:
        for name, fn in tests:
            fn(Path(td))
            print(f"  PASS {name}")
    print(f"{len(tests)} tests passed.")


if __name__ == "__main__":
    main()
