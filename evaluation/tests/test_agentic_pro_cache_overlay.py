"""
Cache overlay: the same segment's caches spread across several roots (§3.1).

The project stores one segment's tool caches in two trees written by two different runs. They
name the directory differently — `..._991828f9_original` in one, `..._02f2fa37` in the other —
and each holds caches the other does not: the core tools and `vjepa2_extractor` in the first,
`frame_captioner` / `material_classifier` / `scene_graph_builder_vlm` in the second. Reading only
one root made rules `unobservable` with the cache sitting in the other tree, which the evaluator
correctly reported as unknown mass and which therefore looked exactly like a missing cache.

These tests pin the four things that have to hold for the union to be safe:

* resolution is per TOOL and the roots union (neither root wins wholesale);
* the timeline agrees with the reader, or a resolved cache still has no processed frames;
* the join key tolerates the differing directory hashes and the `_original` suffix;
* the overlay is part of the execution profile, so frozen Phase 0 records written without one
  cannot be silently reused by a run that has one.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.agentic_pro.execution import PROFILE_FIELDS, ExecutionProfile
from evaluation.agentic_pro.video import VideoView
from evaluation.scoring import cache_io


def _write(d: Path, tool: str, frames=(0, 4, 8, 12), interval: int = 4) -> Path:
    """A minimally realistic tool cache: a `data` wrapper with native frame keys."""
    d.mkdir(parents=True, exist_ok=True)
    payload = {
        "tool_name": tool,
        "data": {"num_frames": 16, "num_frames_sampled": len(frames),
                 "frames": {str(f): {"ok": True} for f in frames}},
        "metadata": {"frame_interval": interval},
    }
    p = d / f"{tool}.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


@pytest.fixture()
def two_roots(tmp_path: Path):
    """Primary holds the tracker and vjepa; the overlay holds captions and materials."""
    primary = tmp_path / "VideoWorldOODCache" / "oops" / "ood_oops_1004_seg0_4p380_7p942_991828f9_original"
    overlay = tmp_path / "VideoWorldOODContextCache" / "oops" / "ood_oops_1004_seg0_4p380_7p942_02f2fa37"
    for tool in ("object_detector", "object_tracker", "vjepa2_extractor"):
        _write(primary, tool)
    for tool in ("object_detector", "object_tracker", "depth_estimator",
                 "contact_detector", "material_classifier", "frame_captioner"):
        _write(overlay, tool)
    return primary, overlay


# ---------------------------------------------------------------------------------------------
# resolution is per tool, and the roots union
# ---------------------------------------------------------------------------------------------


def test_overlay_supplies_a_tool_the_primary_lacks(two_roots):
    primary, overlay = two_roots
    view = VideoView.build("s", "v", primary, overlay_dirs=[overlay])
    assert view.dir_for("depth_estimator") == overlay
    assert view.cache("depth_estimator"), "a cache present in the overlay must be readable"


def test_primary_wins_when_both_roots_have_the_tool(two_roots):
    primary, overlay = two_roots
    view = VideoView.build("s", "v", primary, overlay_dirs=[overlay])
    assert view.dir_for("object_tracker") == primary


def test_primary_only_tool_survives_the_overlay(two_roots):
    """The overlay must not shadow the whole directory: `vjepa2_extractor` exists in no other
    tree, and a root-level swap would lose it."""
    primary, overlay = two_roots
    view = VideoView.build("s", "v", primary, overlay_dirs=[overlay])
    assert view.dir_for("vjepa2_extractor") == primary
    assert view.cache("vjepa2_extractor")


def test_missing_everywhere_reports_against_the_primary(two_roots):
    primary, overlay = two_roots
    view = VideoView.build("s", "v", primary, overlay_dirs=[overlay])
    assert view.dir_for("optical_flow_estimator") == primary
    assert view.cache("optical_flow_estimator") == {}


def test_overlay_order_is_honoured(tmp_path):
    """First root that has the tool wins, so the caller controls precedence."""
    primary = tmp_path / "p_1234abcd_original"
    first = tmp_path / "a_11112222"
    second = tmp_path / "b_33334444"
    _write(primary, "object_tracker")
    _write(first, "depth_estimator")
    _write(second, "depth_estimator")
    view = VideoView.build("s", "v", primary, overlay_dirs=[first, second])
    assert view.dir_for("depth_estimator") == first


def test_no_overlay_is_unchanged(two_roots):
    """With no overlay the view must behave exactly as before: primary for everything."""
    primary, _ = two_roots
    view = VideoView.build("s", "v", primary)
    assert view.dir_for("object_tracker") == primary
    assert view.dir_for("depth_estimator") == primary
    assert view.cache("depth_estimator") == {}
    assert view.cache_sources() == {}


# ---------------------------------------------------------------------------------------------
# the timeline must agree with the reader
# ---------------------------------------------------------------------------------------------


def test_timeline_covers_an_overlay_resolved_tool(two_roots):
    """This is the bug the overlay exists to fix. A tool read from the overlay but absent from
    the timeline has no processed frames, so every rule requiring it stays `unobservable` — the
    cache would be found and still count as unknown mass."""
    primary, overlay = two_roots
    view = VideoView.build("s", "v", primary, overlay_dirs=[overlay])
    tl = view.timeline
    assert tl is not None
    assert "depth_estimator" in tl.tools, "the overlay's tool must appear in the timeline"
    assert tl.tool("depth_estimator").frames, "and must report the frames it actually holds"


def test_span_processed_true_for_an_overlay_tool(two_roots):
    """The rule-level gate (`requires`) asks `span_processed`, not `cache`."""
    primary, overlay = two_roots
    view = VideoView.build("s", "v", primary, overlay_dirs=[overlay])
    assert view.span_processed("depth_estimator", 0, 16, 0.9)


def test_timeline_without_overlay_misses_the_tool(two_roots):
    """The control for the test above: the same segment, primary only."""
    primary, _ = two_roots
    view = VideoView.build("s", "v", primary)
    assert "depth_estimator" not in (view.timeline.tools if view.timeline else {})
    assert not view.span_processed("depth_estimator", 0, 16, 0.9)


# ---------------------------------------------------------------------------------------------
# the join key
# ---------------------------------------------------------------------------------------------


def test_stem_of_joins_the_two_directory_names():
    """The roots disagree on the hash and on `_original`; `stem_of` strips exactly those."""
    a = "ood_oops_1004_seg0_4p380_7p942_991828f9_original"
    b = "ood_oops_1004_seg0_4p380_7p942_02f2fa37"
    assert cache_io.stem_of(a) == cache_io.stem_of(b) == "ood_oops_1004_seg0_4p380_7p942"


def test_index_by_stem_finds_the_partner(two_roots):
    _, overlay = two_roots
    index = cache_io.index_by_stem(overlay.parent)
    assert index["ood_oops_1004_seg0_4p380_7p942"] == overlay


def test_index_by_stem_keeps_ext_suffix_distinct(tmp_path):
    """`__ext<N>s` is part of the identity: a generated clip and its source segment are different
    videos and must not collide in the index."""
    root = tmp_path / "gen"
    _write(root / "ood_oops_1004_seg0_4p380_6p468__ext4s_4343723c", "object_detector")
    _write(root / "ood_oops_1004_seg0_4p380_7p942_991828f9_original", "object_detector")
    index = cache_io.index_by_stem(root)
    assert set(index) == {"ood_oops_1004_seg0_4p380_6p468__ext4s",
                          "ood_oops_1004_seg0_4p380_7p942"}


def test_overlays_for_resolves_through_the_config(two_roots):
    from evaluation.agentic_pro.runner import ProConfig
    primary, overlay = two_roots
    cfg = ProConfig(cache_overlays=(overlay.parent,))
    assert cfg.overlays_for(primary) == [overlay]


def test_overlays_for_is_empty_without_roots(two_roots):
    from evaluation.agentic_pro.runner import ProConfig
    primary, _ = two_roots
    assert ProConfig().overlays_for(primary) == []


def test_overlays_for_skips_the_primary_itself(two_roots):
    """Passing the primary's own root as an overlay must not list the directory twice."""
    from evaluation.agentic_pro.runner import ProConfig
    primary, _ = two_roots
    cfg = ProConfig(cache_overlays=(primary.parent,))
    assert cfg.overlays_for(primary) == []


# ---------------------------------------------------------------------------------------------
# provenance and the execution profile
# ---------------------------------------------------------------------------------------------


def test_cache_sources_names_the_root_per_tool(two_roots):
    primary, overlay = two_roots
    view = VideoView.build("s", "v", primary, overlay_dirs=[overlay])
    src = view.cache_sources()
    assert src["object_tracker"] == str(primary)
    assert src["depth_estimator"] == str(overlay)
    assert "optical_flow_estimator" not in src, "a tool no root holds is not a source"


def test_overlay_is_part_of_the_execution_profile():
    """Frozen Phase 0 and the original's records are reused from disk (§9.1). A run that can see
    more caches must therefore land on a different path, or it silently inherits thresholds
    computed when those caches were invisible."""
    assert "inputs.cache_overlays" in PROFILE_FIELDS


def test_overlay_changes_the_profile_hash(tmp_path):
    cfg = tmp_path / "exec.yaml"
    cfg.write_text("caps:\n  l1:\n    max_candidates: 8\n", encoding="utf-8")
    bare = ExecutionProfile.load(path=cfg)
    with_overlay = ExecutionProfile.load(
        path=cfg, overrides={"inputs.cache_overlays": ["VideoWorldOODContextCache/oops"]})
    assert bare.profile_hash != with_overlay.profile_hash


def test_two_different_overlays_hash_differently(tmp_path):
    cfg = tmp_path / "exec.yaml"
    cfg.write_text("caps:\n  l1:\n    max_candidates: 8\n", encoding="utf-8")
    a = ExecutionProfile.load(path=cfg, overrides={"inputs.cache_overlays": ["A/oops"]})
    b = ExecutionProfile.load(path=cfg, overrides={"inputs.cache_overlays": ["B/oops"]})
    assert a.profile_hash != b.profile_hash


# ---------------------------------------------------------------------------------------------
# which cache TREE the evidence came from
# ---------------------------------------------------------------------------------------------


def test_root_tag_names_the_cache_tree():
    from evaluation.run_agentic_pro import _root_tag
    a = _root_tag(Path("/x/OUTPUTS/VideoWorldOOD/ClosedVideoWorldOODCache_fs3/detection/pixverse/oops"))
    b = _root_tag(Path("/x/OUTPUTS/VideoWorldOOD/ClosedVideoWorldOODCache/detection/pixverse/oops"))
    assert a == "ClosedVideoWorldOODCache_fs3"
    assert b == "ClosedVideoWorldOODCache"
    assert a != b, "the two trees differ only in this component; it is the whole identity"


def test_root_tag_is_machine_independent():
    from evaluation.run_agentic_pro import _root_tag
    assert (_root_tag(Path("/home/a/OUTPUTS/VideoWorldOOD/VideoWorldOODCache/oops"))
            == _root_tag(Path("/scratch/b/VideoWorldOODCache/oops"))
            == "VideoWorldOODCache")


def test_root_tag_falls_back_to_the_directory_name(tmp_path):
    from evaluation.run_agentic_pro import _root_tag
    d = tmp_path / "somewhere" / "else"
    d.mkdir(parents=True)
    assert _root_tag(d) == "else"


def test_the_two_closed_trees_hash_apart(tmp_path):
    """The real hazard: identical per-cell directory names, different sampling density inside.
    Without this the aggregator would pool frame_interval 3 and 4 into one table."""
    cfg = tmp_path / "exec.yaml"
    cfg.write_text("caps:\n  l1:\n    max_candidates: 8\n", encoding="utf-8")
    fs3 = ExecutionProfile.load(
        path=cfg, overrides={"inputs.generated_root": "ClosedVideoWorldOODCache_fs3"})
    plain = ExecutionProfile.load(
        path=cfg, overrides={"inputs.generated_root": "ClosedVideoWorldOODCache"})
    assert fs3.profile_hash != plain.profile_hash


def test_original_root_is_in_the_profile():
    assert "inputs.original_root" in PROFILE_FIELDS
    assert "inputs.generated_root" in PROFILE_FIELDS
