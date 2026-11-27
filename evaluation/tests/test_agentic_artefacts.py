"""Generation-artefact checks (setup/AGENTIC_EVALUATION.md §5.7, r3.17).

Objects appearing from nowhere, vanishing, deforming, changing colour, moving unsmoothly — measured on
the candidate's own tracks, with the tracker's fragmentation merged away and explained entries / exits
(frame border, occluder) left alone. Plus the cache-edited floors that must trip each check, and the
tracker's frame-key repair the checks depend on.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evaluation.agentic.context import build_check_context
from evaluation.agentic.executor import execute_check
from evaluation.agentic.freeze import with_fixed
from evaluation.agentic.manifests import load_manifests
from evaluation.agentic.schema import CAL_DISCRIMINATES, CalibrationRecord, EvaluationAgenda
from evaluation.agentic.status_rules import apply_status
from evaluation.scoring import axis_m_artefacts as M
from evaluation.scoring import cache_keys as CK
from evaluation.scoring.context import build_context
from evaluation.tests.agentic_fixtures import Scene, Tracks, moving_box, static_box, write_cache
from evaluation.tools import instance_appearance as IA

W, H = 640, 360


@pytest.fixture(scope="module")
def manifests():
    return load_manifests(_REPO / "configs" / "evaluation")


def _tracks(frames, **extra) -> Tracks:
    """A clean scene: a person walking, a rigid ball rolling, a static railing and the ground."""
    t: Tracks = {
        "person_3": ("person", {f: [100 + 1.5 * f, 60, 160 + 1.5 * f, 220] for f in frames}),
        "ball_1": ("ball", moving_box(200, 250, 30, 1.2, frames)),
        "railing_0": ("railing", static_box(300, 150, 120, frames)),
        "ground_0": ("ground", static_box(0, 300, 640, frames)),
    }
    t.update(extra)
    return t


def _appearance(video_dir: Path, tracks: Tracks, n: int, edit=None, luma_ramp: float = 0.0) -> None:
    rows: Dict[str, Dict] = {}
    for tid, (label, boxes) in tracks.items():
        fr = sorted(f for f in boxes if 0 <= f < n)
        lab = [[50.0 + luma_ramp * f, 20.0, -10.0] for f in fr]
        hue = [[0.7, 0.3, 0, 0, 0, 0, 0, 0] for _ in fr]
        if edit:
            lab, hue = edit(tid, fr, lab, hue)
        rows[tid] = {"label": label, "frames": fr, "lab_mean": lab, "hue_hist": hue,
                     "mask_area": [100] * len(fr), "mask_source": "rle"}
    write_cache(video_dir, "instance_appearance",
                {"schema_version": IA.SCHEMA_VERSION, "num_frames": n, "frame_keys": "native", "hue_bins": 8,
                 "tracks": rows, "frame_luma": {str(f): 40.0 + luma_ramp * f for f in range(n)}})


def _scene(tmp_path, name="clean", gen_tracks=None, appearance=True, edit=None, luma_ramp=0.0, extra=None):
    sc = Scene(tmp_path / name, n_orig=120, fps=30.0, pnr=30, gen_start=10, n_gen=100)
    orig = sc.video("orig", _tracks(sc.orig_frames()), generated=False)
    tracks = gen_tracks if gen_tracks is not None else _tracks(sc.gen_frames())
    gen = sc.video("gen", tracks, generated=True, extra=extra)
    if appearance:
        _appearance(gen, tracks, sc.n_gen, edit=edit, luma_ramp=luma_ramp)
    ctx = build_context("s", orig, gen, sc.seg_meta, sc.fps)
    return sc, orig, gen, ctx


def _scores(ctx) -> Dict[str, float]:
    m = M.compute(ctx)
    return {k: v.get("score") for k, v in m.items()}


class TestCleanScene:
    def test_everything_passes_on_a_clean_scene(self, tmp_path):
        _, _, _, ctx = _scene(tmp_path)
        s = _scores(ctx)
        assert all(v == pytest.approx(1.0) for v in s.values()), s

    def test_window_is_the_compared_future(self, tmp_path):
        _, _, _, ctx = _scene(tmp_path)
        m = M.compute(ctx)
        lo, hi = m["unexplained_entry_rate"]["window_gen"]
        assert lo == 10 and hi == 100                     # future_only: from gen_start to the end
        assert m["unexplained_entry_rate"]["num_objects"] == 4

    def test_no_tracks_is_missing_evidence_not_a_score(self, tmp_path):
        sc = Scene(tmp_path / "empty")
        orig = sc.video("orig", _tracks(sc.orig_frames()), generated=False)
        gen = sc.video("gen", {}, generated=True)
        ctx = build_context("s", orig, gen, sc.seg_meta, sc.fps)
        m = M.compute(ctx)
        assert all(v["score"] is None and v["status"] == "missing" for v in m.values())


class TestEntriesAndExits:
    def test_object_from_nowhere_is_flagged(self, tmp_path):
        ghost = {"cup_9": ("cup", moving_box(400, 80, 40, 0.5, range(50, 100)))}   # interior, mid-window
        _, _, _, ctx = _scene(tmp_path, gen_tracks=_tracks(range(100), **ghost))
        m = M.compute(ctx)
        assert m["unexplained_entry_rate"]["score"] < 1.0
        assert m["unexplained_entry_rate"]["flagged"][0]["track"] == "cup_9"
        assert m["unexplained_exit_rate"]["score"] == pytest.approx(1.0)

    def test_entry_from_the_border_is_explained(self, tmp_path):
        walker = {"dog_5": ("dog", {f: [-10 + 3.0 * (f - 50), 200, 40 + 3.0 * (f - 50), 260] for f in range(50, 100)})}
        _, _, _, ctx = _scene(tmp_path, gen_tracks=_tracks(range(100), **walker))
        assert _scores(ctx)["unexplained_entry_rate"] == pytest.approx(1.0)

    def test_entry_from_behind_another_object_is_explained(self, tmp_path):
        # appears fully inside the railing's box (railing 300..420 x 150..270) then moves out
        hidden = {"cup_7": ("cup", {f: [330 + 2.0 * (f - 50), 180, 370 + 2.0 * (f - 50), 220] for f in range(50, 100)})}
        _, _, _, ctx = _scene(tmp_path, gen_tracks=_tracks(range(100), **hidden))
        assert _scores(ctx)["unexplained_entry_rate"] == pytest.approx(1.0)

    def test_vanishing_object_is_flagged_and_border_exit_is_not(self, tmp_path):
        base = _tracks(range(100))
        base["ball_1"] = ("ball", moving_box(200, 250, 30, 1.2, range(0, 60)))          # vanishes at frame 59
        base["bird_2"] = ("bird", {f: [560 + 3.0 * f, 40, 600 + 3.0 * f, 70] for f in range(0, 30)})  # leaves right
        _, _, _, ctx = _scene(tmp_path, gen_tracks=base)
        m = M.compute(ctx)
        assert m["unexplained_exit_rate"]["score"] < 1.0
        assert [d["track"] for d in m["unexplained_exit_rate"]["flagged"]] == ["ball_1"]

    def test_tracker_fragments_are_one_object(self, tmp_path):
        base = _tracks(range(100))
        base.pop("ball_1")
        base["ball_1"] = ("ball", moving_box(200, 250, 30, 1.2, range(0, 55)))
        base["ball_8"] = ("ball", moving_box(200, 250, 30, 1.2, range(57, 100)))       # id switch, 2-frame gap
        _, _, _, ctx = _scene(tmp_path, gen_tracks=base)
        m = M.compute(ctx)
        assert m["unexplained_entry_rate"]["score"] == pytest.approx(1.0)
        assert m["unexplained_exit_rate"]["score"] == pytest.approx(1.0)
        assert m["unexplained_entry_rate"]["num_merged_tracks"] == 4

    def test_large_objects_weigh_more_than_specks(self, tmp_path):
        speck = {"object_11": ("object", moving_box(400, 80, 4, 0.2, range(50, 100)))}
        big = {"object_12": ("object", moving_box(380, 60, 90, 0.2, range(50, 100)))}
        _, _, _, c1 = _scene(tmp_path, "speck", gen_tracks=_tracks(range(100), **speck))
        _, _, _, c2 = _scene(tmp_path, "big", gen_tracks=_tracks(range(100), **big))
        assert _scores(c1)["unexplained_entry_rate"] > _scores(c2)["unexplained_entry_rate"]


class TestShapeColourMotion:
    def test_aspect_jitter_on_a_rigid_object_is_flagged(self, tmp_path):
        boxes = {}
        for f in range(100):
            x = 200 + 1.2 * f
            boxes[f] = [x, 250, x + 30, 280] if f % 2 == 0 or f < 40 else [x - 15, 260, x + 45, 270]
        base = _tracks(range(100))
        base["ball_1"] = ("ball", boxes)
        _, _, _, ctx = _scene(tmp_path, gen_tracks=base)
        m = M.compute(ctx)
        assert m["shape_stability"]["score"] < 0.95
        assert m["shape_stability"]["flagged"][0]["track"] == "ball_1"

    def test_a_person_may_change_pose(self, tmp_path):
        base = _tracks(range(100))
        # a person crouching: aspect drifts by 1.4x over 20 frames, never a jump
        base["person_3"] = ("person", {f: [100, 60, 160, 220 - min(60, max(0, f - 40) * 3)] for f in range(100)})
        _, _, _, ctx = _scene(tmp_path, gen_tracks=base)
        assert _scores(ctx)["shape_stability"] == pytest.approx(1.0)

    def test_colour_shift_is_flagged_and_global_illumination_is_not(self, tmp_path):
        def shift(tid, fr, lab, hue):
            if tid == "ball_1":
                lab = [[l[0], l[1] + (30 if i % 2 else 0), l[2]] for i, l in enumerate(lab)]
            return lab, hue
        _, _, _, c1 = _scene(tmp_path, "shift", edit=shift)
        assert _scores(c1)["colour_stability"] < 1.0
        _, _, _, c2 = _scene(tmp_path, "ramp", luma_ramp=0.4)      # every object and the frame brighten together
        assert _scores(c2)["colour_stability"] == pytest.approx(1.0)

    def test_colour_needs_the_appearance_cache(self, tmp_path):
        _, _, _, ctx = _scene(tmp_path, appearance=False)
        m = M.compute(ctx)
        assert m["colour_stability"]["score"] is None and m["colour_stability"]["status"] == "missing"
        assert m["shape_stability"]["score"] == pytest.approx(1.0)

    def test_teleport_is_flagged(self, tmp_path):
        boxes = moving_box(200, 250, 30, 1.2, range(100))
        for f in range(50, 100, 3):
            b = boxes[f]
            boxes[f] = [b[0] + 120, b[1], b[2] + 120, b[3]]
        base = _tracks(range(100))
        base["ball_1"] = ("ball", boxes)
        _, _, _, ctx = _scene(tmp_path, gen_tracks=base)
        m = M.compute(ctx)
        assert m["motion_smoothness"]["score"] < 0.95
        assert m["motion_smoothness"]["flagged"][0]["track"] == "ball_1"

    def test_impacts_are_exempt(self, tmp_path):
        # the ball bounces off the ground at frame 60: velocity reverses, inside a contact event
        boxes = {f: [200 + 1.2 * f, 250 + (8.0 * (f - 60) if f < 60 else -8.0 * (f - 60)),
                     230 + 1.2 * f, 280 + (8.0 * (f - 60) if f < 60 else -8.0 * (f - 60))] for f in range(100)}
        base = _tracks(range(100))
        base["ball_1"] = ("ball", boxes)
        contacts = {"num_frames": 100, "frame_contacts": {},
                    "contact_events": [{"pair": ["ball_1", "ground_0"], "start_frame": 59, "end_frame": 61}]}
        _, _, _, c1 = _scene(tmp_path, "bounce", gen_tracks=base, extra={"contact_detector": contacts})
        assert _scores(c1)["motion_smoothness"] == pytest.approx(1.0)
        _, _, _, c2 = _scene(tmp_path, "nocontact", gen_tracks=base)
        assert _scores(c2)["motion_smoothness"] < 1.0


class TestExecutorWiring:
    def test_fixed_artefact_checks_execute_candidate_only(self, tmp_path, manifests):
        sc, orig, gen, base = _scene(tmp_path)
        agenda = with_fixed(EvaluationAgenda(segment="s"), manifests)
        checks = [c for c in agenda.checks if c.axis == "M"]
        assert {c.metric for c in checks} == {"unexplained_entry_rate", "unexplained_exit_rate", "shape_stability",
                                              "colour_stability", "motion_smoothness"}
        for c in checks:
            assert c.sides == "candidate" and c.construct == "physical_plausibility" and c.fixed
            rec = CalibrationRecord(check_id=c.id, check_hash=c.hash, status=CAL_DISCRIMINATES,
                                    ceiling=1.0, floor_value=0.0, span=1.0)
            res = apply_status(c, execute_check(build_check_context(base, c), c, rec, manifests))
            assert res.status == "observed", (c.metric, res.status, res.reason)
            assert res.value == pytest.approx(1.0)
            assert res.samples == 4 and res.detail["sample_unit"] == "objects"

    def test_missing_appearance_cache_is_unavailable(self, tmp_path, manifests):
        sc, orig, gen, base = _scene(tmp_path, appearance=False)
        agenda = with_fixed(EvaluationAgenda(segment="s"), manifests)
        c = next(c for c in agenda.checks if c.metric == "colour_stability")
        res = apply_status(c, execute_check(build_check_context(base, c), c, None, manifests))
        assert res.status == "unavailable" and "missing_cache" in (res.reason or "")

    def test_pp_floors_exist_in_the_manifest(self, manifests):
        roles = {f["role"] for f in manifests.floors_for("physical_plausibility") if f.get("exists")}
        assert roles == {"floor_pp_entry", "floor_pp_exit", "floor_pp_shape", "floor_pp_colour", "floor_pp_teleport"}
        assert manifests.floors_available("physical_plausibility")


class TestTrackerFrameKeys:
    def test_scaled_tracker_trajectories_are_remapped(self):
        n, k = 122, 4
        data = {"num_frames": n, "tracks": {
            "ball_0": {"label": "ball", "trajectory": [{"frame": i * k, "bbox": [0, 0, 1, 1], "visible": True} for i in range(n)],
                       "frames_visible": [i * k for i in range(n)], "frames_occluded": [], "first_seen": 0, "last_seen": (n - 1) * k}},
            "occlusion_events": [{"track_id": "ball_0", "start_frame": 80, "end_frame": 120}]}
        conv, scale = CK.detect_convention(data, 4, n)
        assert (conv, scale) == (CK.CONVENTION_SCALED, 4)
        out = CK.remap(data, conv, scale)
        tr = out["tracks"]["ball_0"]
        assert [p["frame"] for p in tr["trajectory"]] == list(range(n))
        assert tr["frames_visible"] == list(range(n)) and tr["last_seen"] == n - 1
        assert (out["occlusion_events"][0]["start_frame"], out["occlusion_events"][0]["end_frame"]) == (20, 30)
        assert data["tracks"]["ball_0"]["trajectory"][1]["frame"] == 4            # input untouched

    def test_native_tracker_is_left_alone(self):
        data = {"num_frames": 30, "tracks": {"a_0": {"label": "a", "trajectory": [{"frame": i, "bbox": [0, 0, 1, 1]} for i in range(30)]}}}
        assert CK.detect_convention(data, 1, 30) == (CK.CONVENTION_NATIVE, 1)


class TestAppearanceWriter:
    def test_rle_round_trip(self):
        m = np.zeros((6, 5), dtype=bool)
        m[1:4, 2:4] = True
        flat = m.flatten(order="F").astype(np.uint8)
        counts, cur, run = [], 0, 0
        for v in flat:
            if v == cur:
                run += 1
            else:
                counts.append(run); cur, run = v, 1
        counts.append(run)
        out = IA.decode_rle({"counts": counts, "size": [6, 5]})
        assert out is not None and np.array_equal(out, m)
        assert IA.decode_rle({"counts": [1, 2], "size": [6, 5]}) is None            # wrong total

    def test_cache_from_a_synthetic_video(self, tmp_path):
        import cv2

        n, w, h = 12, 96, 64
        path = tmp_path / "v.mp4"
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (w, h))
        for f in range(n):
            img = np.full((h, w, 3), 40, dtype=np.uint8)
            img[10:30, 10 + f:40 + f] = (30, 30, 220)                                # a red block moving right (BGR)
            vw.write(img)
        vw.release()
        traj = [{"frame": f, "bbox": [10 + f, 10, 40 + f, 30], "visible": True} for f in range(n)]
        tracker = {"num_frames": n, "tracks": {"block_0": {"label": "block", "trajectory": traj,
                                                            "frames_visible": list(range(n))}}}
        detector = {"num_frames": n, "frame_detections": {str(f): [{"label": "block", "bbox_2d": [10 + f, 10, 40 + f, 30]}]
                                                          for f in range(n)}}
        data = IA.compute_instance_appearance(path, detector, tracker, 1)
        assert not data.get("error"), data
        rows = data["tracks"]["block_0"]
        assert len(rows["frames"]) == n and rows["mask_source"] == "mixed"        # bbox-interior fallback
        labs = np.asarray(rows["lab_mean"])
        assert labs[:, 1].mean() > 30                                                # strongly red: a* positive
        assert np.abs(np.diff(labs, axis=0)).max() < 5                              # stable colour frame to frame
        assert sum(rows["hue_hist"][0]) == pytest.approx(1.0, abs=1e-3)


class TestFloorBuilder:
    def _ceiling(self, tmp_path) -> Path:
        from evaluation.tests.agentic_fixtures import alignment_sidecar
        sc = Scene(tmp_path / "cal", n_orig=120, fps=30.0, pnr=30, gen_start=10, n_gen=100)
        root = tmp_path / "cal" / "ceiling"
        d = sc.video("ceiling/seg_a", _tracks(sc.gen_frames()), generated=True)
        _appearance(d, _tracks(sc.gen_frames()), sc.n_gen)
        return d

    def test_each_floor_trips_its_own_check(self, tmp_path):
        from scripts.build_artefact_floors import ROLES, build_floor_dir

        ceiling = self._ceiling(tmp_path)
        sc_meta = {"pnr_frame_relative": 30, "fps": 30.0, "total_frames": 120}
        orig = Scene(tmp_path / "o").video("orig", _tracks(range(120)), generated=False)
        base = _scores(build_context("s", orig, ceiling, sc_meta, 30.0))
        expect = {"floor_pp_entry": "unexplained_entry_rate", "floor_pp_exit": "unexplained_exit_rate",
                  "floor_pp_shape": "shape_stability", "floor_pp_colour": "colour_stability",
                  "floor_pp_teleport": "motion_smoothness"}
        for role in ROLES:
            out = tmp_path / "cal" / role / ceiling.name
            assert build_floor_dir(ceiling, role, out, k=2) == "written"
            assert (out / "object_detector.json").exists()                        # the rest of the dir is linked
            got = _scores(build_context("s", orig, out, sc_meta, 30.0))
            assert got[expect[role]] < base[expect[role]] - 0.05, (role, got, base)
            assert build_floor_dir(ceiling, role, out, k=2) == "cached"

    def test_edited_metadata_names_the_corruption(self, tmp_path):
        from scripts.build_artefact_floors import build_floor_dir

        ceiling = self._ceiling(tmp_path)
        out = tmp_path / "cal" / "floor_pp_exit" / ceiling.name
        build_floor_dir(ceiling, "floor_pp_exit", out)
        meta = json.load(open(out / "object_tracker.json"))["metadata"]
        assert meta["corruption"] == "unexplained_exit" and meta["floor_role"] == "floor_pp_exit"
