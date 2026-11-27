"""Regression tests for the fourth implementation review (2026-09-16, three findings)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evaluation.agentic.calibration import calibration_record
from evaluation.agentic.context import build_check_context
from evaluation.agentic.executor import execute_check, usable_samples
from evaluation.agentic.manifests import load_manifests
from evaluation.agentic.schema import (
    CAL_CEILING_VALIDATED, CAL_DISCRIMINATES, CAL_UNMEASURABLE, RF, ST_OBSERVED, CalibrationRecord, Check, Window,
)
from evaluation.agentic.status_rules import apply_status
from evaluation.scoring.context import build_context
from evaluation.tests.agentic_fixtures import Scene
from evaluation.tests.test_agentic_controller import make_controller, make_segment


@pytest.fixture(scope="module")
def manifests():
    return load_manifests()


def _record(check, floor=0.0, ceiling=1.0):
    return CalibrationRecord(check_id=check.id, check_hash=check.hash, status=CAL_DISCRIMINATES,
                             ceiling=ceiling, floor_value=floor, selected_floor="floor_frozen", span=ceiling - floor)


def _contacts(n_frames, events):
    return {"num_frames": n_frames,
            "frame_contacts": {str(f): {} for f in range(n_frames)},
            "contact_events": [{"pair": ["person_0", "ground_0"], "start_frame": s, "end_frame": e, "duration_frames": e - s + 1}
                               for s, e in events]}


def _contact_check(metric, min_samples=1):
    return Check(id="c", phenomenon="p", construct=RF, metric=metric, axis="E", scope="instance_pair",
                 objects=[["person_3", "ground_0"]], window=Window(start_s=1.0, end_s=2.5),
                 tools=["contact_detector", "object_tracker"], min_samples=min_samples, alignment_policy="event")


class TestContactWindow:
    """Finding 1: generated contacts before the scored window must not enter the comparison."""

    def test_earlier_generated_contact_is_excluded(self, tmp_path, manifests):
        sc = Scene(tmp_path)                       # fps 30, pnr 30, gen_start 10; window [1.0, 2.5] s after the PNR
        # orig frames: PNR at 30 -> window frames 60..105; gen frames: PNR at 10 -> window frames 40..85
        in_window = [(62, 66), (70, 74), (80, 84), (90, 94)]
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False,
                        extra={"contact_detector": _contacts(sc.n_orig, in_window)})
        gen_events = [(s - 20, e - 20) for s, e in in_window] + [(15, 19)]     # + one EARLIER generated contact
        gen = sc.video("seg_gen_0", sc.default_tracks(generated=True),
                       extra={"contact_detector": _contacts(sc.n_gen, gen_events)})
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = _contact_check("contact_f1")
        res = apply_status(check, execute_check(build_check_context(base, check), check, _record(check), manifests))
        assert res.status == ST_OBSERVED
        assert res.value == pytest.approx(1.0)
        assert res.detail.get("num_gen_events", 4) == 4          # the earlier event never entered the window
        assert res.samples == 4                                    # four original contacts in the window


class TestMissingContacts:
    """Finding 2: zero generated contacts against four original ones is an observed failure."""

    def test_missing_contacts_are_observed_failure(self, tmp_path, manifests):
        sc = Scene(tmp_path)
        in_window = [(62, 66), (70, 74), (80, 84), (90, 94)]
        orig = sc.video("seg_orig", sc.default_tracks(generated=False), generated=False,
                        extra={"contact_detector": _contacts(sc.n_orig, in_window)})
        gen = sc.video("seg_gen_0", sc.default_tracks(generated=True),
                       extra={"contact_detector": _contacts(sc.n_gen, [])})
        base = build_context("seg", orig, gen, sc.seg_meta, sc.fps)
        check = _contact_check("contact_f1", min_samples=2)
        res = apply_status(check, execute_check(build_check_context(base, check), check, _record(check), manifests))
        assert res.status == ST_OBSERVED and res.value == 0.0 and res.verdict == "fail"
        assert res.samples == 4 and res.samples_source in ("num_orig_events", "counted_events")
        assert "num_matched" not in res.samples_source            # matches are never the sample count

    def test_matches_are_not_a_sample_count(self):
        assert usable_samples({"num_matched": 0, "num_orig_events": 4}, 0, "events") == (4, "num_orig_events")
        assert usable_samples({"num_matched": 3}, 0, "events") == (0, "counted")


class TestFloorEligibility:
    """Finding 3: a floor whose evidence fails the Phase B gate cannot define a calibration span."""

    def test_unusable_floor_is_not_a_floor(self, tmp_path):
        ctrl, _, _ = make_controller(tmp_path)
        seg = make_segment(tmp_path)
        original_execute = ctrl.execute

        def starve_floors(ctx, check, record, manifests, raw_ok=False):
            res = original_execute(ctx, check, record, manifests, raw_ok=raw_ok)
            if "floor" in ctx.gen_dir.name:
                res.samples = 1                                   # one processed frame on every floor
            return res
        ctrl.execute = starve_floors
        check = Check(id="c", phenomenon="p", construct=RF, metric="object_presence_f1", axis="C", scope="set",
                      window=Window(start_s=0.0, end_s=1.0), tools=["object_detector"], min_samples=4)
        rec, _ = ctrl.calibrate_check(seg, check)
        assert rec.status == CAL_UNMEASURABLE and rec.reason.startswith("floor_unusable")
        assert set(rec.floor_reasons) == {"floor_frozen", "floor_mismatch"}
        assert all(r.startswith("insufficient_samples") for r in rec.floor_reasons.values())
        assert not rec.provisional                                # an unusable floor is NOT "floors missing"

    def test_usable_floors_still_discriminate(self, tmp_path):
        ctrl, _, _ = make_controller(tmp_path)
        seg = make_segment(tmp_path)
        check = Check(id="c", phenomenon="p", construct=RF, metric="object_presence_f1", axis="C", scope="set",
                      window=Window(start_s=0.0, end_s=1.0), tools=["object_detector"], min_samples=4)
        rec, _ = ctrl.calibrate_check(seg, check)
        assert rec.status == CAL_DISCRIMINATES and not rec.floor_reasons

    def test_record_distinguishes_unusable_from_absent(self, manifests):
        check = Check(id="c", phenomenon="p", construct=RF, metric="ade_2d", axis="D")
        absent = calibration_record(check, 0.95, {"floor_frozen": None, "floor_mismatch": None}, manifests)
        assert absent.status == CAL_CEILING_VALIDATED
        unusable = calibration_record(check, 0.95, {"floor_frozen": None, "floor_mismatch": None}, manifests,
                                      floor_reasons={"floor_frozen": "insufficient_samples:1<4"})
        assert unusable.status == CAL_UNMEASURABLE and unusable.reason.startswith("floor_unusable")
