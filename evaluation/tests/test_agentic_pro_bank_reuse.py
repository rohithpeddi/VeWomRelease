"""B0.7 is measured once, not once per cell.

``bootstrap`` has always reused the frozen Phase 0, but the driver called ``annotate_bank``
straight afterwards whichever way that went, so every cell after the first re-annotated the same
bank originals to the same rates.  On job 72160 that was 51/53/56 min per oops cell and 68/70 min
per captaincook cell, each ending in the identical ``candidates=111, settled=90``.

These tests pin the predicate that stops it and the two ways it must NOT fire: an unmeasured
floor, and a floor marked measured that carries no samples (the empty distribution
``FloorDistribution.to_dict`` warns about — reusing it would publish zero baseline uncertainty as
though it had been observed).
"""

from __future__ import annotations

from evaluation.agentic_pro.calibration import FloorDistribution, Thresholds


def _thr(**floors: FloorDistribution) -> Thresholds:
    t = Thresholds(segment="seg")
    t.floors = dict(floors)
    return t


def test_a_fresh_bootstrap_has_no_floors_so_the_bank_is_annotated():
    assert Thresholds(segment="seg").floors_measured() is False


def test_a_measured_floor_with_samples_is_reusable():
    assert _thr(C4=FloorDistribution("C4", rates=[0.0, 0.1, 0.0], measured=True)).floors_measured()


def test_an_unmeasured_floor_is_not_reusable():
    f = FloorDistribution("C4", rates=[0.0, 0.1], measured=False)
    assert _thr(C4=f).floors_measured() is False


def test_measured_but_empty_is_not_reusable():
    """`measured=True` with no rates is the reconstruction bug, not a measurement."""
    assert _thr(C4=FloorDistribution("C4", rates=[], measured=True)).floors_measured() is False


def test_one_measured_category_is_enough():
    """B0.7 ran; that some categories collected nothing is the run's finding, not a reason to
    repeat it — re-annotating the same originals cannot make an unobservable rule observable."""
    t = _thr(C1=FloorDistribution("C1", rates=[], measured=False),
             C4=FloorDistribution("C4", rates=[0.0] * 8, measured=True))
    assert t.floors_measured() is True


def test_floors_survive_a_round_trip_through_the_frozen_file():
    """The guard is only sound if `thresholds.json` really carries the samples back."""
    t = _thr(C4=FloorDistribution("C4", rates=[0.0, 0.25, 0.5, 0.75], measured=True),
             C1=FloorDistribution("C1", rates=[], measured=False))
    t.n_bank, t.bank_videos = 8, [f"v{i}" for i in range(8)]
    back = Thresholds.from_dict(t.to_dict())
    assert back.floors_measured() is True
    assert back.floors["C4"].rates == [0.0, 0.25, 0.5, 0.75]
    assert back.floors["C1"].measured is False
    # the width a reader is shown must survive too, or reuse would flatten the uncertainty band
    assert back.baseline_width("C4") == t.baseline_width("C4") > 0.0


def test_reuse_keeps_the_reliability_verdicts_that_decide_scorability():
    t = _thr(C4=FloorDistribution("C4", rates=[0.0] * 8, measured=True))
    t.reliability = {"C4": "reliable", "C1": "unknown"}
    back = Thresholds.from_dict(t.to_dict())
    assert back.scorable("C4") is True and back.scorable("C1") is False
