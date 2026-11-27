"""The cap must spend its budget on mass, and extent must be measured the same way everywhere.

Two defects found on the first GPU run, both of the same shape as the earlier sixteen: correct
components wired into one function that understood only one of their key spaces.

1. `_rank_key` fell through to DURATION when corroboration and proposer agreement tied, which
   they always do for tool-only candidates.  On real footage the longest-lived tracks are the
   static background ones, so every one of the twelve looks went to a building or a patch of
   grass and every one came back `rejected`.

2. The bank's `stamp_extent` was handed CANONICAL-keyed weights (`P1`, `other:object#0`) while
   it resolves entities by TRACK id, so every lookup missed and the whole bank took
   `default_weight`.  The floor was measured on a different extent scale from the videos it is
   subtracted from.

Note on `extent`: §2.3 gives extent 3 to anything lasting >= 1.0s OR weighing >= 0.5, so it
saturates on duration alone.  That is precisely why the ranking keys on the entity WEIGHT and
not on extent -- the tests below stay under 1.0s wherever a weight difference has to be visible.
"""

from evaluation.agentic_pro.annotation import _rank_key, _weight_of, select_candidates
from evaluation.agentic_pro.records import KIND_TRACK, EntityRef
from evaluation.agentic_pro.taxonomy import stamp_extent
from evaluation.tests import agentic_pro_fixtures as fx

# a participant and a background fragment, at the weights the first GPU run actually produced
REAL, JUNK = 0.89, 0.178


def _ann(aid, tid, dur_frames):
    return fx.annotation(
        anomaly_id=aid, start=0, end=dur_frames,
        entities=[EntityRef(KIND_TRACK, tid, "obj", "subject", "matched", "", None)])


def test_salience_outranks_duration():
    """A short defect on a participant beats a long-lived background track."""
    weights = {"bg": JUNK, "p": REAL}
    background = _ann("A-bg", "bg", 300)
    real = _ann("A-real", "p", 5)
    assert _rank_key(real, weights) < _rank_key(background, weights)
    assert select_candidates([background, real], 1, weights) == [real]


def test_the_cap_no_longer_fills_with_background_tracks():
    """12 long background tracks against 3 short participant ones, budget of 3."""
    weights = {f"bg{i}": JUNK for i in range(12)}
    weights.update({f"p{i}": REAL for i in range(3)})
    bg = [_ann(f"A-bg{i}", f"bg{i}", 200 + i) for i in range(12)]
    real = [_ann(f"A-r{i}", f"p{i}", 3) for i in range(3)]
    picked = select_candidates(bg + real, 3, weights)
    assert {a.anomaly_id for a in picked} == {"A-r0", "A-r1", "A-r2"}


def test_duration_still_breaks_ties_at_equal_salience():
    weights = {"t": REAL}
    short, long_ = _ann("A-s", "t", 10), _ann("A-l", "t", 100)
    for a in (short, long_):
        a.extent = 2                       # hold extent equal so duration is the live key
    assert _rank_key(long_, weights) < _rank_key(short, weights)


def test_without_weights_the_order_is_still_total():
    anns = [_ann(f"A-{i}", f"t{i}", (i * 7) % 50) for i in range(40)]
    assert sorted(anns, key=lambda x: _rank_key(x)) == sorted(anns, key=lambda x: _rank_key(x))
    assert len(select_candidates(anns, 40)) == 40
    assert select_candidates(anns, 0) == []


def test_weight_of_takes_the_most_salient_entity():
    a = fx.annotation(entities=[
        EntityRef(KIND_TRACK, "bg", "grass", "reference", "matched", "", None),
        EntityRef(KIND_TRACK, "p", "person", "subject", "matched", "P1", None)])
    assert _weight_of(a, {"bg": JUNK, "p": REAL}) == REAL
    assert _weight_of(a, {}) == 0.2                    # no inventory: the shared default
    assert _weight_of(a, {"bg": JUNK}) == 0.2          # `p` unknown -> default, not JUNK


def test_extent_needs_track_keyed_weights():
    """The regression itself: canonical-keyed weights silently give the default extent.

    Kept under 1.0s so `extent_of` is deciding on WEIGHT, which is what the crossed key space
    destroyed; at or above 1.0s duration alone saturates extent and hides the bug.
    """
    ent = EntityRef(KIND_TRACK, "track_7", "cup", "subject", "matched", "P2", None)
    a1 = fx.annotation(anomaly_id="A-1", start=0, end=15)      # 0.5s at 30fps
    a2 = fx.annotation(anomaly_id="A-2", start=0, end=15)
    a1.entities = a2.entities = [ent]

    stamp_extent([a1], {"track_7": 0.95})                 # track-keyed: the real weight is seen
    stamp_extent([a2], {"P2": 0.95, "other:cup#0": 0.4})  # canonical-keyed: every lookup misses

    assert a1.extent == 3
    assert a2.extent != a1.extent, (
        "canonical-keyed weights must not silently fall back to the default weight; "
        "if they ever do again the bank's floor is measured on a different scale "
        "from the videos it is subtracted from")


def test_default_weight_is_what_a_missed_lookup_gives():
    """Pins the mechanism above, so that assertion cannot start passing for a new reason."""
    ent = EntityRef(KIND_TRACK, "track_7", "cup", "subject", "matched", "P2", None)
    missed = fx.annotation(anomaly_id="A-m", start=0, end=15)
    nothing = fx.annotation(anomaly_id="A-d", start=0, end=15)
    missed.entities = nothing.entities = [ent]
    stamp_extent([missed], {"P2": 0.95})     # a key space it cannot read
    stamp_extent([nothing], {})              # nothing at all
    assert missed.extent == nothing.extent
