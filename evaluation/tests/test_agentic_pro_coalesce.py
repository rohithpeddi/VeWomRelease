"""A defect that lasts N frames is ONE candidate, not N.

Many rules test their predicate frame by frame and emit ``Span(f, f, ...)`` on each frame that
fails.  `dedup` cannot join those: `same_defect` requires ``span.iou >= 0.3`` and the IoU of two
adjacent single-frame spans is zero.  The result was one continuous defect arriving as dozens of
candidates, which broke three separate things at once -- §0.3 rule 9 (one defect, one
annotation), §7.4 (one judgement, one vote), and the `l1.max_candidates` cap, which the
duplicates starved so that nearly every real candidate came back `omitted` and every bound
widened to [0, 1].
"""

from evaluation.agentic_pro.anomaly_rules import Candidate, coalesce
from evaluation.agentic_pro.annotation import select_candidates
from evaluation.agentic_pro.records import KIND_TRACK, EntityRef, Span


def _ent(tid="t1", label="cup"):
    return EntityRef(KIND_TRACK, tid, label, "subject", "matched", "", [0, 0, 10, 10])


def _run(frames, tid="t1", mech="contact.hover", stat=None):
    return [
        Candidate("C4", mech, Span(f, f, f / 30.0, f / 30.0), [_ent(tid)],
                  "check", [f"depth_estimator:{tid}@{f / 30.0:.2f}s"],
                  statistic=(stat[i] if stat else float(f)))
        for i, f in enumerate(frames)
    ]


def test_contiguous_run_becomes_one_candidate():
    out = coalesce(_run(range(100, 141)))
    assert len(out) == 1
    assert (out[0].span.start_frame, out[0].span.end_frame) == (100, 140)
    assert out[0].detail["n_merged"] == 41


def test_a_real_gap_stays_two_defects():
    out = coalesce(_run(list(range(10, 20)) + list(range(200, 210))), gap_frames=6)
    assert len(out) == 2
    assert [(c.span.start_frame, c.span.end_frame) for c in out] == [(10, 19), (200, 209)]


def test_a_short_dip_does_not_split_one_defect():
    # the predicate fails, holds for 3 frames, fails again: still one event
    out = coalesce(_run(list(range(10, 20)) + list(range(23, 30))), gap_frames=6)
    assert len(out) == 1
    assert (out[0].span.start_frame, out[0].span.end_frame) == (10, 29)


def test_different_entities_never_merge():
    out = coalesce(_run(range(10, 20), tid="t1") + _run(range(10, 20), tid="t2"))
    assert len(out) == 2
    assert {c.entities[0].id for c in out} == {"t1", "t2"}


def test_different_mechanisms_never_merge():
    out = coalesce(_run(range(10, 20), mech="contact.hover")
                   + _run(range(10, 20), mech="contact.interpenetration"))
    assert len(out) == 2


def test_the_peak_statistic_survives():
    out = coalesce(_run(range(10, 15), stat=[0.1, 0.9, 0.2, 0.3, 0.4]))
    assert len(out) == 1
    assert out[0].statistic == 0.9


def test_evidence_is_kept_but_bounded():
    out = coalesce(_run(range(0, 300)))
    assert len(out) == 1
    assert out[0].detail["n_evidence"] == 300       # the true count is not lost
    assert 0 < len(out[0].raw_evidence) <= 8        # the citation list stays usable
    assert len(set(out[0].raw_evidence)) == len(out[0].raw_evidence)


def test_empty_is_empty():
    assert coalesce([]) == []


def test_coalescing_unstarves_the_cap():
    """The point of the fix: without it, one long defect per entity exhausts a cap of 12."""
    raw = []
    for i in range(20):                              # 20 genuinely distinct defects ...
        raw += _run(range(100 * i, 100 * i + 40), tid=f"t{i}")   # ... each lasting 40 frames
    assert len(raw) == 800
    merged = coalesce(raw)
    assert len(merged) == 20

    # `select_candidates` works on annotations, so check the pressure on the cap directly:
    # 800 duplicates against a cap of 12 could only ever confirm defects from the first entity,
    # while 20 merged candidates put every entity in contention.
    assert len({c.entities[0].id for c in merged}) == 20
    assert len({c.entities[0].id for c in raw[:12]}) == 1


def test_select_candidates_matches_what_confirm_keeps():
    """`select_candidates` must pick exactly the set `confirm` caps to, or the runner renders
    evidence for candidates that are then dropped -- or worse, fails to render it for ones kept."""
    from evaluation.agentic_pro.annotation import _rank_key
    from evaluation.tests import agentic_pro_fixtures as fx

    anns = [fx.annotation(anomaly_id=f"A-{i}", extent=(i % 5)) for i in range(30)]
    picked = select_candidates(anns, 12)
    assert picked == sorted(anns, key=_rank_key)[:12]
    assert len(picked) == 12
    assert select_candidates(anns, 0) == []
