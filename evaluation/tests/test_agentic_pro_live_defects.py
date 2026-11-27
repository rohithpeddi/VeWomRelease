"""Three defects that only a live GPU run exposed, pinned as regressions.

Each of these passed every synthetic test in the suite and still produced a number that cannot be
true on real caches:

1. **Phase 0 collected the bank statistics with the ORIGINAL's context** (`runner.bootstrap`).
   One `RuleContext`, built with `matches=None`, was shared across nine bank views.  `participants`,
   `inventory_weights` and `camera` are all properties of ONE video's track ids, so the bank was
   measured with the original's tracker and with no participants at all: `thresholds.json` showed
   `n_videos: 1` out of nine views and six calibrated rules got `n: 0`, which means no percentile,
   no threshold, and a rule that can never fire although every cache it needs was present.

2. **A category with zero observed exposure was still counted scorable** (`scores.anomaly_quality`).
   A live CaptainCook cell reported `coverage: 0.0` over scorable categories `C1,C2,C6,C7` while
   `exposure_by_category` was `{C1: 0.0, C2: 0.0, C6: 0.83, C7: 0.83}`.  C1 and C2 had nothing to
   look at and dragged the whole score's coverage — and the tabulation gate — to zero.

3. **The cap ledger reported more work omitted than considered** (`execution.CapLedger`).
   `caps_fired: {"l5.max_explanations": 7}` against `caps_considered: {"l5.max_explanations": 0}`:
   seven pieces of evidence omitted out of none.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from evaluation.agentic_pro import anomaly_rules as AR
from evaluation.agentic_pro import calibration as cal
from evaluation.agentic_pro import scores as SC
from evaluation.agentic_pro.execution import CapLedger
from evaluation.agentic_pro.records import DOWN, Bounds
from evaluation.agentic_pro.runner import build_view
from evaluation.agentic_pro.taxonomy import CATEGORIES, load_config
from evaluation.tests.test_agentic_pro_runner import build, make_caches, tree  # noqa: F401

CFG = load_config()


# ---------------------------------------------------------------------------------------------
# DEFECT 1 — the bank statistics are collected PER VIEW, with that view's own participants
# ---------------------------------------------------------------------------------------------


def _rename_tracks(dirp: Path, mapping: Dict[str, str]) -> Path:
    """Give a bank cache tree its OWN track ids, as a different video's tracker would.

    Every cache references track ids (contacts by pair, depth by object, appearance by track), so
    the rename is applied to the whole tree at once and the tree stays self-consistent.
    """
    for path in sorted(dirp.glob("*.json")):
        text = path.read_text(encoding="utf-8")
        for old, new in mapping.items():
            text = text.replace(f'"{old}"', f'"{new}"')
        path.write_text(text, encoding="utf-8")
    return dirp


class _NeedsItsOwnParticipants(AR.AnomalyRule):
    """A calibrated rule that can only measure a video whose OWN participants it was handed.

    Every calibrated rule resolves its entities through `ctx.participants`, which is keyed by the
    track ids of the video being measured.  This rule makes that dependency explicit so the test
    fails on the defect instead of on a coincidence of the fixture's cache shapes.
    """

    name = "test.participant_statistic"
    category, mechanism = "C4", "hover"
    requires = ("object_tracker",)
    unit = "count"

    def __init__(self) -> None:
        self.seen: Dict[str, List[str]] = {}

    def _statistic(self, view, ctx, lo, hi):
        tids = {t.tid for t in AR._tracks(view, lo, hi)}
        matched = sorted(set(ctx.participants) & tids)
        self.seen[view.video_id] = matched
        return [float(len(matched))] if matched else []

    def _propose(self, view, ctx, lo, hi, threshold):
        return []


@pytest.fixture
def two_banks(tree: Dict[str, Path]) -> Dict[str, Path]:
    """The fixture tree plus a second bank video whose tracker names everything differently."""
    root = tree["bank"].parent
    tree["bank2"] = _rename_tracks(
        make_caches(root / "b2"),
        {"person_4": "person_44", "bottle_1": "bottle_77", "bowl_1": "bowl_77",
         "table_1": "table_77"})
    return tree


@pytest.fixture
def participant_rule(monkeypatch: pytest.MonkeyPatch) -> _NeedsItsOwnParticipants:
    rule = _NeedsItsOwnParticipants()
    monkeypatch.setitem(AR.RULES_BY_NAME, rule.name, rule)
    monkeypatch.setattr(cal, "CALIBRATED_RULES", tuple(list(cal.CALIBRATED_RULES) + [rule.name]))
    return rule


def test_the_bank_statistics_are_collected_from_every_bank_view(two_banks, participant_rule):
    """B0.5 over three views must produce a statistic from all three, not from one.

    Before the fix `bootstrap` built ONE context with ``matches=None`` and handed it to every view:
    ``ctx.participants`` was empty for the whole statistics pass, so a rule that needs a matched
    participant measured nothing anywhere and the emitted ``statistics`` said ``n_videos: 0``.
    """
    runner = build(two_banks)
    cfg = runner.cfg
    orig = build_view(cfg, "seg_x", "original", two_banks["orig"], "original", 0, 0.0)
    banks = [build_view(cfg, "seg_x", "b1", two_banks["bank"], "original", 0, 0.0),
             build_view(cfg, "seg_x", "b2", two_banks["bank2"], "original", 0, 0.0)]
    _pset, thr = runner.bootstrap("seg_x", orig, banks)

    stat = thr.statistics[participant_rule.name]
    assert stat["n_videos"] == 3, (
        f"the statistic was collected from {stat['n_videos']} of 3 views: {participant_rule.seen}")
    assert stat["n"] >= 3 and thr.get(participant_rule.name) is not None, (
        "a rule with no bank statistic gets no threshold and can never fire")


def test_each_bank_view_is_measured_with_its_own_track_ids(two_banks, participant_rule):
    """Problem (b): `participants` is TRACK-ID keyed, so one shared context is the wrong context.

    Each bank video's tracker names the same bottle something else.  The context handed to a view
    must therefore resolve to ids that exist IN THAT VIEW — which is what `annotate_bank` has
    always done and what B0.5 now does too.
    """
    runner = build(two_banks)
    cfg = runner.cfg
    orig = build_view(cfg, "seg_x", "original", two_banks["orig"], "original", 0, 0.0)
    banks = [build_view(cfg, "seg_x", "b1", two_banks["bank"], "original", 0, 0.0),
             build_view(cfg, "seg_x", "b2", two_banks["bank2"], "original", 0, 0.0)]
    runner.bootstrap("seg_x", orig, banks)

    seen = participant_rule.seen
    assert set(seen) == {"original", "b1", "b2"}
    for vid in ("original", "b1", "b2"):
        assert seen[vid], f"{vid} was measured with no participant of its own"
    b2_ids = {"person_44", "bottle_77", "bowl_77", "table_77"}
    assert set(seen["b2"]) <= b2_ids, (
        f"b2 was measured with another video's track ids: {seen['b2']}")
    assert not set(seen["b2"]) & set(seen["original"]), "the two videos share no track id"


def test_collect_statistics_accepts_a_per_view_context_factory():
    """The unit-level contract behind the fix: ``ctx`` may be a callable, called once per view."""
    from evaluation.tests import agentic_pro_fixtures as fx
    views = [fx.make_view("v1", caches={"object_tracker": fx.tracker(
                 {"cup_1": ("cup", {f: [10, 10, 40, 60] for f in range(30)})})}),
             fx.make_view("v2", caches={"object_tracker": fx.tracker(
                 {"cup_9": ("cup", {f: [10, 10, 40, 60] for f in range(30)})})})]
    rule = _NeedsItsOwnParticipants()
    AR.RULES_BY_NAME[rule.name] = rule
    try:
        calls: List[str] = []

        def ctx_for(view):
            calls.append(view.video_id)
            tid = "cup_1" if view.video_id == "v1" else "cup_9"
            return AR.RuleContext(participants={tid: "P1"})

        stats = cal.collect_statistics(views, ctx_for, rules=[rule.name])
    finally:
        AR.RULES_BY_NAME.pop(rule.name, None)
    assert calls == ["v1", "v2"], "the factory is called exactly once per view"
    assert stats[rule.name].n_videos == 2
    assert rule.seen == {"v1": ["cup_1"], "v2": ["cup_9"]}


def test_a_statistic_records_which_views_could_not_look():
    """``n_videos: 1 of 9`` was unattributable in the live report; now it names the reason.

    A rule that collected nothing because its cache never covered the span and one that collected
    nothing because the footage held no such step are different facts, and only the first is a
    pipeline problem.  ``blind`` and ``silent`` separate them per view.
    """
    from evaluation.tests import agentic_pro_fixtures as fx
    boxes = {f: [10, 10, 40, 60] for f in range(30)}
    ok = fx.make_view("v1", caches={"object_tracker": fx.tracker({"cup_1": ("cup", boxes)})})
    # the cache is PRESENT and keyed, and covers five frames of sixty: the rule cannot look
    blind = fx.make_view("v2", processed={"object_tracker": list(range(5))},
                         caches={"object_tracker": fx.tracker({"cup_1": ("cup", boxes)})})
    silent = fx.make_view("v3", caches={"object_tracker": fx.tracker({"cup_1": ("cup", boxes)})})
    rule = _NeedsItsOwnParticipants()
    AR.RULES_BY_NAME[rule.name] = rule
    try:
        stats = cal.collect_statistics(
            [ok, blind, silent],
            lambda v: AR.RuleContext(participants={"cup_1": "P1"} if v.video_id != "v3" else {}),
            rules=[rule.name])
    finally:
        AR.RULES_BY_NAME.pop(rule.name, None)
    d = stats[rule.name].to_dict()
    assert d["n_offered"] == 3 and d["n_videos"] == 1
    assert "object_tracker" in d["blind"]["v2"], d["blind"]
    assert d["silent"] == ["v3"], "a view the rule could look at but measured nothing on"


# ---------------------------------------------------------------------------------------------
# DEFECT 2 — zero observed exposure is not scorable, and its mass is still carried
# ---------------------------------------------------------------------------------------------


def _excesses(coverage_by_cat: Dict[str, float], upper: float = 1.0) -> Dict[str, Bounds]:
    """An excess per category: coverage 0 means the video observed NO cell of that category, and
    its upper bound is then the whole exposure (`E_unknown == E_total`)."""
    out = {}
    for c in CATEGORIES:
        cov = coverage_by_cat.get(c, 1.0)
        out[c] = (Bounds(0.0, 0.0, upper, 0.0, DOWN) if cov <= 0.0
                  else Bounds(0.0, 0.0, 0.0, cov, DOWN))
    return out


def test_a_category_with_no_observed_exposure_is_not_scorable_on_that_video():
    """The reported symptom: two unobservable categories dragged the coverage to zero."""
    zero = SC.event_breaking([])
    out = SC.anomaly_quality(_excesses({"C1": 0.0, "C2": 0.0}), zero, CFG)
    assert out.coverage > 0.0, (
        "a category with nothing to look at must not drag the score's coverage to zero")
    assert "no observed exposure" in out.note and "C1" in out.note and "C2" in out.note


def test_per_video_does_not_report_zero_coverage_because_one_category_was_blind():
    """The live shape of the defect, through `per_video` with a PER-CATEGORY exposure map.

    C1's channel processed nothing, every other category's processed everything.  Before the fix
    ``anomaly_quality.coverage`` was the MIN over the scorable categories, so one blind channel
    reported the whole score as 0 %-covered and the §13.3 tabulation gate dropped a cell that had
    measured six categories.
    """
    from evaluation.tests import agentic_pro_fixtures as fx
    ents = {"cup_1": 0.5, "table_1": 0.8}
    exp = {c: (fx.exposure(ents, n_frames=20, unprocessed=range(20)) if c == "C1"
               else fx.exposure(ents, n_frames=20)) for c in CATEGORIES}
    orig = {c: fx.exposure(ents, n_frames=20) for c in CATEGORIES}
    out = SC.per_video(exp, [], [], CFG, orig_exposure=orig, orig_annotations=[])

    assert out["rate_gen"]["C1"]["coverage"] == pytest.approx(0.0), "the fixture is blind on C1"
    q = out["anomaly_quality"]
    assert q["coverage"] > 0.0, "six measured categories cannot report zero coverage"
    assert "C1" in q["note"], "the category that was dropped must be named in the report"


def test_excluding_an_unobserved_category_never_improves_the_headline():
    """The four-status algebra: the dropped weight is carried as unknown mass, not renormalised.

    Renormalising it away would move its share onto the categories that happened to be clean and
    RAISE ``anomaly_quality`` — a score improved by having looked at less.
    """
    zero = SC.event_breaking([])
    clean = SC.anomaly_quality(_excesses({}), zero, CFG)
    blind = SC.anomaly_quality(_excesses({"C1": 0.0, "C2": 0.0}), zero, CFG)
    assert blind.headline < clean.headline - 1e-9, (
        f"losing C1 and C2 raised the headline from {clean.headline} to {blind.headline}")
    assert blind.coverage < clean.coverage, "the unobserved weight must lower the coverage too"


def test_the_carried_unknown_mass_equals_what_the_category_contributed_while_scorable():
    """Dropping the category may not change the conservative bound at all.

    While it was (nominally) scorable, an unobserved category's excess upper bound was the whole
    exposure, so it already contributed the maximum penalty.  Carrying its weight as unknown mass
    reproduces that number exactly — the fix changes what is CLAIMED, not what is charged.
    """
    zero = SC.event_breaking([])
    excesses = _excesses({"C1": 0.0})
    dropped = SC.anomaly_quality(excesses, zero, CFG)
    # the same inputs, but with C1's zero coverage hidden from the scorer
    as_if_measured = dict(excesses)
    as_if_measured["C1"] = Bounds(0.0, 0.0, 1.0, 1.0, DOWN)
    kept = SC.anomaly_quality(as_if_measured, zero, CFG)
    assert dropped.lower == pytest.approx(kept.lower), "the conservative bound must not move"
    assert dropped.headline == pytest.approx(kept.headline)


def test_an_unreliable_category_is_still_renormalised_away_not_carried():
    """The existing §3.6 gate is untouched: `unreliable` is about the ANNOTATOR, not this video.

    A category the bank found noisy has no measurable excess on any video, so its weight is
    renormalised away.  Zero exposure is a property of ONE video and is carried instead.  The two
    exclusions are reported separately.
    """
    zero = SC.event_breaking([])
    scorable = {c: (c != "C2") for c in CATEGORIES}
    out = SC.anomaly_quality(_excesses({}), zero, CFG, scorable)
    assert "renormalised over scorable categories" in out.note
    assert "no observed exposure" not in out.note
    assert out.coverage == pytest.approx(1.0), "renormalisation does not cost coverage"


def test_every_scorable_category_unobserved_is_not_a_measurement():
    """All of them blind: the whole rate term is charged at full penalty and coverage is 0.

    What is left of the headline is the `event_breaking` term, which was observed (no confirmed
    event-breaking defect) and is not part of the exposure at all.
    """
    w_e = float((CFG.get("scores") or {}).get("w_e", 0.3))
    zero = SC.event_breaking([])
    out = SC.anomaly_quality(_excesses({c: 0.0 for c in CATEGORIES}), zero, CFG)
    assert out.coverage == pytest.approx(0.0)
    assert out.headline == pytest.approx(w_e * (1.0 - zero.upper)), (
        "no observed exposure anywhere must charge the entire anomaly-rate term")


# ---------------------------------------------------------------------------------------------
# DEFECT 3 — fired <= considered, for every cap
# ---------------------------------------------------------------------------------------------


def _assert_ledger_invariant(ledger_dict: Dict[str, Any]) -> None:
    considered = ledger_dict.get("caps_considered") or {}
    for name, fired in (ledger_dict.get("caps_fired") or {}).items():
        assert fired <= considered.get(name, 0), (
            f"cap {name}: {fired} omitted of {considered.get(name, 0)} considered — a cap cannot "
            f"omit work that was never considered")
    assert not ledger_dict.get("caps_overcounted")


def test_a_noted_cap_counts_its_omissions_as_considered():
    """The live report said 7 fired of 0 considered; `note` now counts what it dropped."""
    ledger = CapLedger()
    ledger.note("l5.max_explanations", 7)
    d = ledger.to_dict()
    assert d["caps_fired"]["l5.max_explanations"] == 7
    assert d["caps_considered"]["l5.max_explanations"] >= 7
    _assert_ledger_invariant(d)


def test_a_noted_cap_may_declare_the_full_population_it_cut_from():
    """A caller that knows how many entries it looked at reports them; the floor is the omissions."""
    ledger = CapLedger()
    ledger.note("l5.max_explanations", 7, n_considered=14)
    d = ledger.to_dict()
    assert d["caps_considered"]["l5.max_explanations"] == 14
    _assert_ledger_invariant(d)


def test_fired_never_exceeds_considered_for_any_cap():
    """The invariant over every way the ledger can be written to."""
    ledger = CapLedger()
    ledger.take("l1.max_candidates", list(range(20)), 12)
    ledger.take("l4.max_rubrics", list(range(3)), 12)          # under the cap: nothing fires
    ledger.take("l4.max_new_candidates", [], 0)
    ledger.note("l5.max_explanations", 7)
    ledger.note("l5.max_explanations", 2, n_considered=5)
    ledger.note("l1.max_looks")
    d = ledger.to_dict()
    assert d["caps_fired"] == {"l1.max_candidates": 8, "l1.max_looks": 1,
                              "l5.max_explanations": 9}
    _assert_ledger_invariant(d)
    assert not ledger.overcounted


def test_an_overcounted_cap_is_reported_rather_than_clamped():
    """If a future caller breaks the invariant the report must SAY so, not hide it."""
    ledger = CapLedger()
    ledger.fired["l5.max_explanations"] = 7
    ledger.considered["l5.max_explanations"] = 0
    assert ledger.overcounted == {"l5.max_explanations": (7, 0)}
    assert ledger.to_dict()["caps_overcounted"] == {"l5.max_explanations": [7, 0]}
