"""Scoring mathematics: calibration, freeze, intervals, roll-ups, comparison, status rules, skill dispatch."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evaluation.agentic import comparison as cmp
from evaluation.agentic.calibration import anchor_value, calibrate_deferred, calibration_record, deferred_record
from evaluation.agentic.executor import skill_value_agreement, skill_value_candidate
from evaluation.agentic.freeze import FreezeError, effective_weights, freeze, with_fixed
from evaluation.agentic.manifests import load_manifests
from evaluation.agentic.parser import Inventory, parse_agenda
from evaluation.agentic.schema import (
    CA, CAL_CEILING_VALIDATED, CAL_DEFERRED, CAL_DISCRIMINATES, CAL_NOT_APPLICABLE, CAL_UNMEASURABLE,
    MATCH_AMBIGUOUS, MATCH_MATCHED, MATCH_NONE, MATCH_NOT_PERFORMED, MATCH_UNMATCHED_GEN, PP, RF, ST_OBSERVED, ST_UNAVAILABLE,
    ST_UNRESOLVED, VQ, Check, CheckResult, ConstructScore, EvaluationAgenda, Phenomenon, is_usable,
)
from evaluation.agentic.scoring import check_terms, group_rollup, phenomenon_rollup, score_all, score_construct
from evaluation.agentic.status_rules import apply_status, assign_status, propagate_instance_absence
from evaluation.scoring import skill_sweeper

from evaluation.tests.test_agentic_contracts import sample_agenda_dict


@pytest.fixture(scope="module")
def manifests():
    return load_manifests()


@pytest.fixture
def inventory():
    return Inventory.from_lists(["person", "skateboard", "railing", "ground"],
                                {"person_3": "person", "skateboard_1": "skateboard", "railing_0": "railing", "ground_0": "ground"})


def _check(cid="c", construct=RF, metric="ade_2d", **kw):
    return Check(id=cid, phenomenon="p", construct=construct, metric=metric, axis="D", **kw)


def _discr(check, ceiling=1.0, floor=0.0):
    from evaluation.agentic.schema import CalibrationRecord
    return CalibrationRecord(check_id=check.id, check_hash=check.hash, status=CAL_DISCRIMINATES,
                             ceiling=ceiling, floor_value=floor, selected_floor="floor_frozen", span=ceiling - floor)


def _rec(check, status, reason=""):
    from evaluation.agentic.schema import CalibrationRecord
    return CalibrationRecord(check_id=check.id, check_hash=check.hash, status=status, reason=reason)


def _two_check_frozen(manifests, essential=False):
    """One RF phenomenon, two equal-weight checks in different groups, no fixed set."""
    agenda = EvaluationAgenda(segment="s")
    agenda.phenomena = [Phenomenon(id="p", type="contact_event", construct=RF, weight=1.0, essential=essential)]
    a = _check("a", group_weight=0.5, member_weight=1.0, dependency_group="g1")
    b = _check("b", metric="fde_2d", group_weight=0.5, member_weight=1.0, dependency_group="g2")
    agenda.checks = [a, b]
    calib = {"a": _discr(a), "b": _discr(b)}
    return freeze(agenda, calib, manifests, "ev_test"), a, b


def _res(check, value, status=ST_OBSERVED, reason=""):
    r = CheckResult(check_id=check.id, check_hash=check.hash, value=value, anchored=value, status=status,
                    reason=reason, samples=10, sides_present={"orig": True, "gen": True})
    return r


# ---------------------------------------------------------------------------
# calibration records
# ---------------------------------------------------------------------------


class TestCalibration:
    def test_discriminates_selects_best_floor(self, manifests):
        c = _check()
        rec = calibration_record(c, 0.95, {"floor_frozen": 0.30, "floor_mismatch": 0.60}, manifests)
        assert rec.status == CAL_DISCRIMINATES and rec.selected_floor == "floor_frozen"
        assert rec.floor_responses == {"floor_frozen": pytest.approx(0.65), "floor_mismatch": pytest.approx(0.35)}

    def test_collapsed_span(self, manifests):
        rec = calibration_record(_check(), 0.95, {"floor_frozen": 0.94, "floor_mismatch": 0.945}, manifests)
        assert rec.status == CAL_UNMEASURABLE and rec.reason == "collapsed_span"

    def test_fails_ceiling(self, manifests):
        rec = calibration_record(_check(), 0.2, {"floor_frozen": 0.0}, manifests)
        assert rec.status == CAL_UNMEASURABLE and rec.reason == "fails_ceiling"

    def test_unavailable_on_original_and_samples(self, manifests):
        assert calibration_record(_check(), None, {}, manifests).reason == "unavailable_on_original"
        assert calibration_record(_check(), 0.9, {"floor_frozen": 0.0}, manifests, samples_ok=False).reason == "insufficient_samples"

    def test_unmatched_on_ceiling_only_for_instance_rf(self, manifests):
        rec = calibration_record(_check(scope="instance"), 0.9, {"floor_frozen": 0.0}, manifests, match_outcome=MATCH_UNMATCHED_GEN)
        assert rec.reason == "unmatched_on_ceiling"
        rec = calibration_record(_check(scope="global"), 0.9, {"floor_frozen": 0.0}, manifests, match_outcome=MATCH_UNMATCHED_GEN)
        assert rec.status == CAL_DISCRIMINATES

    def test_ceiling_validated_when_floors_missing(self, manifests):
        c = _check(construct=PP, metric="cng_transition_legality")
        rec = calibration_record(c, 0.9, {"floor_pp_deletion": None}, manifests)
        assert rec.status == CAL_CEILING_VALIDATED and rec.provisional and is_usable(rec.status)
        assert anchor_value(0.7, rec, 0.02) is None            # no floor -> raw value, flagged provisional by the executor
        rec = calibration_record(c, 0.2, {"floor_pp_deletion": None}, manifests)
        assert rec.reason == "fails_ceiling"

    def test_deferred_record_executes_nothing(self, manifests):
        c = _check(construct=CA, metric="prompt_adherence_gen", calibration="deferred")
        rec = calibration_record(c, None, {}, manifests)
        assert rec.status == CAL_DEFERRED and rec.deferred and rec.deferred_policy["ceiling"]

    def test_calibrate_deferred(self, manifests):
        c = _check(construct=CA, metric="prompt_adherence_gen", calibration="deferred")
        assert calibrate_deferred(c, 0.8, 0.3, manifests).status == CAL_DISCRIMINATES
        assert calibrate_deferred(c, 0.8, 0.795, manifests).reason == "collapsed_span_candidate"
        assert calibrate_deferred(c, None, 0.3, manifests).reason == "missing_text"

    def test_anchor_value(self):
        c = _check()
        assert anchor_value(0.5, _discr(c, 1.0, 0.0), 0.02) == pytest.approx(0.5)
        assert anchor_value(0.6, _discr(c, 0.8, 0.4), 0.02) == pytest.approx(0.5)
        assert anchor_value(0.2, _discr(c, 0.8, 0.4), 0.02) == 0.0


# ---------------------------------------------------------------------------
# freeze: fixed mass, records, masses
# ---------------------------------------------------------------------------


class TestFreeze:
    def test_freeze_requires_record_for_every_check_including_fixed(self, manifests, inventory):
        agenda = with_fixed(parse_agenda(sample_agenda_dict(), "s", manifests, inventory), manifests)
        calib = {c.id: _discr(c) for c in agenda.checks if not c.fixed}
        with pytest.raises(FreezeError):
            freeze(agenda, calib, manifests, "ev")

    def test_fixed_mass_reserved_then_planner_rescaled(self, manifests, inventory):
        agenda = with_fixed(parse_agenda(sample_agenda_dict(), "s", manifests, inventory), manifests)
        f = effective_weights(agenda, manifests)
        # RF reserves the fixed semantic level first (section 5.6.4): the Planner's RF weights are rescaled by 0.70
        # PP reserves 0.45 since r3.17: topology_legality 0.2 of it, the artefact set 0.8
        assert f[PP] == pytest.approx(0.45) and f[VQ] == pytest.approx(1.0) and f[RF] == pytest.approx(0.30)
        pp = {p.id: p.effective_weight for p in agenda.phenomena_of(PP)}
        assert pp["topology_legality"] == pytest.approx(0.09) and pp["artefacts"] == pytest.approx(0.36)
        assert pp["p3"] == pytest.approx(0.55)
        rf = {p.id: p.effective_weight for p in agenda.phenomena_of(RF)}
        assert rf["semantic_correspondence"] == pytest.approx(0.30)
        assert rf["p1"] == pytest.approx(0.7 * 0.4) and rf["p2"] == pytest.approx(0.7 * 0.6)
        assert sum(p.effective_weight for p in agenda.phenomena_of(VQ)) == pytest.approx(1.0)

    def test_vq_fixed_mass_drops_when_planner_adds_identity_persistence(self, manifests, inventory):
        d = sample_agenda_dict()
        d["phenomena"].append({"id": "p4", "type": "identity_persistence", "construct": "visual_quality", "weight": 1.0})
        d["checks"].append({"id": "c4", "phenomenon": "p4", "construct": "visual_quality", "kind": "metric",
                            "metric": "clip_longrange_drift_match", "window": {"start_s": 0, "end_s": 2},
                            "group_weight": 1.0, "member_weight": 1.0})
        agenda = with_fixed(parse_agenda(d, "s", manifests, inventory), manifests)
        f = effective_weights(agenda, manifests)
        assert f[VQ] == pytest.approx(0.60)
        assert agenda.phenomenon_by_id("p4").effective_weight == pytest.approx(0.40)

    def test_masses_split_not_applicable_and_unmeasurable(self, manifests, inventory):
        agenda = with_fixed(parse_agenda(sample_agenda_dict(), "s", manifests, inventory), manifests)
        calib = {}
        for c in agenda.checks:
            if c.id == "c1":
                calib[c.id] = _rec(c, CAL_NOT_APPLICABLE)
            elif c.id == "c1b":
                calib[c.id] = _rec(c, CAL_UNMEASURABLE, "collapsed_span")
            else:
                calib[c.id] = _discr(c)
        fz = freeze(agenda, calib, manifests, "ev")
        m = fz.masses[RF]
        assert m.not_applicable == pytest.approx(0.7 * 0.6 * 0.6)
        assert m.unmeasurable == pytest.approx(0.7 * 0.6 * 0.4)
        assert m.planned == pytest.approx(0.7 * 0.4 + 0.30)     # p1 + the fixed semantic level
        assert not m.essential_unmeasurable
        assert "c1" not in fz.scored_check_ids and "c2" in fz.scored_check_ids

    def test_essential_unmeasurable_flag(self, manifests, inventory):
        agenda = with_fixed(parse_agenda(sample_agenda_dict(), "s", manifests, inventory), manifests)
        calib = {c.id: (_rec(c, CAL_UNMEASURABLE, "collapsed_span") if c.phenomenon == "p2" else _discr(c))
                 for c in agenda.checks}
        fz = freeze(agenda, calib, manifests, "ev")
        assert fz.masses[RF].essential_unmeasurable
        assert score_all(fz, {})[RF].pass_blocked

    def test_deferred_checks_are_scored_and_provisional_flag(self, manifests, inventory):
        agenda = with_fixed(parse_agenda(sample_agenda_dict(), "s", manifests, inventory), manifests, include_ca=True)
        calib = {}
        for c in agenda.checks:
            if c.construct == CA:
                calib[c.id] = deferred_record(c, {"ceiling": "x"})
            elif c.construct in (PP, VQ) and c.fixed:
                calib[c.id] = _rec(c, CAL_CEILING_VALIDATED)
            else:
                calib[c.id] = _discr(c)
        fz = freeze(agenda, calib, manifests, "ev")
        assert all(c.id in fz.scored_check_ids for c in agenda.checks if c.construct == CA)
        assert fz.masses[VQ].provisional and fz.masses[PP].provisional and not fz.masses[RF].provisional
        assert fz.agenda.frozen and fz.agenda_sha256


# ---------------------------------------------------------------------------
# intervals and roll-ups
# ---------------------------------------------------------------------------


class TestIntervals:
    def test_review_example_unresolved(self, manifests):
        fz, a, b = _two_check_frozen(manifests)
        both = score_construct(fz, {"a": _res(a, 0.9), "b": _res(b, 0.1)}, RF)
        assert both.lower == pytest.approx(0.5) and both.upper == pytest.approx(0.5)
        cs = score_construct(fz, {"a": _res(a, 0.9), "b": _res(b, None, ST_UNRESOLVED, "instance_unmatched_gen")}, RF)
        assert cs.lower == pytest.approx(0.45) and cs.upper == pytest.approx(0.95)
        assert cs.coverage == pytest.approx(0.5) and cs.unresolved_mass == pytest.approx(0.5)

    def test_review_example_unavailable_also_widens(self, manifests):
        fz, a, b = _two_check_frozen(manifests)
        cs = score_construct(fz, {"a": _res(a, 0.9), "b": _res(b, None, ST_UNAVAILABLE, "missing_cache")}, RF)
        assert cs.lower == pytest.approx(0.45) and cs.upper == pytest.approx(0.95)
        assert cs.unavailable_mass == pytest.approx(0.5) and cs.unresolved_mass == 0.0

    def test_planned_denominator_invariant(self, manifests):
        fz, a, b = _two_check_frozen(manifests)
        full = score_construct(fz, {"a": _res(a, 0.9), "b": _res(b, 0.1)}, RF)
        missing = score_construct(fz, {"a": _res(a, 0.9)}, RF)         # b has no result at all
        assert full.planned == missing.planned == pytest.approx(1.0)
        assert missing.lower == pytest.approx(0.45)

    def test_group_rollup_preserves_missing_member_mass(self, manifests):
        agenda = EvaluationAgenda(segment="s")
        agenda.phenomena = [Phenomenon(id="p", type="contact_event", construct=RF, weight=1.0)]
        a = _check("a", group_weight=1.0, member_weight=0.6, dependency_group="g")
        b = _check("b", metric="fde_2d", group_weight=1.0, member_weight=0.4, dependency_group="g")
        agenda.checks = [a, b]
        fz = freeze(agenda, {"a": _discr(a), "b": _discr(b)}, manifests, "ev")
        results = {"a": _res(a, 1.0), "b": _res(b, None, ST_UNAVAILABLE, "missing_cache")}
        terms = check_terms(fz, results)
        g = group_rollup(terms)["p/g"]
        assert g["mass"] == pytest.approx(1.0) and g["S"] == pytest.approx(0.6) and g["V"] == pytest.approx(0.4)
        assert g["lower"] == pytest.approx(0.6) and g["upper"] == pytest.approx(1.0)
        assert g["status"] == "partially_observed"
        cs = score_construct(fz, results, RF)
        assert cs.lower == pytest.approx(0.6) and cs.upper == pytest.approx(1.0)

    def test_degenerate_cases(self, manifests):
        fz, a, b = _two_check_frozen(manifests)
        cs = score_construct(fz, {}, RF)
        assert cs.no_evidence and cs.lower == 0.0 and cs.upper == 1.0 and cs.coverage == 0.0
        assert score_construct(fz, {}, VQ).absent            # nothing planned in VQ here

    def test_essential_pass_blocked(self, manifests):
        fz, a, b = _two_check_frozen(manifests, essential=True)
        cs = score_construct(fz, {"a": _res(a, None, ST_UNRESOLVED), "b": _res(b, None, ST_UNRESOLVED)}, RF)
        assert cs.pass_blocked and cs.lower == 0.0 and cs.upper == 1.0
        assert not score_construct(fz, {"a": _res(a, 0.9), "b": _res(b, 0.9)}, RF).pass_blocked

    def test_phenomenon_rollup_verdict(self, manifests):
        fz, a, b = _two_check_frozen(manifests)
        terms = check_terms(fz, {"a": _res(a, 0.2), "b": _res(b, 0.2)})
        ph = phenomenon_rollup(fz, terms)["p"]
        assert ph["verdict"] == "observed_failure" and ph["lower"] == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# comparison outcomes (mutually exclusive)
# ---------------------------------------------------------------------------


def _cs(lower, upper, coverage=1.0, provisional=False, absent=False):
    return ConstructScore(construct=RF, planned=1.0, lower=lower, upper=upper, coverage=coverage,
                          provisional=provisional, absent=absent)


class TestComparison:
    def test_review_examples(self):
        assert cmp.compare(_cs(0.50, 0.50), _cs(0.51, 0.51), jnd=0.02) == cmp.TIE
        assert cmp.compare(_cs(0.50, 0.50), _cs(0.60, 0.60), jnd=0.02) == cmp.B_WINS
        assert cmp.compare(_cs(0.60, 0.60), _cs(0.50, 0.50), jnd=0.02) == cmp.A_WINS

    def test_no_evidence_candidate_abstains(self):
        assert cmp.compare(_cs(0.0, 1.0, coverage=0.0), _cs(0.7, 0.7), jnd=0.02) == cmp.ABSTAIN_COVERAGE
        assert cmp.compare(_cs(0.4, 0.9, coverage=0.9), _cs(0.7, 0.75), jnd=0.02) == cmp.ABSTAIN_UNCERTAINTY

    def test_provisional_mismatch_abstains(self):
        assert cmp.compare(_cs(0.9, 0.9, provisional=True), _cs(0.1, 0.1), jnd=0.02) == cmp.ABSTAIN_COVERAGE

    def test_exactly_one_rule_fires_on_a_grid(self):
        grid = [0.0, 0.25, 0.5, 0.75, 1.0]
        for la in grid:
            for ua in grid:
                if ua < la:
                    continue
                for lb in grid:
                    for ub in grid:
                        if ub < lb:
                            continue
                        for cov in (0.5, 1.0):
                            out = cmp.compare(_cs(la, ua, cov), _cs(lb, ub, cov), jnd=0.02)
                            assert out in cmp.OUTCOMES
                            a_win = la > ub + 0.02
                            b_win = lb > ua + 0.02
                            tie = (ua - lb) <= 0.02 and (ub - la) <= 0.02
                            if cov < 0.8:
                                assert out == cmp.ABSTAIN_COVERAGE
                            elif a_win:
                                assert out == cmp.A_WINS and not b_win and not tie
                            elif b_win:
                                assert out == cmp.B_WINS and not tie
                            elif tie:
                                assert out == cmp.TIE
                            else:
                                assert out == cmp.ABSTAIN_UNCERTAINTY


# ---------------------------------------------------------------------------
# status rules
# ---------------------------------------------------------------------------


class TestStatusRules:
    def test_missing_side_is_unavailable_by_manifest_sides(self):
        c = _check(sides="both", scope="global")
        r = CheckResult(check_id="c", value=0.5, samples=10, sides_present={"orig": False, "gen": True})
        assert assign_status(c, r)[0] == ST_UNAVAILABLE
        c2 = _check(sides="candidate", scope="global", construct=VQ, metric="quality_absolute")
        r2 = CheckResult(check_id="c", value=0.5, anchored=0.5, samples=10, sides_present={"gen": True})
        assert assign_status(c2, r2)[0] == ST_OBSERVED
        # a candidate-only check never needs the original side
        r3 = CheckResult(check_id="c", value=0.5, anchored=0.5, samples=10, sides_present={"orig": False, "gen": True})
        assert assign_status(c2, r3)[0] == ST_OBSERVED
        # an unanchored, non-provisional value has no score -> unresolved, never observed
        r4 = CheckResult(check_id="c", value=0.5, samples=10, sides_present={"gen": True})
        assert assign_status(c2, r4)[0] == ST_UNRESOLVED

    def test_instance_matching_only_for_instance_rf(self):
        r = CheckResult(check_id="c", value=0.5, anchored=0.5, samples=10, match_outcome=MATCH_UNMATCHED_GEN,
                        sides_present={"orig": True, "gen": True})
        assert assign_status(_check(scope="instance"), r) == (ST_UNRESOLVED, "instance_unmatched_gen")
        assert assign_status(_check(scope="global"), r)[0] == ST_OBSERVED
        # required correspondence that was never established is not observed (finding 3)
        r_none = CheckResult(check_id="c", value=0.5, anchored=0.5, samples=10, match_outcome=MATCH_NONE,
                             sides_present={"orig": True, "gen": True})
        assert assign_status(_check(scope="instance"), r_none)[0] == ST_UNRESOLVED
        assert assign_status(_check(scope="global"), r_none)[0] == ST_OBSERVED
        r_np = CheckResult(check_id="c", value=0.5, anchored=0.5, samples=10, match_outcome=MATCH_NOT_PERFORMED,
                           sides_present={"orig": True, "gen": True})
        assert assign_status(_check(scope="instance"), r_np) == (ST_UNRESOLVED, "matching_not_performed")
        assert assign_status(_check(scope="instance", construct=PP, metric="cng_transition_legality", sides="candidate"), r)[0] == ST_OBSERVED
        r.match_outcome = MATCH_AMBIGUOUS
        assert assign_status(_check(scope="instance"), r)[0] == ST_UNRESOLVED

    def test_presence_check_reads_absence_as_outcome(self):
        r = CheckResult(check_id="c", value=0.0, anchored=0.0, samples=10, match_outcome=MATCH_UNMATCHED_GEN,
                        sides_present={"orig": True, "gen": True})
        c = _check(scope="instance", metric="object_presence_f1", presence_check=True)
        assert assign_status(c, r)[0] == ST_OBSERVED
        assert apply_status(c, r).verdict == "fail"

    def test_min_samples(self):
        r = CheckResult(check_id="c", value=0.5, anchored=0.5, samples=2, sides_present={"orig": True, "gen": True})
        assert assign_status(_check(scope="global", min_samples=4), r)[0] == ST_UNRESOLVED

    def test_pp_skill_needs_candidate_instance_and_determinate_verdict(self):
        c = Check(id="s", phenomenon="p", construct=PP, kind="skill", skill="object_permanence",
                  skill_mode="candidate_verdict", scope="instance", sides="candidate", min_samples=1)
        r = CheckResult(check_id="s", value=1.0, anchored=1.0, samples=5, sides_present={"gen": True},
                        detail={"verdict": "consistent", "instance_present": False})
        assert assign_status(c, r) == (ST_UNRESOLVED, "instance_absent_on_candidate")
        # a missing candidate cache is unavailable, not unresolved
        r = CheckResult(check_id="s", value=1.0, anchored=1.0, samples=5, sides_present={"gen": False},
                        detail={"verdict": "consistent", "instance_present": True})
        assert assign_status(c, r)[0] == ST_UNAVAILABLE
        r = CheckResult(check_id="s", value=None, samples=5, sides_present={"gen": True}, detail={"verdict": "indeterminate"})
        assert assign_status(c, r)[0] == ST_UNRESOLVED
        r = CheckResult(check_id="s", value=1.0, anchored=1.0, samples=5, sides_present={"gen": True}, detail={"verdict": "consistent"})
        assert assign_status(c, r)[0] == ST_OBSERVED

    def test_verdict_thresholds(self):
        c = _check(scope="global")
        for val, verdict in ((0.9, "pass"), (0.5, "partial"), (0.1, "fail")):
            r = CheckResult(check_id="c", value=val, anchored=val, samples=10, sides_present={"orig": True, "gen": True})
            assert apply_status(c, r).verdict == verdict

    def test_absence_propagation(self, manifests):
        agenda = EvaluationAgenda(segment="s")
        agenda.phenomena = [Phenomenon(id="p", type="state_change", construct=RF, weight=1.0)]
        presence = _check("pres", metric="object_presence_f1", scope="instance", objects=[["cup_1"]],
                          presence_check=True, group_weight=0.5, dependency_group="g1")
        other = _check("geo", metric="geometric_agreement", scope="instance", objects=[["cup_1"]],
                       group_weight=0.5, dependency_group="g2")
        agenda.checks = [presence, other]
        fz = freeze(agenda, {"pres": _discr(presence), "geo": _discr(other)}, manifests, "ev")
        results = {"pres": _res(presence, 0.0), "geo": _res(other, 0.8)}
        results["pres"].match_outcome = MATCH_UNMATCHED_GEN
        results["geo"].match_outcome = MATCH_UNMATCHED_GEN
        untested = propagate_instance_absence(fz, results)
        assert untested == [] and results["pres"].status == ST_OBSERVED and results["geo"].status == ST_UNRESOLVED
        # without a presence check the instance is flagged
        agenda.checks = [other]
        fz = freeze(agenda, {"geo": _discr(other)}, manifests, "ev")
        results = {"geo": _res(other, 0.8)}; results["geo"].match_outcome = MATCH_UNMATCHED_GEN
        assert propagate_instance_absence(fz, results) == ["cup_1"]


# ---------------------------------------------------------------------------
# skill dispatch by construct
# ---------------------------------------------------------------------------


def _skill_result(verdict, answer=None, status="success"):
    return skill_sweeper.CheckResult(check_id="x", skill="object_permanence", parameters={},
                                     execution_status=status, physics_verdict=verdict, answer=answer)


class TestSkillDispatch:
    def test_candidate_verdict_vs_agreement_on_same_facts(self):
        orig, gen = _skill_result("violated"), _skill_result("violated")
        assert skill_value_candidate(gen)[0] == 0.0            # PP: the candidate breaks the law
        assert skill_value_agreement(orig, gen)[0] == 1.0      # RF: it agrees with the original
        orig, gen = _skill_result("consistent"), _skill_result("violated")
        assert skill_value_candidate(gen)[0] == 0.0 and skill_value_agreement(orig, gen)[0] == 0.0
        orig, gen = _skill_result("consistent"), _skill_result("consistent")
        assert skill_value_candidate(gen)[0] == 1.0 and skill_value_agreement(orig, gen)[0] == 1.0

    def test_indeterminate_is_none(self):
        assert skill_value_candidate(_skill_result("indeterminate"))[0] is None
        assert skill_value_agreement(_skill_result("consistent"), _skill_result("indeterminate"))[0] is None
        assert skill_value_agreement(None, _skill_result("consistent"))[0] is None


class TestSubstantiallyEqual:
    def test_check_weight_change_is_a_change(self, manifests, inventory):
        a = parse_agenda(sample_agenda_dict(), "s", manifests, inventory)
        d = sample_agenda_dict()
        d["checks"][0]["member_weight"], d["checks"][1]["member_weight"] = 0.9, 0.1
        b = parse_agenda(d, "s", manifests, inventory)
        assert b.valid and not a.substantially_equal(b)
        assert a.substantially_equal(parse_agenda(sample_agenda_dict(), "s", manifests, inventory))
