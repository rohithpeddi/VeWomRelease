"""A category's floor rests on the rules that COULD look, and blindness must still cost.

§3.6 derives a threshold per rule and a floor distribution per category, and takes observability
"per category from each rule's `requires`".  r0.6 required EVERY rule of a category to have
looked before the category could be measured.  On real caches that was absolute: with
`instance_appearance` never generated and `material_classifier_windows` unimplemented, six of the
eight categories could never be measured and `anomaly_quality` rested on C6 alone -- while C4 and
C7 were disqualified by a single rule out of four.

The danger in relaxing it is certifying a category on a partially-blind annotator.  These tests
pin the property that makes the relaxation safe: a rule that could not look still contributes its
blindness as unknown mass, so losing a cache can only ever WIDEN a category's interval, never
improve its headline.
"""

from typing import Any, Dict

import pytest

from evaluation.agentic_pro.taxonomy import CATEGORIES as CATEGORIES_ALL
from evaluation.tests.test_agentic_pro_runner import (  # noqa: F401  (tree is a fixture)
    FakeModel, build, run_all, tree,
)

CACHES = ["contact_detector", "depth_estimator", "object_tracker"]


def _coverage(tree_: Dict[str, Any], runner) -> Dict[str, Any]:
    from evaluation.agentic_pro.runner import build_view
    cfg = runner.cfg
    orig = build_view(cfg, "seg_x", "o", tree_["orig"], "original", 0, 0.0)
    banks = [build_view(cfg, "seg_x", "b1", tree_["bank"], "original", 0, 0.0)]
    pset, thr = runner.bootstrap("seg_x", orig, banks)
    thr = runner.annotate_bank("seg_x", banks, pset, thr)
    return thr.calibration_coverage


def test_a_partially_blind_category_is_still_measured(tree):
    """The point of the change: some rules blind must not silence the whole category."""
    cov = _coverage(tree, build(tree, model=FakeModel()))
    per_cat = cov["per_category"]
    for c in CATEGORIES_ALL:
        assert set(per_cat[c]) >= {"rules_measured", "rules_blind", "partial"}

    partial = [c for c in CATEGORIES_ALL if per_cat[c]["partial"]]
    for c in partial:
        assert per_cat[c]["tool_looked"] is True, (
            f"{c} has rules that looked; the floor must rest on them")


def test_a_category_with_no_rule_that_looked_is_never_measured(tree):
    """The half of the old rule that must survive: NO sight is still no floor."""
    cov = _coverage(tree, build(tree, model=FakeModel()))
    for c, row in cov["per_category"].items():
        if row["has_tool_rules"] and not row["rules_measured"]:
            assert row["tool_looked"] is False
            assert row["measured"] is False, (
                f"{c} had no rule that could look anywhere in the bank; it has no floor")


def test_blind_rules_are_named_not_just_counted(tree):
    """A reader must be able to see WHICH rule was blind, or 'partial' is unauditable."""
    cov = _coverage(tree, build(tree, model=FakeModel()))
    for c, row in cov["per_category"].items():
        assert isinstance(row["rules_blind"], list)
        assert isinstance(row["rules_measured"], list)
        assert not (set(row["rules_blind"]) & set(row["rules_measured"])), (
            "a rule that looked on any bank video is not blind")


@pytest.mark.parametrize("cache", CACHES)
def test_losing_a_cache_never_improves_a_headline(tree, cache):
    """The safety property of the whole relaxation.

    Measuring a category from only the rules that could look must not let a missing cache buy a
    better score.  Whatever the blind rules would have said, their mass stays unknown, so every
    interval can only widen.
    """
    base = run_all(tree, build(tree, model=FakeModel()))

    degraded_tree = dict(tree)
    degraded_tree["out"] = tree["out"].parent / f"out_{cache}"
    target = tree["gen"] / f"{cache}.json"
    if not target.exists():
        pytest.skip(f"{cache} not in the fixture tree")
    target.unlink()
    degraded = run_all(degraded_tree, build(degraded_tree, model=FakeModel()))

    for c in CATEGORIES_ALL:
        b = base["per_video"]["rate_gen"].get(c)
        d = degraded["per_video"]["rate_gen"].get(c)
        if not b or not d:
            continue
        # rate_gen is lower-is-better, so its headline is the UPPER endpoint: losing evidence
        # must never pull that endpoint down
        assert d["upper"] >= b["upper"] - 1e-9, (
            f"{c}: deleting {cache} improved the headline from {b['upper']} to {d['upper']}")
        assert (d["upper"] - d["lower"]) >= (b["upper"] - b["lower"]) - 1e-9, (
            f"{c}: deleting {cache} narrowed the interval")
