"""A malformed Verifier reply is a missing observation, never a crash of the whole runner.

Full run 1 (2026-11-23): replies with ``"sides": {"A": "<text>"}`` raised AttributeError in
``parse_observation`` and killed 6 of the first 63 agenda builds.
"""
import pytest

from evaluation.agentic.parser import parse_feedback_items, parse_observation


@pytest.mark.parametrize("raw", [
    '{"sides": {"A": "the cup falls", "B": {"summary": "the cup stays", "cites": ["e1"]}}, "outcome": "different"}',
    '{"sides": "both show a cup", "outcome": "same"}',
    '{"sides": [{"summary": "x"}], "outcome": "same"}',
    '{"sides": {"A": ["e1"], "B": null}}',
])
def test_malformed_sides_do_not_crash(raw):
    obs = parse_observation(raw, "c1", {"e1"}, {"e1": "o1"}, "gen_left")
    assert set(obs.sides) <= {"orig", "gen"}
    for side in obs.sides.values():
        assert isinstance(side["summary"], str) and isinstance(side["cites"], list)


def test_a_well_formed_side_is_unchanged():
    raw = '{"sides": {"A": "text", "B": {"summary": "the cup stays", "cites": ["e1"]}}, "outcome": "different"}'
    obs = parse_observation(raw, "c1", {"e1"}, {"e1": "o1"}, "gen_left")   # A = gen, B = orig
    assert obs.sides["orig"] == {"summary": "the cup stays", "cites": ["o1"]}
    assert obs.sides["gen"] == {"summary": "", "cites": []}
    assert obs.outcome == "different"


def test_feedback_suggest_that_is_not_an_object_is_dropped():
    items = [{"type": "t", "evidence": ["e1"], "suggest": "add a check"}]
    out = parse_feedback_items(items, {"e1"}, ["t"], "task", "c1")
    assert len(out) == 1 and out[0].suggest == {}
