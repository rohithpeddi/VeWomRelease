"""Tests for the validation gate ported to the non-agent pipelines.

Cascaded (three-phase chain) and single-pass zero-shot now share the agent
loop's contract: junk/`{}` responses are schema-validated, retried once with
a deterministic critique (cascaded), never fed back as autoregressive
context, and files that are empty/hollow are refused instead of written.
"""

import json

from anticipation.common.singlepass_pipeline import _quality
from anticipation.common.zeroshot_pipeline import (
    _run_event_phase,
    _run_interaction_rollout,
    _run_scene_graph_rollout,
)
from anticipation.config import ConfidenceConfig


class StubRunner:
    """Scripted VLM runner: pops canned responses per query call."""

    vlm_model = "stub"

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def query(self, prompt, frames=None):
        self.prompts.append(prompt)
        return self.responses.pop(0) if self.responses else ""

    def query_with_logprobs(self, prompt, frames=None):
        return self.query(prompt, frames), None


CONF_OFF = ConfidenceConfig(logit=False, sampling=False)

_SPEC_K2 = {"fps": 3.0, "K": 2, "timestamps": [0.333, 0.667]}

_GRAPH = json.dumps({
    "nodes": [{"id": "o1", "label": "cup"}, {"id": "o2", "label": "table"}],
    "edges": [{"subject": "o1", "predicate": "on", "object": "o2"}],
    "edge_deltas": [],
})

_INTERACTION = json.dumps({
    "interactions": [{"verb": "pour", "primary_object": "milk",
                      "tool_object": "cup", "destination": "table",
                      "state_change_type": "transfer/pour",
                      "final_state": "spilled"}],
})


class TestCascadedEventGate:
    def test_invalid_event_retried_then_valid(self):
        runner = StubRunner(['{"foo": 1}', '{"event_prediction": {"event": "slips"}}'])
        (_, event_dict, _, _, effective_prompt, ok) = _run_event_phase(
            runner, CONF_OFF, [], "frames", "ctx", "")
        assert ok and event_dict == {"event": "slips"}
        # The retry prompt carried the deterministic schema critique.
        assert "INVALID" in runner.prompts[1]
        # The returned prompt is the one that PRODUCED the retained answer —
        # confidence sampling must resample the retry distribution.
        assert effective_prompt == runner.prompts[1]

    def test_effective_prompt_is_original_without_retry(self):
        runner = StubRunner(['{"event_prediction": {"event": "slips"}}'])
        (_, _, _, _, effective_prompt, ok) = _run_event_phase(
            runner, CONF_OFF, [], "frames", "ctx", "")
        assert ok and effective_prompt == runner.prompts[0]

    def test_invalid_event_after_retry_flagged(self):
        runner = StubRunner(["{}", "{}"])
        (_, _, _, _, _, ok) = _run_event_phase(
            runner, CONF_OFF, [], "frames", "ctx", "")
        assert not ok


class TestCascadedRolloutGate:
    def test_invalid_step_retried_and_kept_out_of_prev_context(self):
        # Step 1: junk twice (initial + schema retry) → empty frame;
        # step 2: valid.  Step 2's prompt must NOT contain step-1 junk.
        runner = StubRunner(['{"junk": 1}', '{"junk": 1}', _INTERACTION])
        result = _run_interaction_rollout(
            runner, CONF_OFF, [], "frames", "det", "event", "", _SPEC_K2)
        assert result["valid_frames"] == 1
        assert result["frames"][0]["interactions"] == []
        assert result["frames"][0]["confidence"] == 0.0
        assert result["frames"][1]["verb"] == "pour"
        step2_prompt = runner.prompts[2]
        assert "junk" not in step2_prompt
        assert "(none — first future frame)" in step2_prompt

    def test_bare_array_healed(self):
        # A bare top-level array is a valid answer, not a parse failure.
        bare = json.dumps([{"verb": "pour", "primary_object": "milk"}])
        runner = StubRunner([bare, bare])
        result = _run_interaction_rollout(
            runner, CONF_OFF, [], "frames", "det", "event", "", _SPEC_K2)
        assert result["valid_frames"] == 2
        assert result["parse_failures"] == 0

    def test_scene_graph_invalid_step_gate(self):
        runner = StubRunner(["{}", "{}", _GRAPH])
        result = _run_scene_graph_rollout(
            runner, CONF_OFF, [], "frames", "det", "event", "inter", "",
            _SPEC_K2)
        assert result["valid_frames"] == 1
        assert result["frames"][0]["nodes"] == []
        assert result["frames"][1]["nodes"]
        assert "(none — first future frame)" in runner.prompts[2]


class TestSinglePassQuality:
    def _result(self, event, int_frames, sg_frames):
        return {"event_prediction": event,
                "interaction_frames": int_frames,
                "scene_graph_frames": sg_frames}

    def _meta(self, requested, capped=0):
        return {"frames_requested": requested,
                "frames_capped_by_max_windows": capped}

    def test_valid_result(self):
        q = _quality(
            self._result(
                {"event": "slips"},
                [{"interactions": [{"verb": "slip", "primary_object": "man"}]}] * 2,
                [{"nodes": [{"id": "o1", "label": "man"}], "edges": []}] * 2,
            ),
            self._meta(2),
        )
        assert q["event"]["valid"]
        assert q["interaction"]["fraction"] == 1.0
        assert q["scene_graph"]["fraction"] == 1.0

    def test_padded_empty_frames_count_against(self):
        q = _quality(
            self._result({"event": "slips"},
                         [{"interactions": []}] * 4, [{"nodes": []}] * 4),
            self._meta(4),
        )
        assert q["interaction"]["fraction"] == 0.0
        assert q["scene_graph"]["fraction"] == 0.0

    def test_capped_frames_not_counted_against(self):
        # 10 requested, 6 capped by max_windows → denominator 4.
        frames = [{"interactions": [{"verb": "slip", "primary_object": "man"}]}] * 4
        sg = [{"nodes": [{"id": "o1", "label": "man"}], "edges": []}] * 4
        q = _quality(self._result({"event": "slips"}, frames, sg),
                     self._meta(10, capped=6))
        assert q["interaction"]["attempted"] == 4
        assert q["interaction"]["fraction"] == 1.0

    def test_string_event_accepted(self):
        q = _quality(self._result("the person slips", [], []), self._meta(0))
        assert q["event"]["valid"]

    def test_empty_event_invalid(self):
        q = _quality(self._result({}, [], []), self._meta(0))
        assert not q["event"]["valid"]
