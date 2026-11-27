"""End-to-end smoke tests for the Plan → Observe → Reflect loop with a
stubbed runner — no vLLM/torch required.

These exercise the runtime paths the unit tests cannot: prompt rendering
against the real YAML templates, the schema-retry flow, validity-first
best-of-iterations selection, and the temporal rollout's guarantee that an
invalid step never becomes autoregressive context.
"""

import json

from anticipation.config import ConfidenceConfig, RefineConfig
from anticipation.forecast.pipeline.loop import (
    LevelSpec,
    run_level,
    run_temporal_rollout,
)


class StubRunner:
    """Scripted VLM runner: pops canned responses per query/yes_no call."""

    vlm_model = "stub"

    def __init__(self, responses, yes_no_vals=None):
        self.responses = list(responses)
        self.yes_vals = list(yes_no_vals or [])
        self.prompts = []
        self.yes_no_prompts = []

    def query(self, prompt, frames=None):
        self.prompts.append(prompt)
        return self.responses.pop(0) if self.responses else ""

    def yes_no(self, prompt, frames=None):
        self.yes_no_prompts.append(prompt)
        return self.yes_vals.pop(0) if self.yes_vals else None

    def sample(self, prompt, frames=None, k=5, temperature=0.7, top_p=0.95):
        return []


class StubCache:
    """Minimal ThinkingCache stand-in (slots + thoughts)."""

    def __init__(self):
        self.slots = {}
        self.thoughts = []

    def read_slot(self, name, default=None):
        return self.slots.get(name, default)

    def write_slot(self, name, value, confidence=None, stage=None):
        self.slots[name] = value

    def append_thought(self, stage, role, payload, confidence=None):
        self.thoughts.append({"stage": stage, "role": role,
                              "payload": payload, "confidence": confidence})

    def has(self, name):
        return name in self.slots

    def essence(self):
        return {"will_fail": True, "mishap_type": "fall",
                "anticipated_outcome": "person falls"}


EVENT_SPEC = LevelSpec(
    name="event", subobj_key="event_prediction",
    prompt_file="level1_event", label="event prediction",
    context_fn=lambda det, cache, ess: "test context",
)

SG_SPEC = LevelSpec(
    name="scene_graph", subobj_key="scene_graph_anticipation",
    prompt_file="level3_scenegraph", label="scene graph",
    context_fn=lambda det, cache, ess: "test context",
)

_GRAPH = json.dumps({
    "nodes": [{"id": "o1", "label": "cup"}, {"id": "o2", "label": "table"}],
    "edges": [{"subject": "o1", "predicate": "on", "object": "o2"}],
    "edge_deltas": [],
})

CONF_OFF = ConfidenceConfig(logit=False, sampling=False)


class TestRunLevelValiditySelection:
    def test_invalid_iteration_never_beats_valid(self):
        # iter 0: {} twice (observe + schema retry) → invalid, conf 0.0
        # iter 1: valid event → P(Yes)=0.9 → must win.
        runner = StubRunner(
            responses=["the plan", "{}", "{}", '{"event": "person slips"}'],
            yes_no_vals=[0.9],
        )
        cache = StubCache()
        refine = RefineConfig(enabled=True, max_iters=2, threshold=0.95,
                              verify=True, critique=True, replan=True)
        estimate, breakdown, trace = run_level(
            runner, [], EVENT_SPEC, cache, CONF_OFF, refine)
        assert estimate == {"event": "person slips"}
        assert breakdown["combined"] == 0.9
        assert breakdown["valid"] is True
        assert [t["valid"] for t in trace] == [False, True]
        # The invalid iteration was scored 0.0, not endorsed by the probe.
        assert trace[0]["combined"] == 0.0 and trace[0]["logit"] is None
        # Deterministic schema critique was recorded as a reflect thought.
        reflects = [t for t in cache.thoughts if t["role"] == "reflect"]
        assert reflects and reflects[0]["payload"]["deterministic"] is True

    def test_all_invalid_stores_empty_at_zero(self):
        # Every observe returns junk → the slot must hold {} at confidence 0,
        # never the junk dict (which used to win at P(Yes)~0.99).
        runner = StubRunner(
            responses=["the plan"] + ['{"foo": 1}'] * 4, yes_no_vals=[0.99])
        cache = StubCache()
        refine = RefineConfig(enabled=True, max_iters=2, threshold=0.6,
                              verify=True, critique=True, replan=True)
        estimate, breakdown, _ = run_level(
            runner, [], EVENT_SPEC, cache, CONF_OFF, refine)
        assert estimate == {}
        assert breakdown["combined"] == 0.0
        assert cache.slots["event"] == {}
        # The P(True) probe was never consulted for the junk.
        assert runner.yes_vals == [0.99]

    def test_replan_fires_on_valid_low_confidence(self):
        # Valid but low-confidence estimate → critique + replan + re-observe.
        runner = StubRunner(
            responses=["plan A", '{"event": "a"}', "the critique",
                       "plan B", '{"event": "b"}'],
            yes_no_vals=[0.1, 0.9],
        )
        cache = StubCache()
        refine = RefineConfig(enabled=True, max_iters=2, threshold=0.6,
                              verify=True, critique=True, replan=True)
        estimate, breakdown, _ = run_level(
            runner, [], EVENT_SPEC, cache, CONF_OFF, refine)
        assert estimate == {"event": "b"} and breakdown["combined"] == 0.9
        replans = [t for t in cache.thoughts if t["role"] == "replan"]
        assert len(replans) == 1 and replans[0]["payload"]["plan"] == "plan B"


class TestTemporalRolloutRobustness:
    def _cache(self, k=2):
        cache = StubCache()
        cache.slots["rollout_spec"] = {
            "fps": 3.0, "K": k,
            "timestamps": [round((i + 1) / 3.0, 4) for i in range(k)],
        }
        return cache

    def test_invalid_step_never_becomes_prev_context(self):
        # Step 0 fails twice (observe + schema retry) → empty frame, conf 0.
        # Step 1 is valid.  The step-1 prompt must NOT contain step-0 junk.
        cache = self._cache(k=2)
        cache.slots["observed_graph"] = {
            "note": "OBSERVED state at the decision point (PNR)",
            "nodes": [{"id": "o1", "label": "cup"}], "edges": [],
        }
        runner = StubRunner(
            responses=["the plan", '{"junk": 1}', '{"junk": 1}', _GRAPH],
            yes_no_vals=[0.8],
        )
        refine = RefineConfig(enabled=False, max_iters=3, threshold=0.6,
                              verify=True, critique=True, replan=True)
        result, breakdown, trace = run_temporal_rollout(
            runner, [], SG_SPEC, cache, CONF_OFF, refine)

        assert result["n_frames"] == 2
        assert result["frames"][0]["nodes"] == []          # empty, not junk
        assert result["frames"][0]["confidence"] == 0.0
        assert result["frames"][1]["nodes"]                # the valid step
        assert trace[0]["valid"] is False and trace[1]["valid"] is True
        agg = breakdown["aggregation"]
        assert agg["valid_frames"] == 1 and agg["K"] == 2

        # Step 0's prompts saw the OBSERVED baseline; step 1 (4th query:
        # plan, step0, schema-retry, step1) must still see the baseline —
        # never the junk — as its previous-frame context.
        step1_prompt = runner.prompts[3]
        assert "OBSERVED state at the decision point" in step1_prompt
        assert "junk" not in step1_prompt

    def test_fully_valid_rollout_scores_with_coverage(self):
        cache = self._cache(k=2)
        runner = StubRunner(responses=["the plan", _GRAPH, _GRAPH],
                            yes_no_vals=[0.8, 0.6])
        refine = RefineConfig(enabled=False, max_iters=3, threshold=0.6,
                              verify=True, critique=True, replan=True)
        result, breakdown, _ = run_temporal_rollout(
            runner, [], SG_SPEC, cache, CONF_OFF, refine)
        agg = breakdown["aggregation"]
        assert agg["valid_frames"] == 2 and agg["signal_coverage"] == 1.0
        # base 0.7, consistency 1.0, transition 1.0 → 0.75*0.7 + 0.25*1.0
        assert abs(breakdown["combined"] - 0.775) < 1e-6

    def test_rollout_verifier_receives_plan_and_prev_state(self):
        # The P(True) probe at step 2 must carry the trajectory plan and the
        # previous predicted frame — parity with the critique path.
        cache = self._cache(k=2)
        runner = StubRunner(responses=["the trajectory plan", _GRAPH, _GRAPH],
                            yes_no_vals=[0.8, 0.6])
        refine = RefineConfig(enabled=False, max_iters=3, threshold=0.6,
                              verify=True, critique=True, replan=True)
        run_temporal_rollout(runner, [], SG_SPEC, cache, CONF_OFF, refine)
        assert len(runner.yes_no_prompts) == 2
        step2_verify = runner.yes_no_prompts[1]
        assert "the trajectory plan" in step2_verify
        assert '"cup"' in step2_verify        # prev frame graph is embedded

    def test_blind_refinement_clamped_to_single_pass(self):
        # refine.enabled with verify=False and sampling=False has no ranking
        # signal — the loop must clamp to ONE observation per step instead of
        # burning max_iters on unrankable candidates.
        cache = self._cache(k=1)
        runner = StubRunner(responses=["the plan", _GRAPH, _GRAPH, _GRAPH])
        refine = RefineConfig(enabled=True, max_iters=3, threshold=0.6,
                              verify=False, critique=True, replan=True)
        _, breakdown, trace = run_temporal_rollout(
            runner, [], SG_SPEC, cache, CONF_OFF, refine)
        # plan + exactly one rollout query — not three.
        assert len(runner.prompts) == 2
        assert len(trace[0]["iterations"]) == 1

    def test_consistency_check_can_be_disabled(self):
        from anticipation.config import TemporalRolloutConfig
        cache = self._cache(k=2)
        runner = StubRunner(responses=["the plan", _GRAPH, _GRAPH],
                            yes_no_vals=[0.8, 0.6])
        refine = RefineConfig(enabled=False, max_iters=3, threshold=0.6,
                              verify=True, critique=True, replan=True)
        tc = TemporalRolloutConfig(temporal_consistency_check=False)
        _, breakdown, _ = run_temporal_rollout(
            runner, [], SG_SPEC, cache, CONF_OFF, refine, temporal_cfg=tc)
        assert breakdown["consistency"] is None
        assert breakdown["transition"] is None
        assert abs(breakdown["combined"] - 0.7) < 1e-6   # base only
