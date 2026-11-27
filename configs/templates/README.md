# Global Prediction / Ground-Truth Template

This folder holds the **single schema** shared by model predictions and ground-truth
annotations for the anticipation benchmark.

| File | Purpose |
|---|---|
| `global_prediction_template.json` | Canonical **empty** object — copy this to start a new annotation. |
| `global_prediction_example.json` | A **filled** example (CaptainCook pour → spill) showing the intended granularity. |

The authoritative definition is the `GlobalPrediction` dataclass in
[`anticipation/schema/global_schema.py`](../../anticipation/schema/global_schema.py).
`global_prediction_template.json` is generated from `global_template()`, so if you change the
dataclass, regenerate the template:

```bash
python -c "import json; from anticipation.common.schema.global_schema import global_template; \
print(json.dumps(global_template(), indent=2))" > configs/templates/global_prediction_template.json
```

## One object → four tasks

Both evaluation modes (`zero_shot`, `model_tools`) emit this object, and each task's
evaluator extracts exactly one sub-object:

| Task | Sub-object key | Key fields |
|---|---|---|
| 1. Mishap Recognition | `mishap` | `will_fail` (binary head), `mishap_type`, `mishap_description` (rich, downstream-usable), `confidence` |
| 2. Event Prediction | `event_prediction` | `event` (activity-level NL), `time_horizon` |
| 3. Interaction Anticipation | `interaction_anticipation` | `fps`, `n_frames`, `frames[]` (temporal sequence of `{verb, primary_object, tool_object, destination, state_change_type, final_state}`); top-level fields mirror `frames[0]` |
| 4. Scene Graph Anticipation | `scene_graph_anticipation` | `fps`, `n_frames`, `frames[]` (temporal sequence of `{nodes, edges, edge_deltas}`); top-level `nodes`/`edges` mirror `frames[0]` |

`interaction_anticipation.state_change_type` should be drawn from
`anticipation/schema/event_taxonomy.py::STATE_CHANGE_TYPES`; `verb` from `VERB_TAXONOMY`.

Both interaction and scene graph anticipation use an **autoregressive temporal
rollout** at ``fps`` (default 3 fps) from the decision point to the event end.
Each ``frames[]`` entry is a complete prediction at one future timestamp.
Top-level fields mirror ``frames[0]`` for backward-compatible single-step scoring.

## Ground-truth files

GT lives in `dataloader/annotations/anticipation/<dataset>_event_labels.json` with the shape:

```json
{
  "schema_version": "2.0",
  "dataset": "captaincook",
  "num_annotations": 1,
  "annotations": {
    "ood_captaincook_54_seg0": { /* a GlobalPrediction object (provenance fields blank) */ }
  }
}
```

Populate these via the Gemini-Omni auto-label + manual-correction pass (future GT track).
Provenance fields (`mode`, `vlm_model`, `tools_used`, `stage_context`, `raw_response`) stay
empty in GT; only the four task sub-objects + identity fields are scored.
