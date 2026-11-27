# Anticipation — Architecture & Setup

This document describes the **Anticipation** pipeline: forecasting *what* will go
wrong next, hierarchically (events → interactions → scene graphs), seeded by the
**Early Detection** output. It is **Part 2** of a two-part subsystem; **Part 1**
([`EARLY_DETECTION.md`](EARLY_DETECTION.md)) detects *that* something is going
wrong. For commands, see [`RUN_ANTICIPATION.md`](RUN_ANTICIPATION.md).

> **Status.** Implemented. The former single `anticipation/` staged pipeline is
> split into `detection/` + `forecast/` over a shared `common/`; the module paths
> below are the live layout.

Paths are written relative to the repo root; this doc lives in `setup/`.

📐 **Diagrams:** [ANTICIPATION_DIAGRAMS.md](ANTICIPATION_DIAGRAMS.md) draws every
section below — the detection handoff, the L1→L2→L3 cascade, the plan/observe/
reflect loop, the temporal rollout, the timestamp spec, and the ground-truth
passes. Part 1's drawings are in
[EARLY_DETECTION_DIAGRAMS.md](EARLY_DETECTION_DIAGRAMS.md).

---

## 1. Detection → Anticipation

Anticipation **extends** detection: it takes the *essence of the problematic
error* (what's about to fail, which rules are violated, the consequence
projection) and forecasts the future at three levels of granularity. The two
pipelines communicate through a **dual-cache** design: detection writes to a
detection ThinkingCache, and anticipation reads from it while writing its own
reasoning to an anticipation-native cache:

```
   ┌─────────────────┐        ┌──────────────────────────────────────────────┐
   │ EARLY DETECTION │─writes─▶   Detection Cache: scene, physics_rules,     │
   │  (Part 1)       │        │   mishap, p2c_reasoning, essence              │
   └─────────────────┘        └───────────────────┬──────────────────────────┘
                                                   │ reads essence + scene
                                                   ▼
   ┌──────────────────────────────────────────────────────────────────────────┐
   │  ANTICIPATION  (Part 2, hierarchical, coarse → fine)                       │
   │    L1 event       — scene-level plan  ──┐                                  │
   │    L2 interaction — object-level plan ──┤ each: PLAN → OBSERVE → REFLECT   │
   │    L3 scene_graph — relational plan   ──┘                                  │
   │                                           writes to Anticipation Cache     │
   └──────────────────────────────────────────────────────────────────────────┘
```

Anticipation fills the three **Textual Anticipation** sub-objects; detection fills
`mishap`. Both emit the same `GlobalPrediction`.

---

## 2. The unified prediction schema

A single per-segment object covers all tasks. The dataclass is
[`anticipation/common/schema/global_schema.py`](../anticipation/common/schema/global_schema.py);
the canonical empty form is mirrored at
[`configs/templates/global_prediction_template.json`](../configs/templates/global_prediction_template.json).

```
GlobalPrediction
├── identity:   video_id, segment_id, dataset, horizon
├── provenance: mode, vlm_model, reasoning, tools_used, stage_context, raw_response
└── tasks:
    ├── mishap:                   will_fail, mishap_type, mishap_description, confidence   ← Detection
    ├── event_prediction:         event, time_horizon, confidence                        ← Anticipation L1
    ├── interaction_anticipation: fps, n_frames, frames[{frame_index, timestamp_sec,     ← Anticipation L2
    │                             interactions[{verb, primary_object, tool_object,          (TEMPORAL)
    │                             destination, state_change_type, final_state}],
    │                             verb, …, final_state (mirror of interactions[0]),
    │                             confidence}],
    │                             interactions, verb, … (mirror of frames[0]), confidence
    └── scene_graph_anticipation: fps, n_frames, frames[{frame_index, timestamp_sec, ← Anticipation L3
                                  nodes, edges, edge_deltas, confidence}],            (TEMPORAL)
                                  nodes, edges (mirror of frames[0]), confidence
```

Both L2 and L3 are **temporal**: `frames[]` is a rollout of K steps at `fps` from
the decision point to the event end (§5). Top-level fields mirror `frames[0]` so
single-step scoring still works. Ground-truth files use the identical schema, so
prediction ↔ GT scoring is field-by-field. `interaction_anticipation.state_change_type`
/ `verb` are drawn from [`event_taxonomy.py`](../anticipation/common/schema/event_taxonomy.py).

Two schema invariants (`global_schema.py`):

- **Multi-interaction frames.** Each L2 frame carries an `interactions` **list**
  — one tuple per distinct concurrent interaction (primary/most salient first,
  plus unintended ones such as a substance spilling from a lifted container;
  clipped at 8 per frame in the forecast). The flat fields (`verb`,
  `primary_object`, …) are a **derived mirror of `interactions[0]`** — the old
  flat single-tuple shape is *not* accepted as input (`normalize_interactions`);
  the response boundary heals bare arrays / flat tuples into the list shape.
- **No geometry on predicted nodes.** Anticipated scene-graph nodes are stripped
  of `bbox`/position keys (`strip_node_geometry`) — future positions cannot be
  localized; only objects + relations are scored. Ground-truth nodes (a hosted
  model looking at the real frames) *keep* their `bbox`.

---

## 3. Modes

| Mode | Output subdir (method) | File `mode` | What runs | Fills |
|---|---|---|---|---|
| `zero_shot` | `anticipation/zero_shot` | `zero_shot` | **single-pass**: one prompt asks for the COMPLETE prediction (mishap + event + K-frame interaction and scene-graph rollouts) in one JSON generation; long rollouts are emitted in `single_pass.window`-sized windows (continuations resume the same generation). No detection input, no stage chaining (`singlepass_pipeline.py`). | mishap + the three textual sub-objects |
| `cascaded` | `anticipation/cascaded` | `cascaded` | three-phase temporal rollout: (1) event single call, (2) K interaction rollout calls, (3) K scene graph rollout calls — conditioned on detection cache (`zeroshot_pipeline.run_anticipation_segment`) | the three textual sub-objects (event, interaction, scene_graph) |
| `agent` | `anticipation/agent` | `anticipation` | L1 single → L2 temporal rollout → L3 temporal rollout, each with plan/observe/reflect | the three textual sub-objects |
| `re_zero_shot` | `anticipation/ReZeroShot` | `zero_shot` | fixed-pipeline rerun of `zero_shot` (fresh caches, new tree) | mishap + the three textual sub-objects |
| `re_cascaded` | `anticipation/ReCascaded` | `cascaded` | fixed-pipeline rerun of `cascaded` (dual-cache: reads `detection/zero_shot`, writes its own scratchpad) | the three textual sub-objects |
| `re_agent` | `anticipation/ReAgent` | `anticipation` | agent with the Plan → Observe → **Reflect** loop forced on (fresh caches, new tree) | the three textual sub-objects |

The `Re*` trees are the **post-validation-overhaul reruns**: identical runners,
fresh output trees and anticipation-side thinking caches, so fixed-pipeline
results sit beside the legacy columns. **Detection is never re-run** — every
mode reads the existing detection caches read-only, which is what isolates the
anticipation-pipeline changes. `re_zero_shot` / `re_cascaded` do *not* force the
reflect loop; only `re_agent` does (via the driver's
`mode_cfg_transforms["re_agent"]`, so the driver and the stamped file fingerprint
identically). `re_agent` is deliberately **not** in the default `modes` list —
it costs ~1.3–4× `agent` — so run it with an explicit `--mode re_agent`.

All three fill the same textual sub-objects. Both `cascaded` and `agent` produce
temporal sequences for interaction and scene graph, conditioned on the detection
essence; the `agent` mode adds the Plan → Observe → Reflect agentic loop with
verification/critique, while `cascaded` uses direct prompts. `cascaded` and
`agent` require detection to have been run first; `zero_shot` (single-pass) has
**no** detection prerequisite. (The historical `zero_shot` mode was the
three-phase chain — it is now named `cascaded`, freeing the `zero_shot` name for
the true single-pass baseline.)

### Single-pass (`zero_shot`) configuration

The single-pass mode emits the whole prediction in one generation, windowing
long rollouts so captaincook's K ≈ 570 fits the token budget
(`singlepass_pipeline.py`; prompts
`configs/prompts/anticipation/zeroshot/single_pass.yaml`):

```yaml
scripts:
  anticipation:
    single_pass:
      window: 24            # rollout timestamps emitted per generation
      max_new_tokens: 8192  # generation budget while this mode runs (overrides the global max_new_tokens)
      max_windows: 32       # hard cap on continuation calls per segment
```

Call 1 = mishap + event + window 1; each continuation resumes the SAME rollout
for the next `window` timestamps. A failed continuation stops the rollout early
(remaining frames left empty, recorded in `stage_context`) instead of failing
the segment. Confidences are the model's self-reported JSON values — the
grounded logit/sampling machinery is intentionally **not** run.

---

## 4. Conditioning on the detection essence

Anticipation does not start cold. In agent mode it opens **two** caches:

1. **Detection cache** (read-only) — opened under the `detection/agent` namespace,
   this is the cache written by `run_early_detection.py --mode agent`.
2. **Anticipation cache** (read-write) — opened under the `anticipation/agent`
   namespace, this is the pipeline's own scratchpad for L1/L2/L3 reasoning
   (`rollout_spec`, tool evidence, level slots + thoughts).

From the detection cache, the pipeline reads:

- **`essence()`** — `{will_fail, mishap_type, anticipated_outcome, violated_rules, consequence}`;
- **`scene`** + **`physics_rules`** — the scene perception that grounds planning.

In `cascaded` mode there is a single cache: both scripts share the
`detection/zero_shot` namespace (one file), so the same code works transparently.
(Single-pass `zero_shot` opens no detection cache at all.)

If the detection cache is absent (detection never ran), the pipeline either errors
or runs detection inline first, controlled by `forecast.require_detection` /
`forecast.run_detection_if_missing`. The essence is what makes anticipation
forecast *the specific failure* rather than a generic continuation: e.g. a detected
"balance violation → fall" seeds L1 "person loses balance and falls," L2 "hand
releases support → body drops," L3 "person–floor relation changes `standing_on` →
`fallen_on`."

### Perception-tool evidence (distilled overview + agentic drill-down)

Besides the essence, every level query carries **precomputed perception-tool
evidence** from the PNR-truncated context tool cache
(`paths.context_tool_cache_root`; enabled by `forecast.use_tool_context`).
The evidence flow is a three-step agentic loop, run **once per segment**:

```
1  OVERVIEW    all tools in tools_io.ALL_TOOLS summarized at the decision-point
   (free)      frames (forecast.tool_frames_back), then DISTILLED to the
               decision-relevant facts → cache slot `tool_evidence`
2  DRILL-DOWN  the model sees essence + overview + tool guide and may request
   (1 call)    the COMPLETE data of up to tool_detail_max_tools tools
               (prompt: anticipation/tool_detail.yaml) — request logged as a
               `tool_detail` thought (reason + tools loaded)
3  DETAIL      requested tools' full summaries loaded on demand
   (on demand) → cache slot `tool_evidence_detail`
```

**Distillation** (`tools_io.distill_evidence`) keeps what matters for an
imminent failure — the decision-point state plus the window deltas:
contacts `at_decision_point` / `new_in_window` / `lost_in_window`; the top
movers with `last_speed` + trend; the strongest spatial relations and which
newly formed; deduped scene-graph triplets; the object inventory. A char cap
(`tool_evidence_max_chars` / `tool_detail_max_chars`) is a rarely-hit backstop
— unbounded evidence rides on **every** rollout query and measurably degrades
small VLMs' JSON-format compliance.

Every level header is then assembled by `loop._augment_header` as:

```
<prior_video_context>                       (when frames were batch-summarized)
<level context header>                      (scene/essence/L1/L2 slots)
## PERCEPTION TOOL GUIDE …                  (configs/prompts/anticipation/tool_guide.yaml)
## TOOL EVIDENCE (…)                        (distilled overview, all tools)
## DETAILED TOOL EVIDENCE (…)               (full data the model requested)
```

The **tool guide** is a shared prompt block explaining each tool's distilled
output shape and how to weigh the evidence (trust tools over visual guesses
for contact/speed/geometry; the evidence stops at the decision point). It is
also injected into detection s3 (see `EARLY_DETECTION.md` §3).

---

## 5. Hierarchical anticipation (coarse → fine)

[`anticipation/forecast/pipeline/anticipation_pipeline.py`](../anticipation/forecast/pipeline/anticipation_pipeline.py)
runs three levels in order. **Each level conditions on the levels above it**, so
the cascade is coarse-to-fine and internally consistent.

| Level | Task | Planning altitude | Conditions on | Adds |
|---|---|---|---|---|
| **L1** | event | **scene-level** | essence + `scene` | the activity-level event that unfolds (single, text) |
| **L2** | interaction | **object-level + temporal** | L1 event + object inventory | locus object, verb, tool, destination, state-change — **K-step rollout** at fps |
| **L3** | scene_graph | **relational + temporal** | L1 + L2 + node set | a **K-step rollout** of future graphs, with relation deltas per step |

L1 is a single text prediction. **L2 and L3 are temporal** — they predict
autoregressively over K future timestamps (next subsection).

- **L1 — Event, scene-level**
  ([`level1_event.py`](../anticipation/forecast/pipeline/level1_event.py)). Plans over
  the whole scene: "given the anticipated failure and the scene, what event happens
  next?" Output → `event_prediction`; cached as slot `event`.
- **L2 — Interaction, object-level + temporal**
  ([`level2_interaction.py`](../anticipation/forecast/pipeline/level2_interaction.py)).
  Plans over objects: which object is the **locus of change**, via what
  `verb`/`tool_object`/`destination`, to what `final_state`. Uses the object
  inventory (from the cached s1 scene perception) and the `event_taxonomy`
  closed vocabularies. **Temporal**: predicts a K-step autoregressive rollout at
  `fps`, where each step produces an `interactions` list (primary + concurrent,
  §2). Output → `interaction_anticipation.frames`; cached as slot `interaction`.
- **L3 — Scene graph, relational + temporal**
  ([`level3_scenegraph.py`](../anticipation/forecast/pipeline/level3_scenegraph.py) +
  `loop.run_temporal_rollout`). Predicts a **timestamped sequence** of graphs
  at `fps` from the decision point to the event end — each with nodes (labels
  only, no geometry, §2), edges, and the `edge_deltas` that change versus the
  previous frame. The rollout is **autoregressive**: graph at `t_i` conditions on
  the graph at `t_{i-1}`. L3 conditions on L2 via its **compact view**
  (`compact_interaction_view` — trajectory endpoints + deduped distinct tuples;
  the full K-frame result alone can overflow the context window). Output →
  `scene_graph_anticipation.frames`; cached as slot `scene_graph`.

### Temporal rollout (L2 + L3)

K (the number of steps) and the exact timestamps are an **oracle input, not a
prediction** — they come from the **shared timestamp spec** (§6) when one is
present. The driver reads the segment's `{fps, K, timestamps}` from the spec and
writes them into the ThinkingCache `rollout_spec`; L2 and L3 read it. Absent a
spec, it falls back to deriving `K = round((end − pnr) × fps)` from the annotation
`end` (or `default_horizon_sec` when `end` is `-1`), capped at `max_graphs`.
Step *i* (0-based) targets `t_i = (i+1)/fps` s after the PNR — the first future
frame is at `1/fps`; `t = 0` (the already-observed PNR frame) is excluded. Because
the spec fixes K and the timestamps, predicted and GT sequences align 1:1 for
scoring. The rollout prompts (`plan`, `rollout`, `rollout_verify`,
`rollout_critique`) carry the explicit target timestamp.

Prompts live in `configs/prompts/anticipation/level{1,2,3}_*.yaml`.

---

## 6. Shared timestamp spec (predictions ↔ ground truth)

The post-PNR timestamps every segment is evaluated at are **frozen once** into a
per-dataset JSON, so the predictors and the ground truth annotate the *same*
future moments and scoring is a direct field-by-field compare. This replaces the
former on-the-fly K derivation.

- **Builder** — [`scripts/build_timestamp_spec.py`](../scripts/build_timestamp_spec.py)
- **Module** — [`anticipation/common/timestamp_spec.py`](../anticipation/common/timestamp_spec.py)
  (`SegmentSpec` / `TimestampSpec`).
- **File** — `{spec_dir}/{dataset}_timestamps.json`
  (default `spec_dir = {output_dir}/timestamp_specs/`).

**Semantics.** `timestamps` are offsets in seconds **after the PNR**:
`[1/fps, 2/fps, …]` = `0.333, 0.667, 1.0, …` at `fps: 3.0` (one every 1/3 s).
They are shared by interaction **and** scene-graph anticipation; **event** covers
the whole post-PNR window (a single label, no per-frame timestamp).

> **`t = 0` is excluded on purpose.** `t = 0` is the PNR frame itself — the last
> *observed* context frame handed to the model — so "forecasting" it would be
> trivial. The future starts at the first genuinely-unseen frame, `t = 1/fps`.

**Per-segment window extent** (`timestamps.extent_source`):

| Source | Extent = post-PNR window length | Used for |
|---|---|---|
| `annotation_end` | `end − pnr_ts` | CaptainCook (every segment has `end`) |
| `video_end` | `full_segment_duration − pnr_offset` (reads the segment video) | OOPS (no annotation `end`) |
| `fixed` | `fixed_horizon_sec` | quick tests |
| `auto` *(default)* | annotation_end → video_end → `default_horizon_sec` | both datasets |

`K = floor(extent × fps)`. By default the **full window** is covered
(`max_frames: null`, `max_horizon_sec: null`); set either to a number to bound
cost on the long tail (CaptainCook reaches ~190 s post-PNR → K ≈ 570 at 3 fps).

```yaml
scripts:
  anticipation:
    timestamps:
      spec_dir: null            # null → {output_dir}/timestamp_specs
      fps: 3.0                  # one timestamp every 1/3 s
      extent_source: auto       # auto | annotation_end | video_end | fixed
      default_horizon_sec: 1.0  # fallback extent when nothing else is known
      fixed_horizon_sec: 3.0    # used when extent_source: fixed
      max_horizon_sec: null     # null → full window (no clamp)
      max_frames: null          # null → full window (no K cap)
      use: true                 # predictors/GT prefer the spec when present
```

**How it is consumed.**

```
build_timestamp_spec.py ──▶ {dataset}_timestamps.json
                               │
              ┌────────────────┴──────────────────┐
        forecast driver                       ground-truth run
   writes {fps,K,timestamps} into        annotates the FULL video at
   cache `rollout_spec`; L2/L3 read       PNR + each timestamp (§7)
   it (falls back to derived K if
   no spec is present)
```

Both sides store `frame_index` **0-based** ↔ `timestamp_sec` (the after-PNR
offset), so a prediction and its GT share identical `(frame_index, timestamp_sec)`
pairs. Set `timestamps.use: false` to revert to on-the-fly derivation.

---

## 7. Ground-truth generation (OpenRouter)

Ground truth for the post-PNR tasks is produced by a **hosted multimodal model
that sees the actual future** (e.g. MiniMax M3 via [OpenRouter](https://openrouter.ai)),
not by the local predictors. It emits the same `GlobalPrediction` schema with
`mode = "groundtruth"`, so it drops straight into scoring.

- **Script** — [`scripts/run_groundtruth.py`](../scripts/run_groundtruth.py)
- **Module** — [`anticipation/groundtruth/`](../anticipation/groundtruth/)
  (`config.py`, `openrouter_client.py`, `segment_iter.py`,
  `anticipation/groundtruth/pipeline/groundtruth_pipeline.py`).
- **Config** — `configs/anticipation/groundtruth_{base,utd}.yaml`;
  prompt `configs/prompts/anticipation/groundtruth.yaml`
  (keys `event_system`/`event_instruction` + `frame_system`/`frame_instruction`).

**Input.** The **complete** segment video from `paths.segments_root` (the file
that still contains the post-PNR content) — *not* the pre-PNR context clip the
predictors use. `segment_iter.py` matches `{video_id}_seg{N}[_{start}_{end}].mp4`
filenames against the PNR annotations (the PNR offset *inside the file* is
`pnr_frame_ts − file_start`). Frames are sampled at **PNR + each spec timestamp**
(`PNR + 0.333`, `PNR + 0.667`, …), so GT and predictions target identical moments.

**Two-pass annotation** (covers the full window within API image limits):

```
EVENT pass  (1 call)    sparse frames spanning the whole post-PNR window
                        → description (→ reasoning) + one-line event
FRAME pass  (chunked)   post-PNR frames at fps, split into chunks of
                        max_images_per_call (+ a few pre-PNR context frames
                        each) → per frame: an interactions LIST (primary +
                        concurrent/unintended, e.g. spills) + a grounded
                        scene graph (nodes WITH bbox, edges, edge_deltas);
                        chunks concatenated in order
```

So a 190 s / K ≈ 570 segment becomes 1 event call + ⌈570 / max_images_per_call⌉
frame calls, all aligned to the spec timestamps. The frame passes are **chained**:
each carries the event pass's `$event_description` plus `$prev_state` — the last
annotated frame's scene graph + interactions — so node ids stay stable and the
first frame's `edge_deltas` have a real reference across chunk boundaries.

**Robustness** (`groundtruth_pipeline.py`):

- **Split-on-truncation** — a chunk whose completion is truncated
  (`finish_reason == "length"`) or unusable is split into halves and each half
  retried (chaining `prev_state` through); a single frame that still fails is
  stamped empty and counted.
- **Frame-index alignment** (`_stamp_chunk`) — models skip/duplicate frames;
  entries carrying a valid in-range `frame_index` are placed at it, the rest fill
  positionally, so the sequence always has exactly K entries at the requested
  `(frame_index, timestamp_sec)` pairs.
- **Raw-response sidecar cache** — every raw API response is stored under
  `{out_dir}/_raw/{stem}/` (`event.json`, `frames_0000_0015.json`, …); a re-run
  re-bills **only** the calls that failed. Unparseable/truncated raws are
  re-queried, never reused.
- **Hollow-GT rejection** — when the event pass fails, >50 % of frames fail, or
  >50 % of frames have no usable `interactions`, the result is flagged
  `mode = "parse_error"` and the driver refuses to write it (so `skip_existing`
  cannot entomb a hollow file; successful chunks stay in the raw cache).
  Quality accounting lands in `stage_context["gt_window"]`
  (`api_calls`, `chunk_splits`, `failed_frames`, `empty_interaction_frames`, …).

**OpenRouter client.**
[`openrouter_client.py`](../anticipation/groundtruth/openrouter_client.py) is a
small OpenAI-compatible `/chat/completions` wrapper (requests-based, with retries
and a JSON `response_format`); frames are sent inline as base64 `data:` URIs (no
external hosting; `image_detail` / `jpeg_quality` are configurable). The API key
is read from `$OPENROUTER_API_KEY` (configurable via `provider.api_key_env`) —
never the config. Output:
`{gt output_dir}/{model_slug}/{dataset}/{video_id}[_segN].json`, where
`model_slug` is the OpenRouter id with `/` → `__` and `:` → `_`.

**Window extent.** With a timestamp spec (`timestamps.use: true` + `spec_dir`
pointing at §6's output) the spec timestamps are used verbatim (clipped to the
file duration). Without one, the `horizon` block derives the window locally:
`source: video_end` (default) | `annotation_end` | `fixed`, clamped by
`max_horizon_sec` (`null` = full window) and `frames.max_post_pnr_frames`.

**Experimental variants.**
[`experimental_padded_gt.py`](../anticipation/groundtruth/experimental_padded_gt.py)
(and its DashScope twin `experimental_padded_gt_dashscope.py`) are standalone,
machine-pinned scripts that reproduce the pipeline while prepending ~9 continuous
*local-context* frames before each chunk (`[global ctx] + [local ctx] + [target]`)
to test whether motion-trajectory context improves per-frame uniqueness. They
patch the prompt in-memory and are not part of the production run.

---

## 8. The Plan → Observe → Reflect loop

Every level runs the same agentic loop (a generalization of the earlier
estimate→verify→refine). The roles are explicit and cached as thoughts:
estimate→verify→refine). The roles are explicit and cached as thoughts:

```
PLAN:     what to predict at this altitude, given the essence + level context
            (scene-level / object-level / relational) → a structured expectation
OBSERVE:  generate the estimate grounded in frames + plan;
            VALIDATE it against the level schema (validation.py) — invalid
            estimates get confidence 0 and one deterministic schema retry;
            valid ones get grounded confidence (P(True) verify + sampling)
REFLECT:  if confidence < threshold, critique the estimate against the plan,
            the previous future state, and the confidence breakdown → feed back
REPLAN:   revise the plan in light of the critique (refine.replan; in the
            rollout at most once per segment to bound cost)
PLAN:     what to predict at this altitude, given the essence + level context
            (scene-level / object-level / relational) → a structured expectation
OBSERVE:  generate the estimate grounded in frames + plan;
            VALIDATE it against the level schema (validation.py) — invalid
            estimates get confidence 0 and one deterministic schema retry;
            valid ones get grounded confidence (P(True) verify + sampling)
REFLECT:  if confidence < threshold, critique the estimate against the plan,
            the previous future state, and the confidence breakdown → feed back
REPLAN:   revise the plan in light of the critique (refine.replan; in the
            rollout at most once per segment to bound cost)
```

For L1, OBSERVE produces a single structured estimate. **For L2 and L3, OBSERVE is a
K-step rollout**: the loop runs per timestep `t_i` (autoregressive, conditioned on
`t_{i-1}`), with PLAN producing one temporal trajectory up front (given `fps`,
`K`, and the horizon in seconds) and REFLECT able to re-roll any low-confidence
step. For L3 the **first** step's reference is the `observed_graph` slot — a
structured snapshot of the decision-point state (scene inventory + distilled
scene-graph tool triplets) — so the first frame's `edge_deltas` have a real
observed baseline.
`t_{i-1}`), with PLAN producing one temporal trajectory up front (given `fps`,
`K`, and the horizon in seconds) and REFLECT able to re-roll any low-confidence
step. For L3 the **first** step's reference is the `observed_graph` slot — a
structured snapshot of the decision-point state (scene inventory + distilled
scene-graph tool triplets) — so the first frame's `edge_deltas` have a real
observed baseline.

```python
plan           = PLAN(level, cache.essence(), level_context)
estimate, ok   = OBSERVE(level, plan, frames)        # ok = schema validation
conf           = confidence(estimate) if ok else 0.0 # invalid never probed
best = (estimate, ok, conf)
plan           = PLAN(level, cache.essence(), level_context)
estimate, ok   = OBSERVE(level, plan, frames)        # ok = schema validation
conf           = confidence(estimate) if ok else 0.0 # invalid never probed
best = (estimate, ok, conf)
for _ in range(refine.max_iters - 1):
    if ok and conf >= refine.threshold:
    if ok and conf >= refine.threshold:
        break
    reflection = REFLECT(...) if ok else schema_failure_critique(...)
    plan       = REPLAN(plan, reflection)            # refine.replan
    estimate, ok = OBSERVE(level, plan, frames)
    conf         = confidence(estimate) if ok else 0.0
    best = better(best, (estimate, ok, conf))        # VALIDITY-FIRST
cache.write_slot(level, best.estimate if best.ok else {}, best.conf, trace)
```

**Validity-first selection** (`loop._better_candidate`): a schema-valid
estimate always beats an invalid one regardless of confidence — the P(True)
probe happily endorses `{}` at ~0.99, so confidence is meaningless across the
validity boundary. Validation covers the **full canonical schema**: node
ids/labels (unique, non-empty), edge fields with endpoint references resolved
against the node set, `edge_deltas` typing and allowed operations, and
verb+primary_object on every interaction tuple. A level whose every iteration
is invalid stores `{}` at confidence 0.0; in the rollout, an invalid step is
stored as an **empty frame at confidence 0.0 and never becomes the
`prev_step` context** (the last valid frame remains the autoregressive
reference). **Blind refinement is refused**: `refine.enabled` with neither
`refine.verify` nor `confidence.sampling` has no ranking signal, so the loop
clamps to a single observation with a warning instead of burning `max_iters`
on unrankable candidates.
    reflection = REFLECT(...) if ok else schema_failure_critique(...)
    plan       = REPLAN(plan, reflection)            # refine.replan
    estimate, ok = OBSERVE(level, plan, frames)
    conf         = confidence(estimate) if ok else 0.0
    best = better(best, (estimate, ok, conf))        # VALIDITY-FIRST
cache.write_slot(level, best.estimate if best.ok else {}, best.conf, trace)
```

**Validity-first selection** (`loop._better_candidate`): a schema-valid
estimate always beats an invalid one regardless of confidence — the P(True)
probe happily endorses `{}` at ~0.99, so confidence is meaningless across the
validity boundary. Validation covers the **full canonical schema**: node
ids/labels (unique, non-empty), edge fields with endpoint references resolved
against the node set, `edge_deltas` typing and allowed operations, and
verb+primary_object on every interaction tuple. A level whose every iteration
is invalid stores `{}` at confidence 0.0; in the rollout, an invalid step is
stored as an **empty frame at confidence 0.0 and never becomes the
`prev_step` context** (the last valid frame remains the autoregressive
reference). **Blind refinement is refused**: `refine.enabled` with neither
`refine.verify` nor `confidence.sampling` has no ranking signal, so the loop
clamps to a single observation with a warning instead of burning `max_iters`
on unrankable candidates.

With `refine.enabled: false` each level is a single plan + observe (no reflect
loop) — the validation gate still applies. Every PLAN / OBSERVE / REFLECT /
REPLAN step appends a thought to the cache — **including every temporal-rollout
iteration** (estimate, verifier score, sampling score, validity, critique) —
and the prediction's `anticipation_trace` records per-frame `iterations[]`,
`critiques[]`, and `chosen_iteration`, so the full reasoning chain is
recoverable and auditable.
loop) — the validation gate still applies. Every PLAN / OBSERVE / REFLECT /
REPLAN step appends a thought to the cache — **including every temporal-rollout
iteration** (estimate, verifier score, sampling score, validity, critique) —
and the prediction's `anticipation_trace` records per-frame `iterations[]`,
`critiques[]`, and `chosen_iteration`, so the full reasoning chain is
recoverable and auditable.

**Parse robustness.** Every structured OBSERVE / rollout step tolerantly parses
the response, **heals** it (below), then validates; on a parse failure it
retries **once** with a strict-JSON reminder (`loop._query_json_retry`), and a
parsed-but-schema-invalid estimate retries **once** with a deterministic schema
critique (`validation.schema_failure_critique`) — only then is the empty frame
stored (at confidence 0).

**Pre-validation healing (`validation.heal_estimate`).** Between parsing and
validation, each level's estimate passes through its healer — identity for
`event` and `interaction`, and `heal_scene_graph` for `scene_graph`. It is
wired into **all three settings**: the agent loop and rollout
(`loop.run_level` / `run_temporal_rollout`), the cascaded rollout steps, and
single-pass, where the *stored* frame is healed because there is no frame
assembler or retry to normalize it later. Two repairs, both surgical:

- **Label-key aliasing.** Several VLMs emit `{"name": "cup"}` instead of
  `{"label": "cup"}`. The schema requires `label`, so without this every such
  node reads as unlabeled and the whole graph is refused — and the scorer reads
  `label`, so an unhealed graph would score 0 even if it were kept.
  `name` / `object_name` / `label_name` / `node` are aliased to `label`.
- **Dangling endpoints.** A model routinely writes an edge like
  `{"subject": "cup", "predicate": "on", "object": "floor"}` while listing only
  "cup" in `nodes` — the floor is clearly perceived, just under-declared. The
  strict validator would reject the entire segment for that dangling reference,
  discarding a real prediction along with its valid event and interaction
  rollout. The healer adds a **label-only** node (`id` = normalized label, no
  geometry), which is exactly what the scorer already assumes:
  `confidence._triples` resolves an unknown endpoint to its own label, so a
  healed graph matches how it is scored.

What it deliberately does **not** heal: `removed` deltas (a legitimately
removed relation may name an object that has just left the scene — matching
the lenient `removed` validation), empty graphs, blank labels, edges missing a
predicate, and bad delta ops. Genuine junk is still refused. The healer is
idempotent — a graph with no dangling endpoints is returned unchanged.

---

## 9. Grounded confidence estimation

`OBSERVE` measures confidence with two grounded signals (never the VLM's
self-reported number). [`anticipation/common/confidence.py`](../anticipation/common/confidence.py)
is the dependency-light core.

| Signal | Measures | How |
|---|---|---|
| **Logit-grounded** | how probable the model considered its own words | P(True) verify probe — a Yes/No call *"Is this prediction correct?"* whose `P(Yes)` is read from the Yes/No logits (`runner.yes_no`). (In `cascaded`, instead aggregates per-token logprobs over each field's content; single-pass `zero_shot` runs no grounded confidence at all.) |
| **Distribution-grounded** | how *stable* the prediction is | draw `k` samples, measure agreement matched to the field's structure |

Agreement metrics by level:
- **L1 event** → fuzzy text similarity (`difflib`) to each sample (paraphrase-tolerant);
- **L2 interaction** → per-slot majority-vote fraction (with a `per_slot` breakdown);
- **L3 scene_graph** → triplet / node-label recurrence, by label (id-invariant),
  **per timestep**.

Combined as `combined = w_logit·logit + w_sampling·sampling`; the verbalized
self-report is a last-resort fallback only. The same machinery grounds the
detection mishap confidence ([`EARLY_DETECTION.md` §3](EARLY_DETECTION.md#detection-confidence)).

**Sequence confidence (L2 + L3).** Each timestep gets its own combined score;
the sequence-level confidence comes from
`confidence.aggregate_sequence_confidence`, which is **coverage-aware**: the
base is the mean over **all K steps** with missing signals and invalid steps
counted as 0 (one confident step + nine unscored ones ≈ 0.1, not ≈ 1.0), then
blended at a 0.75/0.25 weighting with the consistency term. For L3 the
consistency term is a **churn penalty, not a persistence reward**: raw
persistence (node **and** edge Jaccard) is transformed as `min(c, τ)/τ`
(τ=0.5), so a frozen rollout and one with a correctly declared relation change
earn the SAME regularizer and only excessive churn is penalized; a completely
frozen K≥3 sequence additionally has the term halved (`is_static_sequence` —
an anticipated failure that never changes anything is likely mode collapse).
`transition_quality` scores each frame's declared `edge_deltas` against the
actual **directional** diff (F1): `added` declarations only match actually
ADDED triples and `removed` only actually REMOVED ones (a disappeared edge
declared "added" earns nothing). A `changed` delta — a predicate replacement
between the same endpoints — is valid only when its declared NEW predicate
actually appears among the pair's added triples AND it can consume one
actual removal on that pair (one-to-one: a single declaration cannot explain
several removed predicates); a correct `changed` scores 1.0 (identical to
explicit removed+added), a wrong new predicate earns nothing. The observed L3 baseline (`observed_graph`, canonical ID-resolved
nodes+edges read from the run_tools `frame_graphs` cache schema; slot carries
a `schema_version` so pre-fix string-only baselines are rebuilt, not trusted)
is **prepended** to the sequence for these terms, so the first future frame's
transition is scored against the decision-point state. Both terms are gated
by `temporal.temporal_consistency_check`. Per-step scores live in
`frames[i].confidence`; the coverage breakdown (`valid_frames`,
`scored_frames`, `content_coverage`, `signal_coverage`,
`consistency_effective`, `static_sequence`) is in
`stage_context["confidence"][…]["aggregation"]`.

**Sampling agreement is coverage-aware and set-complete.** Every sampled
generation is schema-validated like the primary, and agreement is scaled by
`valid_samples / requested_k` — one agreeing valid sample out of five
requested scores ~0.2, and all-invalid samples score 0.0, never 1.0.
Scene-graph agreement is symmetric triple-set Jaccard; interaction agreement
is a soft-set F1 over **all** interaction tuples (greedy slot-similarity
matching), so a contradicted or dropped concurrent interaction (a spill, a
collision) lowers the score even when the primary tuple agrees. The rollout
P(True) verifier receives the trajectory plan and the previous predicted
state — the same context as the critique — so it can actually judge timing
and transition plausibility. Downstream levels record the upstream levels'
confidences under `breakdown["upstream"]` (L2/L3 still consume upstream
results as fact — see the limitations note below).
**Sequence confidence (L2 + L3).** Each timestep gets its own combined score;
the sequence-level confidence comes from
`confidence.aggregate_sequence_confidence`, which is **coverage-aware**: the
base is the mean over **all K steps** with missing signals and invalid steps
counted as 0 (one confident step + nine unscored ones ≈ 0.1, not ≈ 1.0), then
blended at a 0.75/0.25 weighting with the consistency term. For L3 the
consistency term is a **churn penalty, not a persistence reward**: raw
persistence (node **and** edge Jaccard) is transformed as `min(c, τ)/τ`
(τ=0.5), so a frozen rollout and one with a correctly declared relation change
earn the SAME regularizer and only excessive churn is penalized; a completely
frozen K≥3 sequence additionally has the term halved (`is_static_sequence` —
an anticipated failure that never changes anything is likely mode collapse).
`transition_quality` scores each frame's declared `edge_deltas` against the
actual **directional** diff (F1): `added` declarations only match actually
ADDED triples and `removed` only actually REMOVED ones (a disappeared edge
declared "added" earns nothing). A `changed` delta — a predicate replacement
between the same endpoints — is valid only when its declared NEW predicate
actually appears among the pair's added triples AND it can consume one
actual removal on that pair (one-to-one: a single declaration cannot explain
several removed predicates); a correct `changed` scores 1.0 (identical to
explicit removed+added), a wrong new predicate earns nothing. The observed L3 baseline (`observed_graph`, canonical ID-resolved
nodes+edges read from the run_tools `frame_graphs` cache schema; slot carries
a `schema_version` so pre-fix string-only baselines are rebuilt, not trusted)
is **prepended** to the sequence for these terms, so the first future frame's
transition is scored against the decision-point state. Both terms are gated
by `temporal.temporal_consistency_check`. Per-step scores live in
`frames[i].confidence`; the coverage breakdown (`valid_frames`,
`scored_frames`, `content_coverage`, `signal_coverage`,
`consistency_effective`, `static_sequence`) is in
`stage_context["confidence"][…]["aggregation"]`.

**Sampling agreement is coverage-aware and set-complete.** Every sampled
generation is schema-validated like the primary, and agreement is scaled by
`valid_samples / requested_k` — one agreeing valid sample out of five
requested scores ~0.2, and all-invalid samples score 0.0, never 1.0.
Scene-graph agreement is symmetric triple-set Jaccard; interaction agreement
is a soft-set F1 over **all** interaction tuples (greedy slot-similarity
matching), so a contradicted or dropped concurrent interaction (a spill, a
collision) lowers the score even when the primary tuple agrees. The rollout
P(True) verifier receives the trajectory plan and the previous predicted
state — the same context as the critique — so it can actually judge timing
and transition plausibility. Downstream levels record the upstream levels'
confidences under `breakdown["upstream"]` (L2/L3 still consume upstream
results as fact — see the limitations note below).

**Backend support.** Logit/P(True) signals require the **vLLM** backend; on the
transformers backend (`qwen36`) they return `None` and the level falls
back to the sampling signal (or the verbalized self-report if sampling is off).

### Configuration

```yaml
scripts:
  anticipation:
    forecast:
      levels: ["event", "interaction", "scene_graph"]
      require_detection: true            # read the detection cache
      run_detection_if_missing: false    # else run detection inline first
      use_tool_context: true             # distilled tool overview in every level query (§4)
      tool_frames_back: 6                # frames back from the decision point
      tool_evidence_max_chars: 4000      # size cap on the injected overview
      tool_detail_enabled: true          # agentic drill-down (1 extra call/segment)
      tool_detail_max_tools: 3           # 0 disables the drill-down
      tool_detail_max_chars: 8000        # size cap on the loaded detail
      temporal:                        # shared temporal rollout (L2 + L3)
        enabled: true                    # (legacy key `scene_graph:` is an accepted alias)
        fps: 3.0
        k_source: video_duration         # video_duration | fixed (gt_graph_count was never implemented — rejected with a warning)
        max_graphs: 30                   # cap on K — only without a frozen timestamp spec (the spec is the alignment authority and supersedes it, with a warning)
        k_source: video_duration         # video_duration | fixed (gt_graph_count was never implemented — rejected with a warning)
        max_graphs: 30                   # cap on K — only without a frozen timestamp spec (the spec is the alignment authority and supersedes it, with a warning)
        default_horizon_sec: 1.0         # fallback extent when segment end is -1
        rollout: autoregressive          # only autoregressive exists ('joint' is rejected with a warning)
        temporal_consistency_check: true # consistency + transition terms in the sequence confidence
        rollout: autoregressive          # only autoregressive exists ('joint' is rejected with a warning)
        temporal_consistency_check: true # consistency + transition terms in the sequence confidence
    confidence:
      logit: true        # zero_shot/cascaded token-logprob signal ONLY — hierarchical verification is controlled by refine.verify
      sampling: false    # k extra generations (k× cost); samples pass the same schema validation as the primary
      logit: true        # zero_shot/cascaded token-logprob signal ONLY — hierarchical verification is controlled by refine.verify
      sampling: false    # k extra generations (k× cost); samples pass the same schema validation as the primary
      k: 5
      temperature: 0.7
      top_p: 0.95
      w_logit: 0.5
      w_sampling: 0.5
    refine:              # the per-level plan/observe/reflect loop
      enabled: false     # true → reflect while confidence < threshold
      max_iters: 3
      threshold: 0.6
      verify: true       # P(True) probe (the hierarchical logit signal)
      verify: true       # P(True) probe (the hierarchical logit signal)
      critique: true     # REFLECT step
      replan: true       # REPLAN after a critique (rollout: at most once per segment)
```

All numeric knobs are range-validated at load (`config.py __post_init__`) —
out-of-range values warn and clamp to safe defaults instead of silently
misconfiguring a run. On the transformers backend, `sample()` returns **no**
samples (with a warning) rather than `k` temperature-ignoring duplicates, so
the sampling signal reads *unavailable* instead of fabricating agreement.
      replan: true       # REPLAN after a critique (rollout: at most once per segment)
```

All numeric knobs are range-validated at load (`config.py __post_init__`) —
out-of-range values warn and clamp to safe defaults instead of silently
misconfiguring a run. On the transformers backend, `sample()` returns **no**
samples (with a warning) rather than `k` temperature-ignoring duplicates, so
the sampling signal reads *unavailable* instead of fabricating agreement.

Cost note: sampling adds `k` generations per level; the reflect loop multiplies by
`max_iters × (plan + observe + verify + critique + k samples)` per level (+1
replan call per critique iteration when `replan` fires) — both are opt-in.

### Known limitations (deliberately deferred)

The 2026-07 review of this loop surfaced design items that are **recorded but
not yet fixed** — do not over-read the reported confidences until they are:

- **Self-verification bias.** The same MLLM predicts, verifies, critiques, and
  supplies the self-consistency samples; `P(Yes)` measures self-endorsement,
  not correctness, and best-of-iterations selection retains a winner's-curse
  optimism. The validity gate removes the degenerate cases; an independent
  judge model and per-model/task calibration remain open.
- **Uncertainty is recorded, not propagated.** L2/L3 consume upstream levels
  as fact; `breakdown["upstream"]` makes the chain auditable, but downstream
  confidences do not yet discount for upstream uncertainty.
- **No trajectory-level repair.** The rollout is greedy-autoregressive; a
  committed early step cannot be revised by later evidence (no beam search or
  backward smoothing).
- **Versioned skipping is the default.** Every mode stamps
  `stage_context["provenance"]` covering the full behaviour surface: prompt
  SHA-1s, source hashes of the behaviour-critical modules (loop, validation,
  confidence, tools_io, the pipelines), the complete frames / detection /
  forecast / timestamps / single_pass / refine / confidence config,
  `max_new_tokens`, active horizon, effective local/API model configuration,
  a lightweight local-checkpoint content signature, and the per-dataset
  timestamp-spec content hash. The driver computes the fingerprint per
  (mode, model, dataset, horizon) from the **effective** mode config
  (`mode_cfg_transforms` — re_agent's forced `refine.enabled` fingerprints
  identically in the driver and the file) and passes the block down, so
  stamped == checked. `skip_existing_policy: fingerprint` is the default and
  regenerates mismatching/unstamped files; `exists` remains available as an
  explicit legacy opt-out, and `--regenerate-stale` forces the fingerprint
  behaviour from the CLI. The run summary reports
  `processed / skipped / stale_regenerated / errors`. The API driver applies
  the same gate.
- **Oracle horizon.** The timestamp spec reveals the annotated event extent
  (`total_frames`, "until the event completes") to the model — an intentional
  oracle-horizon evaluation; a stricter fixed-horizon variant would need a
  spec built with `extent_source: fixed`.

---

## 10. Models (MLLMs)

Any VLM wired in the codebase is selected by key and loaded once per run via
[`anticipation/common/vlm_runner.py`](../anticipation/common/vlm_runner.py) (a thin
wrapper over `models/vlms/context_compressor.py::VLMStateMemory`, dispatching to the
vLLM or transformers backend per `configs/all_models/perception.yaml`).

Configured models (`scripts.anticipation.vlm_models`): `qwen25_vl_7b`,
`qwen3vl_30b_a3b`, `keyevl`, `internvl35`, `internvl`, `llava_ov`, `ovis`,
`kimikvl_a3b`.

`VLMRunner` exposes `query`/`query_text`/`query_json` plus the confidence-grounding
queries `query_with_logprobs`, `sample(prompt, frames, k, …)`, and
`yes_no(prompt, frames)` (P(Yes) for the P(True) probe).

**Parallelism & per-machine tuning.** With `parallel.num_workers > 1` the
driver processes segments concurrently over one shared engine;
`VLMRunner.enable_concurrency()` routes all four query paths through a
micro-batching **BatchGateway**
([`anticipation/common/batch_gateway.py`](../anticipation/common/batch_gateway.py))
that coalesces concurrent requests (grouped by sampling params) into single
batched vLLM calls — vLLM continuous batching finally sees real batches
instead of batches of 1. vLLM-only; transformers models fall back to
sequential. Per-machine GPU tuning (`gpu_memory_utilization`, `max_model_len`,
`limit_mm_per_prompt`, …) lives in the system config's `vlm_overrides` block
(`_all` + per-model), deep-merged over each model's `perception.yaml` entry at
load time — code and the shared `perception.yaml` are identical on every
machine.

---

## 11. File map

```
anticipation/
├── config.py                  AnticipationConfig (detection + forecast + timestamps + cache + confidence + parallel + vlm_overrides)
├── common/                    shared infra (see EARLY_DETECTION.md §7)
│   ├── vlm_runner.py · frames.py · confidence.py · cache.py
│   ├── validation.py          shared level-estimate schema validation + refusal contract (all settings)
│   ├── provenance.py          prompt/code/config fingerprint → stage_context["provenance"] (§9)
│   ├── batch_gateway.py       BatchGateway — micro-batching for concurrent segment workers (§10)
│   ├── timestamp_spec.py      SegmentSpec / TimestampSpec (§6, shared post-PNR timestamps)
│   ├── tools_io.py            tool-cache resolve + summarize + distill/compact evidence (§4)
│   ├── singlepass_pipeline.py Zero-Shot single-pass anticipation (§3, --mode zero_shot)
│   ├── zeroshot_pipeline.py   zero-shot detection + cascaded three-phase anticipation (§3)
│   ├── prompts.py · dataset_iter.py · driver.py · log_setup.py
│   ├── schema/ global_schema.py · event_taxonomy.py
│   └── tests/  validation-gate · provenance · tools_io scene-graph baseline
├── detection/                 Part 1 (EARLY_DETECTION.md)
├── forecast/                  Part 2 — Anticipation
│   └── pipeline/
│       ├── level1_event.py          L1 scene-level event
│       ├── level2_interaction.py    L2 object-level interaction
│       ├── level3_scenegraph.py     L3 relational scene graph
│       ├── loop.py                  PLAN/OBSERVE/REFLECT + temporal rollout + header assembly
│       └── anticipation_pipeline.py orchestrator (+ tool evidence & drill-down) → GlobalPrediction
│   └── tests/                 loop smoke · validation · confidence aggregation · observed baseline
├── evaluation/                prediction ↔ ground-truth scoring (TEXTUAL_ANTICIPATION_SCORING.md)
│   ├── textual_scoring.py           scorer v2.2 — direct + DTW, cached embedding backend
│   ├── dtw.py                       DTW alignment + path scoring
│   └── tests/test_textual_scoring.py
└── groundtruth/               §7 — OpenRouter post-PNR ground truth
    ├── config.py                    GroundTruthConfig (provider + frames + horizon + timestamps)
    ├── openrouter_client.py         OpenAI-compatible /chat/completions client
    ├── segment_iter.py              iterate FULL segment videos (post-PNR content)
    ├── experimental_padded_gt.py            one-off local-context-padding experiment (§7)
    ├── experimental_padded_gt_dashscope.py  same, hitting DashScope directly
    └── groundtruth/pipeline/groundtruth_pipeline.py  event pass + chunked/chained/split frame passes

configs/
├── anticipation/
│   ├── anticipation_base.yaml               shared base (+ forecast/timestamps/cache/refine)
│   ├── config_{utd,cluster}.yaml             predictor system configs (paths + model_dir)
│   └── groundtruth_{base,utd}.yaml          ground-truth configs (OpenRouter + segments_root)
└── prompts/anticipation/
    ├── zeroshot/detection.yaml              detection-only zero-shot prompt
    ├── zeroshot/anticipation.yaml           cascaded anticipation prompt (with $detection_context)
    ├── zeroshot/single_pass.yaml            single-pass zero-shot prompt (mishap+event+rollouts in one JSON)
    ├── level{1,2,3}_*.yaml                  plan/observe/reflect prompts per level
    ├── tool_guide.yaml                      shared tool-usage guide ($tool_guide, §4)
    ├── tool_detail.yaml                     drill-down request prompt (§4)
    └── groundtruth.yaml                     event-pass + frame-pass GT prompts

scripts/
├── build_timestamp_spec.py    build {dataset}_timestamps.json (run once, §6)
├── create_context_tool_cache.py  PNR-truncated tool-cache mirror (run once, §4)
├── run_anticipation.py        anticipation driver — zero_shot | cascaded | agent
│                                | re_zero_shot | re_cascaded | re_agent (§3)
├── run_groundtruth.py         ground-truth driver (OpenRouter, §7)
├── evaluate_textual_anticipation.py  prediction ↔ GT scoring driver
└── run_textual_scoring_pipeline.sh   embed once (GPU) → score every combo (CPU)
```

---

## 12. Output layout

```
{output_dir}/timestamp_specs/{dataset}_timestamps.json
  Shared post-PNR timestamps (§6) — read by both predictors and ground truth

{output_dir}/{method}/{mllm}/{dataset}/{video_id}.json           ← predictions
  method = anticipation/zero_shot | anticipation/cascaded | anticipation/agent
         | anticipation/ReZeroShot | anticipation/ReCascaded | anticipation/ReAgent
           (the Re* trees are the post-validation-overhaul reruns)
         | anticipation/ReZeroShot | anticipation/ReCascaded | anticipation/ReAgent
           (the Re* trees are the post-validation-overhaul reruns)
  (detection writes detection/zero_shot | detection/agent alongside)

{output_dir}/groundtruth/{model_slug}/{dataset}/{video_id}.json  ← ground truth (§7)
  model_slug = OpenRouter model id with '/' → '__', ':' → '_'  (e.g. minimax__minimax-m3)
{output_dir}/groundtruth/{model_slug}/{dataset}/_raw/{video_id}/*.json
  per-call raw-response cache — re-runs re-bill only failed calls

{output_dir}/thinking/{namespace}/{mllm}/{dataset}/{video_id}.json
  ThinkingCache — namespace = detection/zero_shot (shared by detection and
  cascaded anticipation) | detection/agent (read-only input for agent
  anticipation) | anticipation/agent (agent's own reasoning) |
  anticipation/zero_shot (single-pass; rollout_spec only)

{output_dir}/logs/{run_name}_{timestamp}.log
  per-run log file (console INFO + file DEBUG)
```

Each prediction file is one `GlobalPrediction` with the textual sub-objects filled
(detection fields copied from the cache, so the file is complete and per-task
comparable). Each sub-object's `confidence` holds the grounded `combined` score;
`stage_context["confidence"]` holds the per-field breakdown (incl. the
coverage-aware `aggregation` detail and `upstream` confidences),
`stage_context["confidence"]` holds the per-field breakdown (incl. the
coverage-aware `aggregation` detail and `upstream` confidences),
`stage_context["anticipation_trace"]` holds the per-level plan/observe/reflect
thoughts (incl. per-frame rollout iterations), `stage_context["level_quality"]`
holds per-level valid-frame counts, and `stage_context["provenance"]` holds the
prompt/config fingerprint (agent modes). The **same refusal policy applies to
all three settings** (`anticipation/common/validation.py` is the shared
authority): a segment is flagged `mode = "parse_error"` — **not written**, so
`skip_existing` retries it next run — when any requested level is empty or
schema-invalid, or any temporal rollout has <50% schema-valid frames (the
"hollow" rule, mirroring the GT rejection policy, §7). In agent/re_agent and
cascaded, a parsed-but-invalid step additionally gets one deterministic
schema-critique retry, and an invalid step never becomes the autoregressive
`prev_step` context; single-pass zero_shot has no per-frame retry (one resumed
generation by design) — validation there only decides whether the file is
usable, with the `max_windows` config cap excluded from the hollow denominator.
Partial-but-mostly-valid files ARE written, with the gaps quantified in
`level_quality` so scoring can separate infrastructure failures from model
capability.
thoughts (incl. per-frame rollout iterations), `stage_context["level_quality"]`
holds per-level valid-frame counts, and `stage_context["provenance"]` holds the
prompt/config fingerprint (agent modes). The **same refusal policy applies to
all three settings** (`anticipation/common/validation.py` is the shared
authority): a segment is flagged `mode = "parse_error"` — **not written**, so
`skip_existing` retries it next run — when any requested level is empty or
schema-invalid, or any temporal rollout has <50% schema-valid frames (the
"hollow" rule, mirroring the GT rejection policy, §7). In agent/re_agent and
cascaded, a parsed-but-invalid step additionally gets one deterministic
schema-critique retry, and an invalid step never becomes the autoregressive
`prev_step` context; single-pass zero_shot has no per-frame retry (one resumed
generation by design) — validation there only decides whether the file is
usable, with the `max_windows` config cap excluded from the hollow denominator.
Partial-but-mostly-valid files ARE written, with the gaps quantified in
`level_quality` so scoring can separate infrastructure failures from model
capability.
Ground-truth files share the identical schema (`mode = "groundtruth"`,
event `confidence = 1.0`), annotated at the same timestamps — so
prediction ↔ GT scoring is a field-by-field compare.

The ThinkingCache is written alongside predictions under
`{output_dir}/thinking/{namespace}/{model}/{dataset}/` (the cache root defaults
to `output_dir`; override with `cache.root`).

Scoring (per-task metric → tables) consumes these alongside the GT files. See
the benchmark specification.
