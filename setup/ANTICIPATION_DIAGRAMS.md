# Anticipation — Diagrams

Visual companion to [ANTICIPATION.md](ANTICIPATION.md) — **Part 2** of the
two-part subsystem (forecast *what* goes wrong, hierarchically). Part 1's
drawings live in [EARLY_DETECTION_DIAGRAMS.md](EARLY_DETECTION_DIAGRAMS.md),
which also covers the shared driver, the frame sampler, and the tool-evidence
pipeline — this doc does not redraw them.

Everything is described for **one segment**. Read
[§1](#1-the-handoff--detection-to-anticipation) first; it is the frame the rest
hangs on.

> **Figures.** This doc carries the rendered architecture SVGs from
> `setup/figures/` plus tables and prose. Mermaid sources were removed — the
> SVGs are the canonical drawings; everything else that used to be a flowchart
> is now a table, because tables survive rendering everywhere the docs are read.

### Conventions used inside the SVGs

- **Yellow** — the component being explained.
- **Blue** — a ThinkingCache.
- **Green** — an oracle input (given, not predicted) or a correctness guarantee.
- **Red** — a refusal path, or evidence that must never be read.
- **Grey** — inactive / dead under the default config.
- **Solid** edges are dataflow; **dashed** edges are reads / writes / triggers.

---

## Contents

- [1. The handoff — detection to anticipation](#1-the-handoff--detection-to-anticipation)
- [2. The unified schema](#2-the-unified-schema)
- [3. Mode `cascaded` — three phases](#3-mode-cascaded--three-phases)
- [4. Mode `agent` — the hierarchical cascade](#4-mode-agent--the-hierarchical-cascade)
- [5. The Plan → Observe → Reflect loop](#5-the-plan--observe--reflect-loop)
- [6. The temporal rollout (L2 + L3)](#6-the-temporal-rollout-l2--l3)
- [7. Header assembly + the tool drill-down](#7-header-assembly--the-tool-drill-down)
- [8. The shared timestamp spec](#8-the-shared-timestamp-spec)
- [9. Grounded confidence](#9-grounded-confidence)
- [10. Ground truth (OpenRouter)](#10-ground-truth-openrouter)
- [11. Output, refusal and scoring](#11-output-refusal-and-scoring)
- [12. The six modes side by side](#12-the-six-modes-side-by-side)

---

## 1. The handoff — detection to anticipation

Anticipation does not start cold. It starts from the **essence of the detected
failure** and forecasts *that specific failure* forward, at three altitudes.

![The two-part subsystem: Early Detection writes the ThinkingCache, Anticipation reads its essence](figures/subsystem_overview.svg)

*Where Part 2 sits. The detection cache is opened **read-only** for its
`essence()` and `scene`; the pipeline's own reasoning goes to a second cache
under `anticipation/agent`. In cascaded there is only one namespace and
`det_cache` and `cache` are the same object — which is why one code path serves
both the agent and cascaded handoff. (Single-pass `zero_shot` opens neither
detection cache.)*

Part 1 writes five things into the detection cache; Part 2 reads two of them:

| Detection cache slot | Written by | Read by Part 2 |
|---|---|---|
| `scene` | s1 (agent detection only) | ✅ grounds every level's planning; L2's object inventory |
| `physics_rules` | s1 | ✅ (context) |
| `mishap` | s2, possibly replaced by s3 | ✅ via `essence()`; also **copied** into the output file |
| `violated_rules` | s2 | ✅ via `essence()` |
| `consequence` | s2 (`reasoning.consequence_projection`) | ✅ via `essence()` — but **dropped** by cascaded (§3) |

`essence()` is computed on read and never persisted:
`{will_fail, mishap_type, anticipated_outcome, violated_rules, consequence}`.

The cascade it seeds, on one concrete failure:

| Level | What the essence turns into |
|---|---|
| essence | `mishap_type = balance violation`, `consequence = body drops` |
| **L1** | "person loses balance and falls" |
| **L2** | hand **releases** support → body drops (`verb` · `primary_object` · `final_state`, per timestep) |
| **L3** | person–floor edge `standing_on` → **`fallen_on`** (`edge_deltas`, per timestep) |

### What happens when detection is missing

The gate is `det_cache.has_detection()` — *a non-empty `mishap` slot*, nothing
else. `scene` presence cannot be the gate, because zero-shot detection never
writes one.

| `run_detection_if_missing` | `require_detection` | Behaviour |
|---|---|---|
| `false` | **`true` (default)** | **RuntimeError** — "Run early detection first" |
| `false` | `false` | warn → proceed with an **empty essence** |
| `true` | either | run `detection_pipeline.run_segment` **inline** into the detection cache, then re-check: still no mishap → RuntimeError if `require_detection`, else warn and proceed |

Single-pass `zero_shot` / `re_zero_shot` skip this gate entirely — they predict
the mishap themselves.

---

## 2. The unified schema

One `GlobalPrediction` per segment covers every task, and **ground-truth files
use the identical shape** — which is what makes scoring a field-by-field compare
rather than a translation layer.

```
GlobalPrediction
├── identity     video_id · segment_id · dataset · horizon
├── provenance   mode · vlm_model · reasoning · tools_used
│                stage_context · raw_response
└── tasks
    ├── mishap                     will_fail · mishap_type ·          ← Part 1
    │                              mishap_description · confidence
    ├── event_prediction           event · time_horizon · confidence  ← Part 2 / L1
    ├── interaction_anticipation   fps · n_frames · frames[] ·        ← Part 2 / L2
    │     TEMPORAL                 confidence + mirror of frames[0]      (rollout)
    │     └─ frames[i] = {frame_index, timestamp_sec,
    │                     interactions[] — one entry per concurrent
    │                     interaction, primary first,
    │                     + flat mirror of interactions[0], confidence}
    └── scene_graph_anticipation   fps · n_frames · frames[] ·        ← Part 2 / L3
          TEMPORAL                 confidence + mirror of frames[0]      (rollout)
          └─ frames[i] = {frame_index, timestamp_sec,
                          nodes, edges, edge_deltas, confidence}
```

Two invariants do real work:

**① Multi-interaction frames.** A frame carries a **list**: the primary / most
salient interaction first, plus **unintended** ones — e.g. a substance spilling
from a lifted container. The flat fields (`verb`, `primary_object`, …) are a
**derived mirror of `interactions[0]`**. The schema layer *rejects* the old flat
single-tuple input (`normalize_interactions`); the response boundary *heals*
bare arrays and flat tuples into the list shape. The list is clipped at **8 per
frame** — each frame's list feeds the next rollout step, so a degenerate
generation would otherwise compound across the whole sequence.

**② No geometry on predicted nodes.** `strip_node_geometry` removes
`bbox`/position from every *anticipated* node: future positions cannot be
localized, so only objects and relations are scored. **Ground-truth nodes keep
their `bbox`** — a hosted model looking at the real frames can localize.

Healing lives at the **response boundary**, rejection lives in the **schema** —
the same shape is forgiven coming out of a VLM and refused coming out of a file.

---

## 3. Mode `cascaded` — three phases

Not one call. A **1 + 2K** call baseline: direct prompts conditioned on the
detection results, with the same temporal rollouts the agent mode produces.
This is the **historical `zero_shot`** mode, renamed `cascaded` (the `zero_shot`
name now belongs to the single-pass baseline in `singlepass_pipeline.py`, which
needs no detection cache — see [ANTICIPATION.md §3](ANTICIPATION.md#3-modes)).

| Step | What runs | Refusal on failure |
|---|---|---|
| gate | detection gate (§1). Cascaded shares the `detection/zero_shot` namespace, so `det_cache` **is** `cache` | RuntimeError per §1 |
| spec | read slot `rollout_spec` → `fps` · `K` · `timestamps`<br>*fallback: `cfg.forecast.temporal`, `K = fixed_k`* | — |
| **Phase 1 — event** · 1 call | prompt `configs/prompts/anticipation/zeroshot/anticipation.yaml` + `$detection_context` + frames; `_query_vlm` → logprobs when `confidence.logit` | parse error → **`mode = parse_error`**, segment refused |
| **Phase 2 — interaction rollout** · K calls | for `i` in 0…K−1: plain query at `t = timestamps[i]`; `normalize_interactions` → the list shape only; `prev_interaction ← json({interactions: […]})`, autoregressive | per-step failures counted |
| bridge | **`compact_interaction_view`** — the full K-frame list alone can overflow the context window of *every* Phase-3 step | — |
| **Phase 3 — scene-graph rollout** · K calls | for `i` in 0…K−1: plain query at `t = timestamps[i]`, context = detection + event + **compact** interaction; `strip_node_geometry`; `prev_graph ← json({nodes, edges})`, autoregressive | per-step failures counted |
| assemble | `GlobalPrediction(mode='cascaded')` + mishap copied from `det_cache` | see below |

**Refusal.** Cascaded is now under the same shared validation contract as the
other settings (`anticipation/common/validation.py`): a segment is refused when
the event call is unparseable, when every step of **both** rollouts failed, or
when a rollout is **hollow** — under 50 % schema-valid frames. Per-phase failure
counts land in `stage_context.rollout_parse_failures`, per-level valid-frame
counts in `stage_context.level_quality`, and refused levels in
`stage_context.hollow_levels`.

Three things the prose glosses:

- **The rollout calls re-send the same images every step.** Only the text tail
  (`prev_*`, the target timestamp) changes. That is why the API path pins
  `images_first: true` — it maximizes the provider's prompt-cache prefix.
- **Grounded confidence covers Phase 1 only.** The event gets the full treatment
  (logprobs + optional sampling); the 2K rollout steps use a plain `query`, and
  their `confidence` is the **mean of the model's own verbalized per-frame
  numbers** — ungrounded.
- **Cascaded anticipation writes nothing to the cache.** It only reads
  (`rollout_spec`, `mishap`, `essence()`). Every slot in the shared namespace was
  put there by detection or by the driver. (`re_cascaded` is the exception: it
  reads `detection/zero_shot` and writes its own `anticipation/ReCascaded`
  scratchpad.)

### The dropped consequence

`essence()` returns five fields. `_format_detection_context` renders four of
them into `$detection_context`:

| Field | Reaches the cascaded prompt? |
|---|---|
| `will_fail` | ✅ |
| `mishap_type` | ✅ |
| `anticipated_outcome` | ✅ |
| `violated_rules` | ✅ |
| **`consequence`** | ❌ **silently dropped** — the cascaded baseline never sees s2's consequence projection, though the agent levels (L1) do |

---

## 4. Mode `agent` — the hierarchical cascade

Each level conditions on the levels above it, so the cascade is coarse-to-fine
and internally consistent.

![The L1 to L2 to L3 cascade: scene-level event, object-level interaction, relational scene graph](figures/anticipation_cascade.svg)

*The cascade, carrying one concrete failure ("balance violation → body drops")
down through the three altitudes. Each level adds resolution the one above it
cannot express: L1 names the event, L2 names the object and the verb per
timestep, L3 names the relation that flips. The two panels on the right explain
the couplings that are easy to get wrong — why L2 reaches L3 only as a **compact
view**, and why L2's unintended interactions (a spill) must become L3 candidate
nodes.*

`run_segment`, in order:

1. `_ensure_detection` (§1).
2. copy **`mishap`** from `det_cache` — *so the output file is complete and
   per-task comparable*.
3. frames + `prior_video_context` (see [Part 1 §3](EARLY_DETECTION_DIAGRAMS.md#3-frames--what-the-vlm-actually-sees)).
4. **`_load_tool_evidence`** — distilled overview of ALL tools (§7).
5. **`_request_tool_detail`** — the agentic drill-down, 1 VLM call (§7).
6. for each `name` in `forecast.levels`:
   `interaction`/`scene_graph` **and** `temporal.enabled` → `loop.run_temporal_rollout` (§6);
   `event` → `loop.run_level` (§5).
7. `builder.from_dict(estimate)` → `pred.{event_prediction | interaction_anticipation | scene_graph_anticipation}`; combined confidence → `sub.confidence` when `override_field_confidence`.
8. quality gate (§11): empty levels → `stage_context.empty_levels`; hollow
   rollouts → `stage_context.hollow_levels`; **any** empty or hollow requested
   level → `mode = parse_error`, file **not** written.

### What each level reads, and from which cache

This is the dual-cache in one table — **`scene` always comes from the detection
cache; the level slots always come from the anticipation cache.**

| Level | Reads from the **detection** cache | Reads from the **anticipation** cache | Writes |
|---|---|---|---|
| **L1 — event**<br>scene-level | `scene`, `essence()` — will_fail, mishap_type, anticipated_outcome, violated_rules, **consequence** | — | slot `event` |
| **L2 — interaction**<br>object-level + temporal | `scene` → object inventory (`objects` \| `equipment` \| `items`), `essence()` | `event` | slot `interaction` |
| **L3 — scene_graph**<br>relational + temporal | `scene` → node hints, `essence()` | `event` + **`compact_interaction_view`** of `interaction`, `observed_graph` baseline | slot `scene_graph` |

- **L1** asks: given the failure and the scene, what event happens next?
- **L2** carries **closed vocabularies** in its context (first 40 verbs +
  `state_change_type`, from `event_taxonomy`) and asks which object is the
  **locus of change**, via what verb / tool / destination, to what `final_state`
  — per timestep.
- **L3** builds its **candidate node set** from the scene objects ∪ every object
  named in L2's tuples (`primary_object`, `tool_object`, `destination`) —
  *including the unintended ones, e.g. a spill* — and predicts future graphs plus
  `edge_deltas` versus the previous frame.

`compact_interaction_view` is not an optimization — it is a **requirement**. L3
runs K rollout steps and the L2 context rides on every one of them; the full
K-frame result alone can overflow the context window. The compact view keeps the
trajectory endpoints plus the deduped distinct tuples.

---

## 5. The Plan → Observe → Reflect loop

One engine behind every level. A level is just a `LevelSpec` — a slot key, a
prompt file, a label, and a **context builder that reads the caches at the right
altitude**.

![The plan-observe-reflect loop and the two grounded confidence signals that steer it](figures/level_loop_confidence.svg)

*The loop (left) and the measurement that steers it (right). Two gates, not one:
**`validate_estimate` runs first**, and an invalid estimate is scored 0 without
any probe — running P(True) on junk is how `{}` used to score 0.99 — so
selection is validity-first and confidence only ever ranks candidates that are
already well-formed. Confidence is then the **control signal**: it decides
whether REFLECT (and REPLAN) run and which estimate is kept. Hence the backend
matrix on the right: on transformers or a hosted API the logit signal is simply
`None`, the loop degrades to sampling (or to the verbalized number it was built
to replace), and your `confidence` fields stop meaning the same thing. The panel
at bottom right is the rollout's own arithmetic — coverage-aware, and a churn
penalty rather than a persistence reward, so a frozen sequence earns nothing
extra.*

`loop.run_level`, step by step:

| Step | What happens |
|---|---|
| `LevelSpec` | `name` · `subobj_key` · `prompt_file` · `label` · `context_fn(det_cache, cache, essence) → str` |
| header | `_augment_header(context_header(context), cache)` (§7) |
| **PLAN** | what to predict at this altitude → a short structured expectation. *Failure is tolerated: returns `''` and the loop goes on.* Thought: `plan` |
| **OBSERVE** | `_observe_validated` = `_query_json_retry` → **`heal_estimate`** → **`validate_estimate`**. Thought: `observe` |
| score | **valid** → `combined = w_logit·P(True) + w_sampling·agreement`.<br>**invalid** → `combined = 0.0`, no probes run at all |
| select | `_better_candidate` — **validity first** (below) |
| stop? | `valid AND combined ≥ refine.threshold`, or last iteration → `cache.write_slot(level, best, stage='forecast')` |
| **REFLECT** | valid → critique the estimate against the plan + evidence (1 VLM call).<br>invalid → **`schema_failure_critique`**, deterministic, **no VLM call**. Thought: `reflect` |
| **REPLAN** | `refine.replan` and the critique is non-empty → revise the plan (1 VLM call). Thought: `replan` |
| re-OBSERVE | with `prior_block` = estimate + critique in the prompt |

**Validity-first selection** (`_better_candidate`) is the rule that matters:

| Comparison | Winner |
|---|---|
| valid vs invalid | **valid**, regardless of confidence — the P(True) probe happily endorses `{}` at ~0.99, so confidence is meaningless across the validity boundary |
| both valid (or both invalid), both scored | higher `combined` |
| scored vs unscored | **scored** — an unscored estimate never displaces a scored one |
| both unscored | the **latest** (most refined) — so a transformers backend that cannot produce logits falls back to the most-refined estimate, not the first |

A level whose every iteration is invalid stores `{}` at confidence **0.0** —
invalid content is never exposed to downstream levels or to the scorer.

**What validation checks** (`anticipation/common/validation.py`, shared by all three
settings):

| Level | Must hold |
|---|---|
| `event` | non-empty `event` string |
| `interaction` | every tuple has a non-empty `verb` **and** `primary_object` |
| `scene_graph` | node ids/labels unique + non-empty; edge fields present with **endpoint references resolvable against the node set**; `edge_deltas` correctly typed with allowed operations |

**Blind refinement is refused.** `refine.enabled` with neither `refine.verify`
nor `confidence.sampling` has no ranking signal — the threshold can never be
reached and "latest wins" is not evidence of improvement. The loop logs a
warning and clamps to a single observation.

**`refine.enabled: false` does not mean zero verify calls.** It sets `iters = 1`,
but the body still runs `_verify` when `refine.verify: true` — so each level pays
one P(True) probe regardless. Only the *reflect* branch is skipped. And
`refine.enabled` is further gated per level by `refine.tasks`.

### Parse robustness

| Response shape | Handling |
|---|---|
| dict | ✓ estimate |
| **bare top-level array** `[{…}, {…}]` | wrapped under `interactions` — a valid answer, not a failure; models routinely drop the envelope |
| **flat single tuple** `{verb: …}` | wrapped → `{interactions: [{…}]}` — the schema rejects this shape, so it is healed *here* |
| unparseable, response **empty** | **no retry** — zero tokens generated (context overflow or immediate EOS); a longer prompt cannot help. Postmortem → DEBUG log |
| unparseable, response non-empty | retry **once** with a strict-JSON reminder; a model that fails twice on the same prompt will not comply |
| **scene-graph node keyed `name` / `object_name` / `node`** | aliased to `label` by `heal_scene_graph` *before* validation — the schema requires `label` and the scorer reads it, so an unhealed graph is refused *and* would score 0 |
| **edge / added-changed delta naming a node not in `nodes`** | a **label-only** node is synthesized (no geometry) — the endpoint was clearly perceived, just under-declared, and `confidence._triples` already resolves unknown endpoints to their own label. `removed` deltas are *not* healed (the object may legitimately have left the scene) |
| parsed but **schema-invalid** | retry **once** with the deterministic `schema_failure_critique`, then store the empty estimate at confidence 0 |
| retry still fails | return `{}` — **never** the parse-error sentinel dict, which would masquerade as a valid estimate |

---

## 6. The temporal rollout (L2 + L3)

L1 predicts once. L2 and L3 predict **K times**, autoregressively, at timestamps
that are *given to them*.

![The K-step rollout timeline: t=0 excluded, autoregressive steps, prediction and ground truth aligned](figures/temporal_rollout_timeline.svg)

*The rollout on a real time axis. `t = 0` is the PNR — the last frame the model
was **shown** — so the forecast starts at `1/fps`; predicting `t = 0` would be
free marks. Each step feeds the next through `$prev_step` while the images stay
identical. The green panel is the payoff: because both the predictor and the
ground-truth run read the same frozen spec, their `(frame_index, timestamp_sec)`
pairs match exactly and scoring never becomes a resampling problem.*

`loop.run_temporal_rollout`:

1. Read slot **`rollout_spec` before planning**, so the plan prompt's `$fps` /
   `$total_frames` resolve → `fps` (3.0) · `K` · `timestamps`.
2. **PLAN once** — one temporal trajectory up front, given `fps`, `K`, and the
   horizon in seconds.
3. **First-step reference.** For L3, if the `observed_graph` slot holds a
   structured snapshot of the decision-point state, it becomes `$prev_step` *and*
   is **prepended to the sequence** for the consistency/transition terms — so the
   first future frame's `edge_deltas` are scored against a real observed
   baseline instead of "(none)". For L2 the first step starts from
   `"(none — first future frame)"`.
4. For `i` in 0…K−1 at `t = timestamps[i]`, run the same PLAN/OBSERVE/REFLECT
   iteration budget as §5 — the rollout prompt carries the **explicit target
   timestamp** and `$prev_step` (`frame_index` rendered **1-based**: "frame i+1
   of K"), the verifier and the critique receive the trajectory plan *and* the
   previous predicted state, and `frame_assembler` writes the canonical frame
   dict (`frame_index` stored **0-based**).
5. Aggregate → `aggregate_sequence_confidence` (§9) → `result_assembler` →
   `{fps, n_frames, frames[], + mirror of frames[0], confidence}`.

Three contracts that keep a long rollout from poisoning itself:

- **An invalid step never becomes `prev_step`.** It is stored as an **empty
  frame at confidence 0.0**, and the last *valid* frame (or the observed
  baseline) remains the autoregressive reference. Junk cannot compound.
- **At most one mid-rollout REPLAN per segment** (`replanned` latch) — the
  replan is a cost bound, not a per-step option.
- **Every iteration is persisted** — as cache thoughts and in the returned
  trace, so `stage_context["anticipation_trace"]` carries per-frame
  `iterations[]`, `critiques[]` and `chosen_iteration`.

### K is an oracle input, not a prediction

`driver._write_rollout_spec` decides where `fps` · `K` · `timestamps` come from:

| Condition | Source | Note |
|---|---|---|
| `temporal.enabled: false` | no `rollout_spec` written | — |
| frozen `TimestampSpec` has this segment | **`seg_spec.to_rollout_spec()`** | **the preferred path — identical to the ground truth's timestamps** |
| no spec, `k_source: fixed` | `K = min(fixed_k, max_graphs)` | — |
| no spec, otherwise | `K = num_future_graphs(pnr_ts, end_ts, fps, max_graphs, default_horizon_sec)` = `round((end − pnr) × fps)`, capped | fallback |

Because the spec fixes K *and* the timestamps, predicted and GT sequences align
1:1 for scoring. `max_graphs` applies **only** in the no-spec fallback: the spec
is the alignment authority and supersedes the cap (with a warning). To actually
bound K, rebuild the spec with `timestamps.max_frames`.

### The per-level assemblers

| | **interaction** | **scene_graph** |
|---|---|---|
| normalize | `normalize_interactions(raw)` → the LIST shape only (flat input rejected → warn, frame left empty) | `strip_node_geometry(nodes)` — no bbox on a forecast |
| shape | clip at **8**, salience-ordered → the most important survive | `edges` + `edge_deltas` (what changed vs `t_{i−1}`) |
| mirror | `first = interactions[0]` or empty slots; `frame.update(first)` → **the flat mirror** | top-level mirror of `frames[0]` |
| `prev_step` | `json({interactions: […]})` — the **full list** carries forward | `json({nodes, edges})` — `edge_deltas` are **not** carried forward; they are per-step output, not state |

`t = 0` is excluded everywhere by construction: step *i* targets
`t_i = (i+1)/fps`, so the first predicted moment is `1/fps` after the PNR.
`t = 0` is the PNR frame itself — the last *observed* context frame handed to the
model — so "forecasting" it would be trivial.

---

## 7. Header assembly + the tool drill-down

Every level query carries the same assembled header. This is where the
perception tools enter the forecast.

`_augment_header` composes, in order:

| Block | Content | When |
|---|---|---|
| `prior_video_context` | batch summaries of the earlier frames | only when frames were batch-summarized |
| level context header | scene / essence / L1 / L2 slots (§4) | always |
| `## PERCEPTION TOOL GUIDE` | `configs/prompts/anticipation/tool_guide.yaml` — each tool's distilled output shape + how to weigh it (trust tools over visual guesses for contact/speed/geometry; **the evidence stops at the decision point**) | `use_tool_context` |
| `## TOOL EVIDENCE (…)` | the distilled overview, ALL tools | `use_tool_context` |
| `## DETAILED TOOL EVIDENCE (…)` | full data the model itself requested | after a successful drill-down |

The same tool guide is injected into detection s3 — one shared prompt block.

The evidence itself is a three-step loop, run **once per segment** — not per
level, not per rollout step:

| Step | Cost | What happens |
|---|---|---|
| **① OVERVIEW** | free (no VLM call) | `ALL_TOOLS` summarized at the decision-point frames (`forecast.tool_frames_back = 6`) → **distilled** → slot `tool_evidence` |
| **② DRILL-DOWN** | **1 VLM call** | the model sees essence + overview + tool guide and requests up to `tool_detail_max_tools` tools' COMPLETE data (prompt `configs/prompts/anticipation/tool_detail.yaml`). Validation: dedupe ∩ `ALL_TOOLS`, truncate to max → thought `tool_detail` `{reason, requested, loaded}`. An empty/unparseable request **skips** the drill-down — best-effort, never fatal |
| **③ DETAIL** | on demand | requested tools' FULL (undistilled) summaries → slot `tool_evidence_detail` |

Both slots ride on **every** level query.

**Re-entry is idempotent.** If `tool_evidence` is already present it is
re-distilled (via the `_distilled` mark) and rewritten only if it changed — so a
stale oversized cache from before distillation existed cannot keep bloating
prompts.

The distillation and the PNR-truncated source cache are drawn in
[EARLY_DETECTION_DIAGRAMS.md §6](EARLY_DETECTION_DIAGRAMS.md#6-tool-evidence--cache-to-prompt) —
same code, same leak guarantee.

---

## 8. The shared timestamp spec

Freeze the post-PNR moments **once**, so the predictors and the ground truth
annotate the same future and scoring is a direct compare.
`scripts/build_timestamp_spec.py` — run once per dataset.

**How long is the post-PNR window?** (`extent_source`)

| Source | Extent | Used for |
|---|---|---|
| `annotation_end` | `end − pnr_ts` | CaptainCook (every segment has `end`) |
| `video_end` | `full_segment_duration − pnr_offset` (reads the segment video) | OOPS (no annotation `end`) |
| `fixed` | `fixed_horizon_sec` | quick tests |
| **`auto` (default)** | annotation_end → video_end → `default_horizon_sec` | both datasets |

Then `K = floor(extent × fps)` and `timestamps = [1/fps, 2/fps, …]`
(`= 0.333, 0.667, 1.0 …` at `fps: 3.0`), written to
**`{spec_dir}/{dataset}_timestamps.json`** as a `SegmentSpec`:
`pnr_ts · fps · extent_sec · extent_source · timestamps · end_ts · file_start`.

Consumed by both sides:

| Consumer | How |
|---|---|
| **forecast driver** | `seg_spec.to_rollout_spec()` → cache slot `rollout_spec` → L2 / L3 read it |
| **ground-truth run** | samples the FULL video at `PNR + each timestamp` |

→ **identical `(frame_index, timestamp_sec)` pairs on both sides → field-by-field
scoring.**

By default the FULL window is covered (`max_frames: null`,
`max_horizon_sec: null`). CaptainCook reaches ~190 s post-PNR → **K ≈ 570** at 3
fps — set either cap to bound cost on the long tail.
`timestamps.use: false` reverts to on-the-fly K derivation.

One wrinkle worth knowing when reading a cache by hand: `to_rollout_spec()`
**renames `extent_source` to `k_source`**. A `rollout_spec` whose `k_source`
reads `annotation_end` came from the frozen spec; one reading `video_duration`
came from the driver's fallback.

Note the asymmetry between tasks: `timestamps` are shared by **interaction and
scene graph**, while **event** covers the whole post-PNR window as a single
label with no per-frame timestamp.

---

## 9. Grounded confidence

Never the VLM's self-reported number. Two grounded signals, combined
(`anticipation/common/confidence.py`).

| Signal | Measures | How |
|---|---|---|
| **Logit-grounded** — *hierarchical* | how probable the model considered its own words | **P(True) verify probe** — a Yes/No call *"Is this prediction correct?"*, `P(Yes)` read from the Yes/No logits (`runner.yes_no`) |
| **Logit-grounded** — *cascaded* | same | aggregate per-token logprobs over each field's **content** (not the JSON scaffolding) → `geo_mean = exp(mean logprob)`. *Single-pass `zero_shot`: no grounded confidence at all* |
| **Distribution-grounded** | how **stable** the prediction is | draw `k` samples at `temperature`/`top_p` → agreement matched to the field's structure |

Agreement metric per level:

| Level | Metric |
|---|---|
| **L1 event** | fuzzy text similarity (`difflib`) — paraphrase-tolerant |
| **L2 interaction** | soft-set **F1 over ALL interaction tuples** (greedy slot-similarity matching), plus a `per_slot` majority-vote breakdown — so a contradicted or dropped concurrent interaction (a spill, a collision) lowers the score even when the primary tuple agrees |
| **L3 scene_graph** | symmetric **triple-set Jaccard** + node-label recurrence, by label (id-invariant), **per timestep** |

`combined = (w_logit·logit + w_sampling·sampling) / Σw`. The verbalized
self-report is a **last-resort fallback only**, never blended in.

**Sampling agreement is coverage-aware and set-complete.** Every sampled
generation is schema-validated exactly like the primary, and agreement is scaled
by `valid_samples / requested_k` — one agreeing valid sample out of five
requested scores ~0.2, and all-invalid samples score **0.0**, never 1.0. (If
fewer than half the resamples parse, the signal is dropped entirely — agreement
over the survivors would be wildly overconfident.)

### Sequence confidence (L2 + L3)

Each timestep gets its own combined score in `frames[i].confidence`.
`aggregate_sequence_confidence` turns those into the sub-object's number:

| Term | Definition |
|---|---|
| base | mean over **all K steps**, with missing signals and invalid steps counted as **0** — one confident step plus nine unscored ones ≈ 0.1, not ≈ 1.0 |
| consistency (L2 + L3) | `temporal_consistency` — node/edge persistence between consecutive frames, transformed as a **churn penalty, not a persistence reward**: `min(c, τ)/τ` with τ = 0.5, so a frozen rollout and one with a correctly declared relation change earn the SAME regularizer and only excessive churn is penalized |
| static-sequence guard (L3) | a completely frozen K ≥ 3 sequence has the consistency term **halved** (`is_static_sequence`) — an anticipated failure that never changes anything is likely mode collapse |
| transition (L3) | `transition_quality` — F1 of each frame's declared `edge_deltas` against the actual **directional** diff (below) |
| blend | `0.75 · base + 0.25 · consistency-term`, gated by `temporal.temporal_consistency_check` |

**`transition_quality` is directional and one-to-one.** `added` declarations
only match actually-ADDED triples and `removed` only actually-REMOVED ones — a
disappeared edge declared "added" earns nothing. A `changed` delta (a predicate
replacement between the same endpoints) is valid only when its declared NEW
predicate actually appears among that pair's added triples **and** it can consume
one actual removal on that pair (a single declaration cannot explain several
removed predicates); a correct `changed` scores 1.0, identical to an explicit
removed+added pair, and a wrong new predicate earns nothing.

The observed L3 baseline (`observed_graph`) is **prepended** to the sequence for
both terms, so the first future frame's transition is scored against the
decision-point state. That baseline holds canonical ID-resolved nodes+edges read
from the `run_tools` `frame_graphs` cache schema, and the slot carries a
`schema_version` so pre-fix string-only baselines are **rebuilt, not trusted**.

The coverage breakdown — `valid_frames`, `scored_frames`, `content_coverage`,
`signal_coverage`, `consistency_effective`, `static_sequence` — lands in
`stage_context["confidence"][…]["aggregation"]`. Downstream levels record the
upstream levels' confidences under `breakdown["upstream"]`.

### Backend support — the thing that silently changes your numbers

| Backend | Behaviour |
|---|---|
| **vLLM** | logprobs ✓ · `yes_no` ✓ → full grounded confidence |
| transformers (e.g. `qwen36`) | logit signals → **`None`** → falls back to sampling, then to the verbalized self-report. `sample()` returns **no** samples (with a warning) rather than `k` temperature-ignoring duplicates, so the sampling signal reads *unavailable* instead of fabricating agreement |
| **API path** (`api_based/`) | `query_with_logprobs` → `(text, None)`; `yes_no` → `None`. Chat APIs expose no usable multimodal logprobs → sampling + verbalized only |

Cost: sampling adds `k` generations **per level**; the reflect loop multiplies by
`max_iters × (plan + observe + verify + critique + k samples)`, plus one replan
call per critique iteration when `replan` fires (at most one per rollout). Both
are opt-in.

---

## 10. Ground truth (OpenRouter)

The GT is produced by a **hosted multimodal model that sees the actual future** —
not by the local predictors. It emits the same `GlobalPrediction` with
`mode = "groundtruth"`.

![Ground-truth generation: the event pass and the chunked, chained frame pass](figures/groundtruth_two_pass.svg)

*The GT run is the mirror image of the predictor: same timestamps, opposite
input — the complete segment video instead of the pre-PNR clip. The event pass
covers the window sparsely in one call; the frame pass walks it in chunks that
are **chained** (`$prev_state`) so node ids survive chunk boundaries. The four
panels along the bottom are what makes a ~36-call, real-money run survivable:
failures split rather than poison, frames always land at their requested index,
a re-run re-bills only what failed, and a hollow result is refused outright.*

**Input.** The **complete** segment video from `paths.segments_root` — the file
that still contains post-PNR content, *not* the pre-PNR clip the predictors use.
`segment_iter` matches `{video_id}_seg{N}[_{start}_{end}].mp4` against the PNR
annotations (PNR offset inside the file = `pnr_frame_ts − file_start`), then
samples at **PNR + each spec timestamp**, so GT and predictions target identical
moments.

| Pass | Calls | What it produces |
|---|---|---|
| **EVENT** | 1 | sparse frames spanning the WHOLE post-PNR window → description (→ `reasoning`) + a one-line event |
| **FRAME** | chunked | post-PNR frames at `fps`, split into chunks of `max_images_per_call` (+ a few pre-PNR context frames each) → per frame: an **`interactions` LIST** (primary + concurrent/unintended, e.g. spills) + a grounded scene graph (**nodes WITH bbox**, edges, `edge_deltas`) |

Frame passes are **chained**: each chunk carries `$event_description` plus
`$prev_state` (the last annotated frame's graph + interactions), so node ids stay
stable and the first frame's `edge_deltas` have a real reference across chunk
boundaries. A 190 s / K ≈ 570 segment = 1 event call + ⌈570 / `max_images_per_call`⌉
frame calls.

Output: `{gt output_dir}/{model_slug}/{dataset}/{video_id}[_segN].json`, where
`model_slug` is the OpenRouter id with `/` → `__` and `:` → `_`.

### The four robustness mechanisms

| Mechanism | What it does |
|---|---|
| **Split-on-truncation** | a chunk truncated (`finish_reason == "length"`) or unusable is split into halves and each half retried (chaining `prev_state`); a single frame that still fails is stamped empty and counted |
| **Frame-index alignment** (`_stamp_chunk`) | models skip/duplicate frames — entries carrying a valid in-range `frame_index` are placed **at** it, the rest fill positionally → **always exactly K entries** at the requested pairs |
| **Raw-response sidecar cache** | every raw API response → `{out_dir}/_raw/{stem}/` (`event.json`, `frames_0000_0015.json`, …); a re-run **re-bills only the calls that failed**; unparseable/truncated raws are re-queried, never reused |
| **Hollow-GT rejection** | event pass failed **OR** >50 % of frames failed **OR** >50 % have no usable `interactions` → `mode = "parse_error"` → the driver **refuses to write it**, so `skip_existing` cannot entomb a hollow file (successful chunks stay in the raw cache). Accounting → `stage_context["gt_window"]`: `api_calls` · `chunk_splits` · `failed_frames` · `empty_interaction_frames` |

The client is a small OpenAI-compatible `/chat/completions` wrapper; frames are
sent inline as base64 `data:` URIs (no external hosting). **The API key is read
from `$OPENROUTER_API_KEY` — never from the config.**

`experimental_padded_gt.py` and its DashScope twin are standalone, machine-pinned
scripts that prepend ~9 continuous *local-context* frames before each chunk
(`[global ctx] + [local ctx] + [target]`) to test whether motion-trajectory
context improves per-frame uniqueness. They patch the prompt in-memory and are
**not** part of the production run.

---

## 11. Output, refusal and scoring

```
{output_dir}/
├── timestamp_specs/{dataset}_timestamps.json          §8 — read by BOTH sides
├── {method}/{mllm}/{dataset}/{stem}.json              predictions
│     method = anticipation/{zero_shot | cascaded | agent}
│            | anticipation/{ReZeroShot | ReCascaded | ReAgent}
│     (detection/* written alongside by Part 1)
├── groundtruth/{model_slug}/{dataset}/{video_id}.json §10
│   └── _raw/{video_id}/*.json                         per-call cache
├── thinking/{namespace}/{mllm}/{dataset}/{stem}.json  ThinkingCache
│     namespace = detection/zero_shot | detection/agent
│               | anticipation/agent | anticipation/zero_shot
│               | anticipation/ReCascaded | anticipation/ReAgent
└── logs/{run_name}_{timestamp}.log
```

What lands in a prediction file:

| Field | Content |
|---|---|
| the 3 textual sub-objects | filled, **+ detection fields copied from the cache** → the file is complete and per-task comparable |
| each sub-object's `confidence` | the grounded **combined** score |
| `stage_context["confidence"]` | per-field breakdown, incl. the coverage-aware `aggregation` detail and `upstream` confidences |
| `stage_context["anticipation_trace"]` | per-level plan/observe/reflect thoughts, incl. per-frame rollout `iterations[]` / `critiques[]` / `chosen_iteration` |
| `stage_context["level_quality"]` | per-level valid-frame counts |
| `stage_context["hollow_levels"]` / `["empty_levels"]` | which levels failed the quality gate |
| `stage_context["provenance"]` | the prompt/config fingerprint (§ below) |
| `stage_context["thinking"]` | compact cache view (+ `detection_thinking` in agent mode) |

### The shared refusal contract

`anticipation/common/validation.py` is the single authority for **all three
settings**. A segment is flagged `mode = "parse_error"` — and **not written**, so
`skip_existing` retries it next run — when:

| Trigger | Applies to |
|---|---|
| any requested level is empty or schema-invalid | agent · cascaded · single-pass |
| any temporal rollout has **< 50 % schema-valid frames** (the "hollow" rule, mirroring the GT rejection policy §10) | agent · cascaded · single-pass |
| the first mishap+event call is unparseable | single-pass `zero_shot` |
| event pass failed / >50 % frames hollow | ground truth (§10) |

Per-setting nuance: agent/`re_agent` and cascaded additionally give a
parsed-but-invalid step **one deterministic schema-critique retry**, and an
invalid step never becomes the autoregressive `prev_step` context. Single-pass
`zero_shot` has no per-frame retry — it is one resumed generation by design, so
validation there only decides whether the file is usable, and the `max_windows`
config cap is excluded from the hollow denominator.

**Partial-but-mostly-valid files ARE written**, with the gaps quantified in
`level_quality` — so scoring can separate infrastructure failures from model
capability.

### Versioned skipping (fingerprint provenance)

Every mode stamps `stage_context["provenance"]` covering the full behaviour
surface: prompt SHA-1s, source hashes of the behaviour-critical modules (loop,
validation, confidence, tools_io, the pipelines), the complete frames /
detection / forecast / timestamps / single_pass / refine / confidence config,
`max_new_tokens`, active horizon, effective local/API model configuration, a
lightweight local-checkpoint content signature, and the per-dataset
timestamp-spec content hash.

The driver computes the fingerprint per `(mode, model, dataset, horizon)` from
the **effective** mode config (`mode_cfg_transforms` — `re_agent`'s forced
`refine.enabled` fingerprints identically in the driver and in the file), so
*stamped == checked*.

| `skip_existing_policy` | Behaviour |
|---|---|
| **`fingerprint` (default)** | skip only when the file's stored fingerprint matches; mismatching **and unstamped** files are regenerated (same as `--regenerate-stale`) |
| `exists` | legacy opt-out — skip any existing file |

The API driver applies the same gate.

### Scoring

Predictions and GT are consumed by
[`anticipation/evaluation/textual_scoring.py`](../anticipation/evaluation/textual_scoring.py)
(driver `scripts/evaluate_textual_anticipation.py`; full detail in
[TEXTUAL_ANTICIPATION_SCORING.md](TEXTUAL_ANTICIPATION_SCORING.md)):

| Task | `direct` (index-aligned) | `dtw` (warp-aligned) |
|---|---|---|
| **event** | sentence-embedding cosine | identical to direct |
| **interaction** | per-timestamp soft-set P/R/F1 over interaction tuples, slot-weighted, **Hungarian max-cardinality** matching + a per-slot **gate** | DTW over a cardinality-aware soft-F1 matrix → `dtw_similarity` |
| **scene_graph** | node F1 + triplet F1 + **`edge_deltas` F1**, endpoints resolved **id → label** first | the same three channels, each DTW-aligned |
| **overall** | mean of the three task headlines | same |

Frames are scored over the **full frame universe** `max(n_pred, n_gt)` — a
missing predicted frame is an empty set (0 recall) and an extra one is
empty-GT (0 precision), so under/over-coverage lands in the headline F1;
jointly-empty frames are skipped as uninformative. `mean_timestamp_drift_sec` is
reported as an alignment check.

---

## 12. The six modes side by side

| Mode | Output tree | Cache namespaces (read → write) | Detection needed | Calls / segment | Confidence |
|---|---|---|---|---|---|
| `zero_shot` | `anticipation/zero_shot` | — → `anticipation/zero_shot` (`rollout_spec` only) | **no** | ⌈K / `single_pass.window`⌉ windowed generations | self-reported |
| `cascaded` | `anticipation/cascaded` | `detection/zero_shot` (shared object) | yes | 1 + 2K | logit on the event only |
| `agent` | `anticipation/agent` | `detection/agent` → `anticipation/agent` | yes | 1 drill-down + per level: plan + K × (observe + verify/critique) | P(True) + optional sampling |
| `re_zero_shot` | `anticipation/ReZeroShot` | — → `anticipation/ReZeroShot` | **no** | as `zero_shot` | as `zero_shot` |
| `re_cascaded` | `anticipation/ReCascaded` | `detection/zero_shot` → `anticipation/ReCascaded` | yes | as `cascaded` | as `cascaded` |
| `re_agent` | `anticipation/ReAgent` | `detection/agent` → `anticipation/ReAgent` | yes | as `agent`, with **REFLECT forced on** (~1.3–4× agent) | as `agent` |

The `Re*` trees are the post-validation-overhaul reruns: identical runners,
fresh output trees and anticipation-side caches, so the fixed-pipeline results
sit beside the legacy columns. **Detection is never re-run** — every mode reads
the existing detection caches read-only, which is what isolates the
anticipation-pipeline changes. `re_zero_shot` / `re_cascaded` do *not* force the
reflect loop; only `re_agent` does.

---

## See also

- [ANTICIPATION.md](ANTICIPATION.md) — levels, config, ground truth, file map
- [EARLY_DETECTION_DIAGRAMS.md](EARLY_DETECTION_DIAGRAMS.md) — Part 1's
  drawings: the driver, the frame sampler, the tool-evidence pipeline
- [RUN_ANTICIPATION.md](RUN_ANTICIPATION.md) — commands
- [API_ANTICIPATION.md](API_ANTICIPATION.md) — the same pipelines with the runner
  swapped for a hosted API
- [TEXTUAL_ANTICIPATION_SCORING.md](TEXTUAL_ANTICIPATION_SCORING.md) — scoring
  in detail · the benchmark specification
