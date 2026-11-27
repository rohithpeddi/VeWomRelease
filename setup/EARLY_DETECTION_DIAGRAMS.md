# Early Detection — Diagrams

Visual companion to [EARLY_DETECTION.md](EARLY_DETECTION.md) — **Part 1** of the
two-part subsystem (detect *that* something is going wrong). Part 2's drawings
live in [ANTICIPATION_DIAGRAMS.md](ANTICIPATION_DIAGRAMS.md); the two docs share
the reference architecture and the conventions below.

Everything is described for **one segment** — one pre-PNR VideoContext clip
(`{video_id}_seg{N}.mp4`) — because that is the unit the driver, the cache, and
the output file are all keyed by.

> **Figures.** This doc carries the rendered architecture SVGs from
> `setup/figures/` plus tables and prose. Mermaid sources were removed — the
> SVGs are the canonical drawings; everything else that used to be a flowchart
> is now a table.

### Conventions used inside the SVGs

- **Yellow** — the component being explained.
- **Blue** — the ThinkingCache: the durable handoff between the two pipelines.
- **Red** — a refusal path (the segment is *not* written; a re-run retries it).
- **Grey** — inactive under the default config, or dead.
- **Solid** edges are dataflow; **dashed** edges are reads / writes / triggers.

---

## Contents

- [1. Where Early Detection sits](#1-where-early-detection-sits)
- [2. The shared driver — one segment](#2-the-shared-driver--one-segment)
- [3. Frames — what the VLM actually sees](#3-frames--what-the-vlm-actually-sees)
- [4. Mode `zero_shot` — one call](#4-mode-zero_shot--one-call)
- [5. Mode `agent` — the staged pipeline](#5-mode-agent--the-staged-pipeline)
  - [s1 — planning](#s1--planning) · [s2 — P2C-CoT](#s2--p2c-cot) ·
    [s3 — reflection](#s3--reflection)
- [6. Tool evidence — cache to prompt](#6-tool-evidence--cache-to-prompt)
- [7. The ThinkingCache](#7-the-thinkingcache)
- [8. Confidence](#8-confidence)
- [9. Every refusal path](#9-every-refusal-path)
- [10. Output layout](#10-output-layout)

---

## 1. Where Early Detection sits

Two pipelines, two scripts, joined by a per-video cache on disk. Detection is
the **producer**; Anticipation is the **consumer** and never writes back into
the detection namespace.

![The two-part subsystem: Early Detection writes the ThinkingCache, Anticipation reads its essence](figures/subsystem_overview.svg)

*The whole subsystem on one page. Part 1 (left) runs s1→s2→s3 and writes the
detection cache; `essence()` — computed on read, never persisted — is the only
thing Part 2 conditions on, alongside `scene`. In agent mode Part 2 writes to a
**second** cache rather than back into the detection namespace. Both halves emit
the same `GlobalPrediction`, which is why detection-only and anticipation
outputs stay comparable per task.*

| | Part 1 — **Early Detection** (this doc) | Part 2 — **Anticipation** |
|---|---|---|
| script | `run_early_detection.py --mode zero_shot \| agent` | `run_anticipation.py --mode zero_shot \| cascaded \| agent \| re_*` |
| writes | detection cache: `scene` · `physics_rules` · `mishap` · `violated_rules` · `consequence` | anticipation cache: `event` · `interaction` · `scene_graph` · `tool_evidence` · `rollout_spec` |
| reads | — | detection cache, **read-only**: `essence()` + `scene` + `physics_rules` |
| fills | `GlobalPrediction.mishap` — *Mishap Recognition* | `GlobalPrediction.event / interaction / scene_graph` — *Textual Anticipation* |

The **mode decides how many caches exist**, and this is the single most
confusing thing in the subsystem:

| Pairing | Namespaces | Shape |
|---|---|---|
| detection `zero_shot` + anticipation `cascaded` | **one**: `detection/zero_shot` | detection writes `mishap`; cascaded reads it and **writes nothing back** |
| detection `agent` + anticipation `agent` | **two**: `detection/agent` (primary, read-only for Part 2) and `anticipation/agent` (secondary) | dual-cache |
| anticipation `zero_shot` (single-pass) | **one**: `anticipation/zero_shot` | no detection read at all; only the driver's `rollout_spec` lives there |
| anticipation `re_cascaded` / `re_agent` | reads `detection/zero_shot` / `detection/agent`, writes `anticipation/ReCascaded` / `anticipation/ReAgent` | dual-cache with a fresh scratchpad |

The namespaces come from the entry scripts, not from the pipelines
(`run_anticipation.py` `_CACHE_METHOD_LABEL` / `_SECONDARY_CACHE_LABEL`); the
driver opens them and hands the pipeline `detection_cache=primary,
cache=secondary`. Cascaded passes `secondary = None`, so `det_cache` and
`cache` are literally the same object — which is why one code path serves both
detection zero-shot and cascaded anticipation.

---

## 2. The shared driver — one segment

Both entry points are thin: they map `mode → run_segment` and hand the loop to
[`anticipation/common/driver.py`](../anticipation/common/driver.py).

| Stage | What happens |
|---|---|
| args | `--config` · `--mode` · `--models` · `--datasets` · `--shard` · `--max-segments` · `--dry-run` · `--regenerate-stale` |
| config | `AnticipationConfig.load()` + `cfg_hook` (e.g. `--levels`) |
| **loop: modes × models × datasets × horizons × segments** | ① mode → method label + cache namespace · ② model → **`VLMRunner(model).load()` once per model**, not per segment · ③ dataset → `collect_segments()` → `_shard()` → `max_segments` · ④ `load_spec_if_exists(spec_dir, dataset)` → frozen timestamp spec or `None` · ⑤ horizon → build the **todo** list (skip filter applied first) |
| concurrency | `parallel.num_workers > 1` **and** `runner.enable_concurrency()` → `ThreadPoolExecutor`, queries coalesced by the **BatchGateway**. vLLM only; transformers falls back to sequential |
| **`_one(seg)`** | `stem = out_stem(seg, horizon, multi_horizon)` = `{video_id}_seg{N}` (+ `_{horizon}`) → `cache = ThinkingCache.open(...)` → `_write_rollout_spec(cache, cfg, seg, ts_spec)` → `pred = run_fn(runner, cfg, …, cache=cache)` |
| write | `pred.mode == 'parse_error'` → **not written**, counted as an error, so `skip_existing` cannot entomb it. Otherwise write `{stem}.json` + `cache.persist()` |

**The skip filter is fingerprint-based.** `skip_existing_policy: fingerprint`
(the default) skips an existing file only when its stored
`stage_context["provenance"]` fingerprint matches the current prompts + config;
mismatching **and** unstamped files are regenerated. `--regenerate-stale` forces
the same behaviour from the CLI; `skip_existing_policy: exists` is the legacy
opt-out. The run summary reports `processed / skipped / stale_regenerated /
errors`.

Two details that bite:

- **`_seg{N}` is always in the stem** — segment 0 too, so filenames match the
  `{video_id}_seg{N}.mp4` clips. (See `out_stem`'s docstring and
  `scripts/rename_outputs_to_seg.py` for the one-time migration.)
- **The driver writes `rollout_spec` even in a detection-only run**, into
  whichever cache the forecast will later read it from. It is the driver's job,
  not the pipeline's — which is why the detection cache carries a slot that
  detection itself never touches.

---

## 3. Frames — what the VLM actually sees

The input file is already trimmed to pre-PNR by
`scripts/generate_video_context.py`, so **the clip's duration *is* the context
window and its last frame *is* the decision point**. Nothing here has to know
where the PNR was.

![Frame sampling and batching on a 6-second clip, from 30 uniform samples to 16 active images](figures/frame_sampling_timeline.svg)

*A worked 6.0 s clip. The sampler produces 30 frames — uniformly, not
dense-tailed, under the default `sampling_fps: 5.0` — and `dense_tail_fraction`
only decides where the `"late"` label starts. Because 30 > the 16-image vLLM
limit, the **last** 16 frames become the images (they hold the decision point)
and the 14 earlier ones are collapsed into text by one summary call. Every stage
prompt is then `prior_context` + stage text + those 16 images.*

| Step | Behaviour |
|---|---|
| probe | `probe_video → (duration, fps, n_frames)` — always imageio |
| sample — **`sampling_fps` set (5.0 by default)** | **uniform**: `linspace(0, D, n)` with `n = max(pre_pnr_min_frames, round(D × 5))` |
| sample — `sampling_fps: null` | adaptive dense-tail: `uniform_fraction` 0.3 over `[0, 0.7·D)` + dense `pre_pnr_fps` 10 over `[0.7·D, D]` |
| roles | labels only, **never a sampling decision**: `'late'` if `t ≥ D·(1 − dense_tail_fraction)` else `'context'`; `roles[-1] = 'decision_point'` |
| extract | `extract_frames_at_timestamps(max_edge=384)` |
| batch — `n ≤ 16` | passthrough; `prior_context = ''` (zero calls) |
| batch — `n > 16` | **keep the LAST 16 as the active images** (they hold the dense tail + decision point); earlier frames → `ceil(n_early / 16)` chunks, **1 VLM call per chunk** → free-text summary → `prior_context = '## PRIOR VIDEO CONTEXT' + summaries`. A failed chunk becomes a placeholder, never raises |
| reuse | `prior_context` is **prepended to every stage prompt** and cached as slot `prior_video_context` (stage `frames`), so Part 2 reuses it without re-summarizing |

**The adaptive sampler described in the prose is not what runs.** `sampling_fps`
defaults to `5.0`, which takes the uniform branch — the dense tail survives only
as *role labels* (`dense_tail_fraction` decides which frames get called "late"),
not as extra frames near the PNR. To actually get the adaptive curve you must
set `frames.sampling_fps: null`.

Because the sampler is uncapped, a long clip routinely exceeds the 16-image vLLM
limit and pays the batch-summary calls — that is the intended path, not an edge
case.

---

## 4. Mode `zero_shot` — one call

The baseline. One MLLM call over the frames; the mishap goes into the cache so
Part 2 has something to condition on.

| Step | Detail |
|---|---|
| prompt | `configs/prompts/anticipation/zeroshot/detection.yaml` (system + user), rendered with `frame_descriptions(roles)`, `prior_context` prepended |
| **the ONE call** | `_query_vlm` — `query_with_logprobs` if `confidence.logit`, else plain `query` |
| parse failure | **`mode = parse_error`** → return; *nothing cached, nothing written* |
| parse success | `MishapPrediction.from_dict(parsed['mishap'])` |
| **confidence FIRST** | logit (token logprobs) + optional `k` samples → `combined`; `override_field_confidence` → `mishap.confidence` |
| cache | `write_slot('mishap', …, stage='zero_shot')` + `append_thought('zero_shot_detection', 'detect')` |
| output | `GlobalPrediction(mode='zero_shot')` — mishap filled; textual sub-objects left at template defaults |

Confidence is computed **before** the cache write, so the cached mishap and the
output JSON carry the same number.

Zero-shot detection asks for **`mishap` only**. It no longer fills the
anticipation tasks — that is `run_anticipation.py --mode cascaded`'s job (the
historical zero_shot three-phase chain; see
[ANTICIPATION_DIAGRAMS.md §3](ANTICIPATION_DIAGRAMS.md#3-mode-cascaded--three-phases)).

---

## 5. Mode `agent` — the staged pipeline

The Early Detection "system": three model-agnostic stages, each writing its
reasoning into the cache as it goes.

![The staged detection pipeline: s1 planning, s2 P2C-CoT, the reflection trigger, and s3](figures/detection_staged_pipeline.svg)

*The staged pipeline end to end, with what each stage writes to the cache (right)
and where a segment can be refused (left). The gate in the middle is the design's
core economy: **s3's evidence is only spent when s2 is uncertain**. Note the two
asymmetries — an s1/s2 parse failure refuses the whole segment, while a failed s3
leaves s2's mishap standing; and `1c` (greyed) is generated every segment and
read by nothing.*

| Stage | Calls | Produces | Writes to cache | On parse failure |
|---|---|---|---|---|
| **s1 — planning**<br>`stage1_planning.py` | 3 | `1a` scene perception (image query) → environment · actor · intended_action · equipment · `1b` physics rules (**text-only**, conditioned on 1a) → `[{rule_id, description, observable_cue, violation_consequence}]` · `1c` heuristic prompt (**dead**) | `scene`, `physics_rules` (stage `s1`) + thought `perceive` | **refuse the segment** — everything downstream would reason over garbage |
| **s2 — P2C-CoT**<br>`stage2_detection.py` | 1 | Physics-to-Cue chain of thought (image query): global → local → rule-check → consequence → status · confidence · is_failure_anticipated · mishap_type · anticipated_outcome · violated_rules. *No rules from s1 → status `Insufficient`, conf 0.0, short-circuit, no call* | `mishap`, `violated_rules`, `consequence` (stage `s2`) + thought `detect` | **refuse the segment** rather than cache an empty mishap Part 2 would condition on |
| trigger | — | `_needs_reflection?` — `status ∈ reflection_trigger_statuses` **OR** `confidence < reflection_confidence_threshold` | — | — |
| **s3 — reflection**<br>`stage3_reflection.py` | 0 or 1 | `target_frames = end_target_frames(clip_n_frames, clip_fps, tool_target_frames_back = 6)` → ALL tools summarized → distilled → capped (§6) → re-reason with concrete evidence + tool guide | `mishap` **replaced** (stage `s3`) + thought `reflect` · `tools_used` | **s2's mishap survives** — a parse-failed reflection never overrides |

Call budget for one segment in agent mode: **3 (s1) + 1 (s2) + 1 (s3, only when
uncertain)**, plus any batch-summary calls from §3 — and s3's tool-selection
call is *skipped* under the default `tool_scope: "all"`.

Of those, **s1's 1c heuristic call is dead**: `run_stage1` generates
`heuristic_prompt`, but `run_stage2` renders its prompt from `scene` +
`physics_rules` only, and nothing else ever reads the key. It costs one VLM call
per segment and buys nothing.

### s1 — planning

The foundation Part 2 plans over. Note 1b and 1c are **text-only** — the rules
are derived from 1a's *description* of the scene, not from the frames again.

```
frames ──▶ 1a scene_perception (image query)
              └─▶ scene = {environment, actor_description,
                           intended_action, equipment}
                    │  rendered into the prompt — NO frames
                    ▼
              1b physics_rules (text-only query)
              └─▶ physics_rules[] — each with an observable_cue
                    (what s2 must look for) + violation_consequence
                    │  text-only
                    ▼
              1c heuristic ──▶ heuristic_prompt   ✗ never read

  scene + physics_rules ──▶ cache slots
```

`observable_cue` is the hinge of the whole design: a rule is only useful to s2 if
it names something *visible* in the frames. "The cup must stay upright" is
checkable; "the user must intend to succeed" is not.

### s2 — P2C-CoT

One call over `scene` (1a) + formatted rules (1b) + frames, structured as a
four-step chain:

| Step | Question |
|---|---|
| **global** | what is happening in the scene overall |
| **local** | the fine-grained cues at the decision point |
| **rule-check** | for each Rᵢ: is its `observable_cue` violated? |
| **consequence** | project the violation forward |

Output → `status` · `confidence` · `is_failure_anticipated` · `mishap_type` ·
`anticipated_outcome` · `violated_rules` · `reasoning{…, consequence_projection}`,
which lands in three slots:

| Slot | From |
|---|---|
| `mishap` | will_fail / type / description / confidence |
| `violated_rules` | `['R2', …]` |
| `consequence` | `reasoning.consequence_projection` |

**These three slots ARE the essence** Part 2 conditions on (§7). `reasoning` is
guarded — VLMs sometimes return a string where a dict is asked for
(`_reasoning_dict → {}`).

### s3 — reflection

Fires **only when s2 is uncertain**, so the tool evidence is spent where it
changes an answer.

| `tool_scope` | Behaviour |
|---|---|
| **`"all"` (default)** | `requested = ALL_TOOLS` (all 8); **the selection call is skipped** — one query saved, full evidence |
| `"selected"` (legacy) | 1 extra VLM call: the model picks 1–2 tools first |

Then: `tool_dir` unresolved → every tool becomes `"Error: tool cache not
found."` — *reported, never silently dropped*, so the model can reason about the
absence. Resolved → `summarize_tools_for_frames(tool_dir, requested,
target_frames)` → `distill_evidence` → `compact_evidence(tool_data_max_chars =
6000)` → the `reflection_cot` prompt (`$reasoning` = s2's CoT, `$tool_data`,
**`$tool_guide`**) → a final prediction that **replaces** the s2 mishap unless it
fails to parse.

---

## 6. Tool evidence — cache to prompt

Detection never runs a tool. It reads a **PNR-truncated mirror** of a cache the
evaluation subsystem produced, which is the whole leak-prevention story.

```
evaluation/run_tools.py                  ✗ contains post-PNR = the ground truth
  perception over FULL segments   ────────▶  detection must NEVER read this
        │
        │ scripts/create_context_tool_cache.py   (run once)
        ▼
  context_tool_cache_root  — PNR-truncated mirror
        │
        ▼
  resolve_tool_dir      searches cache_root/dataset/ then cache_root/
        ① segment-qualified: {video_id}_seg{N}[_hash]/
        ② exact:             {video_id}/
        ③ separator-bounded prefix {video_id}_*
             excluding a different seg of the same video
        │
        ▼
  target_frames = end_target_frames(clip_n_frames, clip_fps, frames_back)
                = the last N frame indices
        │
        ▼
  summarize_tool per tool  (contacts, velocities, relations, labels, triplets…)
        │
        ▼
  distill_evidence  ──▶ compact_evidence(max_chars) ──▶ evidence_for_prompt
                                                          (strips _distilled)
        ├──▶ detection s3 reflection ($tool_data)
        └──▶ every anticipation level header (ANTICIPATION_DIAGRAMS.md §7)
```

`distill_evidence` keeps the decision-point state plus the window deltas:

| Channel | Distilled to |
|---|---|
| **contacts** | `at_decision_point` · `new_in_window` · `lost_in_window` |
| **motion** | top 6 movers: `last_speed` + trend (accelerating / steady / decelerating) |
| **relations** | top 10 by score + `new_in_window` |
| **objects** | first 30 |
| **scene graph** | 15 deduped triplets |

It marks itself `_distilled`, so re-entry is idempotent.

Three facts worth carrying:

- **`end_target_frames` ignores its `fps` argument on purpose.** The frame
  *count* is authoritative — the clip and the tool cache derive from the same
  video at native fps, so `n_frames − 1` **is** the PNR index. No fps multiply
  can misalign it. (`tool_assumed_fps` is the deprecated key this replaced.)
- **Prefix matching is separator-bounded** so `oops_100` cannot claim
  `oops_1004`'s cache, and a `_seg1` directory can never serve `_seg0`.
- **The size cap is a backstop, not the mechanism.** Distillation is what keeps
  the evidence small; unbounded evidence measurably degrades small VLMs'
  JSON-format compliance, and in Part 2 it rides on *every* rollout query.

`ALL_TOOLS`, in the order they are presented to the model (most directly
failure-relevant first):

`contact_detector` → `motion_estimator` → `spatial_relation` →
`object_detector` → `object_tracker` → `scene_graph_builder` →
`pose_estimator` *(alias → `vitpose_poses.json`)* → `depth_estimator`

---

## 7. The ThinkingCache

One JSON per video per namespace: the durable record of *how* a prediction was
reached, and the only channel between the two pipelines.

**Slots** — each `{value, confidence, stage}`:

| Slot | Stage | Written by |
|---|---|---|
| `rollout_spec` — fps · K · timestamps | *(none)* | **the DRIVER**, even in a detection-only run |
| `prior_video_context` | `frames` | the frame batcher |
| `scene` · `physics_rules` | `s1` | detection agent mode only |
| `violated_rules` · `consequence` · `mishap` | `s2` | detection |
| `mishap` (overwritten) | `s3` | detection, only if reflection ran |

**Thoughts** — append-only `{order, stage, role, content, confidence}`, with
`role ∈ perceive · detect · plan · observe · reflect · replan`.

**`essence()` — computed on read, never persisted:**

| Field | Source |
|---|---|
| `will_fail`, `mishap_type` | `mishap` slot |
| `anticipated_outcome` | `mishap.mishap_description` |
| `violated_rules` | slot |
| `consequence` | slot |

That is **the** handoff into Anticipation's L1/L2/L3 planning context; `scene` is
read directly alongside it.

**`has_detection()` gates whether Part 2 may run** — and it checks *only* that
the `mishap` slot is present and a non-empty dict. Zero-shot detection never
writes a `scene` slot, so scene presence cannot be the gate; a missing scene
degrades the levels to `'(no scene perception)'` with a debug log. Missing mishap
→ `require_detection` raises, or `run_detection_if_missing` runs detection
inline.

The cache file lives at
`{cache_root}/thinking/{method}/{model}/{dataset}/{stem}.json` — **method ×
model each get their own namespace**, so a qwen agent run and an internvl
zero-shot run never collide. `ThinkingCache.open` loads an existing file when
present (that is how Part 2 sees what Part 1 wrote) and a corrupt file is warned
about and recreated rather than raising. `delete_slot` exists for the case where
a slot's source data is no longer available (e.g. a stale `observed_graph`
baseline written under an older schema version).

---

## 8. Confidence

Grounded confidence applies to **zero-shot detection only**. The staged mode
keeps the model's verbalized number — and *that number gates s3*.

| Mode | Signal |
|---|---|
| **`zero_shot` — grounded** | **logit**: `query_with_logprobs` → per-token logprobs → slice the tokens composing `mishap_type` + `mishap_description` → `geo_mean = exp(mean logprob)`.<br>**sampling**: `k` extra generations → binary `will_fail` vote fraction.<br>`combined = (w_logit·logit + w_sampling·sampling) / Σw` → `mishap.confidence` (if `override_field_confidence`) + `stage_context.confidence` (full breakdown) |
| **`agent` — verbalized** | s2's self-reported confidence float → **gates the s3 reflection trigger** → s3 may overwrite it |

The verbalized self-report is a **last-resort fallback**, never blended in — it
is the uncalibrated quantity the grounded signals exist to replace. The
**P(True) Yes/No probe** (`runner.yes_no`) belongs to the Anticipation refine
loop, **not** to detection.

| Backend | Effect |
|---|---|
| vLLM | logit signals available |
| transformers (e.g. `qwen36`) | logit → `None`; falls back to sampling, then verbalized |

Full machinery in [ANTICIPATION_DIAGRAMS.md §9](ANTICIPATION_DIAGRAMS.md#9-grounded-confidence) —
it is shared code (`anticipation/common/confidence.py`).

---

## 9. Every refusal path

The design rule: **a broken segment must never reach disk**, because
`skip_existing: true` would then make it permanent.

| Failure | Result |
|---|---|
| s1 scene perception → unparseable JSON | **`mode = 'parse_error'`** |
| s2 detection → unparseable JSON | **`mode = 'parse_error'`** |
| zero-shot → unparseable JSON | **`mode = 'parse_error'`** |
| → then | the driver logs an error, returns `'error'`, and **does not write the file**; the next run's skip filter sees no file and **retries** |
| s3 reflection → unparseable JSON | **not a refusal** — s2's mishap survives and the segment is still written |

The asymmetry is deliberate: s1/s2 are load-bearing (everything downstream
conditions on them), while s3 is an *improvement* on an answer that already
exists. Part 2 extends the same contract with the hollow-rollout rule — see
[ANTICIPATION_DIAGRAMS.md §11](ANTICIPATION_DIAGRAMS.md#the-shared-refusal-contract).

---

## 10. Output layout

```
{output_dir}/
├── {method}/{mllm}/{dataset}/{stem}.json
│     method = detection/zero_shot | detection/agent
│     → one GlobalPrediction, mishap filled
│     stem = {video_id}_seg{N} (+ _{horizon} if multi-horizon)
│            — matches the source clip name
├── thinking/{method}/{mllm}/{dataset}/{stem}.json
│     → the ThinkingCache — THE handoff to Part 2
│       (cache.root defaults to output_dir, so predictions and
│        cache sit side by side)
├── timestamp_specs/{dataset}_timestamps.json
│     → written by build_timestamp_spec.py, read by the driver
└── logs/early_detection_{timestamp}.log
      → console INFO · file DEBUG
```

Every written prediction also carries `stage_context["provenance"]` — the
prompt/config fingerprint the driver compares against on the next run under
`skip_existing_policy: fingerprint` (§2).

---

## See also

- [EARLY_DETECTION.md](EARLY_DETECTION.md) — stages, config, paths
- [ANTICIPATION_DIAGRAMS.md](ANTICIPATION_DIAGRAMS.md) — Part 2's drawings
- [RUN_EARLY_DETECTION.md](RUN_EARLY_DETECTION.md) — commands
- [API_ANTICIPATION.md](API_ANTICIPATION.md) — the same pipelines over hosted
  APIs (`api_detection/*`), where `yes_no` and logprobs are unavailable and
  confidence degrades to sampling + verbalized
