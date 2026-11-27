# Early Detection — Architecture & Setup

This document describes the **Early Detection** pipeline: detecting that something
is *going wrong* in a video from pre–Point-of-No-Return (PNR) context only. It is
**Part 1** of a two-part subsystem; **Part 2** ([`ANTICIPATION.md`](ANTICIPATION.md))
extends detection into forecasting *what* will go wrong. For commands, see
[`RUN_EARLY_DETECTION.md`](RUN_EARLY_DETECTION.md).

> **Status.** Implemented. The former single `anticipation/` staged pipeline is
> split into `detection/` + `forecast/` over a shared `common/`; the module paths
> below are the live layout.

Paths are written relative to the repo root; this doc lives in `setup/`.

📐 **Diagrams:** [EARLY_DETECTION_DIAGRAMS.md](EARLY_DETECTION_DIAGRAMS.md) draws
every section below — the two-part subsystem, the shared driver, the frame
sampler, both modes, the s1/s2/s3 stages, the tool-evidence pipeline, and every
refusal path. Part 2's drawings are in
[ANTICIPATION_DIAGRAMS.md](ANTICIPATION_DIAGRAMS.md).

---

## 1. Where Early Detection sits

The subsystem is split into two pipelines joined by a per-video **ThinkingCache**
(§5). Early Detection is the **producer**; Anticipation is the **consumer**.
Anticipation uses a **dual-cache** design: it reads from the detection cache and
writes to its own anticipation-native cache.

```
                       ┌──────────────────────────────────────────────┐
                       │   ThinkingCache  (per video — "LLM thinking") │
   ┌─────────────────┐ │   scene · physics_rules · mishap               │
   │ EARLY DETECTION │─writes─▶  · violated_rules · consequence         │
   │  (this doc)     │ │                                                │
   └─────────────────┘ │                                                │
   ┌─────────────────┐ │                                                │
   │  ANTICIPATION   │─reads──▶ essence(will_fail, mishap, outcome,     │
   │ (own cache)     │ │          violations, consequence)              │
   └─────────────────┘ └──────────────────────────────────────────────┘
```

Cache namespaces mirror the modes: Early Detection writes `detection/zero_shot`
or `detection/agent`; agent-mode Anticipation opens the detection cache
read-only and writes its own reasoning to `anticipation/agent` (cascaded-mode
anticipation shares the single `detection/zero_shot` namespace; single-pass
`zero_shot` anticipation uses its own `anticipation/zero_shot` namespace).

Early Detection answers the **Mishap Recognition** benchmark task; Anticipation
answers the three **Textual Anticipation** tasks.

| Group | Task | `GlobalPrediction` sub-object | Filled by |
|---|---|---|---|
| **Early Detection** | Mishap Recognition | `mishap` | s1/s2/s3 |
| **Textual Anticipation** | Event / Interaction / Scene-graph | `event_prediction`, `interaction_anticipation`, `scene_graph_anticipation` | Anticipation pipeline |

Both pipelines emit the **same** `GlobalPrediction` object
([`anticipation/common/schema/global_schema.py`](../anticipation/common/schema/global_schema.py)),
so detection-only and anticipation outputs are directly comparable per task. See
[`ANTICIPATION.md` §2](ANTICIPATION.md#2-the-unified-prediction-schema) for the
full schema.

---

## 2. Modes

| Mode | Method label | What runs | Fills |
|---|---|---|---|
| `zero_shot` | `detection/zero_shot` | one MLLM call over pre-PNR frames | `mishap` only |
| `agent` | `detection/agent` | the staged pipeline `s1 → s2 → s3` | `mishap` |

`zero_shot` uses a detection-only prompt (`configs/prompts/anticipation/zeroshot/detection.yaml`) that asks for
mishap only — it no longer fills the anticipation tasks. The detection
results are written into the ThinkingCache so the Anticipation pipeline can
condition on them. The **agent** mode is the Early Detection "system."

---

## 3. The staged detection pipeline

[`anticipation/detection/pipeline/detection_pipeline.py`](../anticipation/detection/pipeline/detection_pipeline.py)
orchestrates three model-agnostic stages. Each writes its reasoning into the
ThinkingCache as it runs.

```
                 precomputed tool cache  (run via evaluation/run_tools.py,
                 PNR-truncated by scripts/create_context_tool_cache.py)
                 depth_maps/, point_tracker.json, <tool>.json
                          │
   s1  Planning  ─────────┤  VLM: scene perception → physics/expectation rules
       stage1_planning.py │                                      → cache: scene, physics_rules
                          │
   s2  P2C-CoT   ─────────┤  VLM: global→local→rule-check→consequence
       stage2_detection.py│  → mishap (will_fail, type, desc)    → cache: mishap, violated_rules,
                          │                                              consequence
   s3  Reflection ────────┘  if uncertain: ALL tools' summaries (distilled,
       stage3_reflection.py  size-capped) + tool guide → re-reasons
                             → cache: mishap (updated); tools_used → prediction
```

- **s1** ([`stage1_planning.py`](../anticipation/detection/pipeline/stage1_planning.py))
  — VLM perceives the scene and generates observable physics rules that must hold
  for safe completion. Prompt: `configs/prompts/detection/stage1_planning.yaml`.
  Writes `scene` + `physics_rules` to the cache — these are the foundation the
  Anticipation pipeline plans over.
- **s2** ([`stage2_detection.py`](../anticipation/detection/pipeline/stage2_detection.py))
  — VLM Physics-to-Cue chain-of-thought over the rules + frames → `status`,
  `confidence`, `is_failure_anticipated`, `mishap_type`, `anticipated_outcome`,
  `violated_rules`. Prompt: `configs/prompts/detection/stage2_detection.yaml`.
- **s3** ([`stage3_reflection.py`](../anticipation/detection/pipeline/stage3_reflection.py))
  — fires only when s2 is uncertain (status in the trigger set, or confidence below
  threshold). Tool breadth is set by `detection.tool_scope`:
  - `"all"` *(default)* — **every** tool in `tools_io.ALL_TOOLS` is summarized and
    fed to reflection; the tool-selection VLM call is skipped (one query saved,
    full evidence).
  - `"selected"` — legacy behaviour: the VLM picks 1–2 tools first.

  Tool outputs are summarized around the decision point by
  [`anticipation/common/tools_io.py`](../anticipation/common/tools_io.py), then
  **distilled** to the decision-relevant facts (`distill_evidence`) and
  size-capped (`detection.tool_data_max_chars`) before injection. Both s3
  prompts carry the shared **tool-usage guide**
  (`configs/prompts/anticipation/tool_guide.yaml`, `$tool_guide`) that explains
  each tool's distilled output shape and how to weigh the evidence. Prompt:
  `configs/prompts/detection/stage3_reflection.yaml`.

### Long clips: frame batching

The adaptive sampler is uncapped, so a long context clip can exceed
`frames.max_frames_per_query` (the vLLM image limit per prompt). When it does,
`frames.prepare_batched_frames` keeps the **last** batch (the dense-tail /
decision-point frames) as the active images, summarizes each earlier batch via
a VLM call, and prepends the concatenated text summaries (`prior_context`) to
every stage prompt. The summary is cached as the `prior_video_context` slot
(stage `frames`) so Anticipation reuses it without re-summarizing.

### Parse-failure refusal

If s1 scene perception or s2 detection returns unparseable JSON, the segment
is refused: the prediction comes back with `mode: "parse_error"` and the
driver does **not** write the output file, so `skip_existing: true` cannot
mask the retry. A parse-failed s3 reflection never overrides the s2 mishap.

### Detection confidence

Grounded confidence applies to the **zero-shot** mode, via the shared
`confidence:` config block (same machinery as Anticipation — see
[`ANTICIPATION.md` §9](ANTICIPATION.md#9-grounded-confidence-estimation)):
`logit: true` reads the canonical generation's token logprobs
(`runner.query_with_logprobs`, vLLM backend only) and `sampling: true` adds
agreement over `k` extra generations. The combined score is written into
`mishap.confidence` (when `override_field_confidence: true`) and the full
breakdown under `stage_context.confidence`; it is computed **before** the cache
write so the cached mishap carries the same confidence as the output JSON.

The **agent** (staged) mode keeps the model's verbalized confidence from s2/s3
— it also gates the s3 reflection trigger. The P(True) Yes/No probe
(`runner.yes_no`) is used by the Anticipation refine loop, not by detection.

### Precomputed tools

Tools are produced by the evaluation subsystem (`evaluation/run_tools.py`) and
cached per video. Detection only **reads** them — and it reads the
**PNR-truncated mirror** (`paths.context_tool_cache_root`, built once by
[`scripts/create_context_tool_cache.py`](../scripts/create_context_tool_cache.py)),
never the full-segment cache, so no post-PNR evidence (the ground truth) can
leak into reflection. `tools_io.resolve_tool_dir` searches both
`<cache_root>/<dataset>/` and `<cache_root>/` and matches, in order:

1. segment-qualified: `{video_id}_seg{N}[_<hash>]/<tool>.json` (run_tools' hashed dirs)
2. exact: `{video_id}/<tool>.json`
3. separator-bounded prefix `{video_id}_*` — never a directory that belongs to
   a *different* segment of the same video

With `tool_scope: "all"` stage 3 receives every tool with a summarizer
(`tools_io.ALL_TOOLS`: contact_detector, motion_estimator, spatial_relation,
object_detector, object_tracker, scene_graph_builder, pose_estimator,
depth_estimator); with `"selected"` it may request any of them — there is no
per-task filtering. Missing tools are reported as errors in the evidence so the
model can reason about unavailable data.

---

## 4. What Early Detection writes to the cache

After a staged run, the ThinkingCache for a video holds the detection slots and a
chronological thought log:

```jsonc
{
  "video_id": "ood_oops_1", "segment_id": 0, "dataset": "oops",
  "horizon": "early", "vlm_model": "qwen25_vl_7b",
  "slots": {
    "rollout_spec":    {"value": {"fps": 3.0, "K": 9, ...}, "confidence": null, "stage": null},
    "scene":           {"value": {...}, "confidence": null,  "stage": "s1"},
    "physics_rules":   {"value": [...], "confidence": null,  "stage": "s1"},
    "violated_rules":  {"value": ["R2"], "confidence": null, "stage": "s2"},
    "consequence":     {"value": "momentum carries the cup past the edge",
                        "confidence": null, "stage": "s2"},
    "mishap":          {"value": {...}, "confidence": 0.78,  "stage": "s3"}
  },
  "thoughts": [
    {"order": 0, "stage": "s1", "role": "perceive", "content": "...", "confidence": null},
    {"order": 1, "stage": "s2", "role": "detect",   "content": "...", "confidence": 0.55},
    {"order": 2, "stage": "s3", "role": "reflect",  "content": "...", "confidence": 0.78}
  ]
}
```

(Long clips additionally carry a `prior_video_context` slot, stage `frames` —
see §3. `rollout_spec` is written by the shared driver: the fps/K/timestamps
the later L2/L3 rollouts will use, preferring the frozen timestamp spec from
`scripts/build_timestamp_spec.py` when one exists.)

The `essence` is **computed on read**, not persisted:
`cache.essence()` condenses the `mishap`/`violated_rules`/`consequence` slots
into `{will_fail, mishap_type, anticipated_outcome, violated_rules,
consequence}` — the handoff the Anticipation pipeline conditions on
(see [`ANTICIPATION.md` §4](ANTICIPATION.md#4-conditioning-on-the-detection-essence)).
The cache is persisted at `{cache_root}/thinking/{method}/{model}/{dataset}/{video_id}_seg{N}[_{horizon}].json`
with `method = detection/zero_shot | detection/agent` (mode-separated: each
method × model combination has its own namespace). A zero-shot run stores only
the `mishap` slot (stage `zero_shot`) plus one `detect` thought.

---

## 5. The ThinkingCache

[`anticipation/common/cache.py`](../anticipation/common/cache.py) → `ThinkingCache`:
a per-video reasoning blackboard, modelled on an LLM's scratchpad. Both pipelines
read and write it; it is the durable record of *how* a prediction was reached.

```python
cache = ThinkingCache.open(cache_root, method, model, dataset, stem, video_id=video_id, ...)
cache.write_slot("scene", scene_dict, confidence=None, stage="s1")
cache.append_thought(stage="s2", role="detect", content=reasoning, confidence=0.55)
val = cache.read_slot("mishap")        # consumed by s3 / anticipation
ess = cache.essence()                  # condensed detection summary
cache.persist()                        # write the JSON
```

- **Slots** — the structured outputs (scene, physics_rules, mishap,
  violated_rules, consequence, rollout_spec, prior_video_context — and later
  event/interaction/scene_graph), each `{value, confidence, stage}`.
- **Thoughts** — append-only `{order, stage, role, content, confidence}`;
  `role ∈ {perceive, detect, plan, observe, reflect}`.
- **essence()** — computed on read:
  `{will_fail, mishap_type, anticipated_outcome, violated_rules, consequence}`.

The cache is also summarized into the final `GlobalPrediction.stage_context`, so the
on-disk prediction format is unchanged.

---

## 6. Configuration & paths

Config-driven; no path or parameter is hardcoded. The shared base is
[`configs/anticipation/anticipation_base.yaml`](../configs/anticipation/anticipation_base.yaml);
machine paths live in `config_pragya.yaml` / `config_utd.yaml`.
Detection reads the `scripts.anticipation.detection` and shared (`frames`,
`confidence`, `cache`, `paths`) blocks:

```yaml
scripts:
  anticipation:
    detection:
      stages: ["s1", "s2", "s3"]
      reflection_confidence_threshold: 0.5
      reflection_trigger_statuses: ["Normal", "Insufficient"]
      tool_target_frames_back: 6
      tool_scope: "all"           # all (every tool, no selection call) | selected (legacy)
      tool_data_max_chars: 6000   # size cap on the s3 reflection evidence
      # tool_assumed_fps is deprecated (kept for back-compat, no longer read):
      # s3 now derives the decision-point frame index from the clip's own
      # frame count + native fps (tools_io.end_target_frames).
    cache:
      enabled: true
      root: null                  # null → defaults to output_dir (same as predictions root)
      persist: true
    parallel:                     # concurrent segments over ONE shared vLLM engine
      num_workers: 1              # base default; machine configs raise it
      batch_window_ms: 30         # micro-batching window (BatchGateway)
      max_batch: 16               # max coalesced requests per engine call
    vlm_overrides: {}             # per-machine engine tuning (see machine configs)
```

**Parallelism.** `parallel.num_workers > 1` processes that many segments
concurrently over one shared engine; their queries are coalesced into real
batched vLLM calls by [`anticipation/common/batch_gateway.py`](../anticipation/common/batch_gateway.py)
(vLLM only — transformers models fall back to sequential). **Per-machine GPU
tuning** (gpu_memory_utilization, max_model_len, limit_mm_per_prompt, …) lives
in `vlm_overrides` in the system configs (`_all` + per-model keys, deep-merged
over each model's `perception.yaml` entry) — the shared `perception.yaml` is
never edited per machine.

Key per-machine paths (`scripts.anticipation.paths`):

| Key | Meaning |
|---|---|
| `context_root` | VideoContext clips (pre-PNR trimmed), `{video_id}_seg{N}.mp4` |
| `tool_cache_root` | per-video perception cache over FULL segments (depth_maps/, `<tool>.json`) |
| `context_tool_cache_root` | **PNR-truncated** mirror of `tool_cache_root` (build with `create_context_tool_cache.py`) — what s3 / anticipation actually read |
| `pnr_annotations.<dataset>` | PNR annotation JSON per dataset (repo-relative) |
| `output_dir` | predictions root |
| `cache.root` | ThinkingCache root (defaults to `output_dir`) |

---

## 7. File map

```
anticipation/
├── config.py                  AnticipationConfig (detection + forecast + timestamps + cache + confidence + parallel)
├── common/                    shared infra
│   ├── driver.py              shared driver loop (modes × models × datasets × segments; dual-cache open/persist)
│   ├── vlm_runner.py          VLMRunner — model-agnostic MLLM interface (+ vlm_overrides, gateway)
│   ├── batch_gateway.py       BatchGateway — coalesces concurrent queries into vLLM batches
│   ├── frames.py              config-driven adaptive frame sampling (+ long-clip batching)
│   ├── confidence.py          grounded confidence (logit + sampling)
│   ├── cache.py               ThinkingCache — per-video reasoning blackboard
│   ├── tools_io.py            tool-cache resolve + summarize + distill/compact evidence
│   ├── prompts.py             prompt load + $name rendering (+ tool_guide loader)
│   ├── zeroshot_pipeline.py   zero-shot baselines (detection-only + 3-phase anticipation)
│   ├── dataset_iter.py        context clip iteration from PNR annotations
│   ├── timestamp_spec.py      frozen post-PNR timestamp specs (→ rollout_spec)
│   ├── log_setup.py           console + file logging ({output_dir}/logs/)
│   └── schema/
│       ├── global_schema.py   GlobalPrediction + template helpers
│       └── event_taxonomy.py  closed-set verb/state-change vocabularies
└── detection/
    └── pipeline/
        ├── stage1_planning.py     s1 scene + physics rules
        ├── stage2_detection.py    s2 P2C-CoT → mishap
        ├── stage3_reflection.py   s3 reflection (tool_scope: all | selected)
        └── detection_pipeline.py  orchestrator → GlobalPrediction (mishap)

configs/
├── anticipation/anticipation_base.yaml   shared base (detection + forecast + cache + parallel)
├── prompts/detection/*.yaml              s1/s2/s3 detection prompts
├── prompts/anticipation/zeroshot/detection.yaml   zero-shot detection prompt
└── prompts/anticipation/tool_guide.yaml  shared tool-usage guide ($tool_guide)

scripts/
├── generate_video_context.py             VideoContext clip generation
├── create_context_tool_cache.py          PNR-truncated tool-cache mirror (one-time)
├── build_timestamp_spec.py               frozen post-PNR timestamps (rollout_spec source)
└── run_early_detection.py                detection driver (zero_shot | agent)
```

---

## 8. Output layout

```
{output_dir}/{method}/{mllm}/{dataset}/{video_id}_seg{N}.json
  method = detection/zero_shot | detection/agent

{output_dir}/thinking/{method}/{mllm}/{dataset}/{video_id}_seg{N}.json
  ThinkingCache (mode-separated, one JSON per video)

{output_dir}/logs/early_detection_{timestamp}.log
  per-run log (console shows INFO; the file keeps DEBUG)
```

Each prediction file is one `GlobalPrediction` with `mishap` filled
(textual sub-objects left at template defaults until the Anticipation pipeline
runs). Every segment id gets a `_seg{N}` suffix (segment 0 too) and
multi-horizon runs additionally get a `_{horizon}` suffix. `skip_existing: true`
makes runs resumable; parse-failed
segments are never written, so a re-run retries them.

Every written file also stamps `stage_context["provenance"]` — a fingerprint over
the prompts, the behaviour-critical module sources, and the effective config
(`anticipation/common/provenance.py`). Under the default
`skip_existing_policy: fingerprint`, an existing file is skipped **only** when
its fingerprint matches the current run; mismatching *and* unstamped
(pre-fingerprint) files are regenerated. `skip_existing_policy: exists` is the
legacy opt-out, and `--regenerate-stale` forces the fingerprint behaviour from
the CLI. The run summary reports
`processed / skipped / stale_regenerated / errors`.

The ThinkingCache is written alongside predictions under
`{output_dir}/thinking/{method}/{model}/{dataset}/` — this is the handoff to
Anticipation (the cache root defaults to `output_dir`).

See [`RUN_EARLY_DETECTION.md`](RUN_EARLY_DETECTION.md) for commands and the scoring
plan in the benchmark specification.
