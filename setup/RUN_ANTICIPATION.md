# Running Anticipation

How to run the **Anticipation** pipeline (Part 2 — hierarchical forecasting). For
architecture, see [`ANTICIPATION.md`](ANTICIPATION.md); for Part 1, see
[`RUN_EARLY_DETECTION.md`](RUN_EARLY_DETECTION.md).

> **Status.** Implemented (`detection/` + `forecast/` + `common/` under
> `anticipation/`). Anticipation **reads the ThinkingCache written by Early
> Detection** — run early detection first (or enable inline detection).

---

## 1. Prerequisites

1. **Environment + VideoContext clips + PNR annotations** — same as
   [`RUN_EARLY_DETECTION.md` §1](RUN_EARLY_DETECTION.md#1-prerequisites).
   Generate VideoContext clips first if not already done:

   ```bash
   python scripts/generate_video_context.py --config configs/anticipation/config_pragya.yaml --datasets oops,captaincook
   ```

2. **The detection ThinkingCache** — the essence (mishap, violated rules,
   consequence) + scene/rules that anticipation conditions on. In agent mode,
   anticipation opens the detection cache (read-only, namespace
   `detection/agent`) and its own anticipation cache (read-write, namespace
   `anticipation/agent`); in cascaded mode both scripts share the single
   `detection/zero_shot` cache (single-pass `zero_shot` opens no detection
   cache). Produced by:

   ```bash
   # agent mode detection
   python scripts/run_early_detection.py --config configs/anticipation/config_pragya.yaml --mode agent
   # OR zero-shot mode detection
   python scripts/run_early_detection.py --config configs/anticipation/config_pragya.yaml --mode zero_shot
   ```

   `cascaded` and `agent` anticipation modes require the detection cache;
   `zero_shot` (single-pass) does **not** — it predicts mishap itself and opens
   no detection cache.

   If the cache is missing, behaviour is controlled by
   `scripts.anticipation.forecast`:
   - `require_detection: true` + `run_detection_if_missing: false` → error (default);
   - `run_detection_if_missing: true` → run detection inline first.

3. **The timestamp spec** (recommended) — the frozen per-dataset list of post-PNR
   timestamps the forecast rolls out at (and the ground truth is annotated at).
   Build it once (§3) so predictions and GT align. Without it, the forecast falls
   back to deriving K on the fly from each segment's annotation `end`.

4. **The PNR-truncated tool cache** (recommended; needed for tool evidence) —
   with `forecast.use_tool_context: true` (default) every level query carries
   distilled perception-tool evidence read from
   `paths.context_tool_cache_root`. Build the mirror once:

   ```bash
   python -m evaluation.run_tools --config <eval_config>          # full-segment tools
   python scripts/create_context_tool_cache.py \
       --config configs/anticipation/config_pragya.yaml --datasets oops,captaincook
   ```

   Missing caches degrade gracefully (a warning; levels run without tool
   evidence) — set `forecast.use_tool_context: false` to disable entirely.

---

## 2. Pick a system config

Same configs as Early Detection (paths + `cache.root` + per-machine `parallel`
and `vlm_overrides` GPU tuning); see
[`RUN_EARLY_DETECTION.md` §2](RUN_EARLY_DETECTION.md#2-pick-a-system-config).
Machine decisions live entirely in the config: e.g., an H100 80GB profile (`config_pragya.yaml`) runs 6 workers /
`max_batch 16` / gpu_mem 0.90, and an A100 profile (`config_utd.yaml`) runs 3 workers / `max_batch 8` /
gpu_mem 0.85 — the code is identical.

---

## 3. Build the timestamp spec (once)

Freeze the post-PNR timestamps every segment is evaluated at, so the predictors
and the ground truth annotate the **same** future moments (architecture:
[`ANTICIPATION.md` §6](ANTICIPATION.md#6-shared-timestamp-spec-predictions--ground-truth)).
Entry point: [`scripts/build_timestamp_spec.py`](../scripts/build_timestamp_spec.py).

```bash
# Auto extent per dataset: CaptainCook uses the annotation end; OOPS reads the
# full segment video (so run this on the machine that has segments_root).
python scripts/build_timestamp_spec.py --config configs/anticipation/config_utd.yaml
```

Writes `{output_dir}/timestamp_specs/{dataset}_timestamps.json`. Each entry holds
`{pnr_ts, fps, extent_sec, extent_source, timestamps:[0.333, 0.667, …], end_ts,
file_start}` — offsets **after** the PNR (`t = 0`, the observed PNR frame, is
excluded). The **full window** is covered by default (no `max_frames` /
`max_horizon_sec` cap).

```bash
# Override extent source / fps, or build one dataset
python scripts/build_timestamp_spec.py --config configs/anticipation/config_utd.yaml \
    --datasets captaincook --extent-source annotation_end
python scripts/build_timestamp_spec.py --config configs/anticipation/config_utd.yaml \
    --datasets oops --extent-source video_end --fps 3.0
```

| Flag | Effect |
|---|---|
| `--config` | **(required)** anticipation system config |
| `--datasets` | comma-separated datasets (override) |
| `--extent-source` | `auto` \| `annotation_end` \| `video_end` \| `fixed` (override) |
| `--fps` | timestamps per second (override; `3.0` → every 1/3 s) |

The forecast and ground-truth runs pick the spec up automatically when
`timestamps.use: true` (the default). Rebuild it if you change `fps`, the extent
policy, or the caps.

---

## 4. Run forecasting

The entry point is [`scripts/run_anticipation.py`](../scripts/run_anticipation.py).
It loops over **every model** in `vlm_models` × datasets × segments, loading each
VLM once; the L2/L3 rollouts use the timestamp spec from §3. With
`parallel.num_workers > 1` (set per machine) segments are processed
concurrently and their queries coalesce into batched vLLM calls — roughly a
`num_workers`× wall-clock speedup until the GPU saturates.

```bash
# Agent forecasting (L1 event → L2 interaction rollout → L3 scene_graph rollout)
python scripts/run_anticipation.py --config configs/anticipation/config_pragya.yaml --mode agent

# Cascaded three-phase (event single call → interaction rollout → scene graph
# rollout; detection-conditioned — the historical "zero_shot")
python scripts/run_anticipation.py --config configs/anticipation/config_pragya.yaml --mode cascaded

# Zero-shot single-pass (mishap + event + rollouts in one windowed generation;
# NO detection prerequisite)
python scripts/run_anticipation.py --config configs/anticipation/config_pragya.yaml --mode zero_shot
```

**The `Re*` reruns.** `re_zero_shot` / `re_cascaded` / `re_agent` are the
post-validation-overhaul reruns: identical runners writing to **new** output
trees (`anticipation/ReZeroShot | ReCascaded | ReAgent`) with fresh
anticipation-side thinking caches, so fixed-pipeline results sit beside the
legacy columns. Detection is **never** re-run — they read the existing detection
caches read-only. `re_agent` additionally forces `refine.enabled` (plan → observe
→ **reflect**) for that run only.

```bash
python scripts/run_anticipation.py --config configs/anticipation/config_pragya.yaml --mode re_agent --models internvl35 --datasets oops
```

```bash
for mode in re_zero_shot re_cascaded re_agent; do
    python scripts/run_anticipation.py --config configs/anticipation/config_pragya.yaml --mode "$mode"
done
```

You can also shard across GPUs (one model per GPU) with the three `re_*` modes
running sequentially per GPU (cheapest first). Because the trees are new,
`skip_existing` resumes cleanly and no `--regenerate-stale` is needed.

```bash
# Run a subset of models (else all of vlm_models are run in turn)
python scripts/run_anticipation.py --config configs/anticipation/config_utd.yaml \
    --mode agent --models qwen25_vl_7b,internvl35 --datasets oops
```

```bash
# Plan only — work matrix + output filenames, no model loading
python scripts/run_anticipation.py --config configs/anticipation/config_pragya.yaml --dry-run

# One model / dataset / small sample
python scripts/run_anticipation.py --config configs/anticipation/config_utd.yaml \
    --mode agent --models qwen25_vl_7b --datasets oops --max-segments 20
```

### Recommended end-to-end flow

```bash
# 0) Freeze the shared post-PNR timestamps (once, §3)
python scripts/build_timestamp_spec.py --config configs/anticipation/config_utd.yaml
# 1) Early Detection — writes the ThinkingCache (pick one mode per run)
python scripts/run_early_detection.py  --config configs/anticipation/config_utd.yaml --mode agent
# 2) Anticipation — reads the cache, forecasts at the spec timestamps
python scripts/run_anticipation.py      --config configs/anticipation/config_utd.yaml --mode agent
# 3) Ground truth — annotates the full video at the same timestamps (§5)
export OPENROUTER_API_KEY=<your_openrouter_api_key>
python scripts/run_groundtruth.py       --config configs/anticipation/groundtruth_utd.yaml
```

```bash
# Cascaded end-to-end (detection stays zero_shot; cascaded anticipation reads its cache)
python scripts/run_early_detection.py --config configs/anticipation/config_pragya.yaml --mode zero_shot
python scripts/run_anticipation.py     --config configs/anticipation/config_pragya.yaml --mode cascaded

# Zero-shot single-pass needs no detection — run anticipation alone:
python scripts/run_anticipation.py     --config configs/anticipation/config_pragya.yaml --mode zero_shot
```

### CLI flags

| Flag | Effect |
|---|---|
| `--config` | **(required)** system config |
| `--mode` | `zero_shot` (single-pass) · `cascaded` · `agent` · `re_zero_shot` · `re_cascaded` · `re_agent` (default: from config) |
| `--models` | comma-separated model keys (override `vlm_models`) |
| `--datasets` | comma-separated datasets (override) |
| `--levels` | comma-separated subset of `event,interaction,scene_graph` (override `forecast.levels`) |
| `--max-segments` | cap segments per dataset |
| `--shard` | `id/total` for distributed runs |
| `--dry-run` | plan only; no model calls |
| `--regenerate-stale` | regenerate outputs whose stored provenance fingerprint no longer matches the current prompts + config (and unstamped pre-fingerprint files) |

### Resuming: `skip_existing` is fingerprint-aware

```yaml
scripts:
  anticipation:
    skip_existing: true
    skip_existing_policy: fingerprint   # fingerprint (default) | exists
```

Every written file stamps `stage_context["provenance"]` — prompt SHA-1s, source
hashes of the behaviour-critical modules, the full frames / detection / forecast
/ timestamps / single_pass / refine / confidence config, `max_new_tokens`, the
active horizon, the effective model configuration, a local-checkpoint content
signature, and the timestamp-spec content hash.

| Policy | Behaviour |
|---|---|
| **`fingerprint` (default)** | skip only when the stored fingerprint matches; mismatching **and unstamped** files are regenerated |
| `exists` | legacy opt-out — skip any existing file |

`--regenerate-stale` forces the fingerprint behaviour from the CLI. The run
summary reports `processed / skipped / stale_regenerated / errors`. Segments
flagged `parse_error` are never written, so they retry automatically.

### Zero-shot single-pass config (`--mode zero_shot`)

The single-pass baseline emits mishap + event + both rollouts in one JSON
generation, windowing long rollouts so captaincook's K ≈ 570 fits the token
budget. It has no detection prerequisite and runs no grounded confidence
(`singlepass_pipeline.py`; prompt `configs/prompts/anticipation/zeroshot/single_pass.yaml`).

```yaml
scripts:
  anticipation:
    single_pass:
      window: 24            # rollout timestamps emitted per generation
      max_new_tokens: 8192  # generation budget while this mode runs
      max_windows: 32       # hard cap on continuation calls per segment
```

Call 1 = mishap + event + window 1; each continuation resumes the SAME rollout
for the next `window` timestamps. A failed continuation stops the rollout early
(remaining frames padded empty, recorded in `stage_context`) rather than failing
the segment.

### Perception-tool evidence (overview + drill-down)

In agent mode every level query carries tool evidence (architecture:
[`ANTICIPATION.md` §4](ANTICIPATION.md#4-conditioning-on-the-detection-essence)):
a **distilled overview** of all tools (decision-point state + window deltas)
plus, when the model requests it in the one-call **drill-down**, the complete
data of up to `tool_detail_max_tools` tools. The model's request reasoning is
recorded as a `tool_detail` thought in the anticipation cache.

```yaml
scripts:
  anticipation:
    forecast:
      use_tool_context: true          # distilled overview in every level query
      tool_frames_back: 6             # frames back from the decision point
      tool_evidence_max_chars: 4000   # size cap on the overview (backstop)
      tool_detail_enabled: true       # agentic drill-down (1 extra call/segment)
      tool_detail_max_tools: 3        # 0 disables the drill-down
      tool_detail_max_chars: 8000     # size cap on the loaded detail
```

The evidence lands in the anticipation cache as slots `tool_evidence` /
`tool_evidence_detail`; stale caches from earlier runs are re-distilled
automatically on load. Keep the caps modest — the evidence rides on **every**
rollout step, and oversized prompts degrade small VLMs' JSON compliance.

---

## 5. Generate ground truth (OpenRouter)

Produce post-PNR ground truth with a hosted multimodal model that **sees the
actual future** (architecture:
[`ANTICIPATION.md` §7](ANTICIPATION.md#7-ground-truth-generation-openrouter)).
Entry point: [`scripts/run_groundtruth.py`](../scripts/run_groundtruth.py).

**Prerequisites**

1. An OpenRouter API key in the environment (never in the config):

   ```bash
   export OPENROUTER_API_KEY=<your_openrouter_api_key>        # PowerShell: $env:OPENROUTER_API_KEY = '<your_openrouter_api_key>'
   ```

2. The **full segment videos** reachable at `paths.segments_root`, and the
   timestamp spec from §3 (so GT and predictions align). Both are wired in
   [`configs/anticipation/groundtruth_utd.yaml`](../configs/anticipation/groundtruth_utd.yaml)
   — set `provider.models` to the OpenRouter model id(s) you want (verify slugs at
   <https://openrouter.ai/models>; `minimax/minimax-m3` is the seeded example).

```bash
# All configured models × datasets
python scripts/run_groundtruth.py --config configs/anticipation/groundtruth_utd.yaml

# One model / dataset / small sample; plan-only dry run
python scripts/run_groundtruth.py --config configs/anticipation/groundtruth_utd.yaml \
    --models minimax/minimax-m3 --datasets oops --max-segments 5
python scripts/run_groundtruth.py --config configs/anticipation/groundtruth_utd.yaml --dry-run
```

Each segment is annotated in **two passes** — one event-pass call over sparse
whole-window frames (→ description + event), then chunked frame-pass calls
(≤ `frames.max_images_per_call` post-PNR frames each) for the per-1/3-s
interaction **lists** and grounded scene graphs. Frame passes are chained: each
carries the event description plus the last annotated frame's state
(`$prev_state`), so node ids and `edge_deltas` stay consistent across chunks.
Truncated (`finish_reason=length`) or unusable chunks are **split in half and
retried** automatically. Output:
`{gt output_dir}/{model_slug}/{dataset}/{video_id}[_segN].json` (same
`GlobalPrediction` schema, `mode = "groundtruth"`; slug = model id with
`/` → `__`, `:` → `_`).

**Resumability & rejection.** Every raw API response is cached under
`{gt output_dir}/{model_slug}/{dataset}/_raw/{video_id}/` — a re-run re-bills
only the calls that failed. A segment whose event pass fails, or where >50 % of
frames fail or come back without a usable `interactions` list, is flagged
`parse_error` and **not written** (the driver logs it; the raw cache keeps the
successful chunks for the next attempt). `skip_existing: true` then retries it
on the next run instead of masking it.

### CLI flags

| Flag | Effect |
|---|---|
| `--config` | **(required)** a `groundtruth_*.yaml` config |
| `--models` | comma-separated OpenRouter model ids (override `provider.models`) |
| `--datasets` | comma-separated datasets (override) |
| `--max-segments` | cap segments per dataset |
| `--shard` | `id/total` for distributed runs |
| `--dry-run` | plan only; no API calls |

### Key config knobs (`scripts.groundtruth`)

```yaml
provider:
  models: ["minimax/minimax-m3"]  # OpenRouter model id(s)
  max_tokens: 8192           # each frame costs ~200-350 OUTPUT tokens — keep
  temperature: 0.2           #   max_images_per_call × ~300 well under this
  response_format_json: true # request a JSON object when the model supports it
frames:
  fps: 3.0                 # must match the timestamp spec fps
  max_edge: 512            # max pixel dimension for frames sent to the API
  context_frames: 4        # sparse pre-PNR frames per call (grounding; last one
                           #   sits at the decision point)
  event_frames: 12         # frames spanning the whole window for the event pass
  max_images_per_call: 16  # post-PNR frames per chunked frame-pass call
  max_post_pnr_frames: null  # cap K in the NO-SPEC fallback (null = full window)
  jpeg_quality: 90
  image_detail: "high"     # OpenRouter image_url detail: low | high | auto
horizon:                   # window extent when NO timestamp spec is used
  source: "video_end"      # video_end | annotation_end | fixed
  max_horizon_sec: null    # null = full window (match the predictors' K)
timestamps:
  spec_dir: "/path/to/VideoWorldOODAnticipation/timestamp_specs"  # same dir §3 writes
  use: true                # annotate at the spec timestamps
```

---

## 6. Hierarchical levels

`agent` mode runs three coarse-to-fine levels, each conditioning on the one
above (`forecast.levels`):

| Level | Task | Planning altitude | Fills |
|---|---|---|---|
| L1 | event | scene-level (single text) | `event_prediction` |
| L2 | interaction | object-level + **temporal** (K-step rollout) | `interaction_anticipation.frames` |
| L3 | scene_graph | relational + **temporal** (K-step rollout) | `scene_graph_anticipation.frames` |

Drop a level from `forecast.levels` (or `--levels`) to skip it; downstream levels
then fall back to whatever is in the cache.

**L2 and L3 are temporal** — they predict K steps at `fps` from the PNR across the
post-PNR window. K and the timestamps come from the **timestamp spec** (§3) when
present: the driver copies `{fps, K, timestamps}` into the ThinkingCache
`rollout_spec`, which both L2 and L3 read. Without a spec it falls back to deriving
K from the annotation `end − pnr` (or `temporal.default_horizon_sec` when `end` is
`-1`), capped at `max_graphs`. The rollout is autoregressive (each step conditions
on the previous). Per-step results land in `*.frames[i]` with their own
`timestamp_sec` (offset after PNR) and `confidence`.

---

## 7. The Plan → Observe → Reflect loop

Each level plans (at its altitude), observes (generates + measures grounded
confidence), and — if `refine.enabled` — reflects and re-estimates while confidence
is below `refine.threshold`. See
[`ANTICIPATION.md` §8](ANTICIPATION.md#8-the-plan--observe--reflect-loop).

```yaml
scripts:
  anticipation:
    refine:
      enabled: false       # false → single plan+observe per level (no reflect loop)
      max_iters: 3
      threshold: 0.6
      verify: true         # P(True) probe (logit signal)
      critique: true       # the REFLECT step
      replan: true         # REPLAN after a critique (rollout: at most once/segment)
      tasks: ["event", "interaction", "scene_graph"]   # per-level gate
```

For L2 and L3 the loop runs **per timestep** (each future step), so the reflect
loop multiplies the rollout cost by K. Measured on the 2026-07 runs: **1.3×**
(internvl35, 18 % of steps below threshold) up to **4.0×** (ovis, 100 % below).
`--mode re_agent` forces `enabled: true` for that run only, leaving the `agent`
mode's behaviour — and its existing results — unchanged.

Three behaviours worth knowing before you read the confidences:

- **Validity first.** Every estimate is schema-validated (`anticipation/common/validation.py`)
  *before* any confidence is measured. Invalid estimates score 0, get a
  deterministic schema critique (no VLM call), and can never displace a valid
  one; a level whose every iteration is invalid stores `{}` at confidence 0.
- **Blind refinement is refused.** `enabled: true` with `verify: false` **and**
  `confidence.sampling: false` has no ranking signal, so the loop logs a warning
  and clamps to a single observation instead of burning `max_iters`.
- **`enabled: false` still pays one verify call per level** when `verify: true`
  — only the *reflect* branch is skipped.

### Temporal rollout config (L2 + L3)

```yaml
scripts:
  anticipation:
    forecast:
      temporal:                      # shared temporal rollout (L2 + L3)
        enabled: true                # (legacy key `scene_graph:` is an accepted alias)
        fps: 3.0
        k_source: video_duration     # video_duration | fixed
        max_graphs: 30               # cap on K — ONLY without a frozen timestamp spec
        default_horizon_sec: 1.0     # fallback when annotation end is -1
        fixed_k: 3                   # used only when k_source: fixed
        rollout: autoregressive      # the only implemented mode
        temporal_consistency_check: true   # consistency + transition terms in seq confidence
```

Two values that are **rejected with a warning** rather than honoured:
`k_source: gt_graph_count` (never implemented — falls back to
`video_duration`) and `rollout: joint` (only `autoregressive` exists).

`max_graphs` applies **only** in the no-spec fallback: a frozen timestamp spec
(§3) is the alignment authority shared with the ground truth and supersedes the
cap (with a warning). To actually bound K, rebuild the spec with
`timestamps.max_frames`. Set `enabled: false` (or drop levels from
`forecast.levels`) to skip the temporal rollout entirely.

---

## 8. Grounded confidence & refinement

Both modes replace the VLM's self-reported `confidence` with grounded signals
(logit-grounded + distribution-grounded); the hierarchical mode also drives the
reflect loop. Architecture:
[`ANTICIPATION.md` §9](ANTICIPATION.md#9-grounded-confidence-estimation).

```yaml
scripts:
  anticipation:
    confidence:
      logit: true        # cascaded: per-token logprob; hierarchical: P(True) probe
      sampling: false    # k extra generations (k× cost)
      k: 5
      temperature: 0.7
      top_p: 0.95
      w_logit: 0.5
      w_sampling: 0.5
```

**Cost & backend notes.** `sampling: true` adds `k` generations per level; the
reflect loop multiplies by `max_iters × (plan + observe + verify + critique + k
samples)` per level — both opt-in. Logit/P(True) signals require the **vLLM**
backend; transformers backends (`qwen36`) fall back to sampling or the
verbalized number.

Grounded scores are written to each sub-object's `confidence`; the per-field
breakdown is under `stage_context.confidence` and the per-level plan/observe/reflect
thoughts under `stage_context.anticipation_trace` (full chain in the ThinkingCache).

---

## 9. Outputs

```
{output_dir}/timestamp_specs/{dataset}_timestamps.json            ← spec (§3)

{output_dir}/{method}/{mllm}/{dataset}/{video_id}.json            ← predictions
  method = anticipation/zero_shot | anticipation/cascaded | anticipation/agent
         | anticipation/ReZeroShot | anticipation/ReCascaded | anticipation/ReAgent
  (detection writes detection/zero_shot | detection/agent alongside)

{output_dir}/groundtruth/{model_slug}/{dataset}/{video_id}.json   ← ground truth (§5)
{output_dir}/groundtruth/{model_slug}/{dataset}/_raw/{video_id}/  ← raw-call cache (§5)

{output_dir}/thinking/{namespace}/{mllm}/{dataset}/{video_id}.json
  ThinkingCache — namespace = detection/zero_shot (shared by detection and
  cascaded) | detection/agent (read-only input for agent) | anticipation/agent
  (agent's own) | anticipation/zero_shot (single-pass; rollout_spec only)
  | anticipation/ReCascaded | anticipation/ReAgent (the Re* scratchpads)

{output_dir}/logs/{run_name}_{timestamp}.log                      ← per-run logs
```

Each prediction file is one `GlobalPrediction` with the textual sub-objects filled
(detection fields copied from the cache, so the file is complete and per-task
comparable). Ground-truth files share the identical schema (`mode = "groundtruth"`)
and are annotated at the **same** timestamps, so scoring is a field-by-field
compare (join on `frame_index` or `timestamp_sec`).

```bash
# A prediction and its ground truth share (frame_index, timestamp_sec):
python -c "import json; d=json.load(open('.../anticipation/agent/qwen25_vl_7b/oops/ood_oops_1.json')); \
print(json.dumps(d['interaction_anticipation'], indent=2))"
python -c "import json; d=json.load(open('.../groundtruth/minimax__minimax-m3/oops/ood_oops_1.json')); \
print(json.dumps(d['interaction_anticipation'], indent=2))"
```

Each interaction frame carries an `interactions` **list** (primary first, plus
concurrent/unintended ones such as spills); the flat `verb`/`primary_object`/…
fields mirror `interactions[0]`. Predicted scene-graph nodes carry no `bbox`
(future positions aren't localizable); GT nodes keep theirs.

`skip_existing: true` makes both runs resumable (segments flagged `parse_error`
are never written, so they retry automatically). Delete a file to recompute it.

---

## 10. Modes at a glance

| | `zero_shot` (output `anticipation/zero_shot`) | `cascaded` (output `anticipation/cascaded`) | `agent` (output `anticipation/agent`) |
|---|---|---|---|
| MLLM calls / video | ⌈K/`single_pass.window`⌉ windowed generations (1 for oops) | 1 (event) + K (interaction) + K (scene graph) | 1 tool drill-down + per level: plan + K×(observe + verify/critique); +1 retry per JSON parse failure |
| Needs detection cache | **no** (predicts mishap itself) | **yes** (or `run_detection_if_missing: true`) | yes (or `run_detection_if_missing: true`) |
| Tool evidence | no | no | distilled overview + requested detail in every level query |
| Fills | mishap + event + interaction + scene_graph | event + interaction + scene_graph | event + interaction + scene_graph |
| Temporal | L2 + L3 rollout, windowed (K steps) | L2 + L3 temporal rollout (K steps) | L2 + L3 temporal rollout (K steps) |
| Confidence | self-reported (no grounding) | logit + optional sampling | P(True) verify + optional sampling |
| Prompt(s) | `configs/prompts/anticipation/zeroshot/single_pass.yaml` | `configs/prompts/anticipation/zeroshot/anticipation.yaml` | `anticipation/level{1,2,3}_*.yaml` + `tool_guide.yaml` + `tool_detail.yaml` |

And the three rerun modes, which share the runners above:

| Mode | Output tree | Reads → writes | Differs from its base |
|---|---|---|---|
| `re_zero_shot` | `anticipation/ReZeroShot` | — → `anticipation/ReZeroShot` | nothing but the tree + fresh cache |
| `re_cascaded` | `anticipation/ReCascaded` | `detection/zero_shot` → `anticipation/ReCascaded` | dual-cache instead of the shared namespace |
| `re_agent` | `anticipation/ReAgent` | `detection/agent` → `anticipation/ReAgent` | **`refine.enabled` forced on** (~1.3–4× agent) |

**Refusal is uniform across all settings** (`anticipation/common/validation.py`): a segment is
flagged `parse_error` and **not written** when any requested level is empty or
schema-invalid, or when a temporal rollout has **< 50 % schema-valid frames**
(the "hollow" rule). Partial-but-mostly-valid files *are* written, with the gaps
quantified in `stage_context["level_quality"]` and the failures listed in
`stage_context["hollow_levels"]` / `["empty_levels"]`.

---

## 11. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `No 'scripts.anticipation' block` | pass `--config configs/anticipation/config_pragya.yaml` |
| `detection cache not found` | run `run_early_detection.py` first, or set `forecast.run_detection_if_missing: true` |
| Textual sub-objects empty | check `forecast.levels`; ensure the level isn't dropped |
| L2/L3 look ungrounded | L1/L2 cache slots missing — run the full level cascade; L2's object inventory comes from the detection cache's `scene` slot (agent-mode detection s1), which zero-shot detection never writes |
| `confidence` looks self-reported | enable `confidence.logit`/`confidence.sampling` (and `refine` for the loop); grounded signals need the **vLLM** backend |
| Much slower than expected | the reflect loop / sampling adds calls — set `refine.enabled: false`, `confidence.sampling: false`, or fewer `--levels`; raise `parallel.num_workers` (vLLM) |
| `JSON parse failed … retrying` warnings | one strict-JSON retry fires automatically (skipped when the response was **empty** — zero tokens means context overflow or immediate EOS, and a longer prompt cannot help); if it *keeps* failing check the logged `head=` — persistent failures usually mean oversized prompts (lower `tool_evidence_max_chars` / `tool_detail_max_chars`) or a reasoning-style model |
| `hollow rollout (<50% valid frames) … refused` | most steps failed schema validation, so the segment is **not written** and retries next run. Check `stage_context.level_quality` on a written neighbour; usually an oversized prompt or a model that cannot hold the JSON shape over K steps |
| Everything re-runs even though files exist | the provenance fingerprint changed (prompts, config, or a behaviour-critical module). That is `skip_existing_policy: fingerprint` working as intended — set `exists` to opt out |
| `refine.enabled but … no ranking signal` warning | `refine.verify` and `confidence.sampling` are both off; enable one, or accept the single-observation clamp |
| `no tool cache dir for <video>` | build the PNR-truncated mirror (`create_context_tool_cache.py`) and set `paths.context_tool_cache_root`; or set `forecast.use_tool_context: false` |
| vLLM preemption / KV-cache warnings | lower `parallel.num_workers`, then `parallel.max_batch`; see `vlm_overrides` in the machine config |
| Model load error | check the key is in `configs/all_models/perception.yaml` and weights are under `model_dir` |
| Predictions & GT don't align on K/timestamps | rebuild the spec (§3) and confirm both configs point `timestamps.spec_dir` at the same directory with `use: true` |
| GT: `OPENROUTER_API_KEY is not set` | `export OPENROUTER_API_KEY=<your_openrouter_api_key>` before `run_groundtruth.py` |
| GT: `segments_root missing` | `run_groundtruth.py` needs the **full** segment videos — set `paths.segments_root` in `groundtruth_utd.yaml` |
| GT: too many images per call / API error | lower `frames.max_images_per_call` (chunk size) or `frames.max_edge` |
| GT: `splitting into halves and retrying` warnings | completions truncate (`finish_reason=length`) — raise `provider.max_tokens` or lower `frames.max_images_per_call` (each frame ≈ 200–350 output tokens) |
| GT: `GT rejected … flagged parse_error` | event pass failed or >50 % of frames failed/empty — the file is **not** written; successful calls stay in `_raw/`, so just re-run (only failed calls re-bill). Persistent → try another model or smaller chunks |
| Spec K clamped shorter than expected | raise/remove `timestamps.max_frames` / `max_horizon_sec` (null = full window) |
