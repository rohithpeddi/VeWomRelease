# Running API-Based Anticipation

How to run **Early Detection** (Part 1) and **Textual Anticipation** (Part 2)
against **API-hosted MLLMs** — QwenCloud (DashScope), Kimi (Moonshot),
OpenRouter (MiniMax, StepFun). For architecture, see
[`API_ANTICIPATION.md`](API_ANTICIPATION.md); for the local (GPU) path, see
[`RUN_EARLY_DETECTION.md`](RUN_EARLY_DETECTION.md) /
[`RUN_ANTICIPATION.md`](RUN_ANTICIPATION.md).

> **Status.** Implemented (`anticipation/api_based/`). The pipelines are the
> local ones, unchanged — only the runner (HTTP) and driver differ. No GPU
> and no local VLM weights are needed; everything lands in `api_`-prefixed
> output/cache namespaces so nothing collides with local-model runs.

---

## 1. Prerequisites

1. **API keys in the environment** (never in a config file):

   ```bash
   export DASHSCOPE_API_KEY=<your_api_key>      # QwenCloud: qwen3_vl_plus, qwen37_plus
   export MOONSHOT_API_KEY=<your_api_key>       # Kimi:      kimi_k26
   export OPENROUTER_API_KEY=<your_openrouter_api_key>  # OpenRouter: minimax_m3, stepfun_step37_flash
   ```

   PowerShell: `$env:DASHSCOPE_API_KEY = '<your_api_key>'` etc. Only the keys for the
   models you actually run are required — a missing key fails fast at model
   startup (that model is skipped; the run continues with the rest).

2. **VideoContext clips + PNR annotations** — same inputs as the local path
   ([`RUN_EARLY_DETECTION.md` §1](RUN_EARLY_DETECTION.md#1-prerequisites)).
   No model weights and no GPU are needed.

3. **The timestamp spec** (recommended) — same as
   [`RUN_ANTICIPATION.md` §3](RUN_ANTICIPATION.md#3-build-the-timestamp-spec-once);
   the API driver picks it up identically (`timestamps.use: true`). Build it
   once with `scripts/build_timestamp_spec.py` if not already present.

4. **The PNR-truncated tool cache** (agent mode) — `paths.
   context_tool_cache_root` must point at the `VideoWorldOODContextCache`
   mirror. Agent-mode s3 reflection and the forecast tool overview /
   drill-down read these **precomputed on-disk summaries** (read-only; no GPU
   tools run). Missing caches degrade gracefully with a warning.

   **Recommended:** build the persistent **compressed** tool cache once
   (`VideoWorldOODContextCompressedCache` — one `<tool>.txt` per tool per
   segment; send-everything policy, full evidence as compact text; see
   [`API_CACHE_COMPRESSION.md`](API_CACHE_COMPRESSION.md)). The driver then
   loads it automatically via `paths.compressed_tool_cache_root` — no
   compression during API runs:

   ```bash
   python scripts/create_compressed_tool_cache.py --config configs/anticipation/config_api_utd.yaml
   ```

5. **A cost cap for long segments** (strongly recommended before CaptainCook)
   — every rollout step is one API call that re-uploads all context frames;
   uncapped segments reach K ≈ 570 → >1,100 calls/segment. Uncomment in
   [`config_api_utd.yaml`](../configs/anticipation/config_api_utd.yaml):

   ```yaml
   scripts:
     anticipation:
       timestamps:
         max_horizon_sec: 10.0   # or max_frames: 30
   ```

   Rebuild the timestamp spec after changing the caps.

---

## 2. Pick a system config

[`configs/anticipation/config_api_utd.yaml`](../configs/anticipation/config_api_utd.yaml)
(example machine paths) inherits
[`api_base.yaml`](../configs/anticipation/api_base.yaml) (the `api_models`
registry + API-tuned knobs), which inherits `anticipation_base.yaml`
(everything else). For another machine, copy `config_api_utd.yaml` and change
the paths.

Configured models (`vlm_models` — the key is also the output folder name):

| Key | Platform → slug |
|---|---|
| `qwen3_vl_plus` | DashScope → `qwen3-vl-plus` |
| `qwen37_plus` | DashScope → `qwen3.7-plus` |
| `kimi_k26` | Moonshot → `kimi-k2.6` |
| `minimax_m3` | OpenRouter → `minimax/minimax-m3` |
| `stepfun_step37_flash` | OpenRouter → `stepfun/step-3.7-flash` |

Add/remove models by editing `api_models` + `vlm_models` in `api_base.yaml`
(verify slugs at the provider; OpenRouter: <https://openrouter.ai/models>).
`vlm_device` / `vlm_overrides` are ignored on this path; throughput comes
from `parallel.num_workers` (segment threads) × per-model
`max_concurrent_requests` (in-flight HTTP cap).

---

## 3. Run Early Detection (Part 1)

Entry point:
[`scripts/run_api_early_detection.py`](../scripts/run_api_early_detection.py).
Fills `mishap` and writes the `api_detection/{mode}` ThinkingCache that
anticipation conditions on.

```bash
# Zero-shot (single MLLM call per segment)
python scripts/run_api_early_detection.py \
    --config configs/anticipation/config_api_utd.yaml --mode zero_shot

# Agent (s1 planning → s2 P2C-CoT → s3 tool reflection; needs the tool cache)
python scripts/run_api_early_detection.py \
    --config configs/anticipation/config_api_utd.yaml --mode agent
```

```bash
# One model / dataset / small sample; plan-only dry run
python scripts/run_api_early_detection.py \
    --config configs/anticipation/config_api_utd.yaml \
    --mode zero_shot --models qwen3_vl_plus --datasets oops --max-segments 5
python scripts/run_api_early_detection.py \
    --config configs/anticipation/config_api_utd.yaml --dry-run
```

---

## 4. Run Textual Anticipation (Part 2)

Entry point:
[`scripts/run_api_anticipation.py`](../scripts/run_api_anticipation.py).
Requires the Part 1 cache from §3 **in the same mode** (or set
`forecast.run_detection_if_missing: true` to run detection inline).

```bash
# Cascaded three-phase (event single call → K interaction → K scene-graph
# rollout; the historical "zero_shot"). Reads the api_detection/zero_shot cache
# written by run_api_early_detection.py --mode zero_shot.
python scripts/run_api_anticipation.py \
    --config configs/anticipation/config_api_utd.yaml --mode cascaded

# Agent (L1 event → L2 interaction rollout → L3 scene-graph rollout,
# each plan/observe; + tool overview & drill-down)
python scripts/run_api_anticipation.py \
    --config configs/anticipation/config_api_utd.yaml --mode agent

# Subset of levels
python scripts/run_api_anticipation.py \
    --config configs/anticipation/config_api_utd.yaml \
    --mode agent --levels event,interaction
```

### Recommended end-to-end flow

```bash
export DASHSCOPE_API_KEY=... MOONSHOT_API_KEY=... OPENROUTER_API_KEY=...

# 0) Freeze the shared post-PNR timestamps (once; skip if already built)
python scripts/build_timestamp_spec.py --config configs/anticipation/config_api_utd.yaml

# 1) Sanity pass: one cheap model, a few segments, both parts
python scripts/run_api_early_detection.py --config configs/anticipation/config_api_utd.yaml \
    --mode zero_shot --models qwen3_vl_plus --datasets oops --max-segments 2
python scripts/run_api_anticipation.py    --config configs/anticipation/config_api_utd.yaml \
    --mode cascaded --models qwen3_vl_plus --datasets oops --max-segments 2

# 2) Full sweep (pick one pairing per run):
#    detection zero_shot ↔ anticipation cascaded; detection agent ↔ anticipation agent
python scripts/run_api_early_detection.py --config configs/anticipation/config_api_utd.yaml --mode zero_shot
python scripts/run_api_anticipation.py    --config configs/anticipation/config_api_utd.yaml --mode cascaded
python scripts/run_api_early_detection.py --config configs/anticipation/config_api_utd.yaml --mode agent
python scripts/run_api_anticipation.py    --config configs/anticipation/config_api_utd.yaml --mode agent
```

Ground truth is unchanged — `run_groundtruth.py` with a `groundtruth_*.yaml`
config ([`RUN_ANTICIPATION.md` §5](RUN_ANTICIPATION.md#5-generate-ground-truth-openrouter));
API predictions align with it through the same timestamp spec.

### CLI flags (both scripts)

| Flag | Effect |
|---|---|
| `--config` | **(required)** an API system config (child of `api_base.yaml`) |
| `--mode` | detection: `zero_shot` or `agent`; anticipation: `cascaded` or `agent` (single-pass `zero_shot` is not wired for the API twin) |
| `--models` | comma-separated **registry keys** (override `vlm_models`) |
| `--datasets` | comma-separated datasets (override) |
| `--levels` | *(anticipation only)* subset of `event,interaction,scene_graph` |
| `--max-segments` | cap segments per dataset |
| `--shard` | `id/total` for distributed runs |
| `--dry-run` | plan only; no API calls |

---

## 5. Outputs

Identical layout to the local path, in `api_`-prefixed namespaces (enforced
by the driver — see [`API_ANTICIPATION.md` §5](API_ANTICIPATION.md#5-api_-namespaces--the-intermediate-cache-flow)):

```
{output_dir}/api_detection/{zero_shot,agent}/{key}/{dataset}/{video_id}.json      ← Part 1
{output_dir}/api_anticipation/{cascaded,agent}/{key}/{dataset}/{video_id}.json   ← Part 2

{output_dir}/thinking/api_detection/{mode}/{key}/{dataset}/{video_id}.json
  ThinkingCache — written by Part 1, read by Part 2 (cascaded: shares the
  api_detection/zero_shot file; agent: read-only primary)
{output_dir}/thinking/api_anticipation/agent/{key}/{dataset}/{video_id}.json
  the agent forecast's own cache (rollout_spec, tool evidence, level thoughts)

{output_dir}/logs/api_{early_detection,anticipation}_{timestamp}.log
```

Files are complete `GlobalPrediction`s (`vlm_model` = the registry key;
detection fields copied into anticipation outputs from the cache). Segments
flagged `mode = "parse_error"` are **not written**, so `skip_existing: true`
retries them next run — re-running is always safe and only re-bills
unfinished segments.

---

## 6. Modes at a glance (API calls per segment)

| | detection `zero_shot` / anticipation `cascaded` | `agent` |
|---|---|---|
| Early Detection | 1 (+ frame-batch summaries for long clips) | s1 (2) + s2 (1) + s3 (1, text-only, only when uncertain) |
| Textual Anticipation | 1 event + 2K rollout | 1 drill-down + per level: plan + observe/K rollout steps (+1 retry per parse failure) |
| Needs detection cache | yes (`api_detection/zero_shot`) | yes (`api_detection/agent`) |
| Tool evidence | no | overview + drill-down from `context_tool_cache_root` (read-only) |
| Confidence | verbalized (enable `sampling` for grounded) | verbalized (P(True) probe unavailable; enable `sampling`) |

Logit-grounded confidence and the P(True) verify probe **do not exist over
chat APIs** — `api_base.yaml` ships `confidence.logit: false` and
`refine.verify: false`. `confidence.sampling: true` restores a grounded
signal at k× cost.

---

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Environment variable … is not set` | export the model's API key (§1); only that model is skipped |
| `No 'scripts.anticipation.api_models' block` | `--config` must point at `config_api_utd.yaml` (or a child of `api_base.yaml`) — the local configs have no registry |
| `Model '…' is not in scripts.anticipation.api_models` | `--models` takes **registry keys** (`qwen3_vl_plus`), not provider slugs; local keys (`qwen25_vl_7b`) belong to the local entry points |
| `API driver labels must start with 'api_'` | entry-script namespace guard — only possible if labels were edited; restore the `api_` prefix |
| `Detection cache missing for <video>` | run `run_api_early_detection.py` first **in the same mode**, or set `forecast.run_detection_if_missing: true` |
| HTTP 429 / rate-limit retries | lower `api_models.<key>.max_concurrent_requests` or `parallel.num_workers`; retries with backoff are automatic |
| `completion truncated (finish_reason=length)` warnings | raise that model's `api_models.<key>.max_tokens` (default inherits `max_new_tokens: 2048`) |
| Frequent JSON parse failures on one model | build the compressed cache (`scripts/create_compressed_tool_cache.py`) so evidence enters as compact text; or reduce frames (`frames.max_frames_per_query`); persistent → drop the model or try its sibling slug |
| `No compressed evidence for <video> … falling back` | that segment is missing from `compressed_tool_cache_root` — re-run `create_compressed_tool_cache.py` (resumable); the run still works via runtime evidence |
| Segments crawl / bill explodes on CaptainCook | set `timestamps.max_horizon_sec` / `max_frames` (§1.5) and rebuild the spec — K ≈ 570 uncapped |
| `no tool cache dir for <video>` (agent) | point `paths.context_tool_cache_root` at the `VideoWorldOODContextCache` mirror; or set `forecast.use_tool_context: false` |
| `confidence` looks self-reported | expected default — enable `confidence.sampling` (k× cost); `logit` cannot work over APIs |
| Timeouts on slow providers | raise `api_models._defaults.timeout_sec` (default 300 s) |
| Mixed up with local outputs? | impossible by construction — API runs only ever write `api_*` namespaces |
