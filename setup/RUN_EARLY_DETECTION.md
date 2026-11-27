# Running Early Detection

How to run the **Early Detection** pipeline (Part 1). For architecture, see
[`EARLY_DETECTION.md`](EARLY_DETECTION.md); for Part 2, see
[`RUN_ANTICIPATION.md`](RUN_ANTICIPATION.md).

> **Status.** Implemented (`detection/` + `forecast/` + `common/` under
> `anticipation/`). Run early detection **first** — it writes the ThinkingCache
> that the Anticipation pipeline consumes.

---

## 1. Prerequisites

1. **Environment** — the evaluation environment with the VLM backends (vLLM +
   transformers, per `configs/all_models/perception.yaml`). Models load through
   `models/vlms/context_compressor.py`.
2. **VideoContext clips** — pre-PNR trimmed clips `{video_id}_seg{N}.mp4`
   under the dataset's `context_root`. Generate them first:

   ```bash
   python scripts/generate_video_context.py \
       --config configs/anticipation/config_pragya.yaml --datasets oops,captaincook
   ```

3. **PNR annotations** — `dataloader/annotations/<dataset>_pnr.json` (repo-relative).
4. **(agent mode only) precomputed tool caches** — for stage s3:

   ```bash
   python -m evaluation.run_tools --config <eval_config>   # writes <dataset>/<stem>_<hash>/<tool>.json
   ```

   then build the **PNR-truncated mirror** that s3 actually reads (so no
   post-PNR evidence can leak into reflection):

   ```bash
   python scripts/create_context_tool_cache.py \
       --config configs/anticipation/config_pragya.yaml --datasets oops,captaincook
   ```

   and point `paths.context_tool_cache_root` at the mirror.

   **`zero_shot` mode needs none of these.**

---

## 2. Pick a system config

One config per machine; they differ in **paths and GPU tuning** — code is
identical everywhere. Common settings live in the shared base
[`anticipation_base.yaml`](../configs/anticipation/anticipation_base.yaml).

| System | GPU | Config | `parallel` | `vlm_overrides` |
|---|---|---|---|---|
| Cluster | H100 80GB | [`config_pragya.yaml`](../configs/anticipation/config_pragya.yaml) | 6 workers, max_batch 16 | gpu_mem 0.90 (`_all`), 0.92 (30B MoE) |
| Workstation | A100 | [`config_utd.yaml`](../configs/anticipation/config_utd.yaml) | 3 workers, max_batch 8 | gpu_mem 0.85 (`_all`), 0.92 (30B MoE) |


Set `scripts.anticipation.paths` (and `cache.root` for the ThinkingCache):

```yaml
model_dir:  "/home/.../WEIGHTS"
output_dir: "/home/.../OUTPUTS/VideoWorldOODAnticipation"
scripts:
  anticipation:
    parallel:                    # per-machine concurrency (vLLM only)
      num_workers: 6
      batch_window_ms: 30
      max_batch: 16
    vlm_overrides:               # per-machine engine tuning, merged over perception.yaml
      _all:
        vllm_kwargs:
          gpu_memory_utilization: 0.90
      qwen3vl_30b_a3b:
        vllm_kwargs:
          gpu_memory_utilization: 0.92
    paths:
      context_root:
        captaincook: "/home/.../video_context/captaincook"
        oops:        "/home/.../video_context/oops"
      tool_cache_root:         "/home/.../VideoWorldOODCache"
      context_tool_cache_root: "/home/.../VideoWorldOODContextCache"  # PNR-truncated (s3 reads this)
      output_dir:              "/home/.../VideoWorldOODAnticipation"
    cache:
      enabled: true
      root: null        # null → defaults to output_dir (same as predictions root)
```

**Parallel segment processing.** `parallel.num_workers > 1` runs that many
segments concurrently over one shared engine; their queries coalesce into
batched vLLM calls via the micro-batching gateway (window `batch_window_ms`,
cap `max_batch`). Transformers-engine models automatically fall back to
sequential. If vLLM logs preemption / KV-cache warnings, lower `num_workers`
first, then `max_batch`. Note: the 30B MoE (`qwen3vl_30b_a3b`, ~60 GB bf16)
does **not** fit a 40 GB A100 — drop it from `vlm_models` there.

---

## 3. Run

The entry point is
[`scripts/run_early_detection.py`](../scripts/run_early_detection.py).

```bash
# Step 0: generate VideoContext clips (one-time)
python scripts/generate_video_context.py --config configs/anticipation/config_pragya.yaml --datasets oops,captaincook

# Zero-shot baseline (single MLLM call; no tool caches)
python scripts/run_early_detection.py --config configs/anticipation/config_pragya.yaml --mode zero_shot

# Agent detection (s1–s3; needs tool caches for s3)
python scripts/run_early_detection.py --config configs/anticipation/config_pragya.yaml --mode agent
```

```bash
# Plan only — prints the work matrix + output filenames, no model loading
python scripts/run_early_detection.py --config configs/anticipation/config_pragya.yaml --dry-run

# One model / dataset / small sample
python scripts/run_early_detection.py --config configs/anticipation/config_utd.yaml \
    --mode agent --models qwen25_vl_7b --datasets oops --max-segments 20
```

### CLI flags

| Flag | Effect |
|---|---|
| `--config` | **(required)** system config |
| `--mode` | `zero_shot` or `agent` (default: both, from config) |
| `--models` | comma-separated model keys (override `vlm_models`) |
| `--datasets` | comma-separated datasets (override) |
| `--max-segments` | cap segments per dataset |
| `--shard` | `id/total` for distributed runs (e.g. `0/4`) |
| `--dry-run` | plan only; no model calls |

### Distributed / multi-GPU

Two orthogonal axes of parallelism:

- **Within one GPU** — `parallel.num_workers` (§2): concurrent segments over one
  shared engine, coalesced into batched vLLM calls. Prefer this on a single GPU
  (one copy of the weights).
- **Across GPUs** — `--shard id/total`: independent processes, one engine each.

```bash
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i python scripts/run_early_detection.py \
      --config configs/anticipation/config_pragya.yaml --mode agent --shard $i/4 &
done
wait
```

---

## 4. Detection confidence

In **`zero_shot` mode** the mishap `confidence` can be grounded instead of
self-reported (shared `confidence:` block — see
[`RUN_ANTICIPATION.md` §8](RUN_ANTICIPATION.md#8-grounded-confidence--refinement)):

```yaml
scripts:
  anticipation:
    confidence:
      logit: true      # token-logprob over the canonical generation (vLLM only)
      sampling: false  # k extra generations (k× cost)
      k: 5
```

The combined score overrides `mishap.confidence` (when
`override_field_confidence: true`) and the breakdown lands under
`stage_context.confidence`. **`agent` mode** keeps the model's verbalized
s2/s3 confidence, which also gates the s3 reflection trigger.

The logit signal requires the **vLLM** backend; a transformers backend falls
back to sampling or the verbalized number (every VLM in
`configs/all_models/perception.yaml` currently uses the vLLM engine).

---

## 5. Outputs

```
{output_dir}/{method}/{mllm}/{dataset}/{video_id}_seg{N}.json
  method = detection/zero_shot | detection/agent

{output_dir}/thinking/{method}/{mllm}/{dataset}/{video_id}_seg{N}.json
  ThinkingCache (mode-separated, one per video)

{output_dir}/logs/early_detection_{timestamp}.log
  per-run log (console INFO; file DEBUG)
```

Each prediction file is one `GlobalPrediction` with `mishap` filled.
The ThinkingCache is written to `{output_dir}/thinking/{method}/{model}/{dataset}/{video_id}_seg{N}.json` —
this is the handoff to Anticipation (agent-mode anticipation reads the
`detection/agent` cache and writes its own to `anticipation/agent`).

```bash
# Inspect the detection result + cache slots
python -c "import json; d=json.load(open('.../detection/agent/qwen25_vl_7b/oops/ood_oops_1_seg0.json')); print(json.dumps(d['mishap'], indent=2))"
python -c "import json; print(json.dumps(json.load(open('.../thinking/detection/agent/qwen25_vl_7b/oops/ood_oops_1_seg0.json'))['slots'], indent=2))"
```

`skip_existing: true` skips videos whose output exists (resumable). Delete a file
to recompute it. Parse-failed segments (`mode: "parse_error"`) are deliberately
**not** written, so a re-run retries them automatically.

---

## 6. Modes at a glance

| | `zero_shot` (method `detection/zero_shot`) | `agent` (method `detection/agent`) |
|---|---|---|
| MLLM calls / video | 1 | s1 (3 calls) + s2 (+ s3 when uncertain: 1 call with `tool_scope: all`, 2 with `selected`) |
| Tool caches required | no | yes — the **PNR-truncated** `context_tool_cache_root` (s3) |
| Tool evidence | — | all tools (distilled + size-capped) + tool-usage guide |
| Fills | `mishap` | `mishap` |
| Writes cache | mishap slot | scene, rules, mishap, violated_rules, consequence, thoughts |
| Prompt(s) | `configs/prompts/anticipation/zeroshot/detection.yaml` | `detection/stage{1,2,3}_*.yaml` + `configs/prompts/anticipation/tool_guide.yaml` |

---

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `No 'scripts.anticipation' block` | pass `--config configs/anticipation/config_pragya.yaml` (or `config_utd.yaml`) |
| `context_root missing` | set `paths.context_root.<dataset>` to a real directory; run `generate_video_context.py` |
| `context_tool_cache_root is not set` | build the PNR-truncated mirror (`create_context_tool_cache.py`) and set the path — there is deliberately **no** fallback to the full cache (post-PNR leak) |
| `tool cache not found` in s3 | ensure `<video_id>` dir exists under `context_tool_cache_root` with `<tool>.json` |
| Anticipation can't find the cache | run early detection first, or set `forecast.run_detection_if_missing: true` |
| `Parse error for <file> — not written` | the VLM emitted unparseable JSON (s1/s2 or the zero-shot call); the prediction is skipped on purpose — re-run to retry, and check `{output_dir}/logs/early_detection_*.log` for the raw response |
| Grounded confidence `null` (transformers backend) | enable `confidence.sampling` or accept the verbalized fallback |
| vLLM preemption / KV-cache warnings | too much concurrency for the GPU — lower `parallel.num_workers`, then `parallel.max_batch`; raise per-model `vlm_overrides.<model>.vllm_kwargs.gpu_memory_utilization` for big models |
| `num_workers > 1` but runs sequential | transformers-engine model — the gateway is vLLM-only; expected fallback |
| Model load error | check the key is in `configs/all_models/perception.yaml` and weights are under `model_dir` |
