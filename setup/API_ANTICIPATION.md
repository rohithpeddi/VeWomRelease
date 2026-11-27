# API-Based Anticipation — Architecture & Setup

This document describes the **API-based** execution path for the two-part
anticipation subsystem: running **Early Detection** (Part 1,
[`EARLY_DETECTION.md`](EARLY_DETECTION.md)) and **Textual Anticipation**
(Part 2, [`ANTICIPATION.md`](ANTICIPATION.md)) against **cloud-hosted MLLMs**
behind OpenAI-compatible chat APIs — QwenCloud (DashScope), Kimi (Moonshot),
and OpenRouter (MiniMax, StepFun) — instead of locally loaded vLLM /
transformers engines. For commands, see
[`RUN_API_ANTICIPATION.md`](RUN_API_ANTICIPATION.md).

> **Status.** Implemented under `anticipation/api_based/`. The detection and
> forecast **pipelines are the local ones, unchanged** — only the runner
> (HTTP instead of GPU) and the driver differ. Nothing in
> `anticipation/common/`, `anticipation/detection/`, `anticipation/forecast/`
> or `anticipation/groundtruth/` was modified; the API package reuses them by
> import only.

Paths are written relative to the repo root; this doc lives in `setup/`.

---

## 1. Design: same pipelines, swapped runner

Every pipeline in the subsystem (`zeroshot_pipeline`, staged
`detection_pipeline` s1–s3, hierarchical `anticipation_pipeline` L1–L3)
touches its model through one narrow, duck-typed surface — `query`,
`query_text`, `query_json`, `query_with_logprobs`, `sample`, `yes_no`, plus
`.vlm_model` / `.load()` / `.unload()` / `.enable_concurrency()`. The API path
provides a second implementation of that surface and its own driver loop;
the pipelines cannot tell the difference:

```
                       ┌──────────────────────────────────────────────┐
                       │  UNCHANGED PIPELINES                          │
                       │  zeroshot_pipeline · detection_pipeline (s1-3)│
                       │  anticipation_pipeline (L1-3, loop.py)        │
                       └──────────┬───────────────────┬───────────────┘
                        runner =  │                    │  runner =
                ┌─────────────────▼───────┐   ┌────────▼──────────────────────┐
   LOCAL PATH   │ common/driver.py        │   │ api_based/api_driver.py       │  API PATH
                │ VLMRunner               │   │ APIVLMRunner                  │
                │  └ vLLM / transformers  │   │  └ OpenAI-compatible HTTP     │
                │    (perception.yaml)    │   │    (api_models registry)      │
                └─────────────────────────┘   └───────────────────────────────┘
                 output: detection/… ,          output: api_detection/… ,
                         anticipation/…                 api_anticipation/…
```

Because file naming, sharding, timestamp-spec handling and the rollout-spec
write are **imported from** `anticipation/common/driver.py` (never copied),
the two paths cannot drift: an output or ThinkingCache file produced by the
API path is byte-compatible with a local one — same `GlobalPrediction`
schema, same stems, same cache slots — differing only in its `api_`-prefixed
namespace and `vlm_model` key.

---

## 2. The `api_based` package

```
anticipation/api_based/
├── api_config.py         APIModelSpec + APIModelRegistry — typed accessor over
│                         the scripts.anticipation.api_models config block (§4)
├── api_runner.py         APIVLMRunner — VLMRunner-compatible query surface over
│                         an OpenAI-compatible /chat/completions endpoint (§3)
├── api_driver.py         the API twin of common/driver.run: same loop, same
│                         dual-cache flow, api_-prefix enforcement, auto-load
│                         of the compressed tool cache (§5)
└── cache_compressor.py   cache → compact-text compression + the persistent
                          compressed-cache store (API_CACHE_COMPRESSION.md)

scripts/
├── run_api_early_detection.py       Part 1 via API (zero_shot | agent)
├── run_api_anticipation.py          Part 2 via API (cascaded | agent)
└── create_compressed_tool_cache.py  build VideoWorldOODContextCompressedCache
                                     (one <tool>.txt per tool per segment; once)

configs/anticipation/
├── api_base.yaml            api_models registry + API-tuned knobs
│                            (inherits anticipation_base.yaml)
└── config_api_utd.yaml      example system config (paths; inherits api_base.yaml)
```

Transport is the existing OpenAI-compatible client
[`anticipation/groundtruth/openrouter_client.py`](../anticipation/groundtruth/openrouter_client.py)
(retries with exponential backoff, base64 `data:` URI frames, empty-content
retry) — the same client already proven against OpenRouter and DashScope by
the ground-truth pipeline ([`ANTICIPATION.md` §7](ANTICIPATION.md#7-ground-truth-generation-openrouter)).

---

## 3. APIVLMRunner — interface parity & degradations

[`api_runner.py`](../anticipation/api_based/api_runner.py) implements the full
`VLMRunner` query surface. Multi-image prompts are sent as one user message
whose `content` is a text block plus base64 `image_url` blocks. Two signals
that require token logprobs are **unavailable over chat APIs** and degrade
exactly like the local transformers backend (the pipelines already handle
both):

| Method | API behaviour | Downstream effect |
|---|---|---|
| `query` / `query_text` / `query_json` | chat completion; tolerant JSON extraction; truncation (`finish_reason=length`) logged | none |
| `query_with_logprobs` | returns `(text, None)` | logit-grounded confidence skipped — set `confidence.logit: false` |
| `sample(k, temperature, …)` | `k` sequential completions | sampling confidence works (k× API cost) |
| `yes_no` | returns `None` | P(True) verify probe unavailable — set `refine.verify: false` |
| `enable_concurrency` | returns `True` (no gateway needed) | `parallel.num_workers > 1` runs segments concurrently over HTTP |

Operational details:

- **Frame-encoding memoization.** A PIL frame is base64-encoded **once** and
  the data URI is cached on the image object. This matters: the L2/L3
  rollouts re-send the same context frames on every one of their K steps, so
  per-call re-encoding would dominate segment latency.
- **Concurrency.** One `requests.Session` per thread; a per-model
  `BoundedSemaphore(max_concurrent_requests)` caps total in-flight requests
  across all segment workers (provider rate-limit guard). The vLLM
  micro-batching `BatchGateway` is not involved.
- **Fail-fast key check.** `load()` resolves the model's `api_key_env` and
  raises immediately (with per-shell export instructions) when unset — before
  any segment work starts.
- **No forced JSON response format.** `response_format_json` defaults to
  `false` because several pipeline calls (reflect/critique, frame-batch
  summaries) legitimately request free text; JSON extraction is handled
  tolerantly client-side (`parse_json_from_response`).

---

## 4. The `api_models` registry

Models are declared in the `scripts.anticipation.api_models` block
([`configs/anticipation/api_base.yaml`](../configs/anticipation/api_base.yaml)),
**not** in `perception.yaml` — the local model registry stays untouched, and
the API driver refuses keys it does not know (pointing you at the local entry
points). A `_defaults` entry is deep-merged under every model. The **key** is
the output/cache folder name and the `vlm_model` stamped into every
prediction; `model` is the provider slug sent over the wire.

| Key | Platform | Slug | Key env var |
|---|---|---|---|
| `qwen3_vl_plus` | QwenCloud (DashScope intl, compatible mode) | `qwen3-vl-plus` | `DASHSCOPE_API_KEY` |
| `qwen37_plus` | QwenCloud (DashScope intl, compatible mode) | `qwen3.7-plus` (multimodal) | `DASHSCOPE_API_KEY` |
| `kimi_k26` | Kimi (Moonshot, `api.moonshot.ai/v1`) | `kimi-k2.6` | `MOONSHOT_API_KEY` |
| `minimax_m3` | OpenRouter | `minimax/minimax-m3` | `OPENROUTER_API_KEY` |
| `stepfun_step37_flash` | OpenRouter | `stepfun/step-3.7-flash` (alt: `stepfun-ai/step3`) | `OPENROUTER_API_KEY` |

Per-model knobs: `max_tokens` (`null` → inherit
`scripts.anticipation.max_new_tokens`), `temperature`, `top_p`,
`timeout_sec`, `max_retries`, `retry_base_delay_sec`,
`max_concurrent_requests`, `image_detail`, `jpeg_quality`, `extra_body`.
API keys come from the environment (`api_key_env`) — **never** from a config
file.

---

## 5. `api_` namespaces & the intermediate-cache flow

Everything the API path writes lands in **`api_`-prefixed** namespaces, fully
separated from local-model artifacts under the same output root. The driver
**enforces** the prefix (`api_driver._require_api_prefix`) — a label without
it refuses to run.

```
{output_dir}/api_detection/{zero_shot,agent}/{key}/{dataset}/{stem}.json      ← Part 1 predictions
{output_dir}/api_anticipation/{cascaded,agent}/{key}/{dataset}/{stem}.json     ← Part 2 predictions
{output_dir}/thinking/api_detection/{mode}/{key}/{dataset}/{stem}.json        ← ThinkingCache
{output_dir}/thinking/api_anticipation/agent/{key}/{dataset}/{stem}.json      ← forecast's own cache (agent)
{output_dir}/logs/api_{early_detection,anticipation}_{timestamp}.log
```

The **detection → anticipation handoff** is identical to the local path
([`ANTICIPATION.md` §4](ANTICIPATION.md#4-conditioning-on-the-detection-essence)),
just under `api_` namespaces:

1. `run_api_early_detection.py` opens the `api_detection/{mode}` ThinkingCache;
   the unchanged pipelines write their slots into it (zero-shot: `mishap`;
   agent: `scene`, `physics_rules`, `mishap`, `violated_rules`, `consequence`
   + the s1–s3 thought log) and the driver persists it per segment.
2. `run_api_anticipation.py` re-opens that same cache as the **primary**
   (detection) cache. In `cascaded` mode both scripts share the single
   `api_detection/zero_shot` namespace; in `agent` mode the primary is
   read-only and a **secondary** `api_anticipation/agent` cache receives the
   forecast's own reasoning (`rollout_spec`, `tool_evidence`, level slots +
   thoughts). The pipelines read the detection `essence()` from the cache and
   inject it into every model prompt.
3. `require_detection: true` (default) makes anticipation refuse any segment
   whose `api_detection` cache is missing — run Part 1 first.

**Perception-tool evidence** (agent mode) is read from the same PNR-truncated
context tool cache the local path uses (`paths.context_tool_cache_root` →
`VideoWorldOODContextCache`): s3 reflection and the forecast overview /
drill-down feed **precomputed on-disk tool summaries** to the API model.
Strictly read-only for API runs — no GPU tools execute.

Shared inputs (context clips, PNR annotations, timestamp spec, tool caches)
are identical to the local path, so API and local predictions are directly
comparable per task and align with the same ground truth.

---

## 6. What runs per mode (API calls per segment)

| Mode pairing | Early Detection | Textual Anticipation |
|---|---|---|
| detection `zero_shot` → anticipation `cascaded` | 1 call (+ frame-batch summary calls when the clip yields > `max_frames_per_query` frames) | 1 event + K interaction rollout + K scene-graph rollout calls |
| `agent` | s1 (2 calls) + s2 (1) + s3 reflection (1, text-only; only when uncertain) | 1 tool drill-down + per level: plan + observe (L1) / K rollout steps (L2, L3); + 1 strict-JSON retry per parse failure |

> The single-pass `zero_shot` anticipation baseline (`singlepass_pipeline.py`)
> is **not wired for the API path** — `run_api_anticipation.py --mode` accepts
> only `cascaded` and `agent`. On the API path, detection is run with
> `--mode zero_shot` and anticipation reads its cache in `--mode cascaded`.

**Cost levers** (each rollout call re-uploads all context frames):

- `timestamps.max_frames` / `max_horizon_sec` — bound K. Uncapped CaptainCook
  segments reach K ≈ 570 → **>1,100 image-laden calls per segment** across
  the two temporal phases.
- Tool-evidence size is controlled by **compression, not truncation**: the
  local char caps are raised to effectively unlimited in `api_base.yaml`
  (send everything); the evidence is compressed to compact text **once** into
  the persistent `VideoWorldOODContextCompressedCache`
  (`scripts/create_compressed_tool_cache.py`, one `<tool>.txt` per tool) and
  auto-loaded by the driver via `paths.compressed_tool_cache_root` — see
  [`API_CACHE_COMPRESSION.md`](API_CACHE_COMPRESSION.md). Provider prompt
  caching (images-first message ordering) bills the repeated per-segment
  prefix at a fraction of the input rate.
- `confidence.sampling: false` (default in `api_base.yaml`) — sampling
  multiplies cost by `k` per measured estimate.
- `refine.enabled: false` — the reflect loop multiplies per-level cost by up
  to `max_iters`.
- `frames.max_edge` / `jpeg_quality` / `image_detail` — payload size per call.
- `skip_existing: true` + parse-error refusal make runs resumable: broken
  segments are never written and retry on the next run.

---

## 7. Confidence & refinement over APIs

Grounded confidence
([`ANTICIPATION.md` §9](ANTICIPATION.md#9-grounded-confidence-estimation))
has two signals; only one survives the API boundary:

| Signal | Local (vLLM) | API |
|---|---|---|
| Logit-grounded (token logprobs / P(True) probe) | ✓ | ✗ — `query_with_logprobs` → `(text, None)`, `yes_no` → `None` |
| Distribution-grounded (k-sample agreement) | ✓ | ✓ (k× API cost) |

`api_base.yaml` therefore ships `confidence.logit: false` and
`refine.verify: false`. With both signals off, each sub-object's
`confidence` falls back to the model's verbalized self-report — enable
`confidence.sampling: true` (and optionally `refine.enabled`) when grounded
scores are worth the extra calls.

---

## 8. File map

```
anticipation/api_based/
├── __init__.py          package overview
├── api_config.py        APIModelSpec / APIModelRegistry (§4)
├── api_runner.py        APIVLMRunner (§3)
├── api_driver.py        API driver loop + api_ prefix enforcement +
│                        compressed-cache auto-load (§5)
└── cache_compressor.py  compression + persistent compressed-cache store

scripts/
├── run_api_early_detection.py       Part 1 via API → api_detection/…
├── run_api_anticipation.py          Part 2 via API → api_anticipation/…
└── create_compressed_tool_cache.py  VideoWorldOODContextCompressedCache builder

configs/anticipation/
├── api_base.yaml                registry + API-tuned knobs (parent: anticipation_base.yaml)
└── config_api_utd.yaml          example machine paths (parent: api_base.yaml)

REUSED, UNCHANGED (imported by the above):
├── anticipation/common/         zeroshot_pipeline · driver helpers · cache ·
│                                frames · prompts · timestamp_spec · tools_io
├── anticipation/detection/      staged s1–s3 pipeline
├── anticipation/forecast/       hierarchical L1–L3 pipeline + loop
└── anticipation/groundtruth/openrouter_client.py   HTTP transport
```

---

## 9. Relationship to the other docs

- **[`EARLY_DETECTION.md`](EARLY_DETECTION.md)** — what the detection stages
  do; all of §2–§5 there applies verbatim to API runs.
- **[`ANTICIPATION.md`](ANTICIPATION.md)** — schema, levels, timestamp spec,
  tool evidence, ground truth; §2–§9 apply verbatim to API runs.
- **[`RUN_API_ANTICIPATION.md`](RUN_API_ANTICIPATION.md)** — commands,
  prerequisites, flags and troubleshooting for this path.
- The ground-truth pipeline (`run_groundtruth.py`) is a **separate** API
  consumer with its own config (`groundtruth_*.yaml`); it is unrelated to
  `api_models` and unaffected by this package.
