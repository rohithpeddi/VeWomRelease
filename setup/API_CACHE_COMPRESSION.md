# API Cache Compression — How Cached Context Reaches the Model

How every type of cached intermediate result is **compressed and sent as
context** in the API-based pipelines. Companion to
[`API_ANTICIPATION.md`](API_ANTICIPATION.md) (architecture) and
[`RUN_API_ANTICIPATION.md`](RUN_API_ANTICIPATION.md) (commands).

> **Policy.** API runs **send everything, compressed** — no char-cap
> truncation. The local configs bound serialized tool evidence
> (`tool_evidence_max_chars: 4000`, `tool_data_max_chars: 6000`,
> `tool_detail_max_chars: 8000`) to protect small local VLMs; cloud models
> handle long context, so [`api_base.yaml`](../configs/anticipation/api_base.yaml)
> raises all three caps to 1,000,000 (never hit). Size control comes from
> **compression** instead:
> [`anticipation/api_based/cache_compressor.py`](../anticipation/api_based/cache_compressor.py),
> built **once** into the persistent `VideoWorldOODContextCompressedCache`
> by [`scripts/create_compressed_tool_cache.py`](../scripts/create_compressed_tool_cache.py)
> and loaded directly at run time (§2.2) — no compression during API runs.

---

## 1. The one transport rule

**No cache is ever attached as a file.** Every cached intermediate result is
serialized to text by the (unchanged) pipelines *before* the runner is
invoked, and lands inside the single text block of the API message:

```json
{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,…"}},   ← frames (images FIRST, §4)
    …,
    {"type": "text", "text": "<prompt = header(cache) + tool evidence + prev_step + task>"}
]}
```

So "sending the cache" always means: *render cache content → compact text →
substring of the prompt*. The rest of this doc says exactly what rendering
each cache type gets.

---

## 2. Compression by cache type

### 2.1 Detection ThinkingCache → anticipation prompts

Written by `run_api_early_detection.py` to
`thinking/api_detection/{mode}/…`; read by every anticipation query.

| Slot | Compression | Where it enters the prompt |
|---|---|---|
| `mishap`, `violated_rules`, `consequence` | **`essence()`** — the 5-field condensed view `{will_fail, mishap_type, anticipated_outcome, violated_rules, consequence}`; the full slot values and reasoning stay in the cache file, only the essence travels | cascaded: the `detection_context` block (bulleted lines); agent: every level's context header + the tool drill-down request |
| `scene` (agent detection only) | reduced to the **object inventory** (`_object_inventory` picks the objects list out of the full scene perception) | L2's `## OBJECT INVENTORY` header section |
| `physics_rules` | passed as-is (already a short list) | level context headers |
| detection `thoughts` (s1–s3 reasoning log) | **not sent** — provenance only, stays on disk | — |

This is deliberate lossy compression at the *selection* level: anticipation
conditions on the failure essence, never on detection's full reasoning
transcript.

### 2.2 Tool evidence (`tool_evidence` slot) — the big one

Raw perception-tool caches are huge (per-frame contacts, velocities,
relations). They are compressed in up to three stages:

```
raw tool JSONs (VideoWorldOODContextCache, MBs)
  │  tool_summaries.summarize_tools_for_frames — decision-point frames only
  ▼                                     (tool_frames_back=6); CORRECTED readers
per-tool summaries (≈ KBs)              for tracker / scene-graph / motion (§2.2a)
  │  cache_compressor.compress_tool_evidence   ← compact-text rendering,
  ▼                                     run ONCE by create_compressed_tool_cache.py
VideoWorldOODContextCompressedCache     (persistent: one <tool>.txt per tool
  │  api_driver sync (every run)         + evidence.json per segment)
  ▼
tool_evidence slot  →  json.dumps → "## TOOL EVIDENCE" prompt block
```

Per-tool text renderings (summaries via
[`tool_summaries.py`](../anticipation/api_based/tool_summaries.py), rendering
via `compress_tool_evidence`):

| Tool | Reads | Compressed form (example) |
|---|---|---|
| `contact_detector` | `data.frame_contacts` | `at PNR: hand↔cup, cup↔table \| new: hand↔cup \| lost: cup↔shelf` |
| `motion_estimator` | `data.object_motion` **joined with the tracker trajectory** so each velocity maps to its true frame pair | `cup v=120 accelerating; hand v=2.1 steady` — only movers with motion **inside the decision window**; objects that moved earlier are reported as `last seen frame N`, never credited with stale velocities |
| `spatial_relation` | `data.frame_relations` | `at PNR: cup↔table EC; person↔floor EC \| new: cup↔floor PO [RCC8: EC=touching, PO=overlapping, …]` (legend appended once; the raw pair→code form keeps its RCC-8 codes) |
| `object_detector` | `data.frame_detections` | `12 objects: cup, hand, table, …` (**full** inventory, deduped — no top-30 cap) |
| `object_tracker` | `data.tracks` (per-track visibility) | `4 objects: cup, hand, ball (occluded), …` — objects whose track is visible in the window, occluded ones marked |
| `scene_graph_builder` | `data.frame_graphs[frame].edges` | `at PNR: person holding cup; cup on table \| new: cup on table` — decision-point triplets + what changed across the window (all deduped, no top-15 cap) |
| `pose_estimator` | `data.poses` | `pose tracked in 6 target frames (110-115)` |
| anything else / failures | — | string notes pass through; unknown shapes fall back to minified JSON; a failing corrected reader falls back to the generic summarizer — **a tool is never dropped** |

> **Why `tool_summaries.py` exists.** The generic summarizers in the frozen
> `tools_io.py` mis-read three of the cache shapes actually written by
> `evaluation/run_tools.py`: they look for `frame_objects` where the tracker
> writes `data.tracks` (→ always "No detected objects"), for top-level
> `triplets`/`edges` where the scene-graph builder writes per-frame
> `frame_graphs` (→ always "No scene-graph triplets"), and they index motion
> velocities by absolute frame number although the series runs over an
> object's *visible track points* (→ stale/repeated velocities for
> late-appearing or occluded objects). The builder therefore summarizes
> through the corrected readers; the runtime fallback path and detection s3
> still call the frozen ones (§2.4) — one more reason to build this cache.

The compressed dict carries the `_distilled` idempotence mark, which is what
makes the no-code-change injection work: the unchanged
`_load_tool_evidence` finds the pre-written slot, `distill_evidence` returns
it as-is (marked), the uncapped `compact_evidence` never truncates it, and
`loop._augment_header` injects it into **every** level and rollout prompt as
the `## TOOL EVIDENCE` block (after the `## PERCEPTION TOOL GUIDE`).

Typical size: 4–10 KB distilled JSON → **1–3 KB** compact text, with *more*
information retained (the compressor removes the distiller's top-k caps).

#### The persistent compressed cache (`VideoWorldOODContextCompressedCache`)

Compression runs **once**, not per API call. The builder walks every
segment's tool cache and stores the compressed evidence on disk,
**one text file per tool**:

```
<compressed_root>/                       ← paths.compressed_tool_cache_root
└── <dataset>/
    └── <segment_dir_name>/              ← mirrors the tool-cache dir name
        ├── contact_detector.txt         "at PNR: hand↔cup, cup↔table | new: …"
        ├── motion_estimator.txt         "cup v=3.4 accelerating; hand v=2.1 steady; …"
        ├── spatial_relation.txt
        ├── object_detector.txt
        ├── object_tracker.txt
        ├── scene_graph_builder.txt
        ├── pose_estimator.txt
        ├── depth_estimator.txt
        └── evidence.json                combined dict + build meta
                                         (video_id, target_frames, source dir)
```

```bash
# Build once (model-independent; resumable — skips entries with a VALID evidence.json)
python scripts/create_compressed_tool_cache.py --config configs/anticipation/config_api_utd.yaml
# Inspect a segment's compressed text without writing (dry runs never skip entries)
python scripts/create_compressed_tool_cache.py --config … --datasets oops --max-segments 3 --print --dry-run
# Rebuild after tool-cache updates OR after the summarizers change
python scripts/create_compressed_tool_cache.py --config … --overwrite
```

**Build guarantees** (the builder is designed to be safely re-runnable):

- **Per-segment isolation** — a corrupt clip or tool JSON logs an error and
  moves on (`errors` counter); one bad segment can never abort the batch.
- **Atomic completeness** — the per-tool `.txt` files are written first;
  `evidence.json` is written last via a temp file + atomic rename. An
  interrupted build leaves no entry that counts as complete.
- **Valid, not just present** — "already built" means `evidence.json`
  *parses* and holds non-empty evidence; a corrupt file is rebuilt on the
  next run, never skipped forever.
- **Bad clips are rejected, not cached** — a clip that probes to 0 frames is
  skipped with a `bad_clip` warning and **no entry is written**, so it
  retries once the clip is fixed (caching it would target a nonexistent
  frame 0 and mask the problem as complete).
- **Fail-loud misconfiguration** — the builder errors out at startup when
  `context_tool_cache_root` doesn't exist, and exits non-zero when zero
  segments were found or a non-dry run produced nothing (wrong roots must
  not look like a successful run).
- **CLI semantics match the help text** — `--max-segments`/`--frames-back`
  reject `0`/negative values instead of silently meaning something else,
  and `--dry-run --print` inspects even already-built entries.

**Run-time use is automatic.** When `paths.compressed_tool_cache_root` is
set, the API driver **syncs** each agent-anticipation segment's
`tool_evidence` slot with this cache on every run — so rebuilding the cache
(`--overwrite`) refreshes later API runs instead of serving a stale slot.
`evidence.json` is the authoritative source (written last, atomically; a
corrupt or missing one means "entry absent" — the per-tool `.txt` files are
a human-readable mirror and are never assembled into evidence, so an
interrupted build can't serve a partial tool set). Directory lookup reuses
`tools_io.resolve_tool_dir`, so hashed segment-dir names resolve exactly
like the tool cache itself. Segments missing from the compressed cache (or
an unset root) fall back to the runtime path — evidence is distilled
(uncapped) but stays in JSON form rather than compact text.

> **Rebuild note.** Caches built before the corrected readers landed
> (`tool_summaries.py`) contain the false "No detected objects…" /
> "No scene-graph triplets…" evidence — rebuild once with `--overwrite`;
> the driver's per-run sync propagates the corrected evidence into existing
> ThinkingCaches automatically.

### 2.3 Drill-down detail (`tool_evidence_detail` slot)

The agent forecast's one-call drill-down loads the **complete** summaries of
up to 3 tools the model itself requested. Under the send-everything policy
this is now uncapped (`tool_detail_max_chars: 1000000`) and intentionally
**not** text-compressed — the model asked for the full data, so it gets the
raw per-frame JSON. Injected as the `## DETAILED TOOL EVIDENCE` block.

### 2.4 Detection s3 reflection evidence (`tool_data`)

Stage-3 reflection recomputes its evidence directly from the tool cache
(there is no slot to pre-populate without modifying the frozen
`detection/` code), so it uses the built-in distillation, now uncapped
(`tool_data_max_chars: 1000000`) — full distilled JSON in the
`$tool_data` prompt variable, plus the shared tool guide.

### 2.5 Rollout chaining and the remaining slots

| Cache content | Compression | Where it enters the prompt |
|---|---|---|
| `rollout_spec` (K, fps, timestamps) | numbers, no compression needed | rollout prompts (`$timestamp_sec`, `$frame_index`, `$total_frames`, `$fps`) |
| previous rollout step (`prev_step` / `prev_interaction` / `prev_graph`) | serialized as **minified JSON of the previous step only** (never the whole sequence); threaded in-memory step→step | the autoregressive rollout prompt |
| L2 result → L3 conditioning | **`compact_interaction_view`** — trajectory endpoints + deduped distinct tuples (the full K-frame list would ride on every L3 step) | cascaded phase-3 prompt / L3 header |
| L1 `event` slot | already one sentence + fields | L2/L3 headers, phase-2/3 prompts |
| `prior_video_context` | **VLM-generated text summaries** of earlier frame batches (only produced when a clip yields more frames than `max_frames_per_query`) — semantic compression by the model itself | prepended to the header/prompt |
| anticipation `thoughts` (plan/observe/reflect log) | **not sent** — provenance only | — |

### 2.6 Whole-cache text report

[`cache_compressor.compress_thinking_cache`](../anticipation/api_based/cache_compressor.py)
renders any ThinkingCache file as a compact text report (one minified line
per slot, one line per thought — nothing dropped). The building block if you
ever want to hand an *entire* cache to a model as plain-text context.

---

## 3. Where each prompt block sits (assembly order)

For an agent-mode rollout step, the final text block is assembled by the
unchanged pipelines in this order — static content first, per-step content
last (this ordering matters for §4):

```
<prior_video_context>                      cache slot (§2.5)          [static per segment]
<level context header>                     essence/scene/L1/L2 slots  [static per level]
## PERCEPTION TOOL GUIDE …                 shared prompt block        [static]
## TOOL EVIDENCE (…)                       compressed evidence (§2.2) [static per segment]
## DETAILED TOOL EVIDENCE (…)              drill-down detail (§2.3)   [static per segment]
<plan>                                     level plan                 [static per level]
<prev_step JSON + target timestamp + task> (§2.5)                     [changes every call]
```

---

## 4. Question: is there a better way to send tool context over the API?

Alternatives considered for delivering the cached context:

| Channel | Verdict |
|---|---|
| **Inline text in the message** (current) | ✅ The right channel. Only mechanism supported identically by DashScope, Moonshot and OpenRouter; zero indirection; the model sees evidence and task in one context. |
| Separate `system` message for the static context | Cosmetic — same tokens, same cost. Not portable here anyway: the pipelines pre-concatenate system+user text before the runner boundary. |
| File upload / retrieval APIs (Moonshot files, DashScope OSS) | ✗ Adds an upload round-trip and provider lock-in; the file content is read into the context window anyway (same tokens billed); not available through OpenRouter. Only worth it for documents ≫ context that need retrieval — our compressed evidence is a few KB. |
| Function-calling / tool-result messages | ✗ Semantically neat but no cost or quality benefit; requires restructuring single prompts into multi-turn transcripts; uneven provider support. |
| **Provider prompt caching of the repeated prefix** | ✅ **The real optimization** — not a different channel, but a different *billing* for the same channel. |

**Why prompt caching is the win here.** A segment's K rollout calls repeat
an identical prefix (frames + header + tool evidence + plan) and differ only
in the last few hundred characters (`prev_step`, timestamp). All three
platforms bill cached prefix tokens at a fraction of the normal input rate,
with **no request changes needed**:

| Platform | Mechanism | Effect |
|---|---|---|
| DashScope (Qwen) | implicit context cache — automatic prefix matching | cached portion billed as `cached_token` at ≈ 20 % of the input rate |
| Moonshot (Kimi) | automatic prompt caching | cache-hit input ≈ 6× cheaper than cache-miss (K2.6: $0.16 vs $0.95 /M) |
| OpenRouter (MiniMax, StepFun) | passthrough + sticky routing keeps requests on the same provider so its cache stays warm | provider-dependent discount on the cached prefix |

Two design choices in this repo exploit that:

1. **Images first** (`api_models._defaults.images_first: true`,
   [`api_runner.py`](../anticipation/api_based/api_runner.py) `_build_content`)
   — image blocks precede the text block in each message. The frames are the
   heaviest tokens and are identical across all K calls; text-first ordering
   would break the cache prefix at the first changed character *before* the
   images, images-first keeps them inside the cached prefix.
2. **Static-first prompt assembly** (§3) — already how the unchanged
   pipelines build prompts, so the changing `prev_step`/timestamp sits at
   the very end of the text.

Net: the "send everything, compressed" policy costs little — the fat, static
part of every rollout call is billed at the provider's cached rate after the
first step, and the compressed evidence keeps even the cache-miss cost low.

---

## 5. Config reference (`api_base.yaml`)

```yaml
scripts:
  anticipation:
    detection:
      tool_data_max_chars: 1000000       # s3 evidence: uncapped (§2.4)
    forecast:
      tool_evidence_max_chars: 1000000   # overview: uncapped (§2.2)
      tool_detail_max_chars: 1000000     # drill-down: uncapped (§2.3)
    api_models:
      _defaults:
        images_first: true               # cache-prefix-friendly ordering (§4)
    paths:                               # system config (config_api_utd.yaml)
      compressed_tool_cache_root: "/path/to/VideoWorldOODContextCompressedCache"
```

| Task | Command |
|---|---|
| Build the compressed cache (once) | `python scripts/create_compressed_tool_cache.py --config configs/anticipation/config_api_utd.yaml` |
| Inspect compressed text (no writes) | add `--print --dry-run --max-segments 3` |
| Rebuild after tool-cache updates / summarizer fixes | add `--overwrite` |
| Use at run time | automatic — the API driver **syncs** the slot from it on every run whenever `paths.compressed_tool_cache_root` is set |
| Test the summarizers + serialization contracts | `python anticipation/api_based/tests/test_compressed_cache.py` (torch-free; also runs under pytest) |

The test suite
([`test_compressed_cache.py`](../anticipation/api_based/tests/test_compressed_cache.py))
pins the contracts this doc describes: the corrected tracker / scene-graph /
motion readers against the real `run_tools.py` cache shapes, in-window
motion mapping, store round-trip through hashed directory names,
corrupt/partial entries never serving evidence, the driver's
refresh-on-rebuild policy, and the distill-idempotence injection contract.
