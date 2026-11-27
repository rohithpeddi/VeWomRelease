# Textual Anticipation — Sync & Scoring

End-to-end flow for scoring the textual anticipation tasks (event / interaction
/ scene_graph) of the **zero_shot**, **cascaded**, **agent** and **Re\***
pipelines against Box ground truth. Predictions are produced by
`run_anticipation.py`; ground truth by `run_groundtruth.py` (uploaded to Box).

> **Scorer contract version — `SCORER_VERSION = "2.2"`.** Bumped on any change
> that alters numbers, and stamped into every per-pair score file **and** the
> run manifest. Do not compare tables produced under different versions.
> `2.1` introduced safe-by-default gating, the `edge_deltas` channel in the
> scene-graph headline, and the max-cardinality no-scipy fallback; `2.2` made
> DTW exclude a fully-absent sparse channel (no phantom `delta = 1.0`) and made
> aggregation group by horizon so multi-horizon runs cannot exceed 1.0.

## Method naming (the anticipation settings)

| Key (folders/CLI) | Paper name | What it is |
|---|---|---|
| `zero_shot` | **Zero-Shot** *(single-pass)* | One prompt, one generation (windowed continuation for long rollouts); no detection input, no stage chaining. `singlepass_pipeline.py`. |
| `cascaded` | **Cascaded** | Detection-conditioned three-phase prompt chain (event → interaction → scene-graph). The *historical* `zero_shot` — renamed; migrate old trees with `scripts/migrate_zeroshot_to_cascaded.py` **before** running the new zero_shot mode. |
| `agent` | **Agentic** | Hierarchical plan→observe per level + tool evidence. The reflect loop runs **only** when `refine.enabled: true` (it is `false` by default — the 2026-07 agent results are plan→observe only). |
| `re_agent` | **Reflective Agentic** | Same pipeline as `agent` with the reflect loop **forced on** (verify → critique → re-estimate, up to `refine.max_iters`). Own output tree + thinking cache; *reads* the same `detection/agent` cache, so no detection re-run. Costs ~1.3–4× agent — the loop is inside the per-step rollout loop. |
| `ReZeroShot` / `ReCascaded` / `ReAgent` | **Re\*** reruns | The post-validation-overhaul rerun trees written by `--mode re_zero_shot` / `re_cascaded` / `re_agent` (see [ANTICIPATION.md §3](ANTICIPATION.md#3-modes)). Identical runners, fresh output trees, so fixed-pipeline results sit beside the legacy columns. Detection is never re-run. |

Results are produced for **every prediction tree present** ×
`{qwen3vl, gemini31pro}` GT × `{direct, dtw}` comparison — a method only appears
once its prediction tree exists. The pipeline script emits a per-method table
for each of `zero_shot · cascaded · agent · re_agent · ReZeroShot · ReCascaded ·
ReAgent` that is actually present in a summary.

## Folder layout

```
<base>/TextualAnticipations/   # BASE_SUBDIR (plural) when derived from output_dir; GT/_embeddings/Scores can also live under a separate root (see below)
    Predictions/{setting}/{model}/{dataset}/{video_id}.json        # setting = zero_shot | cascaded | agent | Re*
    GroundTruth/{gt_source}/{dataset}/{video_id}.json              # gt_source = qwen3vl | gemini31pro
    _embeddings/pred/{setting}__{model}.npz                        # per-slice embedding shards
    _embeddings/gt/{gt_source}.npz
    _embeddings/manifest.json                                      # records the real st_model
    Scores/{eval_setting}/{gt_source}/{setting}/{model}/{dataset}/{video_id}.json   # per-prediction
    Scores/{eval_setting}/{gt_source}/summary.csv + summary.json   # all methods together
    Scores/{eval_setting}/{gt_source}/summary_{method}.csv         # per-method tables
    Scores/run_manifest.json                                       # scorer version + flags + cache fingerprint
```

When predictions and ground truth live under separate roots:
- Predictions: `/path/to/OUTPUTS/VideoWorldOODAnticipation/TextualAnticipations/Predictions`
  (symlinks to `<output_dir>/anticipation/{zero_shot,cascaded,agent,Re*}/…`)
- GroundTruth / _embeddings / Scores: `/path/to/DATASETS/VideoWorldOOD/TextualAnticipation/…`

## Components

| File | Role |
|---|---|
| `scripts/sync_textual_groundtruth_from_box.py` | Box → machine GT sync |
| `scripts/sync_textual_predictions_to_box.py` | machine → Box prediction sync |
| `scripts/setup_textual_anticipation_dir.py` | Arrange GT + predictions under one dir (symlinks) |
| `scripts/download_embedding_model.py` | Download the embedding model into `WEIGHTS/<key>` |
| `scripts/build_embedding_cache.py` | **Embed once (GPU)** → per-slice `.npz` shards + `manifest.json` |
| `anticipation/evaluation/textual_scoring.py` | Scoring logic (direct + DTW, cached backend) |
| `anticipation/evaluation/dtw.py` | Dynamic Time Warping alignment + path scoring |
| `anticipation/evaluation/tests/test_textual_scoring.py` | Regression tests for the scoring contract |
| `scripts/evaluate_textual_anticipation.py` | Driver: match pred↔GT, score all combos, aggregate |
| `scripts/migrate_zeroshot_to_cascaded.py` | One-time rename of old `zero_shot` on-disk artifacts → `cascaded` (run once before the new `zero_shot`) |
| `scripts/rename_gemini_seg0.py` | Normalize gemini31pro GT filenames to `{video_id}_seg{N}` (insert missing `_seg0`) |
| `scripts/box_sync_common.py` | Shared config resolver for the Box-sync scripts (`box_sync.<purpose>` + credentials) |
| `scripts/sync_textual_anticipation_to_box.py` | Config-driven whole GT-tree sync with Box (upload / download / sync) |
| `scripts/run_textual_scoring_pipeline.sh` | One-shot: build cache → score → split into per-method tables |

---

## Metric design

### The two eval settings

Both are computed by default.

**`direct`** — frames align **by index**, because prediction and GT share the
frozen timestamp spec. Per-timestamp set matching, macro-averaged over the
rollout:

| Task | Metric |
|---|---|
| event | sentence-embedding cosine similarity |
| interaction | slot-wise weighted tuple similarity (exact → 1.0, else slot-text embedding), tuples matched by **Hungarian assignment**; a pair ≥ `--threshold` is a TP → precision / recall / F1 |
| scene_graph | the same soft-set F1 over **node labels**, **(subject, predicate, object) triplets**, and **`edge_deltas`** |
| coverage | `min(n_pred, n_gt) / n_gt` — how much of the GT rollout the prediction spans |

**`dtw`** — frames align by optimal **Dynamic Time Warping** (banded), so a
prediction generated at a different tempo than the GT (e.g. 3 predicted frames
vs 30 GT frames) matches one-to-many. Reports `dtw_similarity` (path mean,
headline), `aligned_f1` (thresholded along the path), and `warp_amount`
(deviation from the diagonal). The **event** task is identical in both settings.

An empty prediction rollout against a non-empty GT scores a hard **0**, never a
skip — a skipped segment would silently vanish from the aggregates.

### What changed in v2.x (and why the numbers moved)

These are the scoring-correctness fixes; each closes a way an unfaithful
prediction used to score well.

| # | Fix | Effect |
|---|---|---|
| **1** | **Scene-graph endpoints are resolved `id → label`** before comparison (`node_id_map`) — edges and deltas reference local ids (`o1`, `o2`, …) | scene-graph scoring is semantic, not an ID-string coincidence. A dangling id is left as-is so it cannot spuriously match a real label |
| **2** | DTW cells use a **cardinality-aware soft-F1** (`2·Σ matched sim / (n_pred + n_gt)`) instead of a matched-mean | 1 correct + 20 hallucinated items no longer scores 1.0; still continuous, so the warp keeps a smooth gradient |
| **3** | **`edge_deltas` are scored** as their own channel (direct + DTW), and enter the scene-graph headline alongside node and triplet F1 | the anticipated *transitions* — the actual forecasting signal — are finally measured |
| **4** | Embedding-cache misses are **counted**, and fatal under `--strict-cache` (default **on**) | a partly-built cache can no longer silently degrade half the comparisons to lexical similarity |
| **5** | Every summary column carries a `{col}_n` valid count | a mean over 3 of 200 segments is visibly a mean over 3 |
| **6** | `--penalize-missing` (default **on**) divides by the **GT universe** per group, so missing predictions and `None` metrics count as 0; `expected_groups` forces zero-output groups to appear; horizons aggregate as **separate groups** | a model whose predictions mostly errored can no longer post a high mean, nor vanish from the table |
| **7** | DTW excludes **jointly-empty** aligned pairs from the similarity/F1, and the F1 denominators count only non-empty frames. v2.2 additionally returns `None` for a channel absent on **both** sides | empty↔empty alignments can no longer pad the headline, and a delta-free segment no longer reports a phantom `delta = 1.0` |
| **8** | **Per-field gate** (`--gate`, default `0.5`): every slot the **GT specifies** — verb, primary_object, and any non-empty outcome slot (tool_object, destination, state_change, final_state) — must reach the gate, or the tuple similarity collapses to 0. Triplet subject/predicate/object are gated the same way | a correct verb + object can no longer carry wrong outcome fields over the threshold |
| **9** | Assignment maximizes **matched cardinality** (valid pairs ≥ threshold) with total similarity only as a tie-breaker — via a weighted Hungarian solve with scipy, or a true maximum-cardinality Kuhn matching without it | the matcher never strands two threshold-passing pairs to grab one very-high pair |
| **10** | Frames are scored over the **full frame universe** `max(n_pred, n_gt)` | a missing predicted frame is an empty set (0 recall), an extra one is empty-GT (0 precision) — under/over-coverage lands in the headline F1. Jointly-empty frames are skipped as uninformative |

Note on the delta channel's aggregation: `edge_deltas` are **sparse** (a frame
may legitimately have no transition), so delta columns are averaged over the
segments that *have* deltas and are **never** universe-penalized — otherwise a
delta-free dataset would read as 0.

### Summary columns

| Setting | Columns (plus `{col}_n` counts) |
|---|---|
| `direct` | `event_similarity` · `interaction_f1` / `_precision` / `_recall` / `_matched_sim` / `_coverage` · `scenegraph_node_f1` · `scenegraph_triplet_f1` · `scenegraph_delta_f1` · `scenegraph_coverage` · `overall` |
| `dtw` | `event_similarity` · `interaction_dtw_sim` / `_aligned_f1` / `_warp` · `scenegraph_{node,triplet,delta}_dtw_sim` / `_aligned_f1` · `overall` |
| both | `method` · `model` · `dataset` · **`horizon`** · `n_segments` · `n_universe` · `completion` |

`completion = n_segments / n_universe` — read it next to every score; a high
mean over a low completion is a coverage failure, not a capability result.

---

## Embedding cache (embed once, score N×)

`build_embedding_cache.py` embeds every unique string across all predictions +
both GTs a single time on the GPU, deduped globally, then writes **per-slice
shards** (`pred/{setting}__{model}.npz`, `gt/{gt_source}.npz`) plus a
`manifest.json` recording the model actually used. The score passes
(`{direct,dtw}` × `{qwen3vl,gemini31pro}`) then run **CPU-only** by loading the
shards (`--embedding-cache`), so re-scoring never re-embeds.

Scene-graph **edge and delta endpoints are resolved to labels before being
gathered**, so the cache holds the strings actually compared — not the raw `o1`
ids.

Embedding model default: **`Qwen/Qwen3-Embedding-4B`** (Apache-2.0, not gated;
`WEIGHTS/qwen3-embedding-4b`). Swap via `download_embedding_model.py --repo-id`.
The run manifest records the real model **from the cache's own manifest** (not
the `--st-model` default, which would misreport it) plus a cache fingerprint
hash, so a table can always be traced back to the embeddings that produced it.

---

## Run order

One-time setup: install `sentence-transformers` into
the metrics env, sync GT from Box, download the embedding model, arrange dirs —
see `download_embedding_model.py` / `sync_textual_groundtruth_from_box.py`.

Then the whole scoring pipeline is one script (GPU compute node — build needs a
GPU, scoring is CPU):

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_textual_scoring_pipeline.sh
```

| Flag | Effect |
|---|---|
| `--skip-build` | reuse the existing cache (no GPU; re-aggregate only) |
| `--no-clean` | keep existing Scores (default wipes them first) |
| `--gpu N` | GPU index for the build |

The script runs `build_embedding_cache.py` → `evaluate_textual_anticipation.py
--eval-setting both --clean` → splits each combo summary by method. **The
official safeguards are on by default** via
`EVAL_FLAGS="--gate 0.5 --penalize-missing --strict-cache"` — export
`EVAL_FLAGS` to override for exploratory runs. Paths (`REPO`, `ENV`, `MODEL`,
`PRED`, `GT`, `EMB`, `SCORES`) can be overridden by exporting them.

Manual equivalent:

```bash
$ENV scripts/build_embedding_cache.py --pred-root $PRED --gt-root $GT --out $EMB \
     --st-model $MODEL --device cuda:0                     # GPU, once
```

```bash
$ENV scripts/evaluate_textual_anticipation.py --pred-root $PRED --gt-root $GT \
     --out-root $SCORES --embedding-cache $EMB --eval-setting both --clean \
     --gate 0.5 --penalize-missing --strict-cache          # CPU
```

### Scoring CLI

| Flag | Default | Effect |
|---|---|---|
| `--pred-root` / `--gt-root` / `--out-root` | from `--config`'s `output_dir` | roots |
| `--embedding-cache` | — | load `.npz` shards → CPU-only `cached` backend |
| `--eval-setting` | `both` | `direct` \| `dtw` \| `both` |
| `--gt-source` | all discovered | `qwen3vl` \| `gemini31pro` |
| `--methods` / `--models` / `--datasets` | all | comma-separated filters |
| `--tasks` | all three | `event,interaction,scene_graph` |
| `--threshold` | `0.5` | TP similarity threshold |
| **`--gate`** | **`0.5`** | per-field gate (§ fix 8); `0` disables |
| **`--penalize-missing`** | **on** | universe denominator; `--no-penalize-missing` divides by \|produced\| |
| **`--strict-cache`** | **on** | a cache miss is fatal; `--no-strict-cache` allows the lexical fallback |
| `--backend` / `--st-model` / `--device` | `auto` | used only without `--embedding-cache` |
| `--clean` / `--skip-existing` / `--limit` | — | rerun controls |

Every run writes `Scores/run_manifest.json` with the scorer version, the flags,
the true embedding model, the cache hash and the cache-miss count — the record
that makes a table reproducible.

---

## Reading a result table

1. **Check `completion` and `n_segments` first.** Under `--penalize-missing`,
   a low completion already drags the means down; without it, a high score over
   few segments is meaningless.
2. **Check `{col}_n`.** A `scenegraph_delta_f1` over 4 segments is a hint, not a
   number.
3. **Compare `direct` against `dtw`.** A big DTW gain means the content is right
   but the tempo is wrong; no gain means the content itself diverges.
4. **Never mix scorer versions or embedding caches.** Both are stamped — in each
   per-pair file (`scorer_version`, `gate`, `threshold`, `similarity_backend`)
   and in the run manifest.

## See also

- [ANTICIPATION.md](ANTICIPATION.md) — the pipelines that produce the
  predictions, and the ground-truth generator
- [ANTICIPATION_DIAGRAMS.md §11](ANTICIPATION_DIAGRAMS.md#11-output-refusal-and-scoring)
  — where scoring sits in the output layout
- [RUN_ANTICIPATION.md](RUN_ANTICIPATION.md) — commands
