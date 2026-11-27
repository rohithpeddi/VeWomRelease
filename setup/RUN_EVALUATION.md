# Running Evaluation

Quick-reference for the evaluation pipeline entry points. For architecture details, tool descriptions, and skill definitions, see [EVALUATION.md](EVALUATION.md).

> **All commands require `--config`** to select your environment profile. Both `--video-dir` and `--cache-dir` are resolved from the config file automatically — `--video-dir` from `datasets.<dataset>.segments_root` (not `video_dir`) and `--cache-dir` from `cache_dir`.

---

## Configuration

```bash
--config configs/evaluation/evaluation_utd.yaml      # Workstation profile
--config configs/evaluation/evaluation_pragya.yaml   # Cluster profile
```

```yaml
model_dir: "/path/to/weights"
cache_dir: "/path/to/VideoWorldOODCache"

datasets:
  assembly:
    segments_root: "/path/to/VideoWorldOOD/segments/assembly"   # ← used by --dataset
  oops:
    segments_root: "/path/to/VideoWorldOOD/segments/oops"

orchestrator:
  model: "qwen36"          # "qwen36" | "qwen25_vl"
  enable_thinking: true
  max_new_tokens: 2048
  preset: "thinking"

pipeline:
  # seed: 42                     # video-order shuffle seed (default 42 — deterministic)
  vlm_discovery_num_frames: 8    # REQUIRED — step 1 chunk size
  video_caption_num_frames: 10   # REQUIRED — step 12 frame subsample

visualisation:
  enabled: true
  fps: 1
  output_subdir: "viz"
```

> Multi-GPU parallelism (`parallel.enabled`, `num_gpus`, per-step
> `step_overrides`) and the pipeline VLM (`vlm.active_model`) live in
> `configs/all_models/perception.yaml`, not in the evaluation config.

---

## Prerequisites

```bash
pip install -r setup/requirements_eval.txt
bash setup/download_perception_models.sh /path/to/model_dir
# VBench backbones only (steps 15-19), if the above already ran before they were added:
bash setup/download_vbench_models.sh /path/to/model_dir
```

---

## 1. Perception Pipeline (`run_tools.py`)

```bash
# All videos, all steps
python -m evaluation.run_tools \
    --dataset assembly \
    --config configs/evaluation/evaluation_utd.yaml

# Specific steps only
python -m evaluation.run_tools \
    --dataset assembly --steps 1,2,3 \
    --config configs/evaluation/evaluation_utd.yaml

# Override video dir
python -m evaluation.run_tools \
    --dataset assembly \
    --video-dir /custom/path/to/videos \
    --config configs/evaluation/evaluation_utd.yaml

# Limit to first N videos
python -m evaluation.run_tools \
    --dataset assembly --limit 5 \
    --config configs/evaluation/evaluation_utd.yaml

# Frame skipping (temporal subsampling)
# 0 = every frame, 1 = every 2nd frame, 2 = every 3rd frame, ...
# Default comes from pipeline.frame_skip in the config (currently 2);
# CLI overrides. EXEMPT steps that always run at full frame rate:
#   8 (CoTracker point tracking), 9 (MEMFOF optical flow), 13 (scene flow).
# Cache frame keys are NATIVE frame numbers — decimated steps only have
# keys at multiples of skip+1 (e.g. 0, 3, 6, ... at skip 2) — and every
# cache records its frame_interval in metadata. Use the SAME value for
# original and generated caches that will be scored against each other —
# run_scoring now checks this and reports alignment.frame_interval_match
# (warning + false in the report on a mismatch).
python -m evaluation.run_tools --dataset oops --frame-skip 2 --config configs/evaluation/evaluation_utd.yaml
python -m evaluation.run_tools --dataset oops --frame-skip 0 --config configs/evaluation/evaluation_utd.yaml   # force every frame

# Sharding (multi-process)
CUDA_VISIBLE_DEVICES=0 python -m evaluation.run_tools --dataset oops --shard 0/7 --config configs/evaluation/evaluation_utd.yaml
CUDA_VISIBLE_DEVICES=1 python -m evaluation.run_tools --dataset oops --shard 1/7 --config configs/evaluation/evaluation_utd.yaml
CUDA_VISIBLE_DEVICES=2 python -m evaluation.run_tools --dataset oops --shard 2/7 --config configs/evaluation/evaluation_utd.yaml
CUDA_VISIBLE_DEVICES=3 python -m evaluation.run_tools --dataset oops --shard 3/7 --config configs/evaluation/evaluation_utd.yaml
CUDA_VISIBLE_DEVICES=4 python -m evaluation.run_tools --dataset oops --shard 4/7 --config configs/evaluation/evaluation_utd.yaml
CUDA_VISIBLE_DEVICES=5 python -m evaluation.run_tools --dataset oops --shard 5/7 --config configs/evaluation/evaluation_utd.yaml
CUDA_VISIBLE_DEVICES=6 python -m evaluation.run_tools --dataset oops --shard 6/7 --config configs/evaluation/evaluation_utd.yaml

# Suffix tagging
python -m evaluation.run_tools --dataset assembly --suffix original --config configs/evaluation/evaluation_utd.yaml
python -m evaluation.run_tools --dataset assembly --suffix gen --iteration 3 --config configs/evaluation/evaluation_utd.yaml

# Disable visualisations
python -m evaluation.run_tools --dataset assembly --no-viz --config configs/evaluation/evaluation_utd.yaml

# Process specific videos only (filename stem or substring, multiple allowed)
python -m evaluation.run_tools --dataset oops \
    --video-id ood_oops_3670_seg0_5p050_7p294 \
    --config configs/evaluation/evaluation_utd.yaml

# Force re-run steps (delete their caches + viz first)
python -m evaluation.run_tools --dataset assembly --force-steps 2,6 \
    --config configs/evaluation/evaluation_utd.yaml

# Viz-only: render missing visualisations from existing caches (no GPU backends)
python -m evaluation.run_tools --dataset assembly --viz-only --steps 2,5,8 \
    --config configs/evaluation/evaluation_utd.yaml

# Smoke test — validate the pipeline on ONE video before the full sweep
python -m evaluation.run_tools --dataset oops --smoke-test --config configs/evaluation/evaluation_utd.yaml
```

> Videos are shuffled **deterministically** before sharding/limiting
> (`pipeline.seed`, default `42`), so `--shard N/M` splits are consistent
> across machines and re-runs.

### Smoke Test (`--smoke-test`)

Always validate on a single video before launching a full run — especially
when bringing up new model steps (e.g. **13 ZeroMSF scene flow**, **14 CLIP**).

`--smoke-test`:
- forces `--limit 1` (processes one video; honours a larger `--limit` if you set one),
- forces visualisations **ON** (overrides `--no-viz` and a disabled config),
- prints a per-step **PASS/FAIL** table at the end confirming each tool's
  cache JSON and at least one 1-FPS viz frame were produced.

```bash
# Validate the whole pipeline on one video
python -m evaluation.run_tools --dataset oops --smoke-test --config configs/evaluation/evaluation_utd.yaml

# Validate just the new extractors (scene flow + CLIP) — needs detection first
python -m evaluation.run_tools --dataset oops --smoke-test --steps 1,2,13,14 \
    --config configs/evaluation/evaluation_utd.yaml

# Pin a single GPU for the smoke test
CUDA_VISIBLE_DEVICES=0 python -m evaluation.run_tools \
    --dataset oops --smoke-test --config configs/evaluation/evaluation_utd.yaml
```

Example summary output:

```
══════════════════════════════════════════════════════════
  SMOKE-TEST SUMMARY  (1 video(s))
══════════════════════════════════════════════════════════
  STEP   TOOL                       CACHE    VIZ
  ----------------------------------------------------
  2      object_detector            PASS     PASS
  8      point_tracker              PASS     PASS
  9      optical_flow_estimator     PASS     PASS
  13     scene_flow_estimator       PASS     PASS
  14     clip_extractor             PASS     PASS
  ----------------------------------------------------
  RESULT: ALL PASS ✅
══════════════════════════════════════════════════════════
```

A `❌` / `0/1` row means that step's cache or viz was not produced — inspect
`<cache_dir>/<dataset>/<video_id>/pipeline.log` before the full sweep.

### Step Reference

| Step | Name | Model | Multi-GPU |
|------|------|-------|-----------|
| 1 | VLM Object Discovery | Qwen2.5-VL-7B (vLLM) | — |
| 2 | SAM3 Detect+Segment+Track | SAM3 ViT-L | — |
| 3 | DA3 Depth+Pose | DepthAnythingV3 | ✅ |
| 4 | BoxerNet 3D OBB Lifting | BoxerNet | — |
| 5 | VitPose Human Pose | VitPose-Plus-Huge | ✅ |
| 6 | Computed Tools (CPU) | — | — |
| 7 | Material Classification | Qwen2.5-VL-7B | — |
| 8 | CoTracker3 Point Tracking | CoTracker3 | ✅ |
| 9 | MEMFOF Optical Flow | MEMFOF | ✅ |
| 10 | VLM Scene Graph Relations | VLM | — |
| 11 | Frame Captioning | VLM | — |
| 12 | Video Captioning | VLM | — |
| 13 | ZeroMSF Scene Flow | ZeroMSF | ✅ |
| 14 | CLIP Feature Extraction | CLIP ViT-L/14 | ✅ |
| 15 | VBench Consistency | DINOv2-base + CLIP ViT-L/14 | — |
| 16 | VBench Quality | MUSIQ (pyiqa) + LAION-aesthetic | — |
| 17 | VBench Alignment | CLIP ViT-L/14 + ViCLIP | — |
| 18 | VBench Motion | *(CPU — reads caches)* | — |
| 19 | VBench Semantic + Aggregate | *(CPU — reads caches)* | — |
| 20 | Paired Pixel Metrics | LPIPS AlexNet (`pip install lpips`, optional) | — |
| 21 | V-JEPA 2 Embeddings | V-JEPA 2 ViT-L (`vjepa2-vitl`) | — |

### Pipeline Phases

The 21 steps run as **6 isolated phases**, each launched as its own child
subprocess so GPU memory + vLLM are fully freed between phases. Only phases with
work to do for the requested `--steps` are launched.

| Phase | Steps | What runs |
|-------|-------|-----------|
| **1** | `1` | VLM object discovery (own VLM session) |
| **2** | `2, 3, 4, 5, 6, 8, 9, 13, 14` | GPU-heavy perception + CPU computed tools; multi-GPU steps fan out |
| **3** | `7, 10, 11, 12` | VLM material / scene-graph / frame-caption / video-caption — **one shared VLM load** |
| **4** | `15, 16, 17, 18, 19` | VBench-style metrics, reading phase 1–2 caches |
| **5** | `20` | Paired pixel metrics (LPIPS/SSIM/tLP + boundary panel) vs the original videos — runs only on generated sets with `--original-videos-root` set; skipped otherwise |
| **6** | `21` | V-JEPA 2 windowed video embeddings (dynamics representation; scoring axis K + JEDi-style distribution metrics) — run on originals **and** generated sets |

> **VLM sessions:** Step 1 runs in its own session (phase 1); steps 7, 10, 11,
> and 12 share a single VLM load/unload in phase 3.
> Steps 13 (scene flow) and 14 (CLIP) run in **phase 2** alongside the other GPU steps.
> Steps 15–19 are the **VBench-style metrics** (proxy reproductions of the VBench
> dimensions) and run in **phase 4**, after the detection/flow/CLIP/caption caches
> exist. They emit per-dimension scores in `[0, 1]` and a merged `vbench.json`.
> The dimension→method mapping is documented in `evaluation/tools/vbench_*.py`
> and [EVALUATION.md § VBench-Style Metrics](EVALUATION.md#vbench-style-metrics-steps-1519).
>
> Run a single phase directly with `--phase N` (used internally by the
> orchestrator; e.g. `--phase 4` to run only the VBench metrics on existing caches).

### VBench metrics (steps 15–19)

```bash
# Run only the VBench metrics (assumes steps 1–14 already cached)
python -m evaluation.run_tools --dataset oops --steps 15,16,17,18,19 \
    --config configs/evaluation/evaluation_utd.yaml

# Score generated videos (suffix-aware) against their generation prompts
python -m evaluation.run_tools --video-dir /path/to/generated \
    --dataset oops --suffix gen --iteration 1 --steps 15,16,17,18,19 \
    --config configs/evaluation/evaluation_utd.yaml
```

Prompt-conditioned dimensions (scene, color, appearance/temporal style, overall,
object class, multiple objects, human action, spatial relationship) read the
generation prompt from the manifests under `output_dir` via
`VBenchPromptResolver`. **Failure handling:** a missing *backbone* fails loud
(e.g. step 17 raises at load if the ViCLIP loader/checkpoint are absent);
per-video problems — missing upstream cache, unresolvable prompt (original
videos have none), runtime error — log a warning and **skip that video**, and
step 19 only writes `vbench.json` when all five sub-caches have numeric
scores. Ensure steps 1–14 and the generation manifests are in place first.

### Anchor videos (v4 scoring)

The anchored scoring profile
([RUN_METRICS.md §6](RUN_METRICS.md#6-anchored-scoring-ladder-v4)) adds
two video sets per dataset and generation model — `ceiling` (the
original's future re-encoded at the generation fps/resolution) and
`floor_frozen` (last context frame held) — built by
`scripts/build_anchor_videos.py` into `<anchor_root>/<role>/<dataset>/`
with `.align.json` sidecars. They go through this pipeline **exactly like a
generated set**, with the same `--frame-skip`, `--suffix`/`--iteration` and
resolution as the cells they calibrate, into their own cache dirs:

```bash
# Phase 1 is skipped: the anchors contain the original's objects, so each
# original's vlm_discovery.json is copied into the matching anchor cache id
# (video_id = stem + md5(anchor path)[:8]) before phase 2 runs.
CUDA_VISIBLE_DEVICES=0 python -m evaluation.run_tools \
    --config configs/evaluation/evaluation_pragya.yaml \
    --video-dir <anchor_root>/ceiling/oops \
    --cache-dir <cache_dir>/anchors_ceiling/oops \
    --shard 0/8 --frame-skip 3 --suffix none --iteration 0 --phase 2

# then axes A/J/K (steps 20/21 need the originals + frames roots)
CUDA_VISIBLE_DEVICES=0 python -m evaluation.run_tools \
    --config configs/evaluation/evaluation_pragya.yaml \
    --video-dir <anchor_root>/ceiling/oops \
    --cache-dir <cache_dir>/anchors_ceiling/oops \
    --shard 0/8 --frame-skip 3 --suffix none --iteration 0 \
    --steps 15 16 18 20 21 \
    --original-videos-root <segments_root>/oops --segments-root <frames_root>/oops
```

> Do **not** pass `--dataset` here: `--cache-dir` already names the dataset
> level and `--dataset` would nest it a second time. Pass
> `--video-dir`/`--cache-dir` explicitly for every role × dataset, and run
> one process per GPU (SAM3 is compute-bound; packing several per GPU is
> slower).

Cost is dominated by SAM3 (step 3), which scales with the number of VLM
prompts × frames, so the ceiling role costs as much as an original of the
same length. Score the caches with `run_scoring --anchor-role <role>`
(never with `--anchors`), then compile with `scripts/build_anchors.py`.

### Re-extracting optical flow for schema 4.0

The 2026-09-06 scoring pass reads a per-frame-pair
`global_flow_time_series` from `optical_flow_estimator.json` (step 9). The
tool writes it now; caches produced earlier only have the whole-video
`global_flow_stats` and score `global_motion_ratio` as `missing`. To bring
an existing set up to date:

```bash
python -m evaluation.run_tools --config configs/evaluation/evaluation_pragya.yaml \
    --video-dir <videos> --cache-dir <cache> --force-steps 9 \
    --frame-skip 3 --suffix none --iteration 0
```

Step 9 always runs at full frame rate regardless of `--frame-skip`, and
`--force-steps` deletes the step's cache and viz first. Originals, every
generated cell and both anchor roles need it, or the metric stays gated.

### Idempotency

Each step checks for existing cache before processing (empty / corrupt /
zero-byte cache files count as *uncached* and re-run automatically).
Re-running skips already-cached videos. To reprocess, prefer `--force-steps`
(deletes the step's caches **and** viz folders for the selected videos):

```bash
python -m evaluation.run_tools --dataset assembly --force-steps 2 \
    --config configs/evaluation/evaluation_utd.yaml
# or manually:
rm -rf <cache_dir>/<dataset>/<video_id>/object_detector.json
```

---

## 2. Agentic Evaluation (`run_evaluation.py`)

> ⚠️ **Status:** `run_evaluation.py` imports `evaluation.benchmark_spec` at
> module level, but that module (and `LOGIC.xlsx`) has been removed from the
> repository — **every** `run_evaluation` invocation below (not just
> `--benchmark`) currently fails at import until the benchmark loader is
> restored. The commands are kept for reference.

```bash
# Single question
python -m evaluation.run_evaluation \
    --original video_original.mp4 \
    --generated video_generated.mp4 \
    --questions "Does object A still exist when occluded?" \
    --output results.json \
    --config configs/evaluation/evaluation_utd.yaml

# Multiple questions
python -m evaluation.run_evaluation \
    --original video_original.mp4 \
    --generated video_generated.mp4 \
    --questions "Is the ball inside the cup?" "Does the table support the book?" \
    --output results.json \
    --config configs/evaluation/evaluation_utd.yaml

# Questions from file
python -m evaluation.run_evaluation \
    --original video_original.mp4 \
    --generated video_generated.mp4 \
    --question-file questions.txt \
    --output results.json \
    --config configs/evaluation/evaluation_utd.yaml

# Benchmark mode (all LOGIC.xlsx questions)
python -m evaluation.run_evaluation \
    --original video_original.mp4 \
    --generated video_generated.mp4 \
    --benchmark \
    --output benchmark_results.json \
    --config configs/evaluation/evaluation_utd.yaml

# Skip tool precomputation (use existing cache)
python -m evaluation.run_evaluation \
    --original video_original.mp4 \
    --generated video_generated.mp4 \
    --benchmark --no-precompute \
    --output results.json \
    --config configs/evaluation/evaluation_utd.yaml

# Dry run
python -m evaluation.run_evaluation \
    --dry-run \
    --config configs/evaluation/evaluation_utd.yaml
```

---

## 3. Object-Centric Comparison (`run_compare.py`)

```bash
# Step 1: Cache original videos
python -m evaluation.run_tools \
    --dataset assembly --suffix original \
    --config configs/evaluation/evaluation_utd.yaml

# Step 2: Cache composite videos
python -m evaluation.run_tools \
    --video-dir /path/to/composite_videos \
    --dataset assembly --suffix gen --iteration 1 \
    --config configs/evaluation/evaluation_utd.yaml

# Step 3: Compare
python -m evaluation.run_compare \
    --original-cache /path/to/VideoWorldOODCache/assembly \
    --composite-cache /path/to/VideoWorldOODCache/assembly \
    --output comparison_report.json \
    --config configs/evaluation/evaluation_utd.yaml
```

### Severity Levels

| Level | Score | Meaning |
|-------|-------|---------|
| **CRITICAL** | < 0.5 | Object behaviour fundamentally different |
| **WARNING** | 0.5 – 0.75 | Noticeable divergence |
| **GOOD** | ≥ 0.75 | Behaviour closely matches |

---

## 4. Metric Coverage Checker (`run_coverage.py`)

Report-only audit of **what is cached for each model × dataset** and **what is
still missing**, with the exact `run_tools` commands to fill the gaps. It reads
the generation manifests under `output_dir` to map each generated video to its
`(model, dataset)`, locates its cache directory, and checks steps 1–19.

```bash
# Full coverage report (all steps, all models/datasets)
python -m evaluation.run_coverage --config configs/evaluation/evaluation_utd.yaml

# Only the VBench metrics (steps 15–19)
python -m evaluation.run_coverage --config configs/evaluation/evaluation_utd.yaml --steps 15,16,17,18,19

# Also write a machine-readable JSON report
python -m evaluation.run_coverage --config configs/evaluation/evaluation_utd.yaml --report-json coverage.json
```

It prints a per-`(model, dataset)` table of `cached/total` per step, totals, and
a **Suggested commands** block — copy-paste `run_tools` invocations (with the
detected `--suffix`/`--iteration` and the missing `--steps`) to run only what's
missing. It **never runs anything itself** (report-only); `run_tools` is
idempotent, so the suggested commands skip already-cached videos.

> Distinct from `evaluation.evaluation_progress` (per-dataset, per-tool counts
> for all steps 1–19, but no model dimension). `run_coverage` adds the
> **model** dimension (from the generation manifests) and emits the fill
> commands. `evaluation_progress` additionally validates cache files and
> supports `--cleanup` (delete empty/corrupt caches so they re-run) and
> `--detailed` (per-video breakdown).

---

## Closed-Source Evaluation

Closed-source evaluations (such as for `wan2.7` and `pixverse` models under `zero_shot`, `detection`, or `textual_anticipation` settings) use a dedicated configuration file that inherits from the base evaluation configuration but partitions both the evaluation cache and the video source directories to avoid mixing results.

### 1. Configuration
The closed-source configuration is located at:
`configs/closed/closed_evaluation_utd.yaml`

It introduces two parameters to partition the evaluation pipeline:
* `generation_model`: `"wan2.7"` or `"pixverse"`
* `generation_setting`: `"zero_shot"`, `"detection"`, or `"textual_anticipation"`

This automatically restructures the paths as follows (both partitioned as `{setting}/{model}`):
* **Evaluation Cache Directory**: Partitioned under `<cache_dir>/{generation_setting}/{generation_model}/{dataset}/` (e.g., `/path/to/VideoWorldOOD/ClosedVideoWorldOODCache/detection/wan2.7/oops/`)
* **Video Search Directory (`segments_root`)**: Partitioned under `<input_dir>/{generation_setting}/{generation_model}/{dataset}/` (e.g., `/path/to/VideoWorldOOD/ClosedVideoExtend/detection/wan2.7/OOPS/`)

### 2. Usage Examples

You can run evaluations using the default values (configured in the YAML), or override them directly from the command line:

#### A. Running with Default Parameters (wan2.7 + detection)
```bash
# Run all steps on the OOPS dataset with default config values
python -m evaluation.run_tools \
    --dataset oops \
    --config configs/closed/closed_evaluation_utd.yaml

# Check progress across the dataset
python -m evaluation.evaluation_progress \
    --config configs/closed/closed_evaluation_utd.yaml
```

#### B. Overriding Parameters via CLI (e.g., pixverse + textual_anticipation)
```bash
# Run all steps overriding the model and setting
python -m evaluation.run_tools \
    --dataset captaincook \
    --generation-model pixverse \
    --generation-setting textual_anticipation \
    --config configs/closed/closed_evaluation_utd.yaml

# Check progress with the same overrides
python -m evaluation.evaluation_progress \
    --generation-model pixverse \
    --generation-setting textual_anticipation \
    --config configs/closed/closed_evaluation_utd.yaml

# Check coverage with the same overrides
python -m evaluation.run_coverage \
    --generation-model pixverse \
    --generation-setting textual_anticipation \
    --config configs/closed/closed_evaluation_utd.yaml
```

---

## 5. Cache Synchronization (`sync_eval_cache_to_box.py`)

Sync evaluation tool caches to/from Box so results can be shared across
machines without re-running the perception pipeline.  See
[EVALUATION.md § Cache Synchronization](EVALUATION.md#cache-synchronization)
for architecture details.

Two transfer strategies are available:

| Flag | Description |
|------|-------------|
| `--files` (default) | Sync individual cache files |
| `--zipped` | Zip each video folder, sync the `.zip` archives, extract on download |

### Files Mode (`--files`)

```bash
# Upload individual files to Box
python scripts/sync_eval_cache_to_box.py \
    --config configs/evaluation/evaluation_utd.yaml --mode upload --files

# Download individual files from Box
python scripts/sync_eval_cache_to_box.py \
    --config configs/evaluation/evaluation_utd.yaml --mode download --files

# Sync both directions
python scripts/sync_eval_cache_to_box.py \
    --config configs/evaluation/evaluation_utd.yaml --mode sync --files

# Closed-source caches
python scripts/sync_eval_cache_to_box.py \
    --config configs/closed/closed_evaluation_utd.yaml --mode upload --files
```

### Zipped Mode (`--zipped`)

Compresses each video folder into a `.zip` before syncing.  On download,
archives are extracted into the cache directory, overwriting existing files.

```bash
# Upload: zip video folders → push zips to Box
python scripts/sync_eval_cache_to_box.py \
    --config configs/evaluation/evaluation_utd.yaml --mode upload --zipped

# Download: pull zips from Box → extract to cache
python scripts/sync_eval_cache_to_box.py \
    --config configs/evaluation/evaluation_utd.yaml --mode download --zipped

# Sync both directions (zipped)
python scripts/sync_eval_cache_to_box.py \
    --config configs/evaluation/evaluation_utd.yaml --mode sync --zipped

# Closed-source + zipped
python scripts/sync_eval_cache_to_box.py \
    --config configs/closed/closed_evaluation_utd.yaml --mode upload --zipped
```

### Common Options

```bash
# Include viz/ visualisation folders (excluded by default)
python scripts/sync_eval_cache_to_box.py \
    --config configs/evaluation/evaluation_utd.yaml --mode upload --zipped --include-viz

# Include depth_maps/ and scene_flow/ in the zips (both excluded by default in
# --zipped mode; large and regenerable)
python scripts/sync_eval_cache_to_box.py \
    --config configs/evaluation/evaluation_utd.yaml --mode upload --zipped \
    --include-depth-maps --include-scene-flow

# Upload every video cache dir, including incomplete ones (default upload only
# uploads videos in the completed-cache allowlists)
python scripts/sync_eval_cache_to_box.py \
    --config configs/evaluation/evaluation_utd.yaml --mode upload --zipped --all-videos

# Select which cache to sync (default VideoWorldOODCache; aliases tool/context).
# ContextCache resolves its root from the anticipation config (sibling of --config,
# or set explicitly with --anticipation-config).
python scripts/sync_eval_cache_to_box.py \
    --config configs/evaluation/evaluation_pragya.yaml --mode download --zipped \
    --cache-type VideoWorldOODContextCache \
    --anticipation-config configs/anticipation/config_pragya.yaml

# Sync only a specific dataset
python scripts/sync_eval_cache_to_box.py \
    --config configs/evaluation/evaluation_utd.yaml --mode upload --zipped --dataset oops

# Dataset filter with closed-source config (auto-prefixes gen_model/gen_setting)
python scripts/sync_eval_cache_to_box.py \
    --config configs/closed/closed_evaluation_utd.yaml --mode download --zipped --dataset oops

# Dry-run (plan only, no writes)
python scripts/sync_eval_cache_to_box.py \
    --config configs/evaluation/evaluation_utd.yaml --mode upload --dry-run

# Override Box folder ID
python scripts/sync_eval_cache_to_box.py \
    --config configs/evaluation/evaluation_utd.yaml --mode upload \
    --box-folder-id 123456789

# Override local cache directory
python scripts/sync_eval_cache_to_box.py \
    --config configs/evaluation/evaluation_utd.yaml --mode download \
    --local /custom/path/to/cache

# Filter by extension (--files mode only)
python scripts/sync_eval_cache_to_box.py \
    --config configs/evaluation/evaluation_utd.yaml --mode sync --files \
    --include-ext json

# Adjust parallelism (default: 10 workers)
python scripts/sync_eval_cache_to_box.py \
    --config configs/evaluation/evaluation_utd.yaml --mode upload \
    --workers 4
```

> The config may also be passed as a positional argument
> (`python scripts/sync_eval_cache_to_box.py configs/evaluation/evaluation_utd.yaml --mode upload`).
> `--exclude-ext` is available alongside `--include-ext` (both `--files` only).

---

## 6. Other Cache Utilities

```bash
# Merge cache shards from other machines (rsync over SSH; skips local host)
python scripts/compile_cache_shards.py --hosts node1,node2,node3 --dry-run
python scripts/compile_cache_shards.py --hosts node1,node2,node3

# Migrate pre-partition closed-source caches into
# <cache_dir>/<generation_setting>/<generation_model>/<dataset>/ (re-hashes paths)
python scripts/migrate_closed_eval_cache.py \
    --config configs/closed/closed_evaluation_utd.yaml --dry-run
python scripts/migrate_closed_eval_cache.py \
    --config configs/closed/closed_evaluation_utd.yaml --mode move

# Build the context (PNR-truncated) tool cache for Early Detection / Anticipation
# (requires VideoContext clips from scripts/generate_video_context.py)
python scripts/create_context_tool_cache.py \
    --config configs/anticipation/config_pragya.yaml --datasets oops,captaincook
```

See [EVALUATION.md § Related Cache Utilities](EVALUATION.md#related-cache-utilities)
for what each script does.

---

## Troubleshooting

```bash
# "No cached results found for tool X"
python -m evaluation.run_tools --video-dir /path/to/videos --config configs/evaluation/evaluation_utd.yaml
# Or run specific missing steps:
python -m evaluation.run_tools --video-dir /path/to/videos --steps 1,2,3 --config configs/evaluation/evaluation_utd.yaml

# GPU out-of-memory
# - Close other GPU processes
# - Reduce vllm_kwargs.gpu_memory_utilization for the active VLM in
#   configs/all_models/perception.yaml (config default: 0.85)
# - Reduce parallel.num_gpus / disable steps in perception.yaml step_overrides
# - Process fewer videos at a time

# Reprocessing a specific video
rm -rf <cache_dir>/<dataset>/<video_id>/
python -m evaluation.run_tools --dataset <dataset> --video-id <stem> --config configs/evaluation/evaluation_utd.yaml
```
