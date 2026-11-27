# Evaluation Framework — Architecture

The evaluation framework verifies whether AI-generated videos preserve the physical laws and spatial relationships present in their source videos. It operates through a two-stage pipeline:

1. **Perception Tools** extract structured facts from video frames (object detection, depth, tracking, etc.)
2. **Physics Skills** apply deterministic logic to those facts to produce verdicts (`consistent` / `violated` / `indeterminate`)

An **Orchestrator** powered by a configurable LLM (Qwen 3.6 by default — see `orchestrator.model` in the evaluation config; `qwen25_vl` is the alternative) maps natural-language questions to the appropriate tools and skills, then compares verdicts between the original and generated video.

> **Running:** For CLI commands and copy-paste workflows, see [RUN_EVALUATION.md](RUN_EVALUATION.md).
> **Comparative & Agentic Scoring:** For multi-axis paired scoring (v1–v4 anchored profiles), see [METRICS.md](METRICS.md) and [RUN_METRICS.md](RUN_METRICS.md). For the Planner/Verifier/Controller agentic evaluator (`evaluation.run_agentic_scoring`), see [AGENTIC_EVALUATION.md](AGENTIC_EVALUATION.md); for the Anomaly/Interaction/Event explanation-based evaluator (`evaluation.run_agentic_pro`), see [AGENTIC_EVALUATION_PRO.md](AGENTIC_EVALUATION_PRO.md).

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Pipeline Phases](#pipeline-phases)
- [Perception Tools](#perception-tools)
- [Physics Skills](#physics-skills)
- [Task–Skill Mapping](#taskskill-mapping)
- [Object-Centric Comparison](#object-centric-comparison)
- [Cache Structure](#cache-structure)
- [Output Format](#output-format)

---

## Architecture Overview

```
Video Files
    │
    ▼
┌──────────────────────────────────────────────────────┐
│  Stage 1: Perception Pipeline  (run_tools.py)        │
│  Runs as 6 isolated phases — each phase is a child   │
│  subprocess, so GPU memory + vLLM are fully freed    │
│  between phases.                                     │
│                                                      │
│  ─── Phase 1: VLM Object Discovery ───               │
│  Step 1:  VLM Discovery (own VLM session)           │
│                                                      │
│  ─── Phase 2: GPU-heavy + computed (multi-GPU) ───   │
│  Step 2:  SAM3 Detect + Segment + Track             │
│  Step 3:  DA3 Metric Depth + Camera Pose (multi-GPU)│
│  Step 4:  BoxerNet 3D OBB Lifting                   │
│  Step 5:  VitPose Human Pose Estimation  (multi-GPU)│
│  Step 6:  Spatial, Contact, Motion, Scene Graph (CPU)│
│  Step 8:  CoTracker3 Point Tracking      (multi-GPU)│
│  Step 9:  MEMFOF Optical Flow            (multi-GPU)│
│  Step 13: ZeroMSF Scene Flow             (multi-GPU)│
│  Step 14: CLIP Feature Extraction        (multi-GPU)│
│  Step 22: Instance Appearance Statistics (CPU)       │
│                                                      │
│  ─── Phase 3: VLM session (one shared load) ───      │
│  Step 7:  VLM Material Classification               │
│  Step 10: VLM Scene Graph Relations                 │
│  Step 11: Frame Captioning                          │
│  Step 12: Video Captioning                          │
│                                                      │
│  ─── Phase 4: VBench-style metrics (read caches) ─── │
│  Steps 15-19: consistency / quality / alignment /   │
│               motion / semantic + aggregate         │
│                                                      │
│  ─── Phase 5: Paired pixel metrics ───               │
│  Step 20:  LPIPS / SSIM / tLP + boundary panel      │
│            (generated sets only)                    │
│                                                      │
│  ─── Phase 6: V-JEPA 2 video embeddings ───          │
│  Step 21:  Windowed V-JEPA 2 ViT-L features          │
│                                                      │
│  Output → <cache_dir>/<dataset>/<video_id>/*.json    │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│  Stage 2: Skill Evaluation  (run_evaluation.py)      │
│                                                      │
│  Qwen 3.6 → classify question → select skill        │
│  Load cached tool facts → run skill logic            │
│  Compare verdicts (original vs generated)            │
│                                                      │
│  Output → results.json                               │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│  Stage 3: Object-Centric Comparison (run_compare.py) │
│                                                      │
│  Load original + composite caches                    │
│  Match objects by label across video pairs            │
│  Compute per-object track/flow similarity scores     │
│  Flag divergences: CRITICAL / WARNING / GOOD         │
│                                                      │
│  Output → comparison_report.json                     │
└──────────────────────────────────────────────────────┘
```

---

## Pipeline Phases

`run_tools.py` does **not** run all 22 steps in one process. An orchestrator
groups the steps into **6 phases** and runs each phase as an **isolated child
subprocess** (`--phase N`). When a phase finishes, its subprocess exits, which
guarantees every GPU allocation and vLLM `EngineCore` worker is torn down before
the next phase starts. Only phases that actually have work to do for the
requested `--steps` are launched.

| Phase | Steps | Theme | GPU model loads |
|-------|-------|-------|-----------------|
| **1** | `1` | VLM object discovery | One VLM load (its own session) |
| **2** | `2, 3, 4, 5, 6, 8, 9, 13, 14, 22` | GPU-heavy perception + CPU computed tools + instance appearance | Each model loaded/unloaded in turn; multi-GPU steps fan out across devices |
| **3** | `7, 10, 11, 12` | VLM-dependent enrichment | **One shared VLM load** for all four steps |
| **4** | `15, 16, 17, 18, 19` | VBench-style metrics | DINOv2 / CLIP / MUSIQ / ViCLIP, reading phase 1–2 caches |
| **5** | `20` | Paired pixel metrics (LPIPS/SSIM/tLP + boundary panel) — **generated sets only**, needs `--original-videos-root`; skipped otherwise | LPIPS AlexNet (optional; metrics degrade to SSIM/change proxies without it) |
| **6** | `21` | V-JEPA 2 windowed video embeddings (dynamics representation for axis K + JEDi-style distribution metrics) — originals **and** generated sets | V-JEPA 2 ViT-L (`vjepa2-vitl`) |

**VLM session sharing.** The VLM steps are `{1, 7, 10, 11, 12}`. Phase 1 runs
step 1 in its own VLM session. Phase 3 loads the VLM **once** and reuses it
across steps 7, 10, 11, and 12 before unloading — so the 7B model is paid for
twice total (phase 1 and phase 3), not five times.

**Step → phase mapping (`PHASE_STEPS`):**

```python
PHASE_STEPS = {
    1: [1],                                  # VLM discovery
    2: [2, 3, 4, 5, 6, 8, 9, 13, 14, 22],    # GPU-heavy + computed + instance appearance
    3: [7, 10, 11, 12],                      # VLM session (shared load)
    4: [15, 16, 17, 18, 19],                 # VBench metrics
    5: [20],                                 # paired pixel metrics (generated sets)
    6: [21],                                 # V-JEPA 2 video embeddings
}
VLM_SESSION_STEPS = {1, 7, 10, 11, 12}
```

> Within phase 2, steps 3/5/8/9/13/14 use the multi-GPU `GPUDispatcher` when
> `parallel.enabled` is set; the others run sequentially on `cuda:0`. Phase 4
> reads existing caches and loads only the VBench backbones it needs.

### Per-item watchdog

`GPUDispatcher` wraps **each work item** in a best-effort `SIGALRM` timeout
(`_per_item_timeout`, default **600 s**, override with
`RUN_TOOLS_ITEM_TIMEOUT_S`; `0` disables). A hung decoder or model call cannot
be caught by `except` — without the alarm one malformed video pins a GPU
forever and stalls the whole shard. On timeout the item is logged and skipped
(`results[key] = None`) and the worker moves on. The guard is a no-op where
`SIGALRM` is unavailable (Windows) or when not running on the main thread.

### Video decoding

All frame loading goes through
[`evaluation/tools/video_loading.py`](../evaluation/tools/video_loading.py)
(`load_video_frames`), used by the SAM3 backend and mirrored by
`parallel_workers._load_video_frames` / `_iter_video_chunks`:

- **OpenCV, strictly sequential** (`grab()` / `retrieve()`), sampling native
  indices `0, interval, 2·interval, …`. It replaced decord's random-access
  `vr[i]`, whose `seek_accurate()` spins forever on variable-frame-rate /
  irregular-keyframe videos — which is exactly what the raw segment originals
  are.
- **imageio fallback** on any open/grab/retrieve failure — decoding restarts
  from scratch rather than returning a compacted list whose positions no longer
  correspond to native indices.
- Both paths fail loudly on a 0-frame video and log total/sampled counts plus
  decode throughput.

Regression coverage lives in
[`evaluation/tests/test_video_loading.py`](../evaluation/tests/test_video_loading.py).

---

## Perception Tools

Each tool wraps one or more vision models, extracts structured facts from video frames, and caches the output as JSON. Tools are loaded and unloaded one at a time to fit within GPU memory.

### Model-Backed Tools (require GPU)

| # | Tool | Backing Model | Output | Cache File |
|---|------|---------------|--------|------------|
| 1 | **ObjectDetectorTool** | SAM3 ViT-Large + Qwen2.5-VL-7B | Per-frame 2D bboxes, labels, masks, centroids, confidence scores | `object_detector.json` |
| 2 | **ObjectTrackerTool** | SAM3 ViT-Large | Cross-frame tracks with persistent IDs, visibility flags, occlusion intervals | `object_tracker.json` |
| 3 | **DepthEstimatorTool** | DepthAnything V3 (da3metric-large) | Per-frame metric depth maps (metres), 4×4 camera-to-world poses, per-object depth stats | `depth_estimator.json` |
| 4 | **PoseEstimatorTool** | VitPose-Plus-Huge + BoxerNet | 6DoF object poses (position + rotation from 3D OBBs), 17-keypoint COCO human poses | `pose_estimator.json` |
| 5 | **MaterialClassifierTool** | Qwen2.5-VL-7B (vLLM) | Per-object material properties: rigidity, transparency, surface, friction, material type, restitution | `material_classifier.json` |
| 6 | **PointTrackerTool** | CoTracker3 (scaled_offline) | Object-centric dense point tracks: per-object (T, N, 2) trajectories with visibility flags | `point_tracker.json` |
| 7 | **OpticalFlowEstimatorTool** | MEMFOF-Tartan-T-TSKH | Object-centric per-pixel optical flow: per-object flow time series with magnitude/direction stats | `optical_flow_estimator.json` |
| 8 | **SceneFlowEstimatorTool** | ZeroMSF (NVlabs/zero-msf) | Object-centric 3D scene flow: per-object 3D motion time series + dense per-pair scene-flow maps | `scene_flow_estimator.json` |
| 9 | **CLIPExtractorTool** | CLIP ViT-L/14 (`openai/clip-vit-large-patch14`) | Per-frame CLIP image embeddings (768-d) + frame-to-frame cosine similarity series | `clip_extractor.json` |
| 10 | **FrameCaptionerTool** | VLM (vLLM) | Per-frame captions grounded in detected objects, materials, depth, and scene graph relations | `frame_captioner.json` |
| 11 | **VideoCaptionerTool** | VLM (vLLM) | Holistic video-level captions focusing on actions, motion, occlusion, and pose context | `video_captioner.json` |

### Computed Tools (CPU-only, no model loading)

| # | Tool | Description | Cache File |
|---|------|-------------|------------|
| 1 | **SpatialRelationTool** | Pairwise RCC-8 relations (DC, EC, PO, EQ, TPP, NTPP, TPPi, NTPPi) between object pairs per frame | `spatial_relation.json` |
| 2 | **ContactDetectorTool** | Pairwise contact detection from bbox overlap + depth proximity | `contact_detector.json` |
| 3 | **MotionEstimatorTool** | Per-object velocity, acceleration, path length via finite differences on tracker trajectories | `motion_estimator.json` |
| 4 | **SceneGraphBuilderTool** | Per-frame scene graph (nodes = objects, edges = spatial/contact relations) | `scene_graph_builder.json` |
| 5 | **SegmentationTool** | Mask area, bbox, centroid, pairwise IoU statistics from SAM3 detections | `segmentation.json` |
| 6 | **GeometryTool** | Stateless geometric calculator (3D IoU, containment, volume, support fraction) | *(stateless — no cache)* |

> **Note:** `run_tools` step 6 executes only the first four computed tools
> (motion, spatial, contact, scene graph). `SegmentationTool` and
> `GeometryTool` are registered in the `ToolRegistry` and run when the
> orchestrator precomputes tools in `run_evaluation.py`.

### Tool Dependency Chain

```
Phase 1 — VLM discovery (own VLM session):
  Step 1: VLM Discovery → seeds SAM3 prompts for step 2

Phase 2 — GPU-heavy + computed:
  Step 2: SAM3 Detect + Track (sequential, cuda:0)
       ├→ Step 3: DA3 Depth + Pose (multi-GPU)
       │    └→ Step 4: BoxerNet 3D OBBs
       ├→ Step 5: VitPose Human Pose (multi-GPU)
       ├→ Step 6: Computed Tools (motion, spatial, contact, scene graph)
       ├→ Step 8: CoTracker3 Point Tracking (multi-GPU, object-centric)
       ├→ Step 9: MEMFOF Optical Flow (multi-GPU, object-centric)
       └→ Step 13: ZeroMSF Scene Flow (multi-GPU, object-centric)
  Step 14: CLIP Feature Extraction (multi-GPU, no upstream dependency)

Phase 3 — VLM session (steps 7, 10, 11, 12 share one model load):
  Step 7:  VLM Material Classification (uses detections)
  Step 10: VLM Scene Graph Relations (enriches step 6 graph with VLM)
  Step 11: Frame Captioning (uses objects, materials, depth, scene graph)
  Step 12: Video Captioning (uses objects, motion, flow, occlusion, pose)

Phase 4 — VBench-style metrics (steps 15–19):
  Read phase 1–2 caches; load only the VBench backbones required.
```

### Step Reference

| Step | Name | Model | GPU VRAM | Multi-GPU |
|------|------|-------|----------|-----------|
| 1 | VLM Object Discovery | Qwen2.5-VL-7B (vLLM) | ~16 GB | — |
| 2 | SAM3 Detect + Segment + Track | SAM3 ViT-Large | ~8 GB | — |
| 3 | DA3 Depth + Camera Pose | DepthAnything V3 | ~4 GB | ✅ |
| 4 | BoxerNet 3D OBB Lifting | BoxerNet + DINOv3 | ~4 GB | — |
| 5 | VitPose Human Pose | VitPose-Plus-Huge | ~4 GB | ✅ |
| 6 | Computed Tools | *(CPU only)* | 0 | — |
| 7 | VLM Material Classification | Qwen2.5-VL-7B (vLLM) | ~16 GB | — |
| 8 | CoTracker3 Point Tracking | CoTracker3 Offline | ~2 GB | ✅ |
| 9 | MEMFOF Optical Flow | MEMFOF-Tartan-T-TSKH | ~4 GB | ✅ |
| 10 | VLM Scene Graph Relations | VLM (vLLM) | ~16 GB | — |
| 11 | Frame Captioning | VLM (vLLM) | ~16 GB | — |
| 12 | Video Captioning | VLM (vLLM) | ~16 GB | — |
| 13 | ZeroMSF Scene Flow | ZeroMSF (zmsf) | ~4 GB | ✅ |
| 14 | CLIP Feature Extraction | CLIP ViT-L/14 | ~2 GB | ✅ |
| 15 | VBench Consistency | DINOv2-base + CLIP ViT-L/14 | ~2 GB | — |
| 16 | VBench Quality | MUSIQ (pyiqa) + CLIP ViT-L/14 (LAION aesthetic) | ~2 GB | — |
| 17 | VBench Alignment | CLIP ViT-L/14 + ViCLIP | ~3 GB | — |
| 18 | VBench Motion | *(CPU — reads point/flow caches)* | 0 | — |
| 19 | VBench Semantic + Aggregate | *(CPU — reads detector/pose/caption/RCC-8)* | 0 | — |
| 20 | Paired Pixel Metrics | LPIPS AlexNet + SSIM / tLP (generated sets only) | ~1 GB | — |
| 21 | V-JEPA 2 Video Embeddings | V-JEPA 2 ViT-L (`vjepa2-vitl`) | ~3 GB | ✅ |
| 22 | Instance Appearance | *(CPU — per-track colour/mask statistics from step 2 + frames)* | 0 | — |

> **VLM Session:** Step 1 runs in its own VLM session (phase 1). Steps 7, 10,
> 11, and 12 share a **single** VLM load/unload session (phase 3). See
> [Pipeline Phases](#pipeline-phases) for the full grouping.

### Prerequisites — Perception Models (~31 GB total, incl. VBench + V-JEPA 2)

| Model | Size | Local Dir |
|-------|------|-----------|
| Qwen2.5-VL-7B-Instruct | ~14 GB | `qwen25_vl_7b/` |
| SAM3 ViT-Large | ~3 GB | `sam3/` |
| DepthAnything V3 Metric-Large | ~2 GB | `da3metric-large/` |
| BoxerNet | ~1 GB | `boxer/` |
| VitPose-Plus-Huge | ~1 GB | `vitpose-plus-huge/` |
| CoTracker3 Offline | ~200 MB | `cotracker3/` |
| MEMFOF-Tartan-T-TSKH | ~600 MB | `memfof-tartan-t-tskh/` |
| CLIP ViT-L/14 (`openai/clip-vit-large-patch14`) | ~1.7 GB | `clip-vit-l-14/` |
| ZeroMSF (scene flow) | ~2 GB | `zero-msf/` (repo + `checkpoints/`) |
| V-JEPA 2 ViT-L (`facebook/vjepa2-vitl-fpc64-256`) | ~1.2 GB | `vjepa2-vitl/` |

**VBench backbones (phase 4, steps 15–19):**

| Model | Size | Local Dir |
|-------|------|-----------|
| DINOv2-base (subject/background consistency) | ~350 MB | `dinov2/` |
| LAION aesthetic head (on CLIP ViT-L/14) | ~5 MB | `aesthetic/` |
| ViCLIP-L (temporal style / overall alignment) | ~1 GB | `viclip/` (loader + ckpt) |

> MUSIQ (step 16 imaging quality) is fetched at first use by `pyiqa` into
> `~/.cache`, so it has no entry in `model_dir`.
>
> **Switchable VLM:** the pipeline VLM is selected via `vlm.active_model` in
> `configs/all_models/perception.yaml` (default `qwen25_vl_7b`; alternatives
> include `qwen3vl_8b`, `qwen3vl_30b_a3b`, `internvl35_8b`, `kimikvl_a3b`, …).
> Every VLM entry's `local_dir` **must equal its config key** — the weights
> live in `<model_dir>/<key>` and are downloaded with
> `setup/download_vlms.sh --models <key> …`.

---

## VBench-Style Metrics (Steps 15–19)

In addition to the paired physics-verification skills, the perception pipeline
can compute **proxy reproductions of the VBench video-generation dimensions**.
These are single-video quality/alignment scores in `[0, 1]` (higher = better),
complementary to the physics verdicts. They run in **phase 4** (after steps
1–14) and reuse the caches those steps produce. The dimension→method
rationale is documented in the tool modules
(`evaluation/tools/vbench_*.py`).

| Step | Cache file | Dimensions | Method (proxy) |
|------|-----------|------------|----------------|
| 15 | `vbench_consistency.json` | subject, background, I2V consistency | DINOv2-base frame features; cached CLIP adjacent-cosine; CLIP vs reference frame |
| 16 | `vbench_quality.json` | imaging quality, aesthetic quality | MUSIQ (`pyiqa`); LAION aesthetic head on CLIP ViT-L/14 |
| 17 | `vbench_alignment.json` | scene, color, appearance style, temporal style, overall | CLIP ViT-L/14 text↔image; ViCLIP video↔text (required, no fallback) |
| 18 | `vbench_motion.json` | temporal flickering, motion smoothness, dynamic degree | pixel diff; CoTracker track jerk; MEMFOF global flow |
| 19 | `vbench_semantic.json` + `vbench.json` | object class, multiple objects, human action, spatial relationship | SAM3 labels, VitPose, VLM caption, RCC-8 relations |

**Proxy vs. parity.** Per the project decisions these use backbones we already
load (DINOv2-base for DINO, MEMFOF for RAFT, CoTracker jerk for AMT, ViCLIP)
and score the **full concatenated output video**. Every `vbench*.json` carries
`metadata.exact_vbench = false`, `metadata.scored_segment`, and a `backbones`
map, so the scores are explicitly *internal/relative*, not leaderboard-comparable.
`step 19` also writes a merged **`vbench.json`** flattening all dimensions plus a
`mean_score`. **Failure handling:** a missing *backbone* fails loud — e.g.
`ViCLIPBackend.load()` raises if the loader/checkpoint are absent, stopping the
phase before any video is scored. Per-video problems (missing upstream cache,
unresolvable prompt, runtime error) are logged as warnings and that **video is
skipped**, so the phase continues with the remaining videos. Step 19 skips
aggregation for a video whenever one of the five `vbench_*` sub-caches is
missing or holds a non-numeric score — a `vbench.json` is only written when
every dimension has a real value (never null).

---

## Physics Skills

Skills are deterministic validators. Each receives structured facts from tools and template parameters from the orchestrator, then applies logical rules to produce a physics verdict.

### 2D/3D Static Scene Understanding (S1–S11)

| Task ID | Skill | Description | Required Tools |
|---------|-------|-------------|----------------|
| S1 | **RCC8ConsistencySkill** | Checks if three RCC-8 spatial statements are internally consistent | `object_detector`, `spatial_relation` |
| S2 | **RCC8TransitiveClosureSkill** | Verifies transitive closure of a chain of RCC-8 relations | `object_detector`, `spatial_relation` |
| S3 | **TopologicalForecastingSkill** | Predicts the next RCC-8 relation from an observed trajectory | `object_detector`, `spatial_relation` |
| S4 | **ViewpointDisambiguationSkill** | Disambiguates 2D projection artefacts from true 3D contact using depth + contact evidence | `object_detector`, `depth_estimator`, `contact_detector` |
| S5 | **DepthOrderingSkill** | Determines front-to-back ordering of objects using depth | `object_detector`, `depth_estimator` |
| S6 | **SolidityViolationSkill** | Detects solidity violations (object passing through solid screen) | `object_detector`, `object_tracker`, `depth_estimator` |
| S7 | **SizeConstancySkill** | Verifies that object physical size remains constant despite depth changes | `object_detector`, `depth_estimator` |
| S8 | **ObjectPermanenceSkill** | Verifies that an occluded object re-emerges with consistent identity | `object_detector`, `object_tracker`, `point_tracker` |
| S9 | **SpatiotemporalContinuitySkill** | Detects teleportation events (discontinuous position jumps) | `object_detector`, `object_tracker`, `point_tracker`, `optical_flow_estimator` |
| S10 | **ContainerAffordanceSkill** | Checks if an object fits inside a container based on dimensions | `object_detector`, `depth_estimator` |
| S11 | **AllocentricSpatialSkill** | Evaluates allocentric spatial relations (left-of, behind, etc.) from 6DoF poses | `object_detector`, `depth_estimator`, `pose_estimator` |

### 3D/4D Dynamic Scene Understanding (S12–S16)

| Task ID | Skill | Description | Required Tools |
|---------|-------|-------------|----------------|
| S12 | **TunnelEffectSkill** | Checks if transit speed through an occluding tunnel is consistent with pre-occlusion speed | `object_tracker`, `motion_estimator`, `optical_flow_estimator` |
| S13 | **ShellGameSkill** | Tracks an object through a sequence of container swaps | `object_detector`, `object_tracker` |
| S14 | **InvisibleDisplacementSkill** | Verifies correct tracking through invisible displacement (container enters occluder, exits empty) | `object_detector`, `object_tracker` |
| S15 | **SupportRelationSkill** | Evaluates support stability (supported fraction above threshold) | `object_detector`, `depth_estimator` |
| S16 | **EfficiencySkill** | Compares taken action cost against feasible alternatives | `object_detector`, `object_tracker`, `pose_estimator`, `motion_estimator`, `point_tracker` |

### Observable Properties (D1)

| Task ID | Skill | Description | Required Tools |
|---------|-------|-------------|----------------|
| D1 | **MaterialConsistencySkill** | Compares material properties (rigidity, transparency, etc.) between generated and ground-truth | `material_classifier` |

---

## Task–Skill Mapping

The benchmark spreadsheet (`LOGIC.xlsx`) organises questions by task ID. Each task ID maps to exactly one skill:

> ⚠️ **Status:** the benchmark loader (`evaluation/benchmark_spec.py`) and
> `LOGIC.xlsx` are no longer in the repository, but `run_evaluation.py` still
> imports `evaluation.benchmark_spec` at module level — `run_evaluation`
> (including `--benchmark` and `--dry-run`) fails at import until the module is
> restored. The task→skill mapping below is unchanged and still matches the
> registered skills.

```
S1  → rcc8_consistency           S10 → container_affordance
S2  → rcc8_transitive_closure    S11 → allocentric_spatial
S3  → topological_forecasting    S12 → tunnel_effect
S4  → viewpoint_disambiguation   S13 → shell_game
S5  → depth_ordering             S14 → invisible_displacement
S6  → solidity_violation         S15 → support_relation
S7  → size_constancy             S16 → efficiency
S8  → object_permanence          D1  → material_consistency
S9  → spatiotemporal_continuity
```

---

## Object-Centric Comparison

The comparison pipeline compares original videos against composite videos by computing **per-object similarity scores** based on point tracks and optical flow profiles.

### 3-Step Workflow

```
Step 1: Cache original video tool outputs (run_tools.py)
Step 2: Cache composite video tool outputs (run_tools.py)
Step 3: Compare caches (run_compare.py) → per-object scores
```

### Per-Object Scoring

For each object detected in both original and composite videos:

| Metric | Source | Computation |
|--------|--------|-------------|
| **Track Similarity** | `point_tracker` | `1.0 - clamp(RMSE / image_diagonal, 0, 1)` |
| **Flow Consistency** | `optical_flow_estimator` | Average of magnitude ratio and direction cosine similarity |
| **Visibility Agreement** | `point_tracker` | Fraction of (frame, point) pairs with matching visibility |
| **Combined Score** | Both | `0.5 × track_similarity + 0.5 × flow_consistency` |

### Severity Levels

| Level | Condition | Meaning |
|-------|-----------|---------|
| **CRITICAL** | Combined score < 0.5 | Object behaviour fundamentally different |
| **WARNING** | Combined score 0.5–0.75 | Noticeable divergence |
| **GOOD** | Combined score > 0.75 | Behaviour closely matches |

---

## Cache Structure

All tool outputs are stored as JSON files, organised by video ID under
`<cache_dir>/<dataset>/` (`cache_dir` from the config; the built-in fallback
when no config sets it is `~/.cache/video_eval`). A `logs/` folder at the
dataset level collects the global `pipeline_<timestamp>.log` files:

```
<cache_dir>/<dataset>/
├── logs/
│   └── pipeline_20260101_120000.log
├── video_name_a1b2c3d4/
│   ├── vlm_discovery.json
│   ├── object_detector.json
│   ├── object_tracker.json
│   ├── depth_estimator.json
│   ├── depth_maps/
│   │   ├── frame_0000.npy
│   │   └── frame_0000.png
│   ├── boxer_3d_obbs.json
│   ├── vitpose_poses.json
│   ├── spatial_relation.json
│   ├── contact_detector.json
│   ├── motion_estimator.json
│   ├── scene_graph_builder.json
│   ├── material_classifier.json
│   ├── point_tracker.json            # CoTracker3
│   ├── optical_flow_estimator.json  # + global_flow_time_series (per pair)
│   │                                 #   since 2026-09-06; scoring schema 4.0
│   │                                 #   needs it (re-run step 9 on old caches)
│   ├── scene_flow_estimator.json     # ZeroMSF
│   ├── scene_flow/                   # dense per-pair scene-flow maps
│   │   ├── pair_0000.npy             # raw (H, W, 3) 3D motion
│   │   └── pair_0000.png             # colourised magnitude (1 FPS)
│   ├── clip_extractor.json           # CLIP ViT-L/14
│   ├── clip_features/
│   │   └── features.npy              # (T, 768) embedding matrix
│   ├── scene_graph_builder_vlm.json
│   ├── frame_captioner.json
│   ├── video_captioner.json
│   ├── vbench_consistency.json       # step 15 (subject/background/I2V)
│   ├── vbench_quality.json           # step 16 (imaging/aesthetic)
│   ├── vbench_alignment.json         # step 17 (scene/color/style/overall)
│   ├── vbench_motion.json            # step 18 (flicker/smoothness/dynamic)
│   ├── vbench_semantic.json          # step 19 (object/action/spatial)
│   ├── vbench.json                   # step 19 merged summary + mean_score
│   ├── pixel_metrics.json            # step 20 (generated sets only): paired
│   │                                 #   LPIPS/SSIM/tLP + boundary panel
│   ├── vjepa2_extractor.json         # step 21: windowed V-JEPA 2 embeddings
│   ├── vjepa2_features/
│   │   └── features.npy              # (num_windows, 1024) window matrix
│   ├── instance_appearance.json      # step 22: per-track colour/mask stats
│   ├── alignment.json                # mirrored generation align sidecar
│   │                                 #   (comparison_mode, gen_start, fps, PNR)
│   ├── viz/                          # 1-FPS annotated frames per step
│   └── pipeline.log
```

Every tool cache's `metadata` block additionally records the source
video's `width`/`height`/`fps`/`video_path` (probed once per video per
run) — scoring uses the true image diagonal for pixel normalisation and
step 20 uses the recorded paths.

### Video ID Derivation

```
video_id = f"{video_stem}_{md5(absolute_path)[:8]}{suffix}"
```

where `suffix` is `""` (default), `"_original"` (`--suffix original`), or
`"_gen_<N>"` (`--suffix gen --iteration N`).

> Because the hash is over the **absolute path**, moving a video's directory
> changes its `video_id` and orphans the old cache folder — see
> `scripts/merge_duplicate_cache_folders.py`.

### Closed-source layout: `{setting}/{model}/{dataset}`

Closed-generation videos (RunningHub Wan-2.7, PixVerse) are partitioned by
**generation setting** and **generation model**, on both the input and the cache
side. `configs.update_config_segments_root()` and `configs.get_cache_dir()`
insert the two components dynamically, so one config serves every combination:

```
inputs : <root>/ClosedVideoExtend/{setting}/{model}/{dataset}/
cache  : <cache_dir>/{setting}/{model}/{dataset}/
```

| Component | Values |
|---|---|
| `generation_setting` | `zero_shot` · `detection` · `textual_anticipation` |
| `generation_model` | `wan2.7` · `pixverse` |
| `dataset` | `OOPS` · `CaptainCook` (folder names are capitalized to match the synced tree) |

Set them in the config or override per run:

```bash
python -m evaluation.run_tools --config configs/closed/closed_evaluation_pragya.yaml --dataset oops --generation-setting detection --generation-model wan2.7
```

`update_config_segments_root` is **idempotent** — any setting/model components
already in the path are stripped and replaced, so a CLI override after config
load resolves correctly. Configs:
[`configs/closed/closed_evaluation_pragya.yaml`](../configs/closed/closed_evaluation_pragya.yaml)
(inherits `evaluation_pragya.yaml`; overrides `cache_dir` →
`ClosedVideoWorldOODCache` and the per-dataset `segments_root`) and
[`configs/closed/closed_generation_pragya.yaml`](../configs/closed/closed_generation_pragya.yaml)
(Box download configuration for closed-model videos). Pre-partition caches
are migrated by `scripts/migrate_closed_eval_cache.py`, which recomputes the MD5
path hashes.

### Anchor-cell layout (v4 anchored scoring)

The v4 scoring profile
([METRICS.md §8](METRICS.md#8-anchored-scoring-and-pairwise-judgments-v4))
calibrates every metric per segment against two reference videos that run
through this same pipeline. They live beside the originals and the
generated cells, one cache tree per role:

```
videos : <anchor_root>/{ceiling,floor_frozen}/<dataset>/<seg>.mp4 + <seg>.align.json
cache  : <cache_dir>/anchors_{ceiling,floor_frozen}/<dataset>/<seg>_<md5>/...   (Cosmos)
         <cache_dir>/anchors_wan/{ceiling,floor_frozen}/<dataset>/...             (Wan)
```

The sidecar records `comparison_mode: future_only`, `gen_start` (the number
of resampled context frames) and `source: anchor:<role>`, so the scorer
aligns an anchor exactly like a generated continuation. The third role,
`floor_mismatch`, has no videos or cache of its own: `run_scoring
--anchor-role floor_mismatch` re-pairs an existing generated cache with a
different source video's original. Video ids follow the usual
`stem_md5(path)[:8]` rule, so anchors never collide with cells; phase 1 is
seeded by copying the originals' `vlm_discovery.json` into the anchor ids
rather than re-running the VLM. Per-model anchor trees are separate
because the ceiling is re-encoded at the cell's fps and resolution
(Cosmos 24 fps / 1280×704, Wan 16 fps). See
[RUN_EVALUATION.md § Anchor videos](RUN_EVALUATION.md#anchor-videos-v4-scoring).

### Cache File Schema

```json
{
  "tool_name": "object_detector",
  "video_id": "my_video_a1b2c3d4",
  "data": {
    "num_frames": 120,
    "frame_detections": { "..." },
    "unique_objects": ["cup", "table", "hand"]
  },
  "metadata": {
    "model": "SAM3-ViT-L",
    "confidence_threshold": 0.3
  }
}
```

---

## Cache Synchronization

Evaluation caches can be synced to/from **Box** to share results across
machines without re-running the perception pipeline.  The sync is handled by
`scripts/sync_eval_cache_to_box.py`, which wraps the same `SyncService` used
for generation outputs.

### What Is Synced

| Included | Excluded (default) |
|----------|--------------------|
| All `*.json` cache files (steps 1–20, incl. `alignment.json`) | `viz/` debug-visualisation PNGs |
| `depth_maps/*.npy` + `*.png` *(`--files` mode)* | `depth_maps/` in `--zipped` mode |
| `scene_flow/*.npy` + `*.png` *(`--files` mode)* | `scene_flow/` in `--zipped` mode |
| `clip_features/*.npy` | |
| `pipeline.log` | |

The `viz/` subfolder is excluded by default because it contains large,
fully-reproducible annotated frames.  Pass `--include-viz` to sync them.
In `--zipped` mode the `depth_maps/` and `scene_flow/` subfolders are **also**
excluded by default (large and regenerable); add them back with
`--include-depth-maps` / `--include-scene-flow`. In `--files` mode they are
included (subject to `--include-ext`/`--exclude-ext`).

### Box Folder Mapping

The `--cache-type` flag selects which cache to sync (name = Box folder name =
local folder name). Each maps to a Box folder ID:

| `--cache-type` | Local Cache | Box Folder ID |
|----------------|-------------|---------------|
| `VideoWorldOODCache` (default; alias `tool`) | perception tool cache (open-source) | `<YOUR_BOX_FOLDER_ID>` |
| — (closed-source layout of `VideoWorldOODCache`) | `ClosedVideoWorldOODCache` | `<YOUR_BOX_FOLDER_ID>` |
| `VideoWorldOODContextCache` (alias `context`) | PNR-truncated context cache | `<YOUR_BOX_FOLDER_ID>` |
| `GeneratedToolCache` | tool cache over generated videos (needs `--local`) | `<YOUR_BOX_FOLDER_ID>` |
| `ConditionedGeneratedToolCache` | tool cache over conditioned generated videos (needs `--local`) | `<YOUR_BOX_FOLDER_ID>` |

For the open-source vs closed-source `VideoWorldOODCache`, the script
auto-detects which folder to use based on the `cache_dir` path in the config
file.  Use `--box-folder-id` to override.

### Transfer Modes

| Mode | Behaviour |
|------|-----------|
| `upload` | Push local files that are **missing on Box**. Existing Box files are not overwritten. |
| `download` | Pull Box files that are **missing locally**. Existing local files are not overwritten. |
| `sync` | Upload then download (both directions). |

### Transfer Strategies

| Flag | Behaviour |
|------|-----------|
| `--files` (default) | Sync individual cache files via `SyncService`. |
| `--zipped` | Compress each video folder into a `.zip`, sync the zip archives to/from Box, and extract on download. Faster for bulk transfers and simpler to manage on Box. |

**Zipped mode details:**

- Zip archives are stored **directly alongside** the video folders they
  represent (e.g. `VideoWorldOODCache/assembly/vid_abc.zip` next to the
  `vid_abc/` directory).
- On **upload**, zips are only recreated when source files are newer than the
  existing zip (mtime comparison).
- On **download**, all zips pulled from Box are extracted into the cache,
  overwriting existing files in the target video directory.
- Three subfolders are excluded from the zip contents by default, each with
  its own opt-in flag: `viz/` (`--include-viz`), `depth_maps/`
  (`--include-depth-maps`), and `scene_flow/` (`--include-scene-flow`).

### Credentials

The sync uses the same Box CCG (Client Credentials Grant) authentication as
the video download scripts.  Credentials are resolved in order:

1. `--box-cred` CLI flag
2. `box_credentials_path` in the evaluation config YAML
3. `BOX_CRED_PATH` environment variable
4. `<path/to/box_cred.json>` (local git-ignored fallback; never commit credentials)

### Related Cache Utilities

| Script | Purpose |
|--------|---------|
| `scripts/compile_cache_shards.py` | Merge cache shards from multiple machines via `rsync` over SSH (`--hosts node1,node2 [--dry-run]`). Pulls `VideoWorldOODCache`, `ClosedVideoWorldOODCache`, and `OpenWan22WorldOODCache` by default, skipping the local host. |
| `scripts/migrate_closed_eval_cache.py` | One-off migration of pre-partition closed-source caches into the `<cache_dir>/<generation_setting>/<generation_model>/<dataset>/` layout, recomputing the MD5 path hashes (`--config … [--mode copy\|move] [--dry-run]`). |
| `scripts/merge_duplicate_cache_folders.py` | Merge duplicate `<stem>_<hash>` folders created when a video's absolute path (and thus its MD5 hash) changed. |
| `scripts/create_context_tool_cache.py` | Mirror a full-segment cache into a **context** (PNR-truncated) cache for the Early Detection / Anticipation pipelines — every tool JSON is rewritten to cover only pre-PNR frames; `video_captioner` and `vbench*` files are excluded. Cutoffs come from the VideoContext clips produced by `scripts/generate_video_context.py`. |

> **Running:** For CLI commands, see
> [RUN_EVALUATION.md § Cache Synchronization](RUN_EVALUATION.md#5-cache-synchronization-sync_eval_cache_to_boxpy).

---

## Output Format

### Evaluation Results JSON

```json
{
  "summary": {
    "total": 50,
    "consistent": 42,
    "divergent": 6,
    "skipped": 2,
    "consistency_score": 0.84,
    "original_success": 46,
    "original_insufficient_data": 4
  },
  "results": [
    {
      "question": "Is the ball inside the cup?",
      "task_id": "S1",
      "template_id": "T1",
      "skill_name": "rcc8_consistency",
      "slot_values": {"...": "..."},
      "tool_calls": [{"name": "object_detector", "params": {}}],
      "plan_warnings": [],
      "verdict_original": {
        "execution_status": "success",
        "physics_verdict": "consistent",
        "answer": "True",
        "explanation": "...",
        "confidence": 0.95,
        "evidence": {"...": "..."}
      },
      "verdict_generated": {
        "execution_status": "success",
        "physics_verdict": "violated",
        "answer": "False",
        "explanation": "...",
        "confidence": 0.92,
        "evidence": {"...": "..."}
      },
      "consistent": false,
      "facts_original_keys": ["object_detector", "spatial_relation"],
      "facts_generated_keys": ["object_detector", "spatial_relation"],
      "tool_errors": {}
    }
  ]
}
```

### Verdict Fields

| Field | Values | Description |
|-------|--------|-------------|
| `execution_status` | `success`, `insufficient_data`, `error` | Whether the skill ran successfully |
| `physics_verdict` | `consistent`, `violated`, `indeterminate` | Whether the physics law holds |
| `answer` | *(varies)* | Skill-specific answer (bool, string, list, etc.) — serialized as a string in results.json |
| `explanation` | *(string)* | Human-readable rationale for the verdict |
| `confidence` | `0.0` – `1.0` | Confidence in the verdict |
| `evidence` | `{...}` | Supporting data from tool outputs |

### Consistency Scoring

Two videos are **consistent** when:
- Both execution statuses are `success`
- Both physics verdicts are non-`indeterminate`
- Both answers match

The `consistency_score` is `consistent / total`.
