# Video Generation Pipeline — Architecture

The generation pipeline takes PNR-annotated video segments from CaptainCook, HoloAssist, and Oops datasets, extracts the **Point of No Return (PNR) frame**, and generates continuation video for the remaining post-PNR duration using four open-source video world model backends (plus closed-source API runners):

1. **Wan 2.2 / Wan VACE** — I2V: Wan2.2-I2V-A14B MoE DiT (14B active parameters); V2V: Wan VACE masked generation (the `wan22_vace` key loads **Wan2.1-VACE-14B** weights — see note below)
2. **LTX 2.3** — Audio-Video DiT (22B parameters), both I2V and V2V
3. **LTX 2.5** — Audio-Video DiT (22B split-pack with Gemma-4-12B text encoder), V2V and I2V (`ltx25`)
4. **Cosmos3-Super** — NVIDIA 64B Mixture-of-Transformers V2V world model (`cosmos3_super`, 241 frames per call)

The generated videos represent the model's prediction of "what happens after the PNR" and are later compared against ground-truth video in the evaluation pipeline.

> **Running:** For CLI commands and copy-paste workflows, see [RUN_GENERATION.md](RUN_GENERATION.md).
> **Setup:** For shared environment installation see [INSTALL_GENERATION.md](INSTALL_GENERATION.md); for isolated per-backbone environments (`vewom_wan`, `vewom_ltx`, `vewom_ltx25`, `vewom_cosmos`) see [INSTALL_GEN_SEPARATE.md](INSTALL_GEN_SEPARATE.md).
> **Quality plugins & codeflows:** For the inference-time V2V quality plugins (TeDiO, FreeLong, BachVid, RIFLEx, UGFuture, MemAlign, IntentAlign, MixExperts), see [GENERATION_PLUGINS.md](GENERATION_PLUGINS.md) (retired FreeLOC/LVSA in [OLD_GENERATION_PLUGINS.md](OLD_GENERATION_PLUGINS.md)). For tensor-level conditioning and plugin codeflows on Wan VACE and Cosmos3-Super, see [codeflow/GEN_WAN_CONDITIONING.md](codeflow/GEN_WAN_CONDITIONING.md), [codeflow/GEN_WAN_PLUGINS.md](codeflow/GEN_WAN_PLUGINS.md), [codeflow/GEN_COSMOS_CONDITIONING.md](codeflow/GEN_COSMOS_CONDITIONING.md), and [codeflow/GEN_COSMOS_PLUGINS.md](codeflow/GEN_COSMOS_PLUGINS.md).

---

## Table of Contents

- [Generation Modes](#generation-modes)
- [I2V Pipeline](#i2v-pipeline)
- [V2V Pipeline](#v2v-pipeline)
- [Anticipation Pipeline](#anticipation-pipeline)
- [Anticipation-Guided Generation](#anticipation-guided-generation)
- [Backend Architecture](#backend-architecture)
- [Post-Processing](#post-processing)
- [Output Structure](#output-structure)
- [Prompt Strategy](#prompt-strategy)

---

## Generation Modes

| Mode | Script | Conditioning | Use case |
|------|--------|-------------|----------|
| **I2V** | `run_generation.py` | Single PNR frame | Baseline — what the model predicts from one image |
| **V2V** | `run_generation_v2v.py` | All pre-PNR frames | Full temporal context — standard continuation |
| **Anticipation-guided** | `run_generation_anticipation_guided.py` (+ per-setting wrappers) | Pre-PNR frames + `GlobalPrediction` JSONs from the anticipation pipeline | Structured-future conditioning: event text, interaction chunks, scene-graph narration |

### Model Reference

| Model key | Weights | Resolution | Max Frames/Call | Frame Constraint | Native FPS | Min VRAM |
|-----------|---------|-----------|-----------------|------------------|-----------|----------|
| `wan22` | Wan2.2-I2V-A14B-Diffusers | 832 × 480 | 81 | `8k + 1` | 16 | ~80 GB |
| `wan22_vace` | Wan2.1-VACE-14B-diffusers | 832 × 480 | 81 | `8k + 1` | 16 | ~80 GB |
| `ltx23` | LTX-2.3 | 768 × 512 | 97 | `8k + 1` | 24 | ~24 GB |
| `ltx25` | LTX-2.5 (+ Gemma-4-12B) | 768 × 512 | 121 | `8k + 1` | 24 | ~48 GB |
| `cosmos3_super` | Cosmos3-Super (64B MoT) | 832 × 480 | 241 (41 ctx + 200 gen) | `4k + 1` | 24 | ~80 GB |

> **Naming note:** the `wan22_vace` key loads **Wan2.1-VACE-14B** weights
> (`Wan-AI/Wan2.1-VACE-14B-diffusers`, see `configs/all_models/wan22_vace.yaml`)
> via diffusers' `WanVACEPipeline`. The key name is kept stable across configs,
> download folders, and output paths.

> **Closed-source extension:** `runninghub/run_wan27_extend.py` and
> `runninghub/run_pixverse_extend.py` extend clips via the RunningHub API
> (Wan-2.7, PixVerse-V6) using `configs/closed/` — separate from the local
> pipelines documented here.

---

## I2V Pipeline

```
PNR Annotations (JSON)
    │
    ▼
┌──────────────────────────────────────────────────────┐
│  Dataloader                                          │
│                                                      │
│  CaptainCookPNRDataset   ─┐                          │
│  HoloAssistPNRDataset    ─┼→  PNR Frame (PIL Image)  │
│  OopsPNRDataset          ─┘   + metadata + prompt    │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│  Generation Pipeline  (scripts/run_generation.py)    │
│                                                      │
│  1. Extract PNR frame from pre-extracted frames      │
│  2. Resize to model-native resolution                │
│  3. Compute post-PNR duration (seconds × FPS)        │
│  4. Build prompt from annotation descriptions        │
│  5. Generate continuation video (chunked if needed)  │
│  6. Resize output to match input dimensions          │
│  7. Prepend input frames to generated video          │
│                                                      │
│  Output → output_dir/i2v/<model>/<dataset>/          │
└──────────────────────────────────────────────────────┘
```

---

## V2V Pipeline

```
PNR Annotations (JSON)
    │
    ▼
┌──────────────────────────────────────────────────────┐
│  Dataloader                                          │
│                                                      │
│  *PNRDataset → ALL pre-PNR frames (0..PNR inclusive) │
│                + metadata + prompt                    │
└──────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────┐
│  V2V Pipeline  (scripts/run_generation_v2v.py)       │
│                                                      │
│  1. Extract all pre-PNR frames as visual context     │
│  2. Resample context to generation fps               │
│     ("native": Wan 16 fps, LTX 24 fps)               │
│  3. Build prompt (V2VPromptBuilder / anticipated)    │
│  4. Generate continuation — contiguous rolling-      │
│     context chunks if over frame budget              │
│  5. Resize output to match input dimensions          │
│  6. Prepend (resampled) input frames to output       │
│                                                      │
│  Backend: native (default) or vLLM-Omni              │
│           (scripts.run.backend in config)            │
│  Output → output_dir/v2v/<prompt_style>/<model>/     │
│           <dataset>/                                 │
└──────────────────────────────────────────────────────┘
```

### I2V vs V2V

| Aspect | I2V | V2V |
|--------|-----|-----|
| **Input** | Single PNR frame | All pre-PNR frames |
| **Models** | `wan22`, `ltx23`, `ltx25` | `wan22_vace`, `cosmos3_super`, `ltx23`, `ltx25` |
| **Output dir** | `i2v/{model}/...` | `v2v/{prompt_style}/{model}/...` |
| **Prompt** | Annotation text / default | `V2VPromptBuilder` (baseline) or anticipation JSONs |
| **Long videos** | Chunked I2V (last-frame seeding) | Contiguous rolling-context V2V chunks |

### Context Subsampling (70/30 split)

When context + generation frames exceed the single-call frame budget, the
model wrappers subsample (`subsample_context`, `PRESERVE_TAIL_RATIO = 0.3`):

1. **Frame 0** — always preserved (scene establishment)
2. **Last 30% of source frames** — preserved intact (critical pre-PNR action)
3. **Earlier history** — uniformly subsampled to fit the remaining budget

For Wan VACE, the context is additionally trimmed so its length is
**≡ 1 (mod 4)** — Wan's VAE packs 4 pixel frames per latent frame, and a
misaligned context/generate boundary produces a visible seam.

### Chunked Generation (Automatic)

**I2V** (`run_generation.py`), when the post-PNR duration exceeds the
model's single-call frame limit:

1. Generate the first chunk from the PNR frame
2. Extract the last frame of the generated chunk
3. Feed it as the conditioning image for the next chunk
4. Concatenate all chunks into the final output video

**V2V** (`run_generation_v2v.py`) uses a **contiguous rolling-context**
scheme instead (Tier-0):

1. **Chunk 0:** condition on the most recent `chunk_context_frames`
   (default 41, latent-aligned) contiguous real frames, generate the rest
   of the 81-frame budget (41 ctx + 40 gen)
2. **Chunk N > 0:** condition on the last 41 frames of the generated
   timeline so far; frames are handed between chunks **in memory** (no
   lossy H.264 round-trip)
3. **Identity anchor:** the first `anchor_frames` real frames are passed
   to every chunk as VACE `reference_images` (when the diffusers build
   supports it)
4. **Per-chunk seed:** chunk N uses `seed + N` to avoid frozen motion
5. **Per-chunk prompts:** in `anticipated` mode, chunk N uses the Nth
   anticipation prompt
6. Concatenate and trim to the exact requested frame count

Both are fully automatic — no flags needed.

---

## Anticipation Pipeline

The anticipation mode externalizes long-horizon reasoning to a **VLM** (Qwen 2.5 VL 7B served via **vLLM**), which observes keyframes and produces a structured world-state summary. The generation model then receives state-faithful prompts instead of raw context.

```
PNR Annotations (JSON)
    │
    ▼
┌──────────────────────────────────────────────────────┐
│  Context Compression  (run_context_compression.py)   │
│                                                      │
│  1. KeyframeSelector → sparse analysis + dense prefix│
│  2. VLM (Qwen 2.5 VL 7B via vLLM) observes frames   │
│     ── purely observational, no error hints ──       │
│  3. Produces WorldStateSummary (scene, objects,      │
│     actions, noteworthy changes, trajectory)         │
│  4. Saves _state.json + _keyframes.json              │
│                                                      │
│  GPU: VLM on cuda:1 (configurable)                   │
└──────────────────────────────────────────────────────┘
```

### Key Design Principles

1. **VLM is purely observational** — never told errors exist; independently notices noteworthy changes
2. **No annotation leakage** — dataset-provided error labels are never used in prompt construction
3. **Pluggable state memory** — abstract `StateMemory` interface enables future backends (e.g. 3D scene graphs)
4. **Composable** — compression and generation can run independently or in a combined loop

### Components

| Component | File | Framework |
|-----------|------|-----------|
| Keyframe selection (`KeyframeSelector`) | `models/vlms/context_compressor.py` | Pure Python (deterministic) |
| VLM state extraction (`VLMStateMemory`) | `models/vlms/context_compressor.py` | vLLM (shared VLM session) |
| Prompt construction (`build_state_faithful_prompt`) | `models/vlms/context_compressor.py` | Pure Python |
| Context compression runner | `scripts/run_context_compression.py` | CLI |

### WorldStateSummary

The VLM produces a structured summary containing:

- **Scene description** — environment, lighting, setting
- **Visible objects** — with positions and states
- **Ongoing action** — what the agent is doing
- **Noteworthy changes** — anything the VLM independently finds interesting
- **Trajectory** — motion direction and intent

This is persisted as `_state.json` (with the keyframe selection as
`_keyframes.json`) under `anticipation/state/<dataset>/`, and used to
construct state-faithful per-chunk prompts.

### Decoupled Workflow

The VLM analysis and video generation run as **separate scripts**, so you
can iterate on the VLM stage without re-running generation:

| Step | Script | Output |
|------|--------|--------|
| 1. State extraction | `scripts/run_context_compression.py` | `anticipation/state/<dataset>/*_state.json`, `*_keyframes.json` |
| 2. Anticipated V2V generation | `scripts/run_generation_v2v.py` with `scripts.generation_v2v.prompt_style: "anticipated"` | `v2v/anticipated/<model>/<dataset>/*.mp4` |

The anticipated mode reads per-chunk prompts (the `anticipation_prompts`
list) from `anticipation/textual/<dataset>/<segment>_anticipation.json`;
segments without an anticipation JSON are skipped. These JSONs are written
by `run_generation_anticipation_guided.py --export-textual` (see
[Anticipation-Guided Generation](#anticipation-guided-generation) below) —
the context-compression pipeline itself only writes the `_state.json`
world-state files.

---

## Anticipation-Guided Generation

Conditions Wan-VACE V2V generation on the **hierarchical anticipation
pipeline's** structured predictions — the per-segment `GlobalPrediction`
JSONs produced by `scripts/run_anticipation.py` / `run_api_anticipation.py`
(see `anticipation/common/schema/global_schema.py`). Where the anticipation
pipeline above compresses *observed* context into a world state, this mode
consumes the *predicted future* (event, interactions, scene graphs) and
turns it into text conditioning for generation.

```
GlobalPrediction JSON  (event / interaction / scene-graph anticipation)
    │
    ▼
┌──────────────────────────────────────────────────────────┐
│  Conditioning bridge                                     │
│  (models/vid_gen/anticipation_conditioning.py, torch-free)│
│                                                          │
│  1. Discover prediction JSON (3 tree layouts, stem +     │
│     horizon-suffix handling)                             │
│  2. Plan chunks (fixed | interaction phase-aligned)      │
│  3. Narrate per chunk → positive prompt (+ IntentAlign   │
│     `events` with chunk-local time windows)              │
└──────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────┐
│  Guided driver                                           │
│  (scripts/run_generation_anticipation_guided.py)         │
│                                                          │
│  For each segment × conditioning setting × plugin        │
│  variant: rolling-context chunked V2V generation with    │
│  per-chunk prompts (variable-size chunk plans)           │
└──────────────────────────────────────────────────────────┘
```

### Conditioning Settings

The driver exposes **six** conditioning settings
(`CONDITIONING_MODES` in `run_generation_anticipation_guided.py`). The
first three are the **canonical model variants** — the shipped config
default (`conditioning: ["baseline", "detection_text",
"anticipation_text"]`); the last three are **finer-grained level
ablations**, each isolating a single anticipation level.

| Setting | Kind | Anticipation level | Prompting |
|---------|------|--------------------|-----------|
| `baseline` | canonical | none (control) | Built baseline prompt only (same prompt as the V2V `baseline` style), **no prediction text** — isolates what the plugins alone buy |
| `detection_text` | canonical | Early-Detection `mishap` sub-object | One prompt for the whole continuation: *"the action goes wrong: {mishap}"* when the model committed to a failure, else an uneventful-completion clause. **No** anticipation levels — isolates what detection text alone buys |
| `anticipation_text` | canonical | L1 + L2 + L3, condensed | One prompt carrying the event, mishap, full interaction rollout and scene-graph summary as one whole-horizon narrative (mirrors the closed-model `anticipation` compile setting) |
| `event_text` | level ablation | L1 — `event_prediction.event` (+ mishap description when `will_fail`) | One prompt for the whole continuation; chunking only for the 81-frame limit |
| `interaction_chunked` | level ablation | L2 — `interaction_anticipation.frames` (timestamped verb/object tuples) | One narrated prompt per chunk from the interactions whose `timestamp_sec` falls in the chunk's post-PNR window; interaction clauses also emitted as IntentAlign `events` |
| `sg_chunked` | level ablation | L2 + L3 — adds `scene_graph_anticipation.frames` (nodes, subject/predicate/object edges, `edge_deltas`) | Interaction narration plus, per chunk: visible objects, relations appearing/disappearing, and the end-of-chunk relational state |

Every chunk prompt is prefixed with the overall event sentence (each chunk
is a fresh text conditioning) and suffixed with a configurable rendering
style clause. Interaction tuples are verbalized as verb clauses
(*"pouring the water with the pot toward the bowl"*); scene-graph
predicates are humanized (*"the water is no longer inside the pot"*).

### Components

| Component | File | Notes |
|-----------|------|-------|
| Conditioning bridge (discovery, narration, chunk planning, prompt builders) | `models/vid_gen/anticipation_conditioning.py` | Torch-free, unit-testable |
| Sweep driver (settings × plugin variants) | `scripts/run_generation_anticipation_guided.py` | Loads the model once per sweep |
| Detection wrapper | `scripts/run_generation_detection_text.py` | Pins `conditioning=detection_text` |
| Event-text wrapper | `scripts/run_generation_event_text.py` | Pins `conditioning=event_text` |
| Interaction wrapper | `scripts/run_generation_interaction_chunked.py` | Pins `conditioning=interaction_chunked` |
| Scene-graph wrapper | `scripts/run_generation_sg_chunked.py` | Pins `conditioning=sg_chunked` |
| Config | `configs/generation/generation_anticipation_guided.yaml` | Inherits `generation_pragya_wan.yaml`; adds `scripts.anticipation_guided` |

### Prediction Discovery

`GlobalPrediction` JSONs are located per segment at (first hit wins):

```
{predictions_root}/{method}/{model}/{dataset}/{stem}.json
<output_dir>/TextualAnticipations/Predictions/{method}/{model}/{dataset}/{stem}.json
<output_dir>/anticipation/{method}/{model}/{dataset}/{stem}.json          # cache
<output_dir>/api_anticipation/{method}/{model}/{dataset}/{stem}.json      # cache
```

The `predictions_source` config key (default `"textual"`) gates which
trees are searched: `"textual"` searches **only** `{predictions_root}`
and `TextualAnticipations/Predictions` (the finalized / synced
predictions); the local `anticipation` / `api_anticipation` cache trees
are consulted **only** with `predictions_source: "all"`.

`method` ∈ {`agent`, `zero_shot`}, `model` is a VLM key (or any-model
glob), and `stem` = `{video_id}` (segment 0) or `{video_id}_seg{N}`,
tolerating `_early`/`_mid`/`_late` horizon suffixes. Segments without a
prediction are skipped with a warning.

### Chunk Planning

Two policies (`chunk_policy`):

- **`fixed`** — model-max chunks, identical to the V2V pipeline
  (41 ctx + 40 gen = 81); interactions are mapped onto the windows by
  timestamp.
- **`interaction`** — chunk boundaries are placed where the **primary
  interaction phase changes** (the `(verb, primary_object)` pair of
  `interactions[0]` between consecutive rollout frames). Boundaries are
  snapped to multiples of 8 generated frames: with the 41-frame context
  (≡ 1 mod 4), `41 + 8k ≡ 1 (mod 8)` keeps every call at a valid `8k+1`
  total, so the VACE wrapper does no internal snapping and every chunk
  boundary stays on a latent-frame boundary. Oversize phases are split,
  undersize ones merged (`min_chunk_frames`, default 16); falls back to
  `fixed` when no phase change lands inside the horizon.

Anticipation timestamps (`timestamp_sec`, seconds after PNR at 3 fps) and
generation chunk windows (cumulative generated frames at the generation
fps, Wan-native 16) share the post-PNR clock, so the mapping is direct.
Chunk windows past the anticipation horizon carry the last known
interaction/state forward.

### Generation Mechanics

The driver generalizes the V2V contiguous rolling-context scheme
(`_generate_v2v_chunked`) to **variable-size chunk plans**: same in-memory
frame handoff, persistent identity anchor, per-chunk `seed + N`, and
single-call fast path — but chunk `i` generates `chunk_sizes[i]` frames
with `chunk_entries[i]`'s positive/negative prompt and IntentAlign
`events`. Plugin variants are crossed with conditioning settings using the
`run_plugin_ablation.py` spec syntax (`baseline`, `all`, names,
`+`-joined combos), reusing tuned per-plugin params from
`generation.plugins`.

Every output gets a `_prompts.json` sidecar recording the exact prompts,
chunk sizes, chunk policy, and source prediction path — the alignment
record for evaluation.

### Textual-Anticipation Export

`--export-textual` additionally writes the built per-chunk prompts as
`anticipation/textual/<dataset>/<segment>_anticipation.json`
(`anticipation_prompts` + `meta`) — the file `run_generation_v2v.py`
consumes under `prompt_style: "anticipated"`, which previously had **no
writer in the repo**. Combined with `--dry-run` this is a CPU-only prompt
writer (no model load). Export with `chunk_policy: fixed` so the chunk
windows match the V2V pipeline's fixed 40-frame chunks.

> **Running:** see [RUN_GENERATION.md §3⅞](RUN_GENERATION.md#3⅞-anticipation-guided-generation-run_generation_anticipation_guidedpy).

---

## Backend Architecture

All generation modes support two inference backends:

| Backend | Class | Framework | Features |
|---------|-------|-----------|----------|
| **Native** | `NativeBackend` | Direct PyTorch | Single GPU, existing model wrappers |
| **vLLM-Omni** | `VLLMOmniBackend` | `vllm.omni.Omni` | Tensor parallelism, Cache-DiT, CFG-parallel |

### vLLM-Omni Features

- **Tensor Parallelism** — shard DiT weights across multiple GPUs via `tensor_parallel_size`
- **Cache-DiT** — cache intermediate transformer block outputs across denoising steps (~1.5x speedup)
  - Strategies: `dbcache` (dual block), `taylorseer` (Taylor expansion), `scm` (step masking)
- **CFG Parallel** — parallelize classifier-free guidance branches
- **VAE Tiling/Slicing** — reduce VRAM for high-resolution output
- **GPU ID Assignment** — explicit GPU selection to avoid VLM-occupied GPUs

Per-model pipeline classes come from `_VLLM_MODEL_CLASS_MAP` in
`models/vid_gen/vllm_omni_backend.py` and can be overridden via
`generation.vllm_omni.model_classes` in the config.

### GPU Allocation Strategy

The anticipation pipeline runs two GPU-bound components simultaneously:

| Component | Framework | GPU |
|-----------|-----------|-----|
| VLM (Qwen 2.5 VL 7B) | vLLM | Pinned via `scripts.context_compression.vlm_device` (falls back to `generation.anticipation.vlm.device`) |
| DiT (LTX/Wan) | Native or vLLM-Omni | Remaining GPUs |

GPU pinning uses `CUDA_VISIBLE_DEVICES` scoping — set before vLLM engine creation, restored after.

**Recommended GPU layouts:**

| GPUs | VLM | Generation |
|------|-----|-----------|
| **2** | `cuda:1` | `cuda:0` (native) |
| **3** | `cuda:2` | `cuda:0,1` (vLLM-Omni, TP=2) |
| **4** | `cuda:3` | `cuda:0,1,2` (vLLM-Omni, TP=3) |

---

## Post-Processing

After generation, two post-processing steps run automatically on every output:

### 1. Resolution Matching

The model generates at its native resolution (e.g. 768×512). The output video is resized to match the **original input frame dimensions** using LANCZOS interpolation. If dimensions already match, this is a no-op.

### 2. Input Concatenation

All pre-PNR input frames are prepended to the generated video, producing a single continuous video:

```
[Input frames (pre-PNR)] + [Generated frames (post-PNR)] → Final .mp4
```

This ensures the output video shows the full context followed by the model's
prediction. In V2V mode the prepended context is the fps-resampled version
(e.g. 16 fps for Wan), so the final video plays at a uniform rate.

### 3. Alignment Sidecar

Every generation path writes a `{stem}.align.json` sidecar next to the mp4
(`scripts/generation_alignment.py`) recording how the output timeline maps
onto the original segment — evaluation depends on it:

```json
{
  "align_schema_version": 1,
  "stem": "ood_oops_3670_seg0_5p050_7p294",
  "comparison_mode": "future_only",   // full_video for closed models
  "gen_start": 33,                    // context frames physically prepended (gen-fps frames)
  "gen_fps": 16.0,
  "orig_fps": 29.97,
  "pnr_frame_relative": 42,
  "source": "v2v",                    // i2v | anticipation_guided | runninghub:<model> | backfill:*
  "exact": true                       // false when any field was inferred
}
```

Open-source runners (i2v, v2v, anticipation-guided) write
`comparison_mode: "future_only"` with the actual prepend count; the
RunningHub runners write `comparison_mode: "full_video"` with
`gen_start: 0` (closed models are scored whole-video vs whole-segment).
The same fields are duplicated into the generation manifests; the sidecar
wins on conflict. `evaluation/run_tools.py` mirrors the sidecar into the
per-video cache dir as `alignment.json`; for outputs generated before this
contract existed, run `scripts/backfill_alignment_metadata.py`.

---

## Output Structure

```
<output_dir>/
├── i2v/                              # From run_generation.py
│   ├── wan22/<dataset>/*.mp4
│   └── ltx23/<dataset>/*.mp4
├── v2v/                              # From run_generation_v2v.py
│   └── <prompt_style>/               # "baseline" (default), "baseline_detailed", "anticipated"
│       ├── wan22_vace/<dataset>/*.mp4
│       ├── cosmos3_super/<dataset>/*.mp4
│       ├── ltx23/<dataset>/*.mp4
│       └── ltx25/<dataset>/*.mp4
├── anticipation/
│   ├── state/<dataset>/*_state.json          # From run_context_compression.py
│   ├── state/<dataset>/*_keyframes.json
│   └── textual/<dataset>/*_anticipation.json # Per-chunk prompts ("anticipated" mode);
│                                             #   written by --export-textual
├── anticipation_guided/              # From run_generation_anticipation_guided.py
│   └── <conditioning>/               # baseline | detection_text | anticipation_text | event_text | interaction_chunked | sg_chunked
│       └── <variant>/                # baseline | all | tedio+bachvid+... (plugin combo)
│           └── <iteration>/<dataset>/
│               ├── <segment>.mp4
│               └── <segment>_prompts.json    # exact prompts + chunk plan + source prediction
├── plugin_ablation/                  # From run_plugin_ablation.py
├── generation_manifest.json          # I2V
└── v2v_generation_manifest.json      # V2V
```

### Manifest File

Each manifest is a JSON array logging every generated video. I2V entry:

```json
[
  {
    "model": "wan22",
    "dataset": "captaincook",
    "video_id": "ood_captaincook_54",
    "segment_id": 0,
    "output_path": "/path/to/segment_0.mp4",
    "total_num_frames": 81,
    "fps": 30.0,
    "prompt": "Place the tortilla on the cutting board.",
    "elapsed_seconds": 45.2
  }
]
```

V2V entries additionally record `context_frames`, `gen_frames`,
`generation_fps`, `n_chunk_prompts`, and `mode: "v2v"`. The V2V manifest
writer uses `fcntl` file-locking (Linux) so concurrent shards can append
safely, and repairs manifests corrupted by earlier un-locked runs.

---

## Prompt Strategy

### I2V Mode

Text prompts are extracted from annotation metadata:

1. **`modified_description`** — Error-aware step description (CaptainCook)
2. **`step_description`** — Original step annotation (CaptainCook)
3. **`default_prompt`** — Generic fallback: *"Continue the video naturally from this frame."*

HoloAssist and Oops segments use the default prompt since they lack step-level descriptions.

### V2V Mode

Prompts are assembled by `V2VPromptBuilder` (`models/vid_gen/prompt_builder.py`)
using a 6-layer "golden stack":

1. **Subject & action** — from annotation metadata (or generic)
2. **Environment** — dataset-specific
3. **Motion & physics** — dataset-specific material descriptors
4. **Camera** — follow & anticipate directives
5. **Consistency** — temporal coherence constraints
6. **Style** — rendering language

Available styles (`scripts.generation_v2v.prompt_style`):

| Style | Source |
|-------|--------|
| `baseline` (default) | Golden-stack prompt built from metadata |
| `baseline_detailed` | Adds lens / material / motion-energy language |
| `anticipated` | Per-chunk prompts from `anticipation/textual/` JSONs |

All prompt text lives in YAML under `configs/prompts/v2v/`; negative prompts
under `configs/prompts/negative/`. The Wan VACE wrapper additionally ships
Wan's official (Chinese) negative prompt as its built-in default.

### Anticipation Mode

Uses `build_state_faithful_prompt()` (`models/vlms/context_compressor.py`)
which constructs prompts from the VLM's `WorldStateSummary`, including scene
state, objects, and trajectory (styles `state_baseline` / `anticipated`,
templates in `configs/prompts/v2v/anticipation/`). No annotation text is used.

### Anticipation-Guided Mode

Prompts are composed per chunk by `models/vid_gen/anticipation_conditioning.py`
from the `GlobalPrediction` fields (no annotation text, no prompt YAMLs):

```
"The video continues past this moment."          # continuation framing
+ "Overall: {event_prediction.event} {mishap}"   # global context, every chunk
+ interaction narration                          # "The person is pouring the
                                                 #  water..., then spilling..."
+ scene-graph narration (sg_chunked only)        # objects / relation deltas /
                                                 #  end-of-chunk relations
+ style suffix                                   # scripts.anticipation_guided.style_suffix
```

Negative prompts default to the Wan wrapper's built-in official negative
prompt unless `scripts.anticipation_guided.negative_prompt` overrides.
Interaction clauses are emitted verbatim as IntentAlign `events` (phrase +
chunk-local time-fraction window), so enabling the `intent_align` plugin in
a variant aligns cross-attention to the anticipated actions.
