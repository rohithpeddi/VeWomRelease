# Running Generation

Quick-reference for the video generation pipeline entry points. For architecture details, design principles, and backend internals, see [GENERATION.md](GENERATION.md).

> **Conda environments:** Use `vewom_gen` ([INSTALL_GENERATION.md](INSTALL_GENERATION.md)) or the per-backbone environments `vewom_wan`, `vewom_ltx`, `vewom_ltx25`, and `vewom_cosmos` ([INSTALL_GEN_SEPARATE.md](INSTALL_GEN_SEPARATE.md)).

> **Configuration-first:** Shared parameters live under `scripts:` in your config YAML, with common CLI overrides (`--config`, `--shard`, `--dataset`) accepted by the generation runners.

---

## Configuration

### Config files

```bash
# Cluster configs (parent + model-specific children)
configs/generation/generation_pragya.yaml        # Parent — shared settings, all models
configs/generation/generation_pragya_wan.yaml    # Wan2.2 only (I2V: wan22, V2V: wan22_vace)
configs/generation/generation_pragya_cosmos.yaml # Cosmos3-Super V2V (cosmos3_super)
configs/generation/generation_pragya_ltx.yaml    # LTX-2.3 only (I2V + V2V: ltx23)
configs/generation/generation_pragya_ltx25.yaml  # LTX-2.5 only (V2V + I2V: ltx25)
configs/generation/generation_anticipation_guided.yaml  # Anticipation-guided sweep (§3⅞)

# Workstation config
configs/generation/generation_utd.yaml
```

### Config inheritance (`_parent`)

Child config files use `_parent` to inherit all settings from a parent file and only override specific keys:

```yaml
# generation_pragya_wan.yaml — only ~20 lines
_parent: "generation_pragya.yaml"

scripts:
  generation:
    models: ["wan22"]
  generation_v2v:
    models: ["wan22_vace"]
```

The `_parent` path is resolved relative to the child file's directory. Deep-merge is applied: dict values are merged recursively, lists and scalars are replaced entirely. This means `scripts.run` (datasets, shard, dry_run, etc.) is inherited from the parent — only the `models` lists are overridden in the child.

### How to run any script

```bash
# Auto-detect config from conda env
python scripts/<script>.py

# Model-specific config (recommended)
python scripts/<script>.py configs/generation/generation_pragya_wan.yaml
python scripts/<script>.py configs/generation/generation_pragya_ltx.yaml

# All models (parent directly)
python scripts/<script>.py configs/generation/generation_pragya.yaml

# Explicit config (--config flag)
python scripts/<script>.py --config configs/generation/generation_utd.yaml
```

### Key config sections

```yaml
# Paths & datasets (in parent config)
model_dir: "/path/to/weights"
output_dir: "/path/to/VideoWorldOODCache"

datasets:
  captaincook:
    pnr_annotations: "annotations/captaincook_pnr.json"
    segments_root: "/path/to/VideoWorldOOD/segments/captaincook"
    pnr_frames_root: "/path/to/VideoWorldOOD/frames/captaincook"
  holoassist: ...
  oops: ...

# Generation model settings
generation:
  models: ["wan22", "ltx23"]
  default_prompt: "Continue the video naturally from this frame."
  skip_existing: true
  resolution:
    wan22: { width: 832, height: 480 }
    ltx23: { width: 768, height: 512 }
    wan22_vace: { width: 832, height: 480 }
```

### Script parameters (`scripts:` section)

All runtime parameters that were previously CLI flags now live under the `scripts:` section of the config YAML. Here are the key sub-sections:

```yaml
scripts:
  # Shared across all pipeline scripts
  run:
    datasets: ["captaincook", "holoassist", "oops"]
    dry_run: false
    skip_existing: true
    max_segments: null     # null = all, or integer for testing
    video_ids: null        # null = all, or list of video IDs to filter
    shard: null            # null or "N/M" (e.g. "0/4")
    backend: "native"     # "native" or "vllm-omni"
    tensor_parallel: 1

  # Per-script settings (override in child configs)
  generation:
    models: ["wan22", "ltx23"]

  generation_v2v:
    models: ["ltx23", "wan22_vace"]
    max_context_frames: null
    chunk_context_frames: 41       # must be ≡ 1 (mod 4)
    anchor_frames: 1
    prompt_style: "baseline"      # or "baseline_detailed" / "anticipated"
    generation_fps: "native"

  context_compression:
    vlm_model: null                # null = anticipation.vlm.model
    vlm_device: null               # null = anticipation.vlm.device

  sync_to_box:
    mode: "upload"
    workers: 4
    dry_run: false
    include_ext: null
    exclude_ext: null

  # Demo/test scripts also read their own sections:
  # diffusion_models (run_diffusion_models.py), qwen36 (run_qwen36.py),
  # wan22_i2v (run_wan22_i2v.py), test_all_models (test_all_models.py),
  # test_wan22_i2v (test_wan22_i2v.py)
```

---

## 1. Verify Bundled PNR Annotations

PNR annotations are included directly in the repository under `dataloader/annotations/`:

```bash
ls dataloader/annotations/{captaincook,holoassist,oops}_pnr.json
```

---

## 2. Extract PNR Frames

```bash
conda activate vewom_gen

# Extract frames for each dataset
python dataloader/preprocess/extract_pnr_frames.py --dataset captaincook --workers 4
python dataloader/preprocess/extract_pnr_frames.py --dataset holoassist --workers 4
python dataloader/preprocess/extract_pnr_frames.py --dataset oops --workers 4

# With explicit config
python dataloader/preprocess/extract_pnr_frames.py --dataset captaincook --workers 4 --config configs/generation/generation_pragya.yaml

# Limit / dry run
python dataloader/preprocess/extract_pnr_frames.py --dataset captaincook --limit 5
python dataloader/preprocess/extract_pnr_frames.py --dataset captaincook --dry-run
```

### Verify

```bash
ls /path/to/VideoWorldOOD/frames/captaincook/ood_captaincook_54_seg0_18p408_24p686/
```

---

## 3. I2V Generation (`run_generation.py`)

**Configure in YAML** — edit `scripts.run` and `scripts.generation` in the parent config, or use a model-specific child:

```yaml
# In parent config (generation_pragya.yaml):
scripts:
  run:
    datasets: ["oops"]              # which datasets to process
    dry_run: true                   # preview without generating
    max_segments: 1                 # smoke test (1 segment)
    video_ids: null                 # or ["video_42"] to filter
    shard: null                     # or "0/4" for sharding
```

**Run:**

```bash
# Wan2.2 only
python scripts/run_generation.py configs/generation/generation_pragya_wan.yaml

# LTX-2.3 only
python scripts/run_generation.py configs/generation/generation_pragya_ltx.yaml

# All models (parent config)
python scripts/run_generation.py configs/generation/generation_pragya.yaml
```

### Config Reference

| Config key | Default | Description |
|------------|---------|-------------|
| `scripts.run.datasets` | all three | `["captaincook", "holoassist", "oops"]` |
| `scripts.generation.models` | both | `["wan22", "ltx23"]` |
| `scripts.run.max_segments` | `null` (all) | Limit segments per dataset |
| `scripts.run.video_ids` | `null` (all) | List of video IDs to process (e.g. `["video_42"]`) |
| `scripts.run.dry_run` | `false` | Preview without generating |
| `scripts.run.skip_existing` | `true` | Skip already-generated outputs |
| `scripts.run.shard` | `null` | `"N/M"` for round-robin sharding |
| `scripts.run.backend` | `"native"` | `"native"` or `"vllm-omni"` |
| `scripts.run.tensor_parallel` | `1` | GPUs per model (vLLM-Omni only) |

### Filtering by Video ID

To run generation for a specific video (or set of videos), set `scripts.run.video_ids` in your config:

```yaml
scripts:
  run:
    datasets: ["captaincook"]
    video_ids:
      - "ood_captaincook_54"
      - "ood_captaincook_12"
```

This works across all pipeline scripts (`run_generation.py`, `run_generation_v2v.py`, `run_context_compression.py`). Set to `null` to process all videos.

### Multi-GPU Sharding

For sharding, pass `--shard k/M` on the CLI (or set `scripts.run.shard` in your config YAML):

```bash
# GPU 0: shard 0/4
CUDA_VISIBLE_DEVICES=0 python scripts/run_generation.py configs/generation/generation_pragya_wan.yaml --shard 0/4
# GPU 1: shard 1/4
CUDA_VISIBLE_DEVICES=1 python scripts/run_generation.py configs/generation/generation_pragya_wan.yaml --shard 1/4
```

---

## 3½. V2V Generation (`run_generation_v2v.py`)

**Configure in YAML** — shared settings in parent, model selection via child configs:

```yaml
# In parent config (generation_pragya.yaml):
scripts:
  run:
    datasets: ["oops"]
    dry_run: false
  generation_v2v:
    max_context_frames: null         # null = all, or integer to cap
```

**Run:**

```bash
# Wan2.2 VACE V2V
python scripts/run_generation_v2v.py configs/generation/generation_pragya_wan.yaml

# LTX-2.3 V2V
python scripts/run_generation_v2v.py configs/generation/generation_pragya_ltx.yaml

# All V2V models (parent config)
python scripts/run_generation_v2v.py configs/generation/generation_pragya.yaml
```

### Additional Config (V2V-specific)

| Config key | Default | Description |
|------------|---------|-------------|
| `scripts.generation_v2v.models` | `["ltx23", "wan22_vace"]` | Override in child config |
| `scripts.generation_v2v.max_context_frames` | `null` | Cap pre-PNR context (keeps the most recent frames) |
| `scripts.generation_v2v.chunk_context_frames` | `41` | Contiguous overlap/context per chunk. **Must be ≡ 1 (mod 4)** for latent-frame alignment; the driver rounds up if not |
| `scripts.generation_v2v.anchor_frames` | `1` | Leading real frames used as a persistent VACE identity anchor (`0` disables) |
| `scripts.generation_v2v.generation_fps` | `"native"` | Conditioning/generation cadence: `"native"` = model training fps (Wan 16, LTX 24), an int forces it, `null` keeps segment fps. Never upsamples above segment fps |
| `scripts.generation_v2v.prompt_style` | `"baseline"` | `"baseline"` / `"baseline_detailed"` (built prompt) or `"anticipated"` (per-chunk prompts from `anticipation/textual/` JSONs; segments without a JSON are skipped — generate the JSONs with `--export-textual`, see §3⅞) |

> **Output fps changed.** With `generation_fps: "native"`, Wan V2V outputs are
> written at **16 fps** (real-time duration preserved). If downstream tooling
> assumes 30 fps, set `generation_fps: null` or adapt the consumer.

> **Output layout.** V2V outputs are grouped by prompt style:
> `<output_dir>/v2v/<prompt_style>/<model>/<dataset>/<segment>.mp4`
> (e.g. `v2v/baseline/wan22_vace/oops/...`).

> **Two extra behaviors:** `run_generation_v2v.py` also accepts a
> `--shard N/M` CLI flag (overrides `scripts.run.shard`), and it shuffles
> work items so parallel machines sharing `skip_existing: true` balance
> load naturally.

---

## 3⅝. V2V Quality Plugins (TeDiO, FreeLong, BachVid, RIFLEx)

> **Full plugin reference:** see [GENERATION_PLUGINS.md](GENERATION_PLUGINS.md)
> for how each plugin works, its mechanism, and its caveats. This section
> is the operational how-to-run.

### Quick Start

```bash
conda activate vewom_gen

# Plugins are ENABLED by default in generation.plugins config.
# Just run V2V generation normally:
python scripts/run_generation_v2v.py configs/generation/generation_pragya_wan.yaml

# To run WITHOUT plugins (baseline), set all plugins to enabled: false
# in configs/generation/generation_pragya.yaml under generation.plugins
```

### Plugin Reference

| Plugin | What it fixes | Overhead | Default | Activates when |
|--------|---------------|----------|---------|----------------|
| **TeDiO** | Motion jitter / flickering | ~10% | ✅ Enabled | Always |
| **FreeLong** | Long-range temporal drift | — | ⚠️ Deprecated | Removed 2026-07-20 (moved to `plugins/deprecated/`) |
| **BachVid** | Character identity drift across chunks | ~5-8% | ✅ Enabled | **Multi-chunk only** |
| **RIFLEx** | Motion repetition on extrapolation | 0% | ✅ Enabled | **Only >81 frames** (else dormant) |
| **IntentAlign** | Prompted events ignored / mis-ordered | ~10-15% | ❌ Disabled | Run the diagnostic first (see §3⅔) |
| **UGFuture** | Consistency priors fighting legit motion | ~1% | ❌ Disabled | Config default `mode: guide`; use `mode: diagnose` to (re)calibrate; guide needs sequential CFG |
| **MemAlign** | Cross-chunk forgetting / revisit drift | ~10-14% (guide) | ❌ Disabled | **Multi-chunk only**; config default `mode: guide`; use `mode: diagnose` to calibrate `gate_s0` |
| **MixExperts** | Mode collapse across sampled futures | ~0% | ❌ Disabled | Repulsion needs batch ≥ 2 (chunk 0); CADS works everywhere |

Two behaviors to know before you interpret results:

- **RIFLEx is dormant in the default pipeline.** It only engages when a chunk
  exceeds the model's native 81-frame length. At ≤81 frames it detects "no
  extrapolation" and skips — leaving it enabled is free and harmless.
- **BachVid needs more than one chunk** to show any effect (it caches identity
  in chunk 0 and injects it in chunks 1+). On a short, single-call segment it
  only caches. Ablate it on a segment with a post-PNR clip ≳ 2.5 s.
- **FreeLOC/LVSA are retired** (2026-07-20) — they only ran at reduced
  resolution and the low-res runs underperformed. See
  [OLD_GENERATION_PLUGINS.md](OLD_GENERATION_PLUGINS.md).
- **UGFuture and MemAlign are diagnose-first plugins** (the IntentAlign
  discipline), though the shipped config now defaults both to
  `mode: "guide"` so their ablation arms actually edit latents. When
  (re)calibrating, run them in `mode: "diagnose"` on 2-3 multi-chunk
  segments, inspect the npz dumps under `outputs/ug_future_diagnostics/` /
  `outputs/memalign_diagnostics/`, calibrate (`gate_s0` from MemAlign's
  gate-pass curve; check UGFuture's maps against known artifacts), and only
  then switch back to `mode: "guide"`. Diagnose mode never edits latents.
- **MemAlign needs more than one chunk** (chunk 0 only fills its memory
  bank), and like BachVid it relies on the persistent PluginStack.
- **MixExperts' repulsion only engages on batched samples**
  (`num_videos_per_prompt ≥ 2`), which the VACE conditioning path supports
  only while all samples share identical context — i.e. chunk 0. Its CADS
  condition-annealing half works on ordinary single-sample runs and is the
  lever for seed-to-seed diversity across separate branch runs.

### Plugin Config Reference

All plugin settings live under `generation.plugins` in your config YAML
(see [generation_pragya.yaml](../configs/generation/generation_pragya.yaml)):

```yaml
generation:
  plugins:
    tedio:
      enabled: true
      smoothness_sigma: 3.0           # Temporal attention bandwidth (latent frames)
      correction_alpha: 0.1           # Latent correction strength (0-1)
      threshold: 0.3                  # Correct when smoothness D(A) < threshold
      active_step_range: [0.15, 0.85] # Active denoising step fraction
      target_layers: "all"            # "all" or list of block indices

    # freelong: DEPRECATED 2026-07-20 — code moved to
    #   models/vid_gen/plugins/deprecated/freelong.py; no enabled config
    #   block ships (disabled since 2026-07-15 for quality regression).

    bachvid:
      enabled: true
      cache_layers: "auto"            # "auto" = first/last 25% of blocks, or a list
      cache_every_n_steps: 3
      anchor_frame_count: 1           # Leading LATENT frames to lock (frame 0)
      injection_strength: 0.7         # Blend factor (0-1)
      move_cache_to_cpu: true         # Offload cache between chunks

    riflex:
      enabled: true
      k: "auto"                       # Intrinsic frequency index ("auto" or int)
      safety_factor: 0.9              # Keep within 90% of one period

    intent_align:                     # Test-time optimization (experimental)
      enabled: false
      mode: "guide"                   # "guide" or "diagnose"
      query_blocks: 6                 # Shallow DiT blocks used as the probe
      guidance_lr: 0.1                # Latent step on RMS-normalized gradient
      inner_steps: 1
      every_n_steps: 2                # Guide every Nth denoising step
      active_step_range: [0.0, 0.5]   # Early steps only
      w_salience: 1.0                 # Event-token salience loss weight
      w_ordering: 0.5                 # Temporal-window ordering loss weight
      salience_top_frac: 0.02
      max_auto_terms: 8               # Keyword fallback when no events exist
      spatial_pool: 4                 # Probe query pooling (memory bound)
      probe_heads: 16                 # Heads probed (0 = all)
      bidirectional: false            # Also nudge prompt_embeds (experimental)
      embed_lr: 0.001
      cfg_branch: "first"
      diagnostic_dir: "outputs/intent_attn_diagnostics"

    # freeloc / lvsa: retired 2026-07-20 — reduced-resolution only,
    # underperformed. Configs archived in OLD_GENERATION_PLUGINS.md.

    ug_future:                        # Model-intrinsic uncertainty (experimental)
      enabled: false
      mode: "guide"                   # "diagnose" (dump maps) or "guide"
      cfg_rescale: false              # per-region CFG actuator (guide mode)
      omega_min: 0.6                  # effective-scale ratio bounds
      omega_max: 1.2
      tedio_gating: true              # per-frame TeDiO alpha gate (guide mode)
      conflict_step_range: [0.1, 0.9]
      xhat_var_step_range: [0.4, 0.95]
      conflict_ema: 0.7
      w_xhat: 0.6                     # fusion weights for the U map
      w_tedio: 0.4
      diagnostic_dir: "outputs/ug_future_diagnostics"

    memalign:                         # Cross-chunk memory TTO (experimental)
      enabled: false
      mode: "guide"                   # "diagnose" (calibrate!) or "guide"
      probe_blocks: [2, 4]            # shallow attn1 blocks to cache/probe
      probe_heads: 8
      spatial_pool: 4
      bank_capture_every_n: 4
      bank_step_range: [0.0, 0.55]
      guidance_lr: 0.05
      every_n_steps: 2
      active_step_range: [0.0, 0.5]
      topk: 8
      tau: 0.07
      gate_s0: 0.55                   # calibrate from diagnose dumps
      gate_beta: 0.03
      gate_s0_age_ramp: 0.02
      mutual_match: true
      motion_exclude_frac: 0.25       # never anchor high-motion tokens
      keep_last_chunks: 3
      move_bank_to_cpu: true
      diagnostic_dir: "outputs/memalign_diagnostics"

    mix_experts:                      # Multi-future diversity (experimental)
      enabled: false
      repulsion_strength: 0.05        # batched particle repulsion (B >= 2)
      rbf_bandwidth: "auto"
      active_step_range: [0.05, 0.6]
      every_n_steps: 1
      cads_enabled: true              # condition annealing (any batch size)
      cads_anneal_end: 0.4
      cads_noise_scale: 0.1
      cads_rescale: true
```

### Measuring each plugin's influence (ablation)

`scripts/run_plugin_ablation.py` generates the **same real segment(s)** with
no plugins (baseline), each plugin individually, and all plugins together, so
you can compare their visual and timing effect on identical inputs. This is
the recommended way to understand what each plugin actually does.

```bash
conda activate vewom_gen

# Ablate all plugins on the first segment of one dataset (full quality)
python scripts/run_plugin_ablation.py \
    configs/generation/generation_pragya_wan.yaml \
    --datasets captaincook --num-segments 1

# A specific video, only some plugins, at reduced resolution (much faster)
python scripts/run_plugin_ablation.py \
    configs/generation/generation_pragya_wan.yaml \
    --video-ids ood_captaincook_54 \
    --plugins tedio,freelong,bachvid \
    --width 480 --height 272

# Baseline + single-plugin only (skip the all-enabled variant)
python scripts/run_plugin_ablation.py \
    configs/generation/generation_pragya_wan.yaml --no-all
```

**Outputs** land side by side for direct comparison:

```
<output_dir>/plugin_ablation/<dataset>/<segment>/
    baseline.mp4      # no plugins
    tedio.mp4         # TeDiO only
    bachvid.mp4       # BachVid only
    riflex.mp4        # RIFLEx only (≈ baseline at native length — expected)
    all.mp4           # every default-enabled plugin
summary.json          # per-variant timings + overhead-vs-baseline table
```

The script uses the **real chunked V2V pipeline** (native fps, mod-4 context,
per-chunk hand-off), loads the model once, and prints an overhead table. It
warns when a segment is single-chunk (so you know BachVid won't be exercised).

| Flag | Default | Purpose |
|------|---------|---------|
| `--datasets a,b` | `scripts.run.datasets` | Which datasets to pull segments from |
| `--num-segments N` | `1` | Segments per dataset (runtime ≈ N × #variants × one gen) |
| `--video-ids id1,id2` | all | Restrict to specific videos |
| `--plugins a,b,c` | all three (riflex, tedio, bachvid) | Which plugins to ablate individually |
| `--width/--height` | model resolution | Shrink for a fast preview |
| `--no-all` | off | Skip the all-plugins-enabled variant |
| `--model` | `wan22_vace` | V2V model |
| `--seed` | `generation.seed` | Base seed (same across variants for fair comparison) |

**What to look for per plugin:**

| Compare against baseline | Plugin | Expected visible difference |
|--------------------------|--------|-----------------------------|
| `tedio.mp4` | TeDiO | less frame-to-frame flicker / jitter |
| `bachvid.mp4` | BachVid | character/background holds across chunk seams (needs multi-chunk) |
| `riflex.mp4` | RIFLEx | ≈ baseline unless generating >81 frames/chunk |
| `all.mp4` | combined | the shipped default; the target quality |

Like IntentAlign, the experimental plugins are excluded from the default
ablation set — ablate them explicitly (guide modes; multi-chunk segments
for MemAlign):

```bash
python scripts/run_plugin_ablation.py \
    configs/generation/generation_pragya_wan.yaml \
    --plugins memalign,ug_future,mix_experts \
    --datasets captaincook --num-segments 1
```

For MemAlign specifically, compare four arms before adopting it:
baseline / bachvid-only / memalign-only / bachvid+memalign — its goal
overlaps BachVid's and the right composition is an empirical question.

### Smoke test (synthetic, no dataset)

`test_plugins_gpu.py` runs each plugin on synthetic frames — a fast "does it
crash / how much overhead" check. It only exercises **chunk 0**, so it does
not test BachVid injection or chunk transitions; use the ablation script for
that.

```bash
python scripts/test_plugins_gpu.py configs/generation/generation_pragya_wan.yaml
python scripts/test_plugins_gpu.py --plugins tedio,riflex      # specific ones
python scripts/test_plugins_gpu.py --width 416 --height 240    # faster
```

### CPU unit tests

```bash
# No GPU needed — validates plugin math and token-alignment logic:
pytest models/vid_gen/plugins/tests/test_plugins.py -v
```

### Tuning Tips

- **Reduce overhead**: disable whichever default plugin you don't need if
  compute-bound (BachVid and TeDiO carry the only per-step cost; RIFLEx is
  dormant at ≤81 frames).
- **Character drift**: raise `bachvid.injection_strength` toward `1.0`; lower it
  (~`0.4`) if later chunks look frozen.
- **Motion jitter**: lower `tedio.threshold` (e.g. `0.2`) or raise
  `correction_alpha` (e.g. `0.2`) to correct more aggressively.
- **Verify a plugin is actually firing**: check the run log — each plugin logs
  its resolved geometry on setup (`latent frames=21, tokens/frame=1560`) and
  warns once if token alignment fails. If a plugin does nothing, the log says why.
- **RIFLEx**: free — leave enabled; it self-activates only when extrapolating.

---

## 3⅔. IntentAlign — Test-Time Intention Alignment (experimental)

> **Full mechanism reference:** [GENERATION_PLUGINS.md](GENERATION_PLUGINS.md)
> §IntentAlign. This section is the operational how-to-run.

IntentAlign is a **test-time optimization** plugin: at selected denoising
steps it takes gradient steps on the *generated-region latents* so that the
prompt's intention tokens (the anticipated events) achieve salient,
correctly-ordered cross-attention. No weights are trained. It only works on
the **native `wan22_vace` backend** (not vLLM-Omni, not the closed
RunningHub APIs).

### Step 0 — Provide intention events (optional but recommended)

Per-chunk event windows come from, in priority order:

1. an explicit `events` list on an anticipation-JSON prompt entry
   (`anticipation/textual/<ds>/<segment>_anticipation.json`, key per entry:
   `events: [{"phrase": ..., "start": 0.0, "end": 0.5}, ...]`, fractions of
   the chunk's generated span);
2. **derived automatically** from the world-state JSON's
   `predicted_continuation` (+10s/+20s/+30s anchors) — produced by:

   ```bash
   python scripts/run_context_compression.py configs/generation/generation_pragya.yaml
   ```

3. fallback: content-word keywords from the prompt (salience loss only, no
   temporal ordering).

### Step 1 — Run the diagnostic (go/no-go)

Before enabling guidance, check that Wan's cross-attention actually
localizes intention semantics on your data:

```bash
conda activate vewom_gen

python scripts/run_intent_attn_diagnostic.py \
    configs/generation/generation_pragya_wan.yaml \
    --datasets captaincook --num-segments 1

# Faster preview at reduced resolution
python scripts/run_intent_attn_diagnostic.py \
    configs/generation/generation_pragya_wan.yaml \
    --video-ids ood_captaincook_54 --width 480 --height 272

# Re-summarize existing dumps (no GPU needed)
python scripts/run_intent_attn_diagnostic.py --summarize-only \
    <output_dir>/intent_attn_diagnostics/<dataset>/<segment>
```

It runs one single-call generation with the plugin in `diagnose` mode
(capture-only) and prints, per event: **peak/uniform ratio** (how localized
in time), **temporal entropy** (1.0 = uniform), **window mass** (attention
inside the expected window), and pairwise **order agreement**. Rule of
thumb: peak/uniform ≥ 3 and entropy ≤ 0.85 on most events → guide mode is
viable; near-uniform profiles → leave it disabled (there is no signal to
amplify).

Dumps land in
`<output_dir>/intent_attn_diagnostics/<dataset>/<segment>/` as
`intent_attn_chunk*.npz` + `.json` + `summary.json`.

### Step 2 — Enable guidance

```yaml
generation:
  plugins:
    intent_align:
      enabled: true
      mode: "guide"
```

then run V2V generation normally (§3½). `prompt_style: "anticipated"` gives
the most meaningful intention tokens, but `baseline` prompts work via the
keyword fallback. Check the run log for
`IntentAlign: setup ok (mode=guide, N groups from events, ...)` — if the
plugin cannot resolve tokens/geometry it deactivates with a warning instead
of failing the run. On OOM it disables itself for the remainder of the
chunk; reduce `query_blocks` or resolution if that happens.

### Ablate it

`run_plugin_ablation.py` excludes IntentAlign from the default set — ablate
it explicitly:

```bash
python scripts/run_plugin_ablation.py \
    configs/generation/generation_pragya_wan.yaml \
    --plugins intent_align --datasets captaincook --num-segments 1
```

---

## 3⅞. Anticipation-Guided Generation (`run_generation_anticipation_guided.py`)

> **Architecture reference:** [GENERATION.md §Anticipation-Guided Generation](GENERATION.md#anticipation-guided-generation)
> — conditioning settings, prediction discovery, chunk planning, prompt
> composition. This section is the operational how-to-run.

Conditions Wan-VACE V2V generation on the anticipation pipeline's
`GlobalPrediction` JSONs, at three levels of structure, crossed with plugin
combinations:

The **three canonical model variants** (config default — every arm runs
with the generation plugins on, `variants: ["all"]`):

| Setting | Script | Conditioning |
|---------|--------|-------------|
| `baseline` | sweep driver only | Plugins only — built baseline prompt, no prediction text (control) |
| `detection_text` | `run_generation_detection_text.py` | Plugins + Early-Detection mishap clause, single prompt |
| `anticipation_text` | sweep driver only | Plugins + condensed L1+L2+L3 narrative, single prompt |

Finer-grained anticipation settings (level ablations):

| Setting | Script | Conditioning |
|---------|--------|-------------|
| `event_text` | `run_generation_event_text.py` | L1 event sentence, single prompt |
| `interaction_chunked` | `run_generation_interaction_chunked.py` | L2 interactions → per-chunk prompts (+ optional phase-aligned chunk boundaries) |
| `sg_chunked` | `run_generation_sg_chunked.py` | L2 + L3 scene-graph narration per chunk |
| any of the above (sweep) | `run_generation_anticipation_guided.py` | `--conditioning` list × `--variants` plugin combos, one model load |

### Prerequisite — prediction JSONs

The anticipation pipeline's per-segment predictions must be reachable. They
are searched under (first hit wins):

```
{predictions_root}/{method}/{model}/{dataset}/{stem}.json      # explicit root
<output_dir>/TextualAnticipations/Predictions/...              # synced from Box
<output_dir>/anticipation/{agent,zero_shot}/...                # local VLM runs
<output_dir>/api_anticipation/{agent,zero_shot}/...            # API runs
```

Produce them with `run_anticipation.py` / `run_api_anticipation.py` (see
[RUN_ANTICIPATION.md](RUN_ANTICIPATION.md)), or pull them down with
`sync_textual_predictions_to_box.py --mode download`. Segments without a
prediction are skipped with a warning.

### Configure in YAML

`configs/generation/generation_anticipation_guided.yaml` inherits
`generation_pragya_wan.yaml` and adds:

```yaml
scripts:
  anticipation_guided:
    predictions_root: "/path/to/OUTPUTS/VideoWorldOODAnticipation/anticipation"  # null → search <output_dir> defaults above
    predictions_source: "textual"    # "textual" → only TextualAnticipations/Predictions; "all" → also anticipation/api_anticipation caches
    method: "agent"                  # agent | zero_shot
    anticipation_model: "internvl35"     # VLM key; "*" or null = any
    conditioning: ["baseline", "detection_text", "anticipation_text"]
    chunk_policy: "interaction"      # fixed | interaction (phase-aligned)
    min_chunk_frames: 16
    variants:                        # plugin combos (ablation spec syntax)
      - "all"
    include_mishap: true
    style_suffix: "Realistic video, natural human motion, ..."
    negative_prompt: null            # null → Wan built-in default
    num_segments: 0                  # 0 = all
    output_subdir: "anticipation_guided"
    layout: "method"                 # method | segment
```

### Run

```bash
conda activate vewom_gen

# Preview prompts + chunk plans first — CPU only, no model load
python scripts/run_generation_anticipation_guided.py \
    configs/generation/generation_anticipation_guided.yaml --dry-run

# Full sweep (all conditioning settings × all variants), 2-segment smoke test
python scripts/run_generation_anticipation_guided.py \
    configs/generation/generation_anticipation_guided.yaml \
    --datasets captaincook --num-segments 2

# One setting via its wrapper, explicit plugin combos
python scripts/run_generation_sg_chunked.py \
    configs/generation/generation_anticipation_guided.yaml \
    --chunk-policy interaction --variants baseline,tedio+bachvid,all

# Restrict to specific videos / shard across GPUs (pin the iteration!)
CUDA_VISIBLE_DEVICES=0 python scripts/run_generation_anticipation_guided.py \
    configs/generation/generation_anticipation_guided.yaml \
    --conditioning interaction_chunked --shard 0/2 --iteration 1
CUDA_VISIBLE_DEVICES=1 python scripts/run_generation_anticipation_guided.py \
    configs/generation/generation_anticipation_guided.yaml \
    --conditioning interaction_chunked --shard 1/2 --iteration 1
```

### CLI flags

CLI flags override the `scripts.anticipation_guided` config section:

| Flag | Default | Purpose |
|------|---------|---------|
| `--conditioning a,b` | config / `all` | Sweep driver only (wrappers pin it) |
| `--variants specs` | config | Plugin combos: `baseline`, `all`, names, `+`-joined |
| `--memalign-mode` | config (`guide`) | Override `memalign.mode` for this run (`guide`/`diagnose`) |
| `--intent-align-mode` | config (`guide`) | Override `intent_align.mode` for this run (`guide`/`diagnose`) |
| `--ug-future-mode` | config (`guide`) | Override `ug_future.mode` for this run (`guide`/`diagnose`) |
| `--chunk-policy` | config (`interaction`) | `fixed` or `interaction` phase-aligned boundaries |
| `--anticipation-method` | `agent` | Prediction method folder (`agent` / `zero_shot`) |
| `--anticipation-model` | `internvl35` | VLM key of predictions; `*` = any |
| `--predictions-root` | null | Explicit prediction tree root |
| `--datasets a,b` | `scripts.run.datasets` | Datasets to process |
| `--num-segments N` | config (`0` = all) | Segments per dataset |
| `--video-ids id1,id2` | all | Restrict to specific videos |
| `--shard k/M` | null | Round-robin sharding (needs `--iteration` under method layout) |
| `--skip-existing` | off | Resume interrupted runs (pair with `--iteration`) |
| `--layout` | `method` | `method` = per-variant iteration tree; `segment` = side-by-side comparison |
| `--iteration N` | auto-increment | Pin the iteration folder |
| `--width/--height` | model resolution | Shrink for a fast preview |
| `--seed` | `generation.seed` | Base seed (chunk N uses `seed + N`) |
| `--dry-run` | off | Print prompts/chunk plans, skip generation |
| `--export-textual` | off | Also write `anticipation/textual/` JSONs (below) |

### Outputs

```
# --layout method (default; generation-testing/Box tree)
<output_dir>/anticipation_guided/<conditioning>/<variant>/<iteration>/<dataset>/
    <segment>.mp4
    <segment>_prompts.json      # exact prompts, chunk sizes, source prediction

# --layout segment (side-by-side comparison)
<output_dir>/anticipation_guided/<dataset>/<segment>/
    <conditioning>__<variant>.mp4
    <conditioning>__<variant>_prompts.json

<output_dir>/anticipation_guided/summary_<timestamp>.json
```

The driver prints the same machine-parseable `TIMING | variant=... |
dataset=... | ...` lines as `run_plugin_ablation.py` (variant field:
`<conditioning>.<variant>`), so `summarize_generation_testing.py` can
consume the logs.

### Exporting textual-anticipation JSONs (`--export-textual`)

Writes the built per-chunk prompts as
`<output_dir>/anticipation/textual/<dataset>/<segment>_anticipation.json` —
the file `run_generation_v2v.py` reads under `prompt_style: "anticipated"`
(previously there was no writer for these in the repo). Requires exactly
one conditioning mode; combine with `--dry-run` for a CPU-only prompt
writer, and use `--chunk-policy fixed` so the exported chunk windows match
the V2V pipeline's fixed 40-frame chunks:

```bash
python scripts/run_generation_sg_chunked.py \
    configs/generation/generation_anticipation_guided.yaml \
    --chunk-policy fixed --export-textual --dry-run

# then consume via the standard V2V pipeline:
#   scripts.generation_v2v.prompt_style: "anticipated"
python scripts/run_generation_v2v.py configs/generation/generation_pragya_wan.yaml
```

---

## 3¾. vLLM-Omni Backend

Set `scripts.run.backend: "vllm-omni"` in the config:

```yaml
scripts:
  run:
    backend: "vllm-omni"
    tensor_parallel: 2
```

```bash
CUDA_VISIBLE_DEVICES=0,1 python scripts/run_generation_v2v.py configs/generation/generation_pragya.yaml
```

### Multi-GPU Deployment Patterns

```bash
# Pattern A: Data-Parallel (max throughput)
CUDA_VISIBLE_DEVICES=0 python scripts/run_generation_v2v.py configs/generation/generation_pragya_wan.yaml --shard 0/4
CUDA_VISIBLE_DEVICES=1 python scripts/run_generation_v2v.py configs/generation/generation_pragya_wan.yaml --shard 1/4
CUDA_VISIBLE_DEVICES=2 python scripts/run_generation_v2v.py configs/generation/generation_pragya_wan.yaml --shard 2/4
CUDA_VISIBLE_DEVICES=3 python scripts/run_generation_v2v.py configs/generation/generation_pragya_wan.yaml --shard 3/4

# Pattern B: TP + DP Hybrid (backend: "vllm-omni", tensor_parallel: 2)
CUDA_VISIBLE_DEVICES=0,1 python scripts/run_generation_v2v.py configs/generation/generation_pragya_wan.yaml --shard 0/2
CUDA_VISIBLE_DEVICES=2,3 python scripts/run_generation_v2v.py configs/generation/generation_pragya_wan.yaml --shard 1/2

# Pattern C: Full TP (lowest latency, tensor_parallel: 4)
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/run_generation_v2v.py configs/generation/generation_pragya.yaml
```

### vLLM-Omni Config

```yaml
generation:
  vllm_omni:
    tensor_parallel_size: 1
    vae_use_tiling: true
    vae_use_slicing: true
    # cache_backend: "cache_dit"     # ~1.5x speedup
    # cache_strategy: "dbcache"
    # cfg_parallel: false
    # gpu_ids: [0, 2, 3]            # Skip GPU 1 (used by VLM)
    model_classes:
      ltx23: "LTX2ImageToVideoPipeline"
      wan22: "Wan2.2-I2V-A14B-Diffusers"
      wan22_vace: "Wan2.1-VACE-14B-diffusers"
```

### Installation

```bash
# In the unified vewom_gen env (see INSTALL_GENERATION.md §9):
conda activate vewom_gen
pip install vllm-omni==0.18.0 --no-deps
pip install cache-dit==1.3.0 --no-deps

# Or use the dedicated per-model environments (vewom_wan / vewom_ltx)
# with vllm==0.21.0 + vllm-omni==0.20.0 — see INSTALL_GEN_SEPARATE.md.
```

---

## 4. Verify Model Weights

**Configure in YAML:**

```yaml
scripts:
  test_all_models:
    models: ["wan22-i2v"]           # or ["all"], ["ltx23"], etc.
```

**Run:**

```bash
python scripts/test_all_models.py configs/generation/generation_pragya.yaml
```

To list available models, set `models: ["list"]` in the config.

| Key | Model | VRAM |
|-----|-------|------|
| `wan22-i2v` | Wan2.2-I2V-A14B | ~80 GB |
| `ltx23` | LTX-2.3 | ~24 GB |
| `cogview4` | CogView4-6B | ~12 GB |
| `flux2` | FLUX.2-dev | ~64 GB |
| `qwen-image-edit` | Qwen-Image-Edit-2511 | ~28 GB |
| `qwen36` | Qwen3.6-35B-A3B | multi-GPU |

> Note: the smoke tests do not cover `wan22_vace` — its weights
> (`Wan2.1-VACE-14B-diffusers`) are exercised directly by
> `run_generation_v2v.py` / `run_plugin_ablation.py`.

---

## 5. Upload to Box

**Configure in YAML:**

```yaml
scripts:
  sync_to_box:
    mode: "upload"          # "upload", "download", or "sync"
    workers: 4
    dry_run: false
    include_ext: null       # or "mp4" to upload only videos
    exclude_ext: null

# Also requires:
box_cache_dir:
  root: "<YOUR_BOX_FOLDER_ID>"
  box_cred_path: "/path/to/box_cred.json"
```

**Run:**

```bash
# Dry run
# (set scripts.sync_to_box.dry_run: true)
python scripts/sync_generation_to_box.py configs/generation/generation_pragya.yaml

# Upload all
# (set dry_run: false)
python scripts/sync_generation_to_box.py configs/generation/generation_pragya.yaml

# Upload only videos
# (set include_ext: "mp4")
python scripts/sync_generation_to_box.py configs/generation/generation_pragya.yaml

# Download from Box
# (set mode: "download")
python scripts/sync_generation_to_box.py configs/generation/generation_pragya.yaml

# Replace files that changed in place (e.g. after conform_generated_videos.py
# re-encoded every mp4): a plain upload only pushes paths ABSENT from Box, so
# a size-mismatched file is otherwise left stale forever. --replace-changed
# uploads a new Box version for each of them (old version kept in history).
python scripts/sync_generation_to_box.py configs/generation/generation_pragya_wan.yaml --replace-changed

# Sync Cosmos3 / LTX-2.5 trees similarly via their model configs:
python scripts/sync_generation_to_box.py configs/generation/generation_pragya_cosmos.yaml --replace-changed
python scripts/sync_generation_to_box.py configs/generation/generation_pragya_ltx25.yaml --replace-changed
```

Per-model output trees and their Box subfolders (under `box_cache_dir.root`):

| Model | Local tree | Box folder | Config key |
|---|---|---|---|
| wan22 | `OUTPUTS/VideoWorldOOD/VideoGeneration/paper_ablation` | `paper_ablation` | `sync_to_box.local_dir` + `subdirs` in `generation_pragya_wan.yaml` |
| cosmos3 | `OUTPUTS/VideoGeneration/anticipation_guided_cosmos3` | `paper_ablation_cosmos3` | `subdirs` (filter `no_run_json`) in `generation_pragya_cosmos.yaml` |
| cosmos3 | `OUTPUTS/VideoGeneration/plugin_ablation_cosmos3` | `plugin_ablation_cosmos3` | same |
| ltx25 | `OUTPUTS/VideoGeneration/anticipation_guided_ltx25`, `plugin_ablation_ltx25` | `paper_ablation_ltx25`, `plugin_ablation_ltx25` | `generation_pragya_ltx25.yaml` |

`scripts.sync_to_box.local_dir` overrides `output_dir` for the sync only; use it
when a tree lives outside the generation output root (the wan22 tree does).

---

## 6. Checking Progress

```bash
# From manifest
python -c "import json; m=json.load(open('<output_dir>/generation_manifest.json')); print(f'{len(m)} videos generated')"

# Count files
find <output_dir>/i2v/wan22 -name "*.mp4" | wc -l
find <output_dir>/v2v/baseline/wan22_vace -name "*.mp4" | wc -l

# V2V manifest
python -c "import json; m=json.load(open('<output_dir>/v2v_generation_manifest.json')); print(f'{len(m)} videos generated')"
```

---

## End-to-End Workflow

```bash
conda activate vewom_gen

# 1. Verify bundled PNR annotations
ls dataloader/annotations/oops_pnr.json

# 2. Extract frames
python dataloader/preprocess/extract_pnr_frames.py --dataset oops --workers 4

# 3. Edit parent config: set scripts.run.dry_run: true, then dry-run:
python scripts/run_generation.py configs/generation/generation_pragya_wan.yaml

# 4. Edit parent config: set dry_run: false, then generate:
python scripts/run_generation.py configs/generation/generation_pragya_wan.yaml

# 5. V2V generation:
python scripts/run_generation_v2v.py configs/generation/generation_pragya_ltx.yaml

# 6. Upload (set scripts.sync_to_box.dry_run first to preview):
python scripts/sync_generation_to_box.py configs/generation/generation_pragya.yaml
```

---

# Context Compression

Compress pre-PNR video context into world-state JSONs
(`*_state.json` + `*_keyframes.json` under `<output_dir>/anticipation/state/<dataset>/`).
The VLM is purely observational — no error hints, no annotation leakage.

**Configure in YAML:**

```yaml
scripts:
  run:
    datasets: ["captaincook", "holoassist", "oops"]
    dry_run: false
    shard: null              # or "0/4" for sharding
  context_compression:
    vlm_model: null          # null = use anticipation.vlm.model
    vlm_device: null         # null = use anticipation.vlm.device (cuda:1)
```

**Run:**

```bash
python scripts/run_context_compression.py configs/generation/generation_pragya.yaml
```

## GPU Allocation Quick Reference

| GPUs | Config settings |
|------|-----------------|
| **2** | `vlm_device: "cuda:1"` |
| **3** | `vlm_device: "cuda:2"`, `backend: "vllm-omni"`, `tensor_parallel: 2` |
| **4** | `vlm_device: "cuda:3"`, `backend: "vllm-omni"`, `tensor_parallel: 3` |

## Anticipation Config

```yaml
generation:
  anticipation:
    state_memory: "vlm"
    vlm:
      model: "qwen25_vl_7b"
      device: "cuda:1"
      available_models:
        - "qwen25_vl_7b"
        - "qwen36"
        - "keyevl"
        - "internvl35"
        - "internvl"
        - "llava_ov"
        - "ovis"
    chunk_duration_seconds: 10
    visual_prefix_seconds: 3
    max_analysis_keyframes: 6
    cache_state_summaries: true
```

---

## Troubleshooting

```bash
# "Model weights not found"
ls /path/to/weights/Wan2.2-I2V-A14B/
ls /path/to/weights/Wan2.1-VACE-14B-diffusers/   # wan22_vace (V2V)
ls /path/to/weights/LTX-2.3/

# "Annotation file not found" — check datasets.<name>.pnr_annotations points to dataloader/annotations/
ls dataloader/annotations/captaincook_pnr.json

# "No frames found"
python dataloader/preprocess/extract_pnr_frames.py --dataset captaincook --workers 4

# "ltx-pipelines not found"
git clone https://github.com/Lightricks/LTX-2.git
cd LTX-2 && uv sync && source .venv/bin/activate

# GPU OOM
# Wan 2.2: ~80 GB, LTX 2.3: ~24 GB
# Use model-specific configs to run one model at a time:
python scripts/run_generation.py configs/generation/generation_pragya_ltx.yaml
nvidia-smi  # check usage

# Reprocess a dataset
rm -rf <output_dir>/i2v/wan22/oops/          # I2V
rm -rf <output_dir>/v2v/baseline/wan22_vace/oops/   # V2V
# Set scripts.run.skip_existing: false in parent config, then re-run
python scripts/run_generation.py configs/generation/generation_pragya_wan.yaml
```
