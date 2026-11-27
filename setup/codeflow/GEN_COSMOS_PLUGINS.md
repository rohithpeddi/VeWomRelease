# Cosmos3-Super (64B) & Plugins — End-to-End Tensor Flow and Architectural Walkthrough

This document details the exact tensor flow, data structures, intermediate shapes, and
lifecycle transformations for the **NVIDIA Cosmos3-Super (64B Mixture-of-Transformers /
MoT)** video-continuation pipeline and its specialised **Cosmos3 plugin ports**.

**Provenance of the numbers below**

| Marker | Meaning |
| :--- | :--- |
| *(measured)* | Introspected from the real checkpoint on 2026-08-13 and frozen into `models/vid_gen/plugins/cosmos_plugins/cosmos3_arch.json` (diffusers 0.39.0). Authoritative. |
| *(repo)* | Read out of `models/vid_gen/cosmos3_super.py`, `cosmos3_prompt.py`, `plugins/cosmos_plugins/*`, `configs/all_models/cosmos3_super.yaml`. Authoritative. |
| *(upstream)* | Behaviour of `diffusers.Cosmos3OmniPipeline` internals that this repo calls but does not introspect. Flagged individually where the exact mechanism is not verified here. |

---

## 1. System Dimensions & Geometry Reference

* **Checkpoint** *(repo)*: `nvidia/Cosmos3-Super`, ~133 GB BF16 (BF16-only — no
  FP16/FP8/FP4).
* **Execution** *(repo)*: the pipeline-level `device_map="balanced"` strategy assigns
  *whole components* to devices and silently CPU-offloads the 128 GB transformer, so the
  wrapper builds an **explicit layer-wise device map itself**: every top-level non-layer
  module and root embed on `cuda:0`, only `layers.N` distributed. Validated 4-GPU layout
  = `10 / 18 / 18 / 18`. A residual `cpu`/`disk` entry fails closed.
* **Batch size (`B`)**: `1`.
* **Video geometry (this repo's configuration)** *(repo,
  `configs/all_models/cosmos3_super.yaml` + `scripts/run_generation_v2v.py`)*:
  * `num_frames` is the **TOTAL** output length, conditioning echo included. The driver
    budget is `MODEL_MAX_FRAMES["cosmos3_super"] = 241`, split `41` rolling-context /
    `200` generated, so the wrapper asks the pipeline for
    `snap_up_4k1(200 + 5) = **205** total frames` per call (`5` anchored + `200` new).
    The wrapper's own ceiling is `400`, the model's limit.
  * Anchored conditioning span: `cond_pixel_frames = max([0,1]) * 4 + 1 = 5` pixel frames
  * Resolution `H x W = 480 x 832` (generation); outputs are restored to the source
    video's resolution before saving
  * `fps = 24` — `MODEL_NATIVE_FPS`, matching the model's `base_fps`
* **3D causal VAE — `AutoencoderKLWan`** *(measured)*:
  * `scale_factor_temporal = 4`
  * `scale_factor_spatial = **16**` — **not** Wan's usual 8. A stale fallback of 8
    inflates `spatial_tokens_per_frame` by 4x; `_latent_geometry` hard-codes 16 as the
    fallback for exactly this reason.
  * `z_dim = 48` latent channels — **not** 16
  * At `205` frames / `480x832`: `T_lat = (205−1)//4 + 1 = 52`,
    `H_lat = 480//16 = 30`, `W_lat = 832//16 = 52`
* **Dual-stream MoT backbone** *(measured)*:
  * `num_hidden_layers = 64` (`layers.0 … layers.63`, ~1.95 GB each)
  * `hidden_size = 5,120` — **not** 8,192
  * `num_attention_heads = 64`, `num_key_value_heads = 8` (**grouped-query attention**),
    `head_dim = 128`
  * `latent_patch_size = 2` (spatial); `patch_latent_dim = 192 = 48 * 2 * 2`
  * `rope_theta = 5e6`, `rope_scaling.mrope_interleaved = True`,
    `unified_3d_mrope_reset_spatial_ids = True`
  * `base_fps = 24`, `enable_fps_modulation = True`
  * Attention processor keys: `layers.N.self_attn.processor`, class `Cosmos3AttnProcessor`,
    call signature `(attn, und_seq, gen_seq, rotary_emb)`, **returns a tuple**
  * Attention children: `to_q, to_k, to_v, to_out, norm_q, norm_k` (understanding path)
    and `add_q_proj, add_k_proj, add_v_proj, to_add_out, norm_added_q, norm_added_k`
    (generation path)
* **Token geometry at this repo's settings**:
  * `S = (480 // (16*2)) * (832 // (16*2)) = 15 * 26 = **390** tokens per latent frame`
  * `L_gen = 52 * 390 = **20,280** vision tokens`
  * `L_und` = text tokens, `max_sequence_length = 4096` *(repo, official Super recipe)*
* **Sampling** *(repo)*: `UniPCMultistepScheduler` with `flow_shift = 10.0`, `35` steps,
  `guidance_scale = 6.0`. The scheduler swap fails **closed** — a checkpoint running its
  stock scheduler is off the published baseline and must not silently enter experiments.

---

## 2. End-to-End Cosmos3 Pipeline Data Flow

The old revision of this diagram jumped straight from "conditioning video" to "noisy
latents". The stages below separate the four things that actually happen: tail selection,
JSON prompt construction, clean-latent anchoring, and noisy-target initialisation.

### 2.0 Stage map

```
 STAGE A            STAGE B              STAGE C           STAGE D         STAGE E
 context tail       prompt build         VAE encode        noise init      packing
 ────────────       ────────────         ──────────        ──────────      ───────
 last 5 px      →   structured JSON  →   z_cond        →   z_T ~ N(0,I) →  patchify
 frames             + official neg       (latents 0,1)     UniPC sigmas    → gen_seq
 (stride 1)         tokenize → und_seq                     anchored idx    text → und_seq
                                                                              │
                                                                              ▼
 STAGE I           STAGE H            STAGE G           STAGE F
 output            CFG + step         head              64x MoT block
 ──────            ──────────         ────              ─────────────
 guardrail    ←    v = u+g(c−u)  ←    unpatchify   ←   dual-stream packed attn
 strip 5 px        UniPC step                           + dynamic mRoPE
 trim overshoot    plugin callback                       ▲
 restore res              │                              │
                          └──────── iterate 35 steps ────┘
```

---

### 2.1 Stage A — Conditioning clip selection *(repo)*

```
 rolling context window (up to 41 frames of real + previously generated frames)
                          │
                          ▼
     _select_cond_frames(stride = cond_stride = 1)
       span = cond_pixel_frames * stride
       tail = frames[−span:] , strided FROM THE END so the last
              context frame is always kept
                          ▼
     cond[5]  (short context: left-padded by repeating cond[0])
                          ▼
     resize LANCZOS → 832 x 480     →  video= kwarg
                          ▼
     condition_frame_indexes_vision = [0, 1]   (pinned explicitly, never
     condition_video_keep = "last"              left to a library default)
```

**The defining asymmetry vs. Wan-VACE** *(repo, logged on every call)*: everything in the
rolling context beyond those `5` pixel frames is **dropped**. Cross-chunk consistency
rests entirely on 5 anchored frames plus the text prompt, so more drift than VACE's
41-frame masked conditioning is expected and expected *by design*.

Frame accounting the wrapper owns:
```text
total_frames = snap_up_4k1(num_gen_frames + 5)      ≤ max_frames (400)
               = snap_up_4k1(200 + 5) = 205  for the shipped 200-frame chunk
returned     = output.video[5 : 5 + num_gen_frames] ← strips the echo, trims the
                                                      4k+1 snapping overshoot
```
A short output raises rather than silently corrupting the chunk timeline.

---

### 2.2 Stage B — Structured JSON prompt *(repo, `cosmos3_prompt.py`)*

Cosmos3 is trained/evaluated on a structured JSON caption (the "prompt upsampling"
format). This repo wraps its conditioning text into that schema **without an LLM
upsampler** — the conditioning text is the experimental variable and must pass through
verbatim.

```
 conditioning text (baseline / detection_text / anticipation_text / …)
        │                             intent_events [{phrase, start, end}]
        │                                       │  fractions of the generated span
        ▼                                       ▼
   context ─┐                        events_to_actions(duration_s)
   temporal_caption ─┤                          │  t = fraction * duration_s
        │            │                          ▼
        │            │                  actions: [{"time": "0:00-0:03",
        │            │                             "description": phrase}, …]
        └────────────┴──────────────┬────────────┘
                                    ▼
              build_json_prompt → json.dumps of the FULL schema:

  subjects[], background_setting, lighting{conditions, direction, shadows,
  illumination_effect}, aesthetics{composition, color_scheme, mood_atmosphere,
  patterns}, cinematography{camera_motion, framing, camera_angle, depth_of_field,
  focus, lens_focal_length}, style_medium, artistic_style, context, actions[],
  text_and_signage_elements[], segments[], transitions[], temporal_caption,
  audio_description, resolution{W, H}, aspect_ratio ("16,9" comma form),
  duration ("10s"), fps
                                    ▼
        negative prompt = assets/negative_prompt_i2v.json (official, re-serialised)
                          → falls back to negative_prompt.json → repo plain text
                                    ▼
        add_resolution_template = add_duration_template = False
        (the JSON already carries these as fields; the appended prose sentences
         would trail the serialized JSON string)
                                    ▼
        tokenize (max_sequence_length = 4096) → und_seq [L_und, 5120]
```

Empty strings / empty lists are schema-legitimate — the official example assets use them
for unknown fields. `prompt_format: "plain"` remains available as an ablation knob, but
it is off the published quality baseline.

---

### 2.3 Stage C — Clean conditioning latents *(upstream)*

```
 cond_resized [1, 3, 5, 480, 832]
        ▼
 AutoencoderKLWan encode (4x temporal, 16x spatial)
        ▼
 z_cond [1, 48, 2, 30, 52]      ← latent frames 0 and 1
                                  (1 + 4*(k−1) = 5 pixel frames for k = 2 indexes)
```

---

### 2.4 Stage D — Noisy target and anchoring *(upstream)*

```
 generator = torch.manual_seed(seed)
        ▼
 z_T ~ N(0, I) → [1, 48, 52, 30, 52]        ← full span, all 52 latent frames
        ▼
 UniPC flow-matching, flow_shift = 10.0, 35 steps
        ▼
 anchored indexes [0, 1] are pinned to z_cond during denoising;
 latent frames 2 … 60 carry the noisy target
```

> **Mechanism note.** The measured `patch_latent_dim = 192 = 48 * 2 * 2` accounts for the
> latent channels *exactly* — there is **no extra conditioning or mask channel** in the
> generation stream, unlike Wan-VACE's 96-channel control tensor. The anchored frames
> must therefore be carried by **latent replacement at the listed indexes**, not by
> channel concatenation. The replacement schedule itself (every step vs. initialisation
> only) is *(upstream)* and has not been introspected in this repo.

Plugin-visible consequence *(repo)*: `context_latent_frames = max(cond_latent_indexes) + 1
= 2` — for non-contiguous indexes such as `[0, 2]` the context span is latents `0..2`,
not just the two listed.

---

### 2.5 Stage E — Packing into the two streams *(upstream + measured)*

```
   z_t [1, 48, 52, 30, 52]                     und_seq (text tokens)
              │                                         │
      causal patchify (latent_patch_size = 2)           │
      48 * 2 * 2 = 192 → 5120                           │
              ▼                                         ▼
   gen_seq [L_gen = 20280, 5120]              und_seq [L_und, 5120]
   rank-2 PACKED (no batch dim)               rank-2 PACKED
              └───────────────┬───────────────────────┘
                              ▼
                 joint multimodal sequence + dynamic mRoPE
```

With no sound and no action stream (`enable_sound` off, `action_latents` unused), the
generation stream is **purely** the video latent tokens — which is why
`gen_video_span()` returns `(0, L_gen)` when the geometry divides, and warns loudly (then
assumes video-first packing) when it does not.

---

### 2.6 Stage F — One dual-stream MoT block, `l = 0 … 63` *(measured)*

```
                          Cosmos3AttnProcessor
                                   │
      ┌────────────────────────────┴────────────────────────────┐
      ▼                                                         ▼
 Understanding stream (und_seq)                       Generation stream (gen_seq)
 [L_und, 5120]  causal text                           [20280, 5120]  bidirectional video
      │                                                         │
      ├─► to_q()                                                ├─► add_q_proj()
      ├─► to_k() + norm_k()                                     ├─► add_k_proj() + norm_added_k()
      └─► to_v()                                                └─► add_v_proj()
      │      (norm_q)                                           │      (norm_added_q)
      └────────────────────────────┬────────────────────────────┘
                                   ▼
                   joint packed attention (64 Q heads, 8 KV heads — GQA)
                   - dynamic mRoPE (theta = 5e6, interleaved, 3D t/h/w)
                   - causal mask on und_seq
                   - full bidirectional attention on gen_seq
                   - cross-stream text→vision coupling
                                   │
      ┌────────────────────────────┴────────────────────────────┐
      ▼                                                         ▼
   und_out [L_und, 5120]   (to_out)              gen_out [20280, 5120]   (to_add_out)
```

Contract every port must honour:
```python
def processor(attn, und_seq, gen_seq, rotary_emb) -> Tuple[torch.Tensor, torch.Tensor]:
    # returns (und_out, gen_out) matching the shapes of (und_seq, gen_seq)
```

Two facts every port depends on *(repo, `dual_stream.py`)*:
* `to_k` is the **understanding** pathway. Projecting video tokens through it captures
  wrong-stream features silently, so there is deliberately **no fallback** from
  `add_k_proj` to `to_k` — an absent attribute warns and deactivates the plugin.
* Streams are **rank-2** (no batch dim). A rank-3 assumption from the Wan ports would
  misread the whole tensor.

---

### 2.7 Stages G–I — Head, sampling, and output *(upstream + repo)*

```
 gen_out → unpatchify → v_theta [1, 48, 52, 30, 52]
        ▼
 v_hat = v_uncond + 6.0 * (v_cond − v_uncond)
        (guidance_scale = 1.0 runs ONE transformer pass; anything else runs two —
         the profiler fingerprints this because it doubles the workload)
        ▼
 UniPC step (flow_shift 10.0)  →  z_{t−1}
        ▼  callback_on_step_end(latents) → CosmosPluginStack.step_callback
        ▼  ... 35 steps ...
 z_0 [1, 48, 52, 30, 52]
        ▼
 AutoencoderKLWan decode → output.video   (flat frame list — NOT .frames[0])
        ▼
 cosmos_guardrail safety checker  (mandatory under the NVIDIA Open Model License;
                                   MAY PIXELATE DETECTED FACES — matters downstream)
        ▼
 strip leading 5 conditioning frames; trim the 4k+1 overshoot from the tail
        ▼
 restore the source video's resolution (LANCZOS)
        ▼
 export_to_video(fps = 24, macro_block_size = 1)
```

---

## 3. Cosmos3 Plugin Stack Architecture

`CosmosPluginStack` (`models/vid_gen/plugins/cosmos_plugins/stack.py`) adds two
Cosmos-specific responsibilities on top of the base stack:

1. **Key parsing** — processor keys are `layers.N.self_attn.processor`. The base
   `blocks?\.(\d+)` regex never matches, so every plugin would see `block_idx = -1`; the
   Cosmos stack matches `(?:blocks?|layers)\.(\d+)\.`.
2. **Effectiveness telemetry** — after the silent-no-op incident (Wan-contract processors
   installed on the dual-stream call), every Cosmos plugin run must **prove** it did
   something. The stack tracks per-plugin latent mutations by object identity and merges
   each plugin's own `effectiveness()` counters; the wrapper calls `assert_effective()`
   after generation and **raises** for any requested plugin with zero installed
   processors, zero mutations, zero reported activity, and no legitimate skip reason.
   Counters reset per chunk, so a chunk-1 no-op cannot ride on chunk-0's numbers.

```
                     CosmosPluginStack Lifecycle
                                  │
         ┌────────────────────────┴────────────────────────┐
         │ 1. Setup (per chunk)                            │
         │    setup(pipe, num_frames=205, chunk_idx,       │
         │          num_inference_steps=35,                │
         │          num_latent_frames=52,                  │
         │          spatial_tokens_per_frame=390,          │
         │          native_num_latent_frames=100,          │
         │          context_latent_frames=2, prompt,       │
         │          intent_events)                         │
         │    - walks layers.N.self_attn submodules        │
         │    - installs dual-stream processors            │
         │    - allocates / retains cross-chunk state      │
         └────────────────────────┬────────────────────────┘
                                  │
 ┌────────────────────────────────┴────────────────────────────────┐
 │ 2. Denoising step s = 0 … 34 (UniPC)                            │
 │                                                                 │
 │   forward through the 64B sharded MoT:                          │
 │     * gen_seq passes through the dual-stream processors         │
 │     * BachVid  : caches / injects gen_out anchor tokens         │
 │     * TeDiO    : records temporal smoothness on gen_seq         │
 │     * MemAlign : captures add_k_proj generation keys            │
 │                                                                 │
 │   step-end callback:                                            │
 │     * TeDiO blends Gaussian-smoothed latents (generated tail)   │
 │     * MemAlign runs its test-time retrieval probe (guide mode)  │
 └────────────────────────────────┬────────────────────────────────┘
                                  │
         ┌────────────────────────┴────────────────────────┐
         │ 3. Teardown & telemetry                         │
         │    - processors restored, diagnostics flushed   │
         │    - assert_effective() HARD-FAILS on no-ops    │
         └─────────────────────────────────────────────────┘
```

**Requested-but-unported plugins abort the run** *(repo)*: any name without a Cosmos3
port invalidates the variant label (a `"tedio+riflex"` output with riflex skipped is not
what its label claims), so `generate_continuation` raises rather than writing a
mislabeled result. Cosmos-valid variant specs use `tedio` / `bachvid` / `memalign`.

**Shipped state** *(repo, `plugins_cosmos3` block in `generation_pragya.yaml`)*: all three
ports are `enabled: false` — a clean baseline. Arms are built explicitly with
`run_plugin_ablation.py --variants tedio / bachvid / memalign / tedio+bachvid`. Note
`plugins_cosmos3` is a **separate config block** from the Wan-tuned `plugins` block;
reading the Wan block would enable `riflex` and hard-fail every Cosmos run.

---

### 3.1 Detailed port implementations

#### 1. Cosmos-TeDiO (`tedio_cosmos.py`)
* **Target**: generation stream `gen_seq` `[20280, 5120]`, recorded on the layers selected
  by `target_layers` (`"all"` by default → all 64).
* **Mechanism** — identical maths to the Wan plugin, different plumbing (the Cosmos VAE
  *is* `AutoencoderKLWan`, so the latent geometry carries over verbatim):
  1. `gen_video_span()` → `(offset, length)` of the video tokens.
  2. Reshape `[T_lat, S, D] = [52, 390, 5120]`, pool spatially → `[52, 5120]`.
  3. Cosine similarity `S_temp [52, 52]`.
  4. Band-diagonal metric `D(A) = sum(S+ * W) / sum(S+)`, `W[i,j] = exp(−(i−j)^2/2σ²)`,
     `σ = smoothness_sigma = 3.0`.
  5. `on_step_end()`: if `D(A) < threshold = 0.3` and the step fraction is inside
     `[0.15, 0.85]`, blend a temporally Gaussian-smoothed copy into the **generated tail**
     latents with `correction_alpha = 0.1`.
* The inherited Wan `__call__` would classify every call as cross-attention (`gen_seq`
  lands in the `encoder_hidden_states` slot) and record nothing — hence the direct
  dual-stream implementation. `recorded_calls` feeds the effectiveness report.

---

#### 2. Cosmos-BachVid (`bachvid_cosmos.py`)
* **Target**: the generation **output** `gen_out` `[20280, 5120]` in the identity layers
  (`cache_layers: "auto"` = first 25% ∪ last 25% → `layers 0 … 15` ∪ `48 … 63` for 64
  layers).
* **Anchor span**: `anchor_frame_count = 1` latent frame = `1 x 390 = 390` tokens at the
  head of the video span *(repo config — not the `2 x S` of the earlier revision)*.
* **Chunk 0 — cache** every `cache_every_n_steps = 3` steps:
  ```text
  C[step, layer, branch] = gen_out[offset : offset+390, :]     [390, 5120]  → CPU
  ```
* **Chunk >= 1 — inject**:
  ```text
  gen_out[offset : offset+390, :] =
      (1 − beta)*gen_out[...] + beta*C[...],   beta = injection_strength = 0.7
  ```
* The tuple return `(und_out, gen_out)` is preserved. The CFG branch convention is
  **unverified on Cosmos**; the sequential-call counter is kept and a token-count guard
  skips injection on mismatch — confirm on the 1-segment GPU audit.

---

#### 3. Cosmos-MemAlign (`memalign_cosmos.py`)
* **Target**: the generation key projection, `norm_added_k(add_k_proj(gen_seq))` →
  `[L_gen, D]`, on `probe_blocks` (Cosmos default `[2]`, `probe_heads = 4`,
  `spatial_pool = 4`).
* **Carried over from Wan**: the memory bank, the retrieval-gated loss (similarity gate +
  age ramp + mutual-NN + motion firewall), the step scheduling, the diagnose/guide state
  machine.
* **Overridden for Cosmos**:
  * block discovery walks `transformer.layers` (64), not `blocks` / `transformer_blocks`;
  * the probe replay swaps a grad-enabled latent copy into the captured forward call's
    **`vision_tokens`** slot (a list of per-item pre-patchify tensors), not
    `hidden_states`; the swap needs an exact (or channels-last) shape match and skips
    loudly otherwise;
  * the Wan `hidden_states` clean re-encode cannot work here, so diagnose-mode clean
    capture is disabled (pooled-latent snapshots remain — they only need the callback
    latents).
* **VRAM guard**: a gradient probe re-forwards `max(probe_blocks)+1` of 64 layers of a 64B
  sharded model. Default mode is `diagnose` (no gradient risk); `guide` carries an
  automatic OOM self-disable.

---

### 3.2 Plugin status, de-registrations & rationale

| Plugin | Cosmos3 status | Mechanism / architectural reason |
| :--- | :--- | :--- |
| **TeDiO** | **Active port** | True dual-stream processor on `gen_seq` temporal diagonals. |
| **BachVid** | **Active port** | True dual-stream processor caching/injecting `gen_out` anchor tokens. |
| **MemAlign** | **Active port** | Dual-stream key capture via `add_k_proj` + packed probe replay. |
| **RIFLEx** | **De-registered** | Cosmos3 computes mRoPE dynamically (`inv_freq` only — no static table to patch) and never extrapolates beyond its native frame limit. |
| **MixExperts** | **De-registered** | Batch repulsion needs `B >= 2` (this repo generates `B = 1`), and CADS needs text-embedding exposure the packed API does not provide. |
| **IntentAlign** | **Not ported** | Cosmos3 consumes intention events natively as timestamped JSON `actions` (Stage B) — the guidance loss would duplicate a first-class conditioning channel. |
| **UGFuture** | **Not ported** | Its sequential-CFG pre/post hook needs dual-branch interception that the sharded MoT pipeline does not expose. |
| **FreeLong** | **Deprecated** | Retired upstream. |

---

## 4. Comparison Matrix: Wan 2.2 VACE vs. Cosmos3-Super

Both columns use **this repo's** shipped settings (`832 x 480`), not the models' maxima.

| Dimension | Wan 2.2 VACE (14B) | Cosmos3-Super (64B) |
| :--- | :--- | :--- |
| **Architecture** | Single-stream DiT + VACE control branch | Dual-stream Mixture-of-Transformers (MoT) |
| **Attention contract** | `processor(attn, hidden_states, encoder_hidden_states)` | `processor(attn, und_seq, gen_seq, rotary_emb) -> tuple` |
| **Stream rank** | rank-3 `[B, L, D]` | rank-2 packed `[L, D]` |
| **Depth / hidden / heads** | 40 blocks, 5,120, 40 heads (MHA) | 64 layers, 5,120, 64 Q heads / 8 KV heads (GQA) |
| **VAE** | `AutoencoderKLWan`, 4x t / **8x** s, 16 ch | `AutoencoderKLWan`, 4x t / **16x** s, **48** ch |
| **Tokens per latent frame** | `30 x 52 = 1,560` | `15 x 26 = 390` |
| **Visual conditioning** | Inpainting mask: 41 px context + 40 px generate, 96-ch control tensor | Leading latent anchor `[0, 1]` ≈ **5 px frames**; rest of the context is dropped |
| **Text conditioning** | UMT5-XXL, `[1, 512, 4096]` → 5,120 | Structured JSON schema, `max_sequence_length = 4096`, packed as `und_seq` |
| **Intention events** | IntentAlign plugin (cross-attn guidance) | Native: timestamped `actions` in the JSON prompt |
| **Positional encoding** | Precomputed complex table `(1024, 64)`, split `[22 \| 21 \| 21]` | Dynamic mRoPE, `theta = 5e6`, interleaved |
| **Per-call frames** | `81` total (41 ctx + 40 gen) | `205` total (5 anchored + 200 new); driver budget 241 |
| **Cross-attention** | Separate `attn2` block | Joint packed multimodal attention |
| **Size / VRAM** | 14B, ~28 GB BF16, single GPU | 64B, ~133 GB BF16, explicit layer-wise shard (4x A100-80 validated) |
| **Scheduler** | UniPC flow-matching, 30 steps, `g = 5.0`, 16 fps | UniPC `flow_shift = 10.0`, 35 steps, `g = 6.0`, 24 fps |
| **Safety filter** | none | `cosmos_guardrail`, mandatory, may pixelate faces |
| **No-op protection** | none | `assert_effective()` fails the run closed |

---

## 5. Summary Table: Tensor Shapes Across Cosmos3 Stages

At this repo's settings: `205` frames, `480 x 832`, `T_lat = 52`, `S = 390`,
`L_gen = 20,280`, `D_model = 5,120`, `C_lat = 48`.

| Pipeline stage / plugin | Active module | Input shape | Output shape | Precision |
| :--- | :--- | :--- | :--- | :--- |
| **Context tail select** | `_select_cond_frames` | `list[PIL]` | `5 x PIL(832x480)` | uint8 |
| **JSON prompt** | `build_json_prompt` | text + intent events | JSON string | text |
| **Negative prompt** | `load_default_negative` | `assets/negative_prompt_i2v.json` | JSON string | text |
| **Understanding stream** | text embedder | JSON string (≤ 4096 tok) | `und_seq [L_und, 5120]` | bf16 |
| **VAE encode (cond)** | `AutoencoderKLWan` | `[1, 3, 5, 480, 832]` | `z_cond [1, 48, 2, 30, 52]` | bf16 |
| **Noisy target init** | `randn(generator)` | — | `z_T [1, 48, 52, 30, 52]` | fp32 → bf16 |
| **Patchify & pack** | causal patchify (`p = 2`) | `[1, 48, 52, 30, 52]` | `gen_seq [20280, 5120]` | bf16 |
| **MoT attention** | `Cosmos3AttnProcessor` | `und_seq, gen_seq` | `und_out, gen_out` (same shapes) | bf16 |
| **Cosmos-TeDiO** | attn processor + `on_step_end` | `gen_seq [20280, 5120]` | `S_temp [52, 52]`, smoothed `z_t` | fp32 |
| **Cosmos-BachVid** | attn processor | `gen_out [20280, 5120]` | `C [390, 5120]` | bf16 (CPU) |
| **Cosmos-MemAlign** | `add_k_proj` hook | `K_gen [L_pooled, D_probe]` | `K_bank [M, D_probe]` | bf16 |
| **Flow predictor** | linear + unpatchify | `gen_out [20280, 5120]` | `v_theta [1, 48, 52, 30, 52]` | bf16 |
| **CFG combine** | pipeline | `2 x [1, 48, 52, 30, 52]` | `[1, 48, 52, 30, 52]` | bf16 |
| **Scheduler step** | `UniPCMultistepScheduler` | `v_hat, z_t` | `z_{t−1}` | fp32 |
| **VAE decode** | `AutoencoderKLWan` | `z_0 [1, 48, 52, 30, 52]` | `[1, 3, 205, 480, 832]` | fp32 |
| **Guardrail** | `cosmos_guardrail` | decoded frames | filtered frames | uint8 |
| **Strip + trim** | frame slicer | `205` frames | `num_gen_frames` frames | uint8 |
| **Restore resolution** | LANCZOS resize | `832x480` | source resolution | uint8 |
