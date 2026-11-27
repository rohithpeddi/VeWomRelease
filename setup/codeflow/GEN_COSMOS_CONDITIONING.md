# Cosmos3-Super (64B) — Conditioning Axes, Attention Patterns, and Tensor Flow

In-depth analysis of the **conditioning axes** and **dual-stream attention patterns**
inside the **NVIDIA Cosmos3-Super (64B Mixture-of-Transformers / MoT)** continuation
pipeline and its specialised inference-time plugins.

Companion document: `GEN_COSMOS_PLUGINS.md` (stage-by-stage tensor flow). Numbers are
marked *(measured)* — frozen into `plugins/cosmos_plugins/cosmos3_arch.json` from a real
2026-08-13 introspection — *(repo)*, or *(upstream)* where the mechanism belongs to
`diffusers.Cosmos3OmniPipeline` and has not been introspected here.

---

## 1. Multi-Axis Conditioning System

Cosmos3 conditions on **six** axes. The decisive structural difference from Wan-VACE is
that Cosmos3 has **no control branch and no mask channel** — `patch_latent_dim = 192 =
48 * 2 * 2` accounts for the latent channels exactly, so conditioning enters either as
*anchored clean latents at listed indexes* or as *text inside the packed understanding
stream*.

```
                          ┌──────────────────────────────────────────────┐
                          │              Conditioning Axes               │
                          └──────────────────────┬───────────────────────┘
                                                 │
 ┌───────────────┬───────────────┬───────────────┼───────────────┬───────────────┐
 ▼               ▼               ▼               ▼               ▼               ▼
Axis 1          Axis 2          Axis 3          Axis 4          Axis 5          Axis 6
Leading latent  Structured      Anticipation    Modeling FPS    Official        Cosmos
visual anchor   JSON prompt     → timestamped   + temporal      negative        guardrail
                schema          actions         mRoPE           prompt asset    filter
last 5 px       18 top-level    "0:00-0:03"     base_fps = 24   negative_       face / safety
frames, tail    keys, text      m:ss-m:ss       fps modulation  prompt_i2v.json check on
stride 1        VERBATIM in     from event      on timestep     re-serialised   DECODED
idx [0, 1]      context +       fractions       + mRoPE         as JSON string  frames
                temporal_caption
 │               │               │               │               │               │
 ▼               ▼               ▼               ▼               ▼               ▼
clean latents   und_seq          actions[] in    rotary freqs   und_seq          post-decode
z_cond [0,1]    [L_und, 5120]    the same JSON   + AdaLN        (uncond branch)  video filter
```

---

### 1.1 Axis 1 — Leading latent visual anchor *(repo + upstream)*

* **Mechanism**: unlike Wan-VACE's 41-frame masked video-to-video conditioning, Cosmos3
  anchors generation on **leading latent frame indexes**:
  ```text
  condition_frame_indexes_vision = [0, 1]      (pinned explicitly by the wrapper so a
  condition_video_keep          = "last"        library default change cannot silently
                                                alter experiments)
  ```
* **Frame arithmetic** *(repo, `cond_pixel_frames`)*: with the 4x causal VAE, latent frame
  0 maps to pixel frame 0 and each further latent covers 4 pixel frames, so the span is
  `max(indexes) * t_stride + 1` — **not** the index count, which would be wrong for
  non-contiguous indexes like `[0, 2]`:
  ```text
  cond_pixel_frames = 1 * 4 + 1 = 5 pixel frames
  ```
* **Clip selection** *(repo, `_select_cond_frames`)*: the last `5` contiguous frames of
  the rolling context, strided **from the end** so the final context frame is always kept.
  Short context (< 5 frames) is left-padded by repeating the first frame.
* **Frame accounting** *(repo)*: `num_frames` is the **total** output length.
  ```text
  total_frames = snap_up_4k1(num_gen_frames + 5) ≤ 400   (model limit)
               = snap_up_4k1(200 + 5) = 205         (shipped 200-frame chunk;
                                                     driver budget 241 = 41 ctx + 200 gen)
  returned     = output.video[5 : 5 + num_gen_frames]
  ```
  The `5` leading conditioning frames are stripped and the 4k+1 snapping overshoot is
  trimmed from the tail; a short output **raises** rather than corrupting the timeline.
* **The cost, stated plainly** *(repo, logged on every call)*: long-horizon context beyond
  the anchored span is **dropped**. Cross-chunk consistency rests on 5 frames plus the
  text prompt, so more drift than VACE's 41-frame conditioning is expected by design.
* **Plugin-visible boundary**: `context_latent_frames = max(cond_latent_indexes) + 1 = 2`.

> **Injection mechanism note.** Because there is no extra conditioning/mask channel in the
> generation stream (see the `patch_latent_dim` arithmetic above), the anchored frames
> must be carried by **latent replacement at the listed indexes**, not by channel
> concatenation. The exact replacement schedule (every step vs. initialisation only) is
> *(upstream)* and is not introspected in this repo.

---

### 1.2 Axis 2 — Structured JSON prompt schema *(repo, `cosmos3_prompt.py`)*

Cosmos3 was pre-trained and evaluated on a structured JSON caption (the "prompt
upsampling" format); plain text is valid but off the quality baseline. This repo wraps
its conditioning text into that schema **without an LLM upsampler**, because the
conditioning text is the experimental variable and must pass through verbatim. The
wrapping is a **fixed transform applied identically to every arm**, so cross-arm
comparability is preserved.

Schema source: `assets/example_*_prompt.json` shipped inside the `nvidia/Cosmos3-Super`
weights repo. All top-level keys are reproduced; empty strings / lists are
schema-legitimate (the official examples use them for unknown fields).

```json
{
  "subjects": [],
  "background_setting": "",
  "lighting": {"conditions": "", "direction": "", "shadows": "",
               "illumination_effect": ""},
  "aesthetics": {"composition": "", "color_scheme": "", "mood_atmosphere": "",
                 "patterns": ""},
  "cinematography": {
    "camera_motion": "Handheld egocentric viewpoint following the camera wearer's head and hand movements",
    "framing": "First-person view centered on the ongoing activity",
    "camera_angle": "Eye-level, first-person perspective",
    "depth_of_field": "",
    "focus": "On the hands and manipulated objects",
    "lens_focal_length": ""
  },
  "style_medium": "Live-action video",
  "artistic_style": "Realistic egocentric activity footage",
  "context": "<conditioning text, VERBATIM>",
  "actions": [
    {"time": "0:00-0:03", "description": "hand reaches toward the knife handle"},
    {"time": "0:03-0:06", "description": "fingers grip knife and begin slicing"}
  ],
  "text_and_signage_elements": [],
  "segments": [],
  "transitions": [],
  "temporal_caption": "<conditioning text, VERBATIM>",
  "audio_description": "",
  "resolution": {"W": 832, "H": 480},
  "aspect_ratio": "16,9",
  "duration": "10s",
  "fps": 24
}
```

* **Preservation guarantee**: the conditioning text goes verbatim into **both** `context`
  and `temporal_caption`. No rewriting, no summarisation.
* **Official metadata formats** (verified against the example assets): `resolution` is a
  `{"W", "H"}` object, aspect ratio uses the **comma** form (`"16,9"`, not `"16:9"`),
  duration is compact (`"10s"`), fps is numeric.
* **Template suppression** *(repo)*: with `prompt_format: "json"` the wrapper sets
  `add_resolution_template = add_duration_template = False` — those templates append prose
  sentences *after* the prompt string, which would trail the serialized JSON. They stay on
  for `prompt_format: "plain"`, where they *are* the metadata.
* **Token budget**: `max_sequence_length = 4096` (official Super recipe), which also keeps
  the native and vLLM prompt budgets identical — structured JSON prompts are long.

---

### 1.3 Axis 3 — Anticipation → timestamped actions *(repo, `events_to_actions`)*

The hierarchical anticipation outputs become schema elements deterministically:

```text
intent_events = [{"phrase": str, "start": float, "end": float}]    fractions ∈ [0, 1]
                                  │
       t0 = start * duration_s ,  t1 = end * duration_s
       duration_s = total_frames / fps
                                  ▼
       {"time": "m:ss-m:ss", "description": phrase}   → prompt["actions"]
```

* `_mmss()` renders the official `m:ss` form (`0:00`, `0:03`).
* Entries with an empty phrase are dropped; a malformed start/end yields an empty `time`
  label rather than a crash.
* **This is why IntentAlign was never ported to Cosmos3**: the same structured events that
  IntentAlign injects as a *guidance loss* on Wan are a **first-class conditioning
  channel** here.

---

### 1.4 Axis 4 — Modeling framerate & temporal mRoPE *(measured + repo)*

* `base_fps = 24`, `enable_fps_modulation = True` *(measured)*.
* In Cosmos3, `fps` is **not** merely an encoder setting: it modulates the diffusion
  timestep embeddings and scales the temporal mRoPE coordinates. The wrapper therefore
  passes the same `fps` **into** the pipeline and to the MP4 encoder, so modeled and
  encoded rates always agree *(repo)*.
* Experiments run at `24` fps — the model's native rate, per this repo's policy of running
  each model at its own training rate (`MODEL_NATIVE_FPS`: ltx23/ltx25/cosmos3 = 24,
  wan = 16).
* mRoPE parameters *(measured)*: `rope_theta = 5e6`,
  `rope_scaling.mrope_interleaved = True`, `unified_3d_mrope_reset_spatial_ids = True`.
  Frequencies are computed on the fly from `inv_freq` — there is **no static table**,
  which is precisely why RIFLEx has no Cosmos3 port.

---

### 1.5 Axis 5 — Official negative prompt *(repo, `load_default_negative`)*

* Loaded from the weights directory as a JSON string, exactly like the official examples:
  `assets/negative_prompt_i2v.json` (what the official I2V/V2V examples use) with a
  fallback to `assets/negative_prompt.json`, then to the repo's plain-text default.
* Resolved **pre-flight**, before the profiler's kernel fingerprint is built, so the
  fingerprint and the pipeline call share one value.
* Cached per model directory.
* Guidance cost: `guidance_scale = 1.0` runs **one** transformer pass; anything else runs
  **two** — the profiler fingerprints `guidance_scale` for exactly this reason.

---

### 1.6 Axis 6 — Cosmos guardrail safety checker *(repo)*

* Mandatory under the NVIDIA Open Model License; runs by default on all decoded frames.
* Checks content-policy adherence and **may pixelate detected faces** — which matters for
  downstream evaluation, so the flag is flipped only deliberately and is logged.
* Construction-time disable (`enable_safety_checker: False`) means no checker is
  instantiated and no guardrail weights are loaded — relevant for offline compute-node
  runs, where the guardrail weights must otherwise be prefetched.
* The checker is left wherever the pipeline placed it during sharding: its text guard can
  be multi-GB, and moving it could evict transformer layers from GPU 0.

---

## 2. Dual-Stream Attention Patterns

The 64B backbone uses **Mixture-of-Transformers packed attention**. Multimodal tokens live
in two separate **rank-2** streams inside every one of the 64 blocks.

```
                      Joint multimodal input
                                │
    ┌───────────────────────────┴───────────────────────────┐
    ▼                                                       ▼
Understanding stream (und_seq)                      Generation stream (gen_seq)
[L_und, 5120]  causal text                          [20280, 5120]  bidirectional video
    │                                                       │
    ├─► to_q()          (norm_q)                            ├─► add_q_proj()   (norm_added_q)
    ├─► to_k() + norm_k()                                   ├─► add_k_proj() + norm_added_k()
    └─► to_v()                                              └─► add_v_proj()
    │                                                       │
    └───────────────────────────┬───────────────────────────┘
                                ▼
                 joint packed attention computation
                 - 64 query heads / 8 KV heads (grouped-query attention)
                 - dynamic multimodal 3D rotary embeddings (mRoPE)
                 - causal mask on und_seq (autoregressive)
                 - full bidirectional attention on gen_seq
                 - cross-stream text→vision coupling
                                │
    ┌───────────────────────────┴───────────────────────────┐
    ▼                                                       ▼
  und_out (to_out)                                 gen_out (to_add_out)
[L_und, 5120]                                      [20280, 5120]
```

Token geometry at this repo's settings *(measured + repo)*: `480 x 832`, VAE `16x` spatial
and `4x` temporal, `latent_patch_size = 2`
→ `S = (480 // 32) * (832 // 32) = 15 * 26 = 390` tokens per latent frame;
`205` frames → `T_lat = 52` → `L_gen = 20,280`.

---

### 2.1 Stream projections & pathway separation

1. **Understanding pathway (text)**
   ```text
   Q_und = X_und * W_to_q          (norm_q)
   K_und = norm_k(X_und * W_to_k)
   V_und = X_und * W_to_v
   ```
   Causal lower-triangular mask: text token `i` attends only to `j ≤ i`.

2. **Generation pathway (video)**
   ```text
   Q_gen = X_gen * W_add_q_proj    (norm_added_q)
   K_gen = norm_added_k(X_gen * W_add_k_proj)
   V_gen = X_gen * W_add_v_proj
   ```
   Full bidirectional spatial-temporal attention: any vision token may attend to any
   other across all frames and positions.

3. **Cross-stream interaction**
   Inside the packed kernel, generation tokens query the understanding keys to condition
   synthesis on the JSON prompt, while understanding tokens keep their causal progression.

**Two hard rules for any port** *(repo, `dual_stream.py`)*:
* `to_k` is the **understanding** pathway. Projecting video tokens through it would
  capture wrong-stream features silently, so there is deliberately **no fallback** from
  `add_k_proj` to `to_k` — an absent attribute warns and deactivates the plugin.
* The streams are **rank-2** (no batch dim), and the processor **returns a tuple**. A
  rank-3 assumption or a dropped tuple from the Wan ports is a silent no-op — which is the
  incident that motivated the `assert_effective()` gate.

With no sound and no action stream, the generation stream is **purely** the video latent
tokens, so `gen_video_span()` returns `(0, L_gen)` when the geometry divides; a mismatch
assumes video-first packing but says so loudly (flagged UNVERIFIED, to confirm on the
1-segment GPU audit).

---

### 2.2 Multimodal rotary position embeddings (mRoPE)

* Temporal coordinate `t ∈ [0, T_lat − 1]`; spatial `h ∈ [0, H_lat // 2 − 1]`,
  `w ∈ [0, W_lat // 2 − 1]` (the `// 2` is `latent_patch_size`).
* Text tokens take sequential 1D positions;
  `unified_3d_mrope_reset_spatial_ids = True` resets spatial ids across the unified
  sequence *(measured)*.
* Frequencies are computed on the fly from `inv_freq` (`Cosmos3VLTextRotaryEmbedding`,
  `rope_theta = 5e6`, interleaved) — no static table size limit, which is what enables
  native generation up to 400 frames and what makes RIFLEx inapplicable.

---

## 3. Plugin Interventions on Cosmos3 Attention

All three ports hook the **generation** pathway; none touches the understanding pathway.

```
                     Cosmos3 dual-stream block
                                 │
     ┌───────────────────────────┴───────────────────────────┐
     ▼                                                       ▼
Understanding pathway                                   Generation pathway
(causal text tokens)                                    (bidirectional vision latents)
                                                             │
                                                             ├─► Cosmos-MemAlign :
                                                             │   intercepts add_k_proj keys
                                                             │   (+ norm_added_k)
                                                             ├─► Cosmos-TeDiO :
                                                             │   measures gen_seq temporal
                                                             │   smoothness
                                                             └─► Cosmos-BachVid :
                                                                 caches / injects gen_out
                                                                 anchor tokens
```

---

### 3.1 Cosmos-TeDiO (`tedio_cosmos.py`)

* **Touchpoint**: `gen_seq`, recorded before delegating to the original processor.
* **Mechanism** — identical maths to the Wan plugin (the Cosmos VAE *is*
  `AutoencoderKLWan`, so latent geometry carries over):
  1. `gen_video_span()` → `(offset, length)`.
  2. Reshape `[T_lat, S, D] = [52, 390, 5120]`; spatially pool → `[52, 5120]`.
  3. `S_temp[i,j] = cos(X_bar_i, X_bar_j)` → `[52, 52]`.
  4. `D(A) = sum(S+ * W) / sum(S+)`, `W[i,j] = exp(−(i−j)^2 / 2σ²)`, `σ = 3.0`.
  5. `on_step_end()`: if `D(A) < 0.3` inside step range `[0.15, 0.85]`, blend a temporally
     Gaussian-smoothed copy into the **generated tail** latents with `α = 0.1`.
* The inherited Wan `__call__` would treat `gen_seq` as cross-attention context and record
  nothing — hence the direct dual-stream implementation.

---

### 3.2 Cosmos-BachVid (`bachvid_cosmos.py`)

* **Touchpoint**: `gen_out`, the generation output the processor returns (tuple preserved).
* **Layers**: `cache_layers: "auto"` = first 25% ∪ last 25% of `transformer.layers` →
  `0 … 15` ∪ `48 … 63` of 64.
* **Anchor slice**: `anchor_frame_count = 1` latent frame = `1 x 390 = 390` tokens.
* **Chunk 0 (cache)**, every `cache_every_n_steps = 3`:
  ```text
  C[step, layer, branch] = gen_out[offset : offset+390, :]    [390, 5120]  → CPU
  ```
* **Chunk ≥ 1 (inject)**:
  ```text
  gen_out[offset : offset+390, :] = (1 − beta)*gen_out[...] + beta*C[...],  beta = 0.7
  ```
* The CFG branch convention is **unverified on Cosmos**: the sequential-call counter is
  kept and a token-count guard skips injection on mismatch — confirm on the 1-segment GPU
  audit.

---

### 3.3 Cosmos-MemAlign (`memalign_cosmos.py`)

* **Touchpoint**: `norm_added_k(add_k_proj(gen_seq))` on `probe_blocks` (Cosmos default
  `[2]`, `probe_heads = 4`, `spatial_pool = 4`).
* **Carried over from Wan**: memory bank, retrieval-gated loss (similarity gate + age ramp
  + mutual-NN + motion firewall), step scheduling, diagnose/guide state machine.
* **Overridden**: block discovery walks `transformer.layers`; the probe replay swaps a
  grad-enabled latent copy into the captured call's **`vision_tokens`** slot (a list of
  per-item pre-patchify tensors), not `hidden_states`, and skips loudly on shape mismatch;
  diagnose-mode clean re-encode is disabled (pooled-latent snapshots remain).
* **Safety**: default mode is `diagnose`; `guide` re-forwards `max(probe_blocks)+1` of 64
  layers of a 64B sharded model and carries an automatic OOM self-disable.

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
| **Visual conditioning** | Inpainting mask: 41 px context + 40 px generate, 96-ch control tensor into `vace_blocks` | Leading latent anchor `[0, 1]` ≈ **5 px frames**, replaced in-place; rest of the context dropped |
| **Mask channel** | 64 channels (8x8 pixel-unshuffle) | none — `patch_latent_dim = 48*2*2` exactly |
| **Text conditioning** | UMT5-XXL `[1, 512, 4096]` → 5,120, cross-attention | Structured JSON schema, ≤ 4096 tokens, packed as `und_seq` |
| **Intention events** | IntentAlign plugin (cross-attn guidance loss) | Native: timestamped `actions` in the JSON prompt |
| **Positional encoding** | Precomputed complex table `(1024, 64)`, split `[22 \| 21 \| 21]` | Dynamic mRoPE from `inv_freq`, `theta = 5e6`, interleaved |
| **FPS role** | encode setting only | **modeling input** — timestep modulation + mRoPE + prompt metadata |
| **Per-call frames** | `81` total (41 ctx + 40 gen) @ 16 fps | `205` total (5 anchored + 200 new) @ 24 fps; driver budget 241 |
| **Cross-attention** | Separate `attn2` block | Joint packed multimodal attention |
| **Size / VRAM** | 14B, ~28 GB BF16, single GPU | 64B, ~133 GB BF16, explicit layer-wise shard (4x A100-80 validated: 10/18/18/18) |
| **Scheduler** | UniPC flow-matching, 30 steps, `g = 5.0` | UniPC `flow_shift = 10.0`, 35 steps, `g = 6.0` (fails closed if not configurable) |
| **Safety filter** | none | `cosmos_guardrail`, mandatory, may pixelate faces |
| **Shipped plugins** | `tedio`, `bachvid`, `riflex` enabled | all ports disabled (clean baseline); arms built per-variant |
| **No-op protection** | none | `assert_effective()` fails the run closed |
