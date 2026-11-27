# Wan 2.2 VACE (14B) — Conditioning Axes, Attention Patterns, and Tensor Flow

In-depth analysis of the **conditioning axes** and **attention patterns** inside the
**Wan 2.2 VACE (`wan22_vace` → Wan2.1-VACE-14B)** continuation pipeline and its
inference-time plugins.

Companion document: `GEN_WAN_PLUGINS.md` (stage-by-stage tensor flow). Numbers are marked
*(repo)* — read out of this repository — or *(upstream)* — behaviour of
`diffusers.WanVACEPipeline`, which this repo calls but does not vendor.

---

## 1. Multi-Axis Conditioning System

Wan-VACE conditions a continuation on **six** interacting axes, injected at **four**
distinct places in the network: the VACE control branch (axes 1–2), cross-attention
(axes 3, 5, 6), test-time gradient guidance (axis 4), and AdaLN modulation (timestep only).

```
                          ┌──────────────────────────────────────────────┐
                          │              Conditioning Axes               │
                          └──────────────────────┬───────────────────────┘
                                                 │
 ┌───────────────┬───────────────┬───────────────┼───────────────┬───────────────┐
 ▼               ▼               ▼               ▼               ▼               ▼
Axis 1          Axis 2          Axis 3          Axis 4          Axis 5          Axis 6
Visual context  Identity        Hierarchical    Structured      Cinematography  Negative
+ inpaint mask  anchor          text            intention       "golden stack"  prompt
                                anticipation    events
41 px ctx,      1 ref frame,    L1 event        {phrase,        6 prose layers  Wan official
mod-4 aligned   prepended on    L2 interaction  start, end}     from YAML       (137 ch ZH)
40 px generate  the time axis   L3 scene graph  fractions
 │               │               │               │               │               │
 ▼               ▼               ▼               ▼               ▼               ▼
inactive/        prepended ref   UMT5-XXL        IntentAlign     folded into     UMT5-XXL
reactive split   latents on      512 x 4096      truncated       the positive    uncond
+ 8x8 mask       BOTH streams    → 512 x 5120    grad guidance   prompt string   branch
= 96-ch control                  cross-attn      on blocks 0-5                   (CFG)
→ vace_blocks
```

---

### 1.1 Axis 1 — Visual context & inpainting mask *(repo + upstream)*

* **Source**: real frames leading up to the Point of No Return (PNR) for chunk 0; the
  previously generated chunk's frames (in memory, no H.264 round-trip) for chunks ≥ 1.
* **Mod-4 temporal alignment** *(repo, `_align_context_mod4`)*:
  Wan's 3D VAE has causal temporal stride `s_t = 4` — pixel frames `4i−3 … 4i` compress
  into latent frame `i`.
  * If the context length is not `≡ 1 (mod 4)` the context/generate boundary falls
    *inside* a latent frame, blending real context pixels with gray placeholders and
    producing a visible seam at the chunk join.
  * Context is therefore trimmed to `N_ctx ≡ 1 (mod 4)`, e.g.
    `N_ctx = 41 → T_ctx_lat = (41 − 1) // 4 + 1 = 11` latent frames.
* **Mask tensor** *(repo builds the frames, upstream converts them)*:
  `41` black frames (`0` = keep/condition) ++ `40` white frames (`255` = generate).
  ```text
  m_pixel : [1, 1, 81, 480, 832] ∈ [0, 1]
      8x8 spatial pixel-unshuffle (one channel per sub-pixel position, s_s² = 64)
      + nearest-exact temporal interpolation to the latent grid
  m_lat   : [1, 64, 21, 60, 104]
  ```
* **Two complementary pixel streams, not one** *(upstream)* — this is what lets the model
  distinguish "pixels I must keep" from "slots I must fill":
  ```text
  inactive = video * (1 − m)     context pixels kept, future zeroed  → VAE → [1, 16, 21, 60, 104]
  reactive = video * m           gray placeholders kept, ctx zeroed  → VAE → [1, 16, 21, 60, 104]
  ```
* **Control-branch injection** — VACE does **not** channel-concatenate the condition into
  the main patch embed. It builds a separate 96-channel control tensor that runs through
  its own embedding and its own block stack:
  ```text
  control_hidden_states = cat([inactive, reactive, m_lat], dim=1)
                        = [1, 16 + 16 + 64 = 96, 21, 60, 104]      (= vace_in_channels)
           │
           ├─ vace_patch_embedding : Conv3d(96 → 5120, k = s = (1, 2, 2))
           ├─ vace_blocks          : produce hints h_j [1, L_seq, 5120]
           └─ injected ADDITIVELY into the main blocks listed in vace_layers:
                  X_l ← X_l + context_scale * h_j

  meanwhile the MAIN stream carries only the noisy target:
           patch_embedding : Conv3d(16 → 5120, k = s = (1, 2, 2))  on z_t
  ```
  Repo-side evidence *(repo, `plugins/base.py::is_temporal_self_attention`)*: every
  `vace_blocks.*` processor key is deliberately **excluded** from temporal plugins,
  because the control stream is not the generated video stream.

> **Consequence for every latent-editing plugin.** The noisy target covers **all 21**
> latent frames, context included — the context is re-synthesised each step and held in
> place only by the control branch. Plugins therefore restrict their edits to
> `z_t[:, :, T − T_gen_lat:, :, :]`, and the wrapper **tail-slices** the decoded video
> rather than trusting frame indices from the front.

---

### 1.2 Axis 2 — Reference-image identity anchor *(repo + upstream)*

* **Source** *(repo, `DEFAULT_ANCHOR_FRAMES = 1`)*: the **first real context frame of the
  segment**, re-sent on every chunk so identity is pinned to one image for the whole
  segment. Passed as `reference_images` only when the installed diffusers build exposes
  that parameter — otherwise the wrapper logs and drops it (never silently).
* **Temporal prepending** *(upstream)*: `x_ref [1, 3, R_px, 480, 832]` → VAE →
  `z_ref [1, 16, R_lat, 60, 104]`, prepended on the time axis of **both** the noisy target
  and the control streams (control gets `z_ref` in the inactive slot, zeros in the
  reactive slot, and a zero mask):
  ```text
  [1, 16, 21, 60, 104]  →  [1, 16, R_lat + 21, 60, 104]
  ```
* **Token-geometry impact**: sequence length grows from `21 x 1,560 = 32,760` to
  `(R_lat + 21) x 1,560` = `34,320` for a single anchor frame.
* **Why every plugin is tail-aligned** *(repo)*: prepended reference tokens shift the
  video's frame-0 away from token 0, so plugins compute
  `offset = seq_len − num_latent_frames * spatial` and index from there. A sequence length
  that is not a multiple of `spatial_tokens_per_frame` disables the plugin with a
  one-shot warning rather than mis-indexing.

---

### 1.3 Axis 3 — Hierarchical textual anticipation *(repo, `anticipation_conditioning.py`)*

The anticipation pipeline's `GlobalPrediction` JSONs carry three levels; the generation
side converts them to prose deterministically (no LLM in the loop — the text is the
experimental variable and must stay comparable across arms).

```
Level 1: Event text — one global narrative sentence
   │        get_event_text()   (+ optional mishap clause when will_fail)
   ▼
Level 2: Interaction rollout — timestamped tuples, narrated per chunk
   │        interaction_sentence() over frames inside the chunk's time window
   ▼
Level 3: Scene-graph rollout — nodes + subject/predicate/object edges + edge deltas
            scene_graph_sentence(), woven on top of the Level-2 narration
```

* **Interaction slot order** *(repo, `INTERACTION_SLOTS`)*:
  ```text
  (verb, primary_object, tool_object, destination, state_change_type, final_state)
  ```
* **Scene-graph clause**: `(subject → predicate → object)` plus `edge_delta` changes,
  e.g. `hand → holding → knife`, `knife → cutting → tomato`.
* **Timestamp convention** *(repo)*: `frames[*].timestamp_sec` are seconds **after** the
  PNR. Chunk `c` covers `[bounds[c][0], bounds[c][1])` on the same post-PNR clock, derived
  from cumulative generated frames at the generation FPS (Wan native: `16`).
* **Conditioning settings actually shipped** *(repo,
  `generation_anticipation_guided.yaml`)*: the canonical trio is
  `baseline` (control arm — no prediction text), `detection_text` (mishap clause only),
  `anticipation_text` (condensed L1+L2+L3 narrative). `event_text`,
  `interaction_chunked` and `sg_chunked` are finer-grained level ablations.
* **Encoding**: all prompt text is tokenised to `L_text ≤ 512` and encoded by UMT5-XXL to
  `[1, 512, 4096]`, then projected to `[1, 512, 5120]` by the transformer's
  `condition_embedder.text_embedder` before it reaches cross-attention.

---

### 1.4 Axis 4 — Structured intention events (IntentAlign only) *(repo)*

* **Format**: sub-phrases mapped to **chunk-local fractions** of the generated span:
  ```json
  { "phrase": "pour milk into pan", "start": 0.25, "end": 0.60 }
  ```
* **Construction** *(repo, `_events_for_window`)*: each event phrase is the *primary*
  interaction clause of a rollout frame — a **verbatim substring of the chunk narration**,
  which is what IntentAlign's token matching needs. The window is
  `center ± 0.25`, clipped to `[0, 1]`, where
  `center = (timestamp_sec − chunk_start) / chunk_duration`.
* **Mapping to latent frames**: over `T_gen_lat = 10` generated latent frames starting at
  latent index `11`, a window `[0.25, 0.60]` covers latent frames `[13, 17]`.
* **Path**: events travel **beside** the prompt, not inside it — they are handed to
  `plugin_stack.setup(intent_events=…)` and ignored entirely when IntentAlign is disabled
  (which it is by default).

---

### 1.5 Axis 5 — Cinematography & physics "golden stack" *(repo, `prompt_builder.py`)*

Six prose layers, all loaded from YAML under `configs/prompts/v2v/` and dataset-aware
(CaptainCook gets kitchen physics, HoloAssist assembly language, Oops generic-but-grounded):

1. **Subject & action** — primary agent and ongoing interaction.
2. **Environment** — dataset-specific room and lighting.
3. **Motion dynamics & material physics** — fluid viscosity, rigid-body dynamics, cloth.
4. **Camera anticipation** — follow the established egocentric head motion and anticipate
   where the camera moves next from the action trajectory.
5. **Consistency constraints** — identity retention, stable lighting, object persistence.
6. **Rendering style** — documentary realism, natural high-definition video.

Styles: `baseline`, `baseline_detailed`, `state_baseline`, `anticipated`
(`PromptStyle` enum). A `style_suffix` is appended to every positive prompt; the shipped
default is *"Realistic video, natural human motion, consistent lighting, objects keep
their appearance and identity."*

---

### 1.6 Axis 6 — Negative prompt conditioning *(repo)*

* **Wan default** (`wan22_vace.py::DEFAULT_NEGATIVE_PROMPT`): the official Chinese
  negative prompt from the Wan repo — **137 characters**, suppressing compression
  artefacts, deformities, static scenes and messy backgrounds. Wan is trained/evaluated
  with CFG against it; leaving the negative prompt empty measurably degrades quality.
* **Repo negative-prompt assets** (`configs/prompts/negative/`): `default.yaml`
  (329 chars) is used by the LTX wrappers and the vLLM backend; `anticipation.yaml`
  (406 chars, adds scene-change/physics suppressors) is used by
  `build_state_faithful_prompt()`. Neither replaces the Wan default on the VACE path
  unless a caller passes `negative_prompt` explicitly — the shipped
  `generation_anticipation_guided.yaml` sets `negative_prompt: null`, i.e. *use the Wan
  official prompt*.
* **Cost**: the negative prompt is a full second transformer forward per step (sequential
  CFG), not a batched one.

---

## 2. Attention Patterns & Transformer Mechanics

Each of the 40 Wan DiT blocks runs **3D-RoPE full self-attention** (`attn1`) followed by
**latent-to-text cross-attention** (`attn2`).

```
                Latent tokens X_l  [1, 32760, 5120]
                                 │
     ┌───────────────────────────┴───────────────────────────┐
     ▼                                                       ▼
Self-attention (attn1)                                 Cross-attention (attn2)
Q, K, V : [1, 40, 32760, 128]                          Q      : [1, 40, 32760, 128]
3D-RoPE over (t, h, w)                                 K, V   : [1, 40,   512, 128]
     │                                                       │
     ▼                                                       ▼
Full bidirectional pattern                             Latent-to-text map
A_self  : 32760 x 32760                                A_cross : 32760 x 512
```

---

### 2.1 3D-RoPE spatial-temporal self-attention

#### Axis split — the actual Wan partition *(repo, `infer_wan_axis_dims`)*

For `head_dim = 128`:
```text
h_dim = w_dim = 2 * (128 // 6) = 42
t_dim = 128 − 42 − 42          = 44
```
so a query head vector splits as `[ q_t (44) || q_h (42) || q_w (42) ]`, and the complex
frequency table has `128 // 2 = 64` columns laid out as `[ t 22 | h 21 | w 21 ]`.
(An earlier revision of this document claimed a 64/32/32 split — that is not Wan's
partition and would put RIFLEx's patch column in the wrong block.)

Rotary embedding is applied independently per axis using that axis's coordinate:
```text
q_rot_t = q_t * R_theta_t(t),   q_rot_h = q_h * R_theta_h(h),   q_rot_w = q_w * R_theta_w(w)
A_self[i, j] = softmax( dot(q_rot_i, k_rot_j) / sqrt(128) )
```

#### Expected temporal structure (illustrative)

```
                    Temporal attention structure (21 x 21 latent frames)
                     Frame 0    Frame 5    Frame 10   Frame 15   Frame 20
                    (context)  (context)  (boundary)   (gen)      (gen)
        Frame 0   [   1.0        0.8        0.4        0.2        0.1   ]
        Frame 5   [   0.8        1.0        0.6        0.3        0.2   ]
 ctx    Frame 10  [   0.4        0.6        1.0        0.7        0.4   ]
        ──────────┼─────────────────────────────────────────────────────┤
 gen    Frame 15  [   0.2        0.3        0.7        1.0        0.8   ]
        Frame 20  [   0.1        0.2        0.4        0.8        1.0   ]
```

* **Band-diagonal property**: healthy generations concentrate temporal energy near the
  diagonal, `|t_i − t_j| ≤ Δt`. This is exactly the quantity TeDiO measures.
* **Context anchoring**: generated frames (`t > 10`) keep strong attention back to the
  boundary latent (`t ≈ 10`) and to the anchor frames (`t = 0`).
* **Caveat**: the numbers above are illustrative. TeDiO does **not** read `A_self` — it
  computes a cheap cosine-similarity proxy on spatially pooled hidden states, because
  capturing real attention weights would mean reimplementing the QKV path.

---

### 2.2 Text-to-video cross-attention (`attn2`)

```text
Q_cross = LayerNorm(X') * W_Q            [1, 40, 32760, 128]
K, V    = text_5120 * W_{K,V}            [1, 40,   512, 128]
A_cross = softmax(Q K^T / sqrt(128))     [1, 40, 32760, 512]
```

Expected density (illustrative — the `diagnose` mode of IntentAlign exists precisely to
**test** whether this holds on egocentric data before trusting guidance):

```
 Token region            Prompt tokens (1 .. 512)
                 [Subject]  [Action]  [Tool]  [Destination]  [Style/Pad]
 Context frames  [  0.15      0.05     0.05       0.02          0.01   ]  weak text pull
 (tokens 0..17k) [  0.18      0.04     0.06       0.01          0.01   ]  (held by control branch)
 ────────────────┼──────────────────────────────────────────────────────┤
 Gen frames      [  0.30      0.45     0.35       0.40          0.02   ]  strong text pull
 (tokens 17k..32k)[ 0.28      0.50     0.38       0.42          0.02   ]  (synthesising future)
```

The boundary token index is `T_ctx_lat * S = 11 * 1,560 = 17,160` — measured from
`offset`, not from token 0, when a reference anchor is prepended.

---

## 3. Plugin Interventions on Attention Patterns

```
                               DiT block attention core
                                          │
            ┌─────────────────────────────┴─────────────────────────────┐
            ▼                                                           ▼
   Self-attention (attn1)                                      Cross-attention (attn2)
   │                                                           │
   ├─► RIFLEx  : rewrites one temporal column of the RoPE      └─► IntentAlign :
   │             table (setup only; dormant at native length)       - pooled A_cross over
   ├─► BachVid : caches / injects attention OUTPUT at the             event-token groups
   │             anchor latent frame (blocks 0-9, 30-39)             - salience + temporal
   ├─► MemAlign: re-projects pooled keys via to_k/norm_k                ordering losses
   │             (blocks 2, 4) into a cross-chunk bank               - truncated-grad step
   └─► TeDiO   : pools hidden states per latent frame                  on generated latents
                 (ALL blocks) → band-diagonal metric
```

Retired: **FreeLOC** and **LVSA** (both need a dense `seq x seq` mask, so they only ran at
reduced resolution and underperformed); **FreeLong** (deprecated 2026-07-20).

---

### 3.1 TeDiO — band-diagonal regularisation *(enabled by default)*

* **Problem**: motion jitter and frame flicker show up as dispersed off-diagonal energy in
  temporal structure.
* **Where**: `attn1` on **all** blocks (`target_layers: "all"`), not a mid-block subset.
* **Measurement**:
  ```text
  H_bar      = spatial mean of the attention INPUT per latent frame   [1, 21, 5120]
  S_temp[i,j]= cosine(H_bar_i, H_bar_j)                               [21, 21]
  D(A)       = sum(S+ * W) / sum(S+),  W[i,j] = exp(−(i−j)^2 / 2σ²),  σ = 3.0
  ```
  `S` is clamped at 0 first — cosine similarities can be negative, and a
  weighted-sum/total-sum ratio is only a `[0,1]` score over a non-negative distribution.
* **Correction**: when `D(A) < 0.3` and the step fraction lies in `[0.15, 0.85]`, blend a
  temporally Gaussian-smoothed copy (`σ_t = 1.0`, reflect padding) into the **generated
  tail latents only**, with `α = 0.1` — optionally scaled per frame by
  `ug_future/frame_alpha` so confident fast motion is left alone (TeDiO's known
  over-smoothing failure mode).

---

### 3.2 IntentAlign — cross-attention temporal guidance *(off by default)*

* **Problem**: "action neglect" (appearance continues, the intended action never happens)
  and "temporal collapse" (the action happens at the wrong time).
* **Where**: `attn2` in blocks `0 … 5`. The only plugin that targets cross-attention —
  the temporal self-attention filter deliberately does not apply.
* **Two losses over the relative attention mass of each event token group**:
  1. **Salience** — the group must reach high relative mass *somewhere* in the generated
     region (top `salience_top_frac = 2%` of tokens), `w_salience = 1.0`.
  2. **Temporal ordering** — its per-frame mass must concentrate inside the event's
     window, `w_ordering = 0.5`.
* **Memory**: queries pooled `4x` (`1560 → 390` per frame), `probe_heads = 16` of `40` —
  retaining full `(S_vid x 512)` maps across 6 blocks would cost many GB.
* **Update**: `torch.inference_mode(False)` + clone → truncated forward through 6 blocks
  (early exit) → backward → one RMS-normalised step at `lr = 0.1` on
  `z_t[:, :, 11:, :, :]`, every 2nd step over `[0.0, 0.5]` of denoising.
* **Run `mode: diagnose` first** — it dumps per-event temporal attention profiles from the
  *main* forward so you can check whether Wan's cross-attention localises intention
  semantics on your data at all before enabling guidance.

---

### 3.3 BachVid — anchor identity caching *(enabled by default)*

* **Problem**: faces and background textures drift across multi-chunk rollouts.
* **Where**: `attn1` **output** in the identity layers — `cache_layers: "auto"` = first
  25% ∪ last 25% → blocks `0 … 9` ∪ `30 … 39`.
* **Anchor span**: `anchor_frame_count = 1` latent frame = `1 x 1,560 = 1,560` tokens at
  `offset` (tail-aligned).
* **Chunk 0** (every 3rd step): `C[block, step, branch] = O_self[:, offset:offset+1560, :]`,
  detached and moved to CPU.
* **Chunk ≥ 1**: `O_self[anchor] ← (1 − β)*O_self[anchor] + β*C[…]` with a **constant**
  `β = injection_strength = 0.7`.
* Caching and injection both operate on the attention **output** so cached features and
  the injection site live in the same representation space. Requires the persistent
  plugin stack — a fresh stack per chunk silently disables injection.

---

### 3.4 MemAlign — cross-chunk retrieval-gated key matching *(off by default)*

* **Problem**: objects that leave the frame and return lose visual consistency.
* **Where**: `attn1` in `probe_blocks = [2, 4]`. Keys are re-projected through the block's
  **own** key path, `norm_k(to_k(pool_4(h)))`, keeping a strided subset of
  `probe_heads = 8` of `40` heads → feature dim `8 x 128 = 1,024`, `390` pooled tokens per
  latent frame. Keys, not attention outputs: keys are the model's own retrieval index, so
  matching probe keys against bank keys measures similarity in exactly the geometry the
  frozen model uses to decide "what is the same thing".
* **Gate** (fully detached — guidance cannot open its own gate):
  ```text
  s_ij   = cos(K_probe_i, K_bank_j)
  gate_i = sigmoid((max_j s_ij − s0 − ramp*age_i) / beta) * mutual_i * static_i
           s0 = 0.55, beta = 0.03, ramp = 0.02 per chunk of memory age
  ```
  * `mutual_i` — mutual-nearest-neighbour check (repeated-texture defence)
  * `static_i` — the top `motion_exclude_frac = 0.25` of latent temporal difference are
    **never** anchored (the frozen-motion firewall: consistency priors clamp only
    slowly-varying identity/scene content)
  * the age ramp is the post-PNR staleness defence — the scene changes irreversibly and
    old memory must not pull it back
* **Loss**: `L_mem = −sum_i gate_i * log sum_{j∈topk(8)} exp(s_ij / 0.07)`, applied as one
  RMS-normalised step at `lr = 0.05` on `z_t[:, :, 11:, :, :]`.
* Chunk 0 only fills the bank; chunks ≥ 1 retrieve. Context tokens are never probed or
  updated — they are real/carried-over content.

---

## 4. Summary: Conditioning Inputs vs. Attention Receptive Fields

| Conditioning axis | Injection mechanism | Active modules | Shape / receptive field |
| :--- | :--- | :--- | :--- |
| **Visual context** | `inactive`/`reactive` split → VACE control tensor | `vace_patch_embedding` + `vace_blocks` → additive hints at `vace_layers` | `[1, 32, 21, 60, 104]` of the 96-ch control |
| **Inpainting mask** | 8x8 pixel-unshuffle + temporal interp | same control tensor | `[1, 64, 21, 60, 104]` |
| **Noisy target** | main `patch_embedding` (16 ch) | all 40 DiT blocks | bidirectional self-attn `32760 x 32760` |
| **Reference anchor** | `torch.cat(dim=2)` on time, both streams | patch embeds + all blocks | `+R_lat * 1560` tokens, tail-alignment enforced |
| **Text anticipation** | cross-attention K/V | `attn2` in all 40 blocks | `32760 x 512` |
| **Intent events** | truncated-grad guidance | blocks `0 … 5` (`attn2`) | temporal-window concentration on 10 gen latents |
| **Identity cache** | attention-output blending | blocks `0 … 9`, `30 … 39` (`attn1`) | anchor span `1560 x 5120` |
| **Memory bank** | retrieval-gated key optimisation | blocks `2`, `4` (`attn1`) | `[3900, 1024]` probe vs `[M, 1024]` bank |
| **Timestep** | AdaLN — one global MLP → `[1, 6, 5120]`, plus a per-block `scale_shift_table` | every block + final head | global scale/shift/gate vectors |
