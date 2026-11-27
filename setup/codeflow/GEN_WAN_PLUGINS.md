# Wan 2.2 VACE (14B) & Plugins — End-to-End Tensor Flow and Architectural Walkthrough

This document details the exact tensor flow, data structures, intermediate shapes, and
lifecycle transformations for the **Wan 2.2 VACE (`wan22_vace` → Wan2.1-VACE-14B)**
video-continuation pipeline and its associated **inference-time plugins**.

**Provenance of the numbers below**

| Marker | Meaning |
| :--- | :--- |
| *(repo)* | Read directly out of this repository — `models/vid_gen/wan22_vace.py`, `models/vid_gen/plugins/*`, `scripts/run_generation_v2v.py`, `configs/generation/generation_pragya.yaml`. Authoritative. |
| *(upstream)* | Behaviour of `diffusers.WanVACEPipeline` / `WanVACETransformer3DModel`, which this repo calls but does not vendor. Consistent with the plugin-side introspection this repo *does* perform (processor keys, RoPE table layout, `vace_blocks.*` exclusion), but not re-derived here. |

---

## 1. System Dimensions & Geometry Reference

Standard production configuration — the values the chunked V2V driver actually uses
(`scripts/run_generation_v2v.py`, `configs/generation/generation_pragya.yaml`).

* **Batch Size (`B`)**: `1`. Conditional and unconditional CFG branches are **two
  sequential transformer calls**, not a batch of 2 *(repo — every plugin's
  `_next_branch_index` / `cfg_branch: "first"` depends on this)*.
* **Pixel Video Geometry** *(repo)*:
  * Total frames per pipeline call (`N`): `81` (`MODEL_MAX_FRAMES["wan22_vace"]`, and a
    valid `8k + 1` count)
  * Rolling context frames (`N_ctx`): `41` (`DEFAULT_CHUNK_CONTEXT`), trimmed to
    `N_ctx ≡ 1 (mod 4)` by `_align_context_mod4`
  * Generated future frames (`N_gen`): `40` (`= model_max − ctx_budget`)
  * Identity anchor frames (`R_px`): `1` (`DEFAULT_ANCHOR_FRAMES`), passed as
    `reference_images` only when the installed diffusers build supports it
  * Spatial resolution (`H × W`): `480 × 832`
  * Generation FPS: `16` (`MODEL_NATIVE_FPS["wan22_vace"]`)
* **3D Causal VAE (`AutoencoderKLWan`)** *(upstream)*:
  * Temporal compression (`s_t`): `4×` causal — pixel frames `4i−3 … 4i` → latent frame `i`
  * Spatial compression (`s_s`): `8×`
  * Latent channels (`C_lat`): `16`
  * `T_lat = (81 − 1) // 4 + 1 = 21`; of these `T_ctx_lat = (41 − 1) // 4 + 1 = 11`
    are context and `T_gen_lat = 10` are generated
  * `H_lat = 480 // 8 = 60`, `W_lat = 832 // 8 = 104`
* **DiT tokenisation (Wan 14B backbone)** *(upstream)*:
  * 3D patch size `(p_t, p_h, p_w) = (1, 2, 2)`
  * Spatial tokens per latent frame `S = (60 // 2) × (104 // 2) = 30 × 52 = 1,560`
  * Sequence length `L_seq = 21 × 1,560 = 32,760` — **`22 × 1,560 = 34,320` when the
    reference anchor is active** (reference latents are prepended on the time axis)
  * Hidden dim `D_model = 5,120`; heads `H = 40`; head dim `D_head = 128`; depth `40` blocks
  * FFN: **GELU-approximate (tanh) MLP**, inner dim `13,824` — *not* SwiGLU
  * VACE control branch: `vace_patch_embedding` (`96 → 5,120`) + `vace_blocks`, whose
    outputs are injected **additively** into the main blocks listed in the checkpoint's
    `vace_layers`
* **Text conditioning (UMT5-XXL)** *(upstream)*:
  * `L_text ≤ 512` tokens, `D_text = 4,096`, projected to `5,120` by the transformer's
    `condition_embedder.text_embedder` before cross-attention
* **Sampling** *(repo)*: UniPC flow-matching, `30` steps, `guidance_scale = 5.0`, seeded
  `torch.manual_seed(seed)`.

> **Frame-count invariants the wrapper enforces** *(repo,
> `wan22_vace.py::generate_continuation`)*: total must be `8k + 1` and `≤ 81`; context
> must be `≡ 1 (mod 4)`; at least one generated latent frame must remain
> (`len(context) ≤ total − 4`). A context length that is not `≡ 1 (mod 4)` puts the
> context/generate boundary *inside* a latent frame — that latent mixes real context
> pixels with gray placeholders and produces a visible seam at the chunk join.

---

## 2. End-to-End Pipeline Data Flow

The previous revision of this document compressed conditioning into a single box. The
real path has **four independent conditioning streams** (visual context, inpainting
mask, identity anchor, text) built separately, encoded separately, and injected at three
different places — and a **noisy target that covers the whole span, context included**.
Each stage below is a distinct tensor transformation.

### 2.0 Stage map

```
 STAGE A          STAGE B           STAGE C            STAGE D          STAGE E
 host / PIL       text encode       pixel → latent     noise init       injection
 ─────────        ───────────       ──────────────     ──────────       ─────────
 rolling ctx  →   UMT5-XXL      →   VAE encode     →   z_T ~ N(0,I) →   patch embed
 mask frames      cond + uncond     inactive/reactive  UniPC sigmas     + VACE hints
 gray pad                           mask unshuffle
 anchor frame                       ref latents
                                                                            │
                                                                            ▼
 STAGE I          STAGE H           STAGE G            STAGE F
 decode           CFG + step        head               40x DiT block
 ────────         ──────────        ────               ─────────────
 strip refs   ←   v = u+g(c−u)  ←   unpatchify    ←   AdaLN / self-attn+RoPE
 VAE decode       UniPC step                           cross-attn / GELU MLP
 tail slice       plugin callback                       ▲
                        │                               │
                        └───────── iterate 30 steps ────┘
```

---

### 2.1 Stage A — Context assembly (host side, PIL) *(repo)*

```
 real pre-PNR frames                previously generated chunk frames
 (chunk 0)                          (chunks >= 1, in-memory PIL — no H.264 round-trip)
          │                                        │
          └────────────────┬───────────────────────┘
                           ▼
              rolling context window
                           │
        ┌──────────────────┴──────────────────┐
        │ subsample=True  (single-call path)  │ subsample=False (chunked driver)
        │  70/30 split:                       │  keep contiguous tail
        │   - always keep frame 0             │  (cadence preserved — double
        │   - last 30% preserved intact       │   subsampling causes jitter)
        │   - middle uniformly sampled        │
        └──────────────────┬──────────────────┘
                           ▼
          _align_context_mod4  →  N_ctx ≡ 1 (mod 4)   [41]
                           ▼
              resize LANCZOS → 832 x 480
                           │
      ┌────────────────────┼──────────────────────────┬─────────────────────┐
      ▼                    ▼                          ▼                     ▼
 condition_video      mask_video               reference_images        (text: Stage B)
 ctx[41]              black(0) x 41            context_frames[:1]
 ++ gray(128) x 40    ++ white(255) x 40       (identity anchor,
 = 81 PIL RGB         = 81 PIL L               persistent across chunks)
```

* The `40` future slots are **neutral gray `(128, 128, 128)`** — not black, not noise.
  They are placeholders whose pixels the mask discards.
* `black = 0 = keep / condition`, `white = 255 = generate`.
* The anchor is the *first* real context frame of the segment and is re-sent on **every**
  chunk, so identity is pinned to the same image for the whole segment.

---

### 2.2 Stage B — Text conditioning *(repo → upstream)*

```
 anticipation GlobalPrediction JSON            prompt_builder 6-layer golden stack
 (L1 event / L2 interactions / L3 SG)          (subject, environment, physics,
          │                                     camera, consistency, style)
          └───────────────┬────────────────────────────────┘
                          ▼
              positive prompt (per chunk)          negative prompt
                          │                        (Wan official, 137 chars ZH,
                          │                         unless the caller overrides)
                          ▼                                  ▼
                 UMT5-XXL tokenizer (max 512) ───────────────┘
                          ▼
       prompt_embeds  [1, 512, 4096]     negative_prompt_embeds  [1, 512, 4096]
                          ▼
       condition_embedder.text_embedder → [1, 512, 5120]   (per CFG branch)
```

`intent_events` (`{"phrase", "start", "end"}`, fractions of the chunk's generated span)
travel **beside** the prompt, not inside it: they go to `plugin_stack.setup()` and are
consumed only by IntentAlign.

---

### 2.3 Stage C — Pixel → VACE control latents *(upstream)*

This is the stage the old diagram collapsed into "3D Causal VAE Encoder". VACE does
**not** encode the padded video once; it splits it into two complementary streams so the
model can tell "real pixels I must keep" from "slots I must fill".

```
 condition_video [1, 3, 81, 480, 832] ∈ [−1, 1]     mask_video [1, 1, 81, 480, 832] ∈ [0, 1]
             │                                                   │
             ├───────────────────────────────┬───────────────────┤
             ▼                               ▼                   ▼
   inactive = video * (1 − m)      reactive = video * m     8x8 pixel-unshuffle
   (context pixels kept,           (gray placeholders kept,  → [1, 64, 81, 60, 104]
    future zeroed)                  context zeroed)          nearest-interp on T
             │                               │                   ▼
        VAE encode                      VAE encode          m_lat [1, 64, 21, 60, 104]
             ▼                               ▼                   │
   [1, 16, 21, 60, 104]            [1, 16, 21, 60, 104]          │
             │                               │                   │
             │  (anchor active: prepend ref latent / zeros / zero-mask on the T axis)
             ▼                               ▼                   ▼
   [1, 16, 21+R, 60, 104]          [1, 16, 21+R, 60, 104]   [1, 64, 21+R, 60, 104]
             └───────────────┬───────────────┴───────────────────┘
                             ▼
              torch.cat(dim=1)  →  control_hidden_states
                    [1, 16 + 16 + 64 = 96, 21+R, 60, 104]
```

* The mask reaches the latent grid by an **8x8 spatial pixel-unshuffle** (one channel per
  sub-pixel position, `s_s² = 64` channels) followed by nearest-neighbour temporal
  interpolation — *not* by a 4-channel downsample. `96 = 16 + 16 + 64` is exactly the
  transformer's `vace_in_channels`.
* `R = R_lat` is the reference-latent count (`1` anchor image → `1` latent frame). When
  the installed build has no `reference_images` parameter the wrapper logs and drops the
  anchor, and `R = 0` *(repo)*.

---

### 2.4 Stage D — Noisy target latents *(upstream)*

```
      generator = torch.manual_seed(seed)
                       ▼
      z_T ~ N(0, I)  →  [1, 16, 21+R, 60, 104]      ← the TARGET, fully noised
                       ▼
      UniPC flow-matching schedule: 30 steps, sigmas σ_30 … σ_1
```

**The most often mis-drawn fact about this pipeline:** the noisy target spans **all**
`21` latent frames, context included. VACE is *not* an image-to-video pipeline that
copies context latents into the target and denoises only the tail. The context is
re-synthesised every step and is held in place solely by the control branch (Stage C) —
which is exactly why:

* the mod-4 boundary matters (a half-context latent frame is only half-conditioned);
* the decoded output must be **tail-sliced** rather than trusted frame-for-frame;
* TeDiO / IntentAlign / MemAlign all restrict their latent edits to
  `z_t[:, :, T − T_gen_lat:, :, :]` — editing context latents would fight the control
  branch *(repo)*.

---

### 2.5 Stage E — Dual patch-embedding and hint injection *(upstream)*

```
   z_t [1, 16, 21+R, 60, 104]              control_hidden_states [1, 96, 21+R, 60, 104]
              │                                          │
      patch_embedding                          vace_patch_embedding
      Conv3d(16 → 5120, k=s=(1,2,2))          Conv3d(96 → 5120, k=s=(1,2,2))
              ▼                                          ▼
      X_0 [1, L_seq, 5120]                     C_0 [1, L_ctrl, 5120]
      L_seq = (21+R) * 1560                    (zero-padded to L_seq)
              │                                          │
              │                                    vace_blocks
              │                                          ▼
              │                              hints h_j [1, L_seq, 5120]
              └──────────────► main block l ◄────────────┘
                     X_l ← X_l + context_scale * h_j   for l ∈ vace_layers
```

Two consequences the plugins depend on *(repo)*:

* `is_temporal_self_attention()` **excludes** every `vace_blocks.*` processor key — the
  control stream is not the generated video stream, and wrapping it would measure the
  wrong tensor.
* Because reference latents are *prepended*, video tokens are **tail-aligned**. Every
  plugin computes `offset = seq_len − num_latent_frames * spatial` and indexes from
  there, never from token 0.

---

### 2.6 Stage F — One DiT block, `l = 0 … 39` *(upstream)*

#### F.1 AdaLN modulation
A **single global** timestep MLP produces `temb` of shape `[1, 6, 5120]` for the whole
network; each block adds its own learned `scale_shift_table` (`[1, 6, 5120]`) and chunks
the result into `(γ₁, β₁, α₁, γ₂, β₂, α₂)`. There is no per-block projection MLP.

#### F.2 Self-attention with 3D-RoPE
```
 X_norm = LayerNorm(X_l) * (1 + γ₁) + β₁            [1, 32760, 5120]
 Q, K, V = X_norm * W_{Q,K,V}                       [1, 40, 32760, 128]  (+ RMSNorm on Q, K)
 3D-RoPE axis split (repo: infer_wan_axis_dims):
     h_dim = w_dim = 2 * (128 // 6) = 42
     t_dim = 128 − 42 − 42          = 44
   → complex table columns [ t 22 | h 21 | w 21 ] = 64
 O_self = FlashAttention(Q_rot, K_rot, V)           [1, 32760, 5120]
 X'     = X_l + α₁ * (O_self * W_O)
```

#### F.3 Cross-attention (`attn2`)
```
 Q_cross = LayerNorm(X') * W_Q            [1, 40, 32760, 128]
 K, V    = text_5120 * W_{K,V}            [1, 40,   512, 128]
 A_cross = softmax(Q K^T / sqrt(128))     [1, 40, 32760, 512]
 X''     = X' + A_cross * V * W_O
```

#### F.4 Feed-forward
```
 X_n     = LayerNorm(X'') * (1 + γ₂) + β₂
 O_ffn   = GELU_tanh(X_n * W_up) * W_down    W_up [5120, 13824], W_down [13824, 5120]
 X_{l+1} = X'' + α₂ * O_ffn
```

---

### 2.7 Stage G — Head & unpatchify *(upstream)*

```
 X_final = norm_out(X_40), modulated by the final scale_shift_table   [1, 32760, 5120]
 Y = X_final * W_head                                                 [1, 32760, 64]
     64 = p_t * p_h * p_w * C_lat = 1 * 2 * 2 * 16
 reshape [1, 21, 30, 52, 1, 2, 2, 16] → v_θ [1, 16, 21+R, 60, 104]
```

---

### 2.8 Stage H — CFG, scheduler step, plugin callback

```
 v_cond   = DiT(z_t, t, c_cond,   control)     ← call 1  (branch index 0)
 v_uncond = DiT(z_t, t, c_uncond, control)     ← call 2  (branch index 1)
 v_hat    = v_uncond + 5.0 * (v_cond − v_uncond)
 z_{t−1}  = UniPCScheduler.step(v_hat, t, z_t)
 callback_on_step_end(latents=z_{t−1}) → PluginStack.step_callback   ← plugins edit HERE
```

`callback_on_step_end_tensor_inputs` is `["latents"]`, plus any extra name a plugin
requests *and* the pipeline declares in `_callback_tensor_inputs` (IntentAlign's
bidirectional mode asks for `prompt_embeds`) *(repo)*.

---

### 2.9 Stage I — Decode & slice *(upstream + repo)*

```
 after 30 steps:  z_0 [1, 16, 21+R, 60, 104]
        │  strip prepended reference latents:  z_0[:, :, R:, :, :]
        ▼
 VAE decode → x_hat [1, 3, 81, 480, 832]
        │  TAIL slice (never front-counted — some builds still emit ref frames)
        ▼
 x_generated = x_hat[:, :, −40:, :, :]  →  export_to_video(fps=16)
```

---

## 3. Numeric Recap

### 3.1 Input preparation

| Tensor | Construction | Shape | dtype |
| :--- | :--- | :--- | :--- |
| `condition_video` | 41 resized context frames ++ 40 gray `(128,128,128)` | `[1, 3, 81, 480, 832]` | fp32 → `[−1, 1]` |
| `mask_video` | 41 x `L`-mode black ++ 40 x white | `[1, 1, 81, 480, 832]` | fp32 → `[0, 1]` |
| `reference_images` | `context_frames[:1]`, LANCZOS to `832x480` | `[1, 3, 1, 480, 832]` | fp32 |
| `prompt_embeds` | UMT5-XXL, 512-token cap | `[1, 512, 4096]` | bf16 |

### 3.2 VAE encode & control assembly (with `R = 1`)

| Tensor | Shape |
| :--- | :--- |
| `inactive` latents | `[1, 16, 22, 60, 104]` |
| `reactive` latents | `[1, 16, 22, 60, 104]` |
| `m_lat` (8x8 unshuffle) | `[1, 64, 22, 60, 104]` |
| `control_hidden_states` | `[1, 96, 22, 60, 104]` |
| `z_T` (noisy target) | `[1, 16, 22, 60, 104]` |
| `X_0` (main tokens) | `[1, 34320, 5120]` |

---

## 4. Plugin Interceptions & Intermediate Tensor Traversal

Canonical stack order *(repo, `plugins/__init__.py::CANONICAL_ORDER`)*:

```
riflex → ug_future → intent_align → memalign → tedio → freelong
       → bachvid → freeloc → lvsa → mix_experts
```

Rationale: RIFLEx first (it patches RoPE before any attention runs); the `ug_future`
estimator next so its maps are published before consumers read them; the test-time
optimisation plugins (IntentAlign, MemAlign) before the latent-smoothing plugins; LVSA
last of the attention plugins because it rewrites the attention pattern itself;
MixExperts last so its repulsion acts on the final per-step latents.

**Shipped enabled set** *(repo, `generation_pragya.yaml`)*: `tedio`, `bachvid`, `riflex`.
Everything else is `enabled: false` and is switched on per-arm by
`run_plugin_ablation.py`. `freelong` is deprecated; `freeloc` / `lvsa` are retired (code
present, no config block).

```
                ┌────────────────────────────────────────────────────────────┐
                │ 1. Setup — once per chunk, before denoising                │
                │    plugin_stack.setup(pipe, num_frames=81, chunk_idx,      │
                │        num_inference_steps=30, num_latent_frames=21,       │
                │        spatial_tokens_per_frame=1560,                      │
                │        native_num_latent_frames=21,                        │
                │        context_latent_frames=11, prompt, intent_events)    │
                │    - RIFLEx patches every transformer's RoPE freqs table   │
                │    - BachVid / MemAlign keep cross-chunk caches (the stack │
                │      instance is REUSED across generate_continuation calls)│
                │    - Composed attention processors installed on the 40     │
                │      blocks (vace_blocks.* and attn2 filtered out, except  │
                │      IntentAlign which deliberately targets attn2)         │
                │    Transactional: a failure tears down in reverse order    │
                └───────────────────────────┬────────────────────────────────┘
                                            │
 ┌──────────────────────────────────────────┴───────────────────────────────────────────┐
 │ Denoising step s = 0 … 29                                                            │
 │                                                                                      │
 │  (1) Conditional DiT forward (branch 0)                                              │
 │      tokens X: [1, 32760, 5120]  (34320 with anchor)                                 │
 │      blocks 0-5    attn2 : IntentAlign captures pooled A_cross (probe/diagnose)      │
 │      blocks 2, 4   attn1 : MemAlign captures pooled keys                             │
 │      blocks 0-9,                                                                     │
 │            30-39   attn1 : BachVid caches (chunk 0) / injects (chunk >= 1) O_self    │
 │      blocks 0-39   attn1 : TeDiO pools to [1, 21, 5120] → S_temp [21, 21]            │
 │      → v_cond [1, 16, 21, 60, 104]                                                   │
 │                                                                                      │
 │  (2) Unconditional DiT forward (branch 1) → v_uncond                                 │
 │      (branch-aware plugins keep a separate cache slot per branch)                    │
 │                                                                                      │
 │  (3) UGFuture estimator (pre/post hooks around the transformer)                      │
 │      C   = mean((v_cond − v_uncond)^2, dim=1), mean-normalised  [21, 60, 104]        │
 │      x0  = z_t − sigma_t * v_hat ; Welford running variance     [21, 60, 104]        │
 │      + tedio/frame_smoothness [21] from the blackboard                               │
 │      → publishes ug_future/{U, C_map, frame_U, frame_alpha}                          │
 │                                                                                      │
 │  (4) Test-time optimisation (inside on_step_end, escapes inference_mode)             │
 │      IntentAlign : truncated fwd+bwd over blocks 0-5 → z_t[:, :, 11:, :, :] step     │
 │      MemAlign    : truncated fwd+bwd over blocks 0-4 → z_t[:, :, 11:, :, :] step     │
 │      (both set shared["probe_active"] so capture hooks ignore the replay)            │
 │                                                                                      │
 │  (5) Latent regularisation                                                           │
 │      TeDiO      : if D(A) < 0.3 → z_t[:, :, 11:] ← (1−a)*z + a*gaussian_t(z)         │
 │      MixExperts : batch repulsion (B >= 2) + CADS condition annealing                │
 └──────────────────────────────────────────┬───────────────────────────────────────────┘
                                            │
                ┌───────────────────────────┴────────────────────────────────┐
                │ 2. Teardown — always, even on exception                    │
                │    - attention processors restored per transformer         │
                │    - RIFLEx RoPE columns restored from saved clones        │
                │    - cross-chunk caches (BachVid, MemAlign bank) PRESERVED │
                │      on the plugin instance                                │
                │    NOTE: the Wan stack has NO assert_effective() gate —    │
                │    only the Cosmos3 stack fails closed on silent no-ops.   │
                └────────────────────────────────────────────────────────────┘
```

---

### 4.1 Detailed plugin-by-plugin tensor specifications

#### 1. RIFLEx (`riflex.py`) — **enabled by default (but dormant at 81 frames)**
* **Hook**: `setup()` / `teardown()` on each transformer's `WanRotaryPosEmbed`
  (`iter_pipe_transformers` covers `transformer` **and** `transformer_2`).
* **Input**: precomputed complex table `self.freqs` of shape
  `(max_seq_len, head_dim // 2)` = `(1024, 64)` by default, laid out as `[ t 22 | h 21 | w 21 ]`.
* **Operation**: find the intrinsic temporal index `k` (first frequency whose period
  exceeds `L_test` **latent** frames), then rewrite temporal **column** `k−1` across all
  positions — not a scalar write:
  ```text
  theta' = safety_factor * 2*pi / L_test          (safety_factor = 0.9)
  F[n, k−1] = exp(1j * n * theta')
  ```
* **Activation gate**: skips entirely when `L_test <= native_num_latent_frames`. At the
  shipped `81`-frame chunk (`L_test = native = 21`) **RIFLEx does nothing** — it is
  enabled in the config only so longer-chunk runs pick it up automatically.
* **Cost**: zero at inference; one-time table patch, restored at teardown.

---

#### 2. UGFuture (`ug_future.py`) — *disabled by default*
* **Hook**: pre/post forward hooks around the transformer + `on_step_end()`.
* **Inputs**: `v_cond`, `v_uncond` `[1, 16, 21, 60, 104]`; `sigma_t`;
  `tedio/frame_smoothness [21]`.
* **Intermediates**: conflict map `C [21, 60, 104]` (EMA `0.7`, steps `[0.1, 0.9]`);
  Welford variance of `x0_hat` over the **late** window `[0.4, 0.95]`; rank-normalised
  fusion `U = 0.6 * V_x0 + 0.4 * (1 − s_tedio)`.
* **Published**: `ug_future/U [21,60,104]`, `C_map`, `frame_U [21]`, `frame_alpha [21]`.
* **Actuators (guide mode)**: `tedio_gating` (default on) publishes `frame_alpha`;
  `cfg_rescale` (default off) rewrites the uncond branch to realise a per-region
  effective scale bounded by `omega_min/max ∈ [0.6, 1.2] x g`.
* Only `tedio_gating` is on, so **UGFuture does nothing unless TeDiO is also enabled**.

---

#### 3. IntentAlign (`intent_align.py`) — *disabled by default*
* **Hook**: cross-attention (`attn2`) processors in blocks `0 … query_blocks−1` (`6`),
  plus `on_step_end()`. The only plugin that deliberately targets `attn2`.
* **Token slice** (tail-aligned): `offset = seq_len − 21 * 1560`;
  probe region `[offset + 11*1560, offset + 21*1560)` = the `15,600` generated tokens;
  diagnose region = the whole `21`-frame video span.
* **Memory control**: queries are spatially pooled by `spatial_pool = 4`
  (`1560 → 390` per frame) and only `probe_heads = 16` of `40` heads are probed —
  without this the retained `(S_vid x 512)` maps across 6 blocks cost many GB.
* **Losses**: relative attention mass `rel_mass [G, S_pooled]` per event group `G`
  → `L = w_sal * salience(top 2%) + w_ord * ordering(frame_mass, window)`
  with `w_sal = 1.0`, `w_ord = 0.5`.
* **Update**: `torch.inference_mode(False)` + clone → truncated forward through 6 blocks
  (early exit) → backward → `inner_steps = 1` RMS-normalised step at `lr = 0.1` on
  `z_t[:, :, 11:, :, :]` `[1, 16, 10, 60, 104]`, every 2nd step over the first half of
  denoising (`active_step_range [0.0, 0.5]`).
* **Events**: windows come from `_events_for_window` — each interaction clause gets
  `center ± 0.25` in chunk-local fractions.

---

#### 4. MemAlign (`memalign.py`) — *disabled by default*
* **Hook**: self-attention (`attn1`) processors in `probe_blocks = [2, 4]` + `on_step_end()`.
* **Key capture**: re-runs the block's *own* key path on pooled hidden states —
  `norm_k(to_k(pool_4(h)))` — then keeps a strided subset of `probe_heads = 8` of `40`
  heads. Feature dim `= 8 * 128 = 1,024`; `390` pooled tokens per latent frame.
  * bank region: all frames on chunk 0, generated frames only afterwards
  * probe region: generated frames only — context tokens are never probed or updated
* **Bank**: snapshots every `4`th step within step-fraction `[0.0, 0.55]`, fp16 on CPU,
  `keep_last_chunks = 3` with chunk 0 always retained (~10-20 MB/chunk).
* **Gate** (fully detached — guidance cannot open its own gate):
  ```text
  gate_i = sigmoid((s_max_i − s0 − ramp*age_i) / beta) * mutual_i * static_i
           s0 = 0.55, beta = 0.03, ramp = 0.02/chunk, motion_exclude_frac = 0.25
  ```
* **Loss / update**: `L_mem = −sum_i gate_i * log sum_{j in topk(8)} exp(s_ij / 0.07)`;
  RMS-normalised step at `lr = 0.05` on `z_t[:, :, 11:, :, :]`, every 2nd step in
  `[0.0, 0.5]`.
* **Known limit** *(repo)*: guide-mode probes do not fit CaptainCook chunks on 80 GB; the
  plugin self-disables there. Launch with
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

---

#### 5. TeDiO (`tedio.py`) — **enabled by default**
* **Hook**: self-attention (`attn1`) processors on **all** blocks
  (`target_layers: "all"` → `0 … 39`), plus `on_step_end()`.
* **Measurement** (a *proxy* for the attention map, not the map itself — capturing real
  weights would mean reimplementing QKV):
  ```text
  H          : [1, 32760, 5120]                (attention INPUT hidden states)
  H_framed   : [1, 21, 1560, 5120]
  H_bar      : mean over spatial              → [1, 21, 5120]
  S_temp[i,j]: cosine(H_bar_i, H_bar_j)       → [21, 21]
  D(A)       = sum(S+ * W) / sum(S+),  W[i,j] = exp(−(i−j)^2 / 2*sigma^2),  sigma = 3.0
               (S clamped at 0 — cosine similarities can be negative)
  ```
  The row-wise variant `s_f ∈ [0,1]^21` is published as `tedio/frame_smoothness`.
* **Correction** (`on_step_end`, only when `D(A) < threshold = 0.3` and the step fraction
  lies in `[0.15, 0.85]`):
  ```text
  start   = T − T_gen_lat                        ← generated tail ONLY
  z_sm    = gaussian1d(z_t[:, :, start:], sigma_t = 1.0, reflect padding)
  a_eff   = 0.1 * ug_future/frame_alpha[start:]  (scalar 0.1 when UGFuture is off)
  z_t[:, :, start:] ← (1 − a_eff)*z_t[:, :, start:] + a_eff*z_sm
  ```
  Context and reference latent frames are never touched.

---

#### 6. BachVid (`bachvid.py`) — **enabled by default**
* **Hook**: self-attention (`attn1`) **output** in the identity layers.
  `cache_layers: "auto"` = first 25% ∪ last 25% of depth → blocks `0 … 9` ∪ `30 … 39`
  for a 40-block DiT.
* **Anchor span** (tail-aligned): `anchor_frame_count = 1` latent frame
  → `1 * 1560 = 1,560` tokens at `offset = seq_len − 21*1560`.
* **Chunk 0 — cache**, every `cache_every_n_steps = 3` steps:
  ```text
  C[block, step, branch] = O_self[:, offset : offset+1560, :].detach()   [1, 1560, 5120]
  → moved to CPU (move_cache_to_cpu: true)
  ```
* **Chunk >= 1 — inject**, using the nearest cached step:
  ```text
  O_self[:, offset : offset+1560, :] =
      (1 − beta)*O_self[...] + beta*C[block, nearest_step, branch],   beta = 0.7 (CONSTANT)
  ```
  `injection_strength` is a flat config value — there is no per-step ramp. Branch-count
  mismatches fall back to the conditional branch's cache; batch-size mismatches skip with
  a one-shot warning.
* **Requires** the persistent stack — a fresh `PluginStack` per chunk silently disables
  injection.

---

#### 7. MixExperts (`mix_experts.py`) — *disabled by default*
* Particle-guidance repulsion between batched samples — **inert at `B = 1`**, which is
  what this repo generates — plus CADS condition annealing (`cads_anneal_end = 0.4`,
  `cads_noise_scale = 0.1`), which *does* act on single-sample runs and is the lever for
  seed-to-seed diversity across branch runs.

---

## 5. Summary Table: Tensor Shapes Across Pipeline & Plugins

Shapes assume the shipped `81`-frame / `832x480` chunk **without** the reference anchor
(`R = 0`); add one latent frame (`+1560` tokens) throughout when the anchor is active.

| Pipeline stage / plugin | Active module | Input shape | Output shape | dtype |
| :--- | :--- | :--- | :--- | :--- |
| **Context assembly** | `subsample_context` + `_align_context_mod4` | `list[PIL]` | `41 x PIL(832x480)` | uint8 |
| **Condition video** | ctx ++ gray pad | `81 x PIL` | `[1, 3, 81, 480, 832]` | fp32 |
| **Mask video** | `_build_mask_frames` | `41x0 ++ 40x255` | `[1, 1, 81, 480, 832]` | fp32 |
| **Text encode** | UMT5-XXL | prompt str | `[1, 512, 4096]` | bf16 |
| **Text projection** | `condition_embedder.text_embedder` | `[1, 512, 4096]` | `[1, 512, 5120]` | bf16 |
| **VAE encode (inactive)** | `AutoencoderKLWan` | `[1, 3, 81, 480, 832]` | `[1, 16, 21, 60, 104]` | bf16 |
| **VAE encode (reactive)** | `AutoencoderKLWan` | `[1, 3, 81, 480, 832]` | `[1, 16, 21, 60, 104]` | bf16 |
| **Mask → latent grid** | 8x8 unshuffle + nearest interp | `[1, 1, 81, 480, 832]` | `[1, 64, 21, 60, 104]` | bf16 |
| **VACE control concat** | `torch.cat(dim=1)` | `16 + 16 + 64` | `[1, 96, 21, 60, 104]` | bf16 |
| **Noisy target init** | `randn(generator)` | — | `[1, 16, 21, 60, 104]` | fp32 → bf16 |
| **Main patchify** | `patch_embedding` Conv3d | `[1, 16, 21, 60, 104]` | `[1, 32760, 5120]` | bf16 |
| **VACE patchify** | `vace_patch_embedding` Conv3d | `[1, 96, 21, 60, 104]` | `[1, 32760, 5120]` | bf16 |
| **RoPE table** | `WanRotaryPosEmbed` | `(1024, 64)` complex | same | complex64 |
| **Self-attention** | `attn1` | `[1, 32760, 5120]` | `[1, 32760, 5120]` | bf16 |
| **Cross-attention** | `attn2` | Q `[1, 32760, 5120]`, KV `[1, 512, 5120]` | `[1, 32760, 5120]` | bf16 |
| **FFN (GELU-tanh)** | `WanFeedForward` | `[1, 32760, 5120]` | `[1, 32760, 5120]` | bf16 |
| **Head + unpatchify** | `proj_out` | `[1, 32760, 5120]` | `[1, 16, 21, 60, 104]` | bf16 |
| **CFG combine** | pipeline | `2 x [1,16,21,60,104]` | `[1, 16, 21, 60, 104]` | bf16 |
| **Scheduler step** | `UniPCMultistepScheduler` | `v_hat, z_t` | `z_{t−1}` | fp32 |
| **RIFLEx** | `setup()` | `F (1024, 64)` | `F' (1024, 64)` | complex64 |
| **UGFuture** | fwd hooks + `on_step_end` | `v_c, v_u [1,16,21,60,104]` | `U [21,60,104]`, `alpha [21]` | fp32 |
| **IntentAlign** | `attn2` 0-5 + `on_step_end` | pooled `rel_mass [G, 3900]` | `dz_t [1,16,10,60,104]` | fp32 |
| **MemAlign** | `attn1` {2,4} + `on_step_end` | keys `[3900, 1024]`, bank `[M, 1024]` | `dz_t [1,16,10,60,104]` | fp16/fp32 |
| **TeDiO** | `attn1` 0-39 + `on_step_end` | `H [1, 32760, 5120]` | `S [21,21]`, `z_t [1,16,21,60,104]` | fp32 |
| **BachVid** | `attn1` 0-9, 30-39 | `O_self [1, 32760, 5120]` | `C [1, 1560, 5120]` | bf16 (CPU) |
| **VAE decode** | `AutoencoderKLWan` | `[1, 16, 21, 60, 104]` | `[1, 3, 81, 480, 832]` | fp32 |
| **Tail slice** | frame slicer | `[1, 3, 81, 480, 832]` | `[1, 3, 40, 480, 832]` | uint8 |
