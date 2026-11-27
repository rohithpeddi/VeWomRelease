# Generation Plugins — Diagrams

Visual companion to [GENERATION_PLUGINS.md](GENERATION_PLUGINS.md). For each
plugin there are two views:

1. **Mechanism** — what the plugin does, on its own terms.
2. **Placement** — where it attaches to the Wan 2.1 VACE pipeline, and what
   it reads or rewrites.

Read [§ Reference architecture](#reference-architecture) first; every
placement section is a view of those drawings with one plugin's touchpoints
highlighted.

All numbers are for the default config: `wan22_vace`
(**Wan2.1-VACE-14B** — see [the naming note](#a-note-on-names)), 832×480,
81 pixel frames, 40 DiT blocks, `head_dim` 128, hidden dim 5120.

> **Figures.** This doc carries the rendered architecture SVGs from
> `setup/figures/` plus tables and prose. Mermaid sources were removed — the
> SVGs are the canonical drawings; everything else that used to be a flowchart
> is now a table.

### Conventions used inside the SVGs

- **Yellow** — the component being explained.
- **Blue** — model-owned state a plugin reads or rides on (RoPE table, the
  cross-plugin blackboard, a plugin's own persistent cache).
- **Green** — a correctness guarantee, or a fix.
- **Red** — a defect, or a path that corrupts / drops data.
- **Grey** — inactive, dormant, or dead under the default config.
- **Solid** edges are the model's own dataflow; **dashed** edges are
  hooks / wraps / reads / writes.

---

## Contents

- [Reference architecture](#reference-architecture) — the stack, the
  pipeline, the DiT, [the token geometry](#the-geometry--why-everything-is-resolved-from-the-end),
  [one step and the `+ 1` rule](#one-step-and-the--1-rule)
- [Where every plugin attaches](#where-every-plugin-attaches) — the five
  hook points and the wrapper onion
- [1. RIFLEx](#1-riflex) · [2. UGFuture](#2-ugfuture) ·
  [3. IntentAlign](#3-intentalign) · [4. MemAlign](#4-memalign) ·
  [5. TeDiO](#5-tedio) · [6. FreeLong](#6-freelong) ·
  [7. BachVid](#7-bachvid) · [8. MixExperts](#8-mixexperts)
- [Lifecycle](#lifecycle--the-frame-everything-hangs-on)

> **Retired:** FreeLOC and LVSA (2026-07-20 — reduced-resolution-only;
> the low-res runs underperformed). Their diagrams moved to
> [OLD_GENERATION_PLUGINS_DIAGRAMS.md](OLD_GENERATION_PLUGINS_DIAGRAMS.md).
> Some reference figures (the stack overview and wrapper-onion SVGs) still
> draw them for historical completeness.

### A note on names

The model key is `wan22_vace` and the wrapper class is `Wan22VACEModel`,
but the weights it resolves to are **Wan2.1-VACE-14B** — a single-DiT
pipeline. The two-stage (`transformer` + `transformer_2`) path the plugins
now support is a Wan 2.2 feature; it is drawn where relevant but is
**dormant on the current model**.

---

## Reference architecture

![The plugin stack: ten training-free hooks into one Wan VACE denoising run](figures/plugin_stack_overview.svg)

*The whole stack on one page. The loop (left) and the DiT (centre) are the
model; everything a plugin may touch is one of the five points on the
right. Two details in this drawing explain most of the subsystem's history:
the CFG branches are **two sequential calls into the same blocks** — so any
per-step cache that does not key on the branch has its first entry
overwritten by the second — and Wan hands the attention processor its
arguments **positionally**, so a wrapper that reads `kwargs` alone gets
`None` and silently drops RoPE or the mask. The canonical order at the
bottom is not cosmetic: for attention it becomes nesting, and for the
blackboard it decides who publishes before whom.*

### Pipeline — one chunk, end to end

`wan22_vace.generate_continuation` takes five per-chunk inputs:

| Input | What it is |
|---|---|
| `prompt` | the chunk prompt |
| negative prompt | the Wan default |
| conditioning video | 41 context + 40 blank = **81 px frames** |
| mask video | black = keep · white = generate |
| `reference_images` | identity anchor, optional |

```
prompt ─────┐
neg prompt ─┴──▶ UMT5-XXL text encoder ──▶ prompt_embeds / negative_embeds ──┐
                                                                            │
cond video ─┐                                                               │
mask video ─┼──▶ VAE encoder (8× spatial · 4× temporal)                      │
ref images ─┘        ├──▶ VACE control latents (conditioning + mask stream) ─┤
                     └──▶ reference latents                                  │
                            │ PREPENDED on the temporal axis                 │
                            │ cat([ref, z], dim=1)                           │
                            ▼                                                │
        z_T  (B, 16, R+21, 60, 104)   ← 21 latent frames = 81 px @ 4×        │
                            │                                                │
                            ▼                                                ▼
      ┌───────────── Denoising loop — N steps · flow matching · sigmas ──────────┐
      │  ① cond forward   → v_cond                                              │
      │  ② uncond forward → v_uncond      (SEQUENTIAL, not batched)             │
      │  v = v_u + g·(v_c − v_u)          g = 5.0                               │
      │  scheduler.step → z_{s+1}                                               │
      │  callback_on_step_end  = PluginStack.step_callback   ◀── the hook       │
      └──────────────────────────────┬──────────────────────────────────────────┘
                                     ▼
        strip reference frames  latents[:, :, R:] ──▶ VAE decoder
                                     ▼
                     81 frames → tail 40 kept as "generated"
```

The two facts that drive half the plugin fixes are both visible here:
reference latents are **prepended** (so frame 0 of the video is not
position 0), and CFG runs as **two sequential forwards** (so a per-step
cache sees each block twice, with different conditioning).

### DiT internals — one forward

| Stage | Shape / content |
|---|---|
| `z_s` | `(B, 16, T, 60, 104)` |
| `patch_embed (1, 2, 2)` | → `hidden_states (B, 32760, 5120)` = 21 frames × 1560 tokens/frame |
| **`WanRotaryPosEmbed.freqs`** | complex `(max_seq, 64)`; columns `[ t 0–21 | h 22–42 | w 43–63 ]` → `rotary_emb` |
| `condition_embedder` | `timestep` + `prompt_embeds` → `temb` + `encoder_hidden_states` |
| `vace_patch_embedding` → **`vace_blocks × 8`** | VACE control latents → conditioning hints, added as `hidden += hint · scale` at layers 0, 5, 10, …, 35 |
| **main blocks × 40** (`WanTransformerBlock`) | `attn1` — SELF attention over video tokens, called as `processor(attn, hidden, encoder_hs, mask, rotary_emb)` with **all four passed POSITIONALLY** → `attn2` — CROSS attention to text tokens → `ffn` |
| `proj_out` | → `v` (velocity prediction) |

`is_temporal_self_attention` admits **only** the 40 main blocks' `attn1`;
`attn2` (text) and `vace_blocks.*` (control stream) are excluded — except
IntentAlign, which deliberately wraps `attn2` only.

### The geometry — why everything is resolved from the end

![Token geometry: reference latents are prepended, so the video's first frame is not position zero](figures/token_geometry.svg)

*The single most important picture in this doc, because it is where the
implementation silently failed twice. Reference latents are **prepended**
on the temporal axis (`cat(ref, z), dim=1`), so the video's first latent
frame is not position 0 — reading anchors from the front reads the
*reference image's* tokens instead, with no error and no warning. The video
is always the **last** `num_latent` frames, so the tail is the one landmark
that survives whether or not an identity anchor is in play. Note the two
units: token sequences use `offset`, latent tensors use `g0` — the same
rule, different arithmetic, and mixing them up is its own bug.*

### One step, and the `+ 1` rule

![One denoising step: the two sequential CFG branches, and why callback state is keyed to step+1](figures/denoising_step_timeline.svg)

*Three separate bugs traced back to this one drawing. `on_step_end` is named
for the step it **ends** — but the next thing to execute is the *forward of
step s+1*, so any state it prepares belongs to `step_index + 1`. Storing
`step_index` left BachVid's steps 0 and 1 sharing a cache key and made
LVSA's anchors rotate a step late. The right-hand panel is the other half:
because ① and ② are sequential calls into the same blocks, a
`(block, step)` key lets the unconditional branch clobber the conditional
one — and injection then feeds uncond-derived features into both.*

---

## Where every plugin attaches

| # | Attachment point | Plugins |
|---|---|---|
| **A** | RoPE table (setup, before any attention) | RIFLEx |
| **B** | `attn1` processor (every self-attn call) | TeDiO · FreeLong · BachVid · MemAlign (key capture) |
| **C** | `attn2` processor (every cross-attn call) | IntentAlign (attention probe) |
| **D** | transformer forward hooks (whole-DiT pre/post) | UGFuture (`x_t`, `v_cond`, `v_uncond`) · IntentAlign (call capture) · MemAlign (call capture) |
| **E** | `callback_on_step_end` (between steps, edits latents) | TeDiO · BachVid · UGFuture · IntentAlign · MemAlign · MixExperts |

Applied in the canonical order — `riflex → ug_future → intent_align →
memalign → tedio → freelong → bachvid → freeloc → lvsa → mix_experts`
(the retired `freeloc`/`lvsa` keep their slots in the code's
`CANONICAL_ORDER` but are never built). For attention wrapping this order
is **nesting**: the later plugin wraps the earlier one, so `bachvid` is
now the outermost processor and `tedio` the innermost.

![The attention-processor onion: canonical order becomes nesting, with LVSA outermost](figures/attention_wrapper_onion.svg)

*Canonical order is easy to read as "who runs first". For attention it is
really "who wraps whom", and the consequences are not obvious from the
list. FreeLong sits outside TeDiO, so its window sub-calls re-enter
TeDiO's recorder carrying short sequences that look like real
measurements. The right-hand panels separate what the nesting causes from
what defends against it. (The SVG still draws the retired mask plugins
LVSA/FreeLOC as the outermost layers — their mask-injection conflicts are
archived in
[OLD_GENERATION_PLUGINS_DIAGRAMS.md](OLD_GENERATION_PLUGINS_DIAGRAMS.md).)
Worth keeping in view: with the **default** config only
`bachvid → tedio → original` is ever built, and none of these conflicts can
arise.*

The full nesting, outermost first:

```
call ──▶ bachvid ──▶ freelong ──▶ tedio ──▶ original WanAttnProcessor
              ◀───────── returns ─────────────────┘
```

---

## 1. RIFLEx

![RIFLEx: one temporal RoPE column rewritten, and why it stays dormant at native length](figures/riflex_rope.svg)

*What "patch the intrinsic frequency" actually means, spatially. The table
is 64 frequency **columns** — 22 temporal, then height, then width — and
the fix rewrites exactly one of them, every position. The bug it replaced
overwrote a position **row** with a real scalar: a horizontal stripe
through all three axis blocks, corrupting height and width RoPE along with
time. The wave panels are the intuition for `k`: at native length nothing
wraps and RIFLEx correctly does nothing, so a log line saying it skipped
the patch is the expected outcome, not a failure.*

**Mechanism** — one RoPE frequency column, rewritten so the extrapolated
length stays inside a single period.

| Step | What happens |
|---|---|
| gate | `L_test = num_latent_frames`. **`L_test ≤ native` (21 latent frames)** — the default chunked path — → **skip the patch entirely, RIFLEx dormant**; patching at native length only hurts |
| find `k` | `t_dim = 44` → 22 temporal freq columns; `θᵢ = 1 / θ_base^(2i/t_dim)`; `k` = first `i` whose period `2π/θᵢ > L_test` — the frequency that would **wrap** |
| new freq | `θ'ₖ = safety_factor · 2π / L_test = 0.9 · 2π / L_test` |
| patch | rewrite **one temporal column**: `freqs[:, k−1] = e^(i·n·θ')` |
| result | extrapolated positions cover ≤ 90 % of one period → no motion looping |
| teardown | the saved column is restored exactly |

The table it edits, and what the old bug did instead:

```
freqs — complex (max_seq, 64)
┌──────────┬──────────────────┬───────────┬──────────────┬──────────────┐
│ t col 0  │ t col k−1        │ t col 21  │ h cols 22–42 │ w cols 43–63 │
│          │ ◀── PATCHED      │           │ untouched    │ untouched    │
└──────────┴──────────────────┴───────────┴──────────────┴──────────────┘

The old bug: overwrote a whole POSITION ROW with a real scalar
             → corrupted all three axes at once.
```

**Placement** — setup only; zero cost in the loop.

| When | What |
|---|---|
| `PluginStack.setup`, ① **before any attention runs** | `RIFLExPlugin.setup` patches temporal column `k−1` of `WanRotaryPosEmbed.freqs` (and `transformer_2.rope.freqs` on the two-stage path — *dormant on Wan 2.1*) |
| every forward, every step | `rotary_emb` feeds `blocks.i.attn1` (all 40) and `vace_blocks` (all 8) — **RIFLEx itself does nothing here** |
| `PluginStack.teardown` | restore the saved columns |

RIFLEx is the reason the canonical order starts with it: RoPE is consumed
by every attention call, so the table must be patched before the first one.

---

## 2. UGFuture

**Mechanism** — three free uncertainty signals from tensors the model
already computes, fused into one map, driving two narrow actuators.

| Signal | Captured from | Turned into |
|---|---|---|
| `x_t` | transformer **pre**-hook, cond call | `x̂₀ = x_t − σ_t·v̂` (flow-matching clean estimate) → **Welford variance** over the LATE window `[0.4, 0.95]` — *late churn = trajectory unsettled* |
| `v_cond`, `v_uncond` | transformer **post**-hooks, calls ① and ② | `C = ‖v_c − v_u‖²`, mean-normalized per step, EMA |
| `tedio/frame_smoothness` | the blackboard — **free** | `deficit = 1 − smoothness` |

The two rank-normalized maps (Welford variance and the TeDiO deficit) fuse
as `U = (w_xhat·r1 + w_tedio·r2) / Σw`, guarded so `Σw ≤ 0` produces no map.
Ranking is **tie-aware** — a *constant* input map carries no information, and
naive argsort ranking would turn it into a full 0→1 gradient that both
actuators would then act on.

| Actuator | Driven by | Effect |
|---|---|---|
| **① `tedio_gating`** | the fused `U` | publish `ug_future/frame_alpha` → TeDiO multiplies α by the gate → smooth incoherent frames only |
| **② `cfg_rescale`** | the CFG-conflict map `C` | Ω map bounded to `[omega_min, omega_max]`; rewrite `v_uncond` so the pipeline's fixed `u + g(c−u)` realizes a per-region scale |

Each actuator is driven **strictly** by the signal it can fix: temporal
incoherence → smoothing; conditioning conflict → guidance scale.

**Placement** — wraps the whole DiT, not any block.

| Point in one step | UGFuture's action |
|---|---|
| pre-hook ① | capture `x_t` |
| forward (cond) → post-hook ① | capture `v_cond` |
| pre-hook ② → forward (uncond) → post-hook ② | capture `v_uncond`, **may REWRITE the output** (guide + `cfg_rescale`) |
| CFG combine + `scheduler.step` | uses the rewritten `v_u'` |
| `callback_on_step_end` | stats · fuse · publish |

Blackboard traffic: UGFuture **publishes** `ug_future/frame_alpha`,
`ug_future/U`, `ug_future/C_map` (read by `TeDiO.on_step_end`) and **reads**
`tedio/frame_smoothness`. A TTO probe re-forward (IntentAlign / MemAlign) sets
`probe_active = true`, and the hooks then **ignore the call**. The plugin
requires `scheduler.sigmas`, and it requires sequential single-sample CFG — a
non-unit batch makes per-branch attribution ambiguous and deactivates it.

UGFuture sits **before every consumer** in the canonical order so its maps
are published before any other `on_step_end` reads them.

---

## 3. IntentAlign

**Mechanism** — test-time optimization on the latents, using the DiT's own
cross-attention as the latent↔text bridge.

Where intention events come from (**first match wins**):

| Priority | Source |
|---|---|
| ① | explicit events on the prompt entry — `{phrase, start, end}` |
| ② | derived from world-state `predicted_continuation` (+10/20/30 s) |
| ③ | fallback: content-word keywords (salience only, no ordering) |

`build_token_groups` matches those phrases → prompt token indices. Then, per
guided step (`every_n_steps`, `active_step_range`):

| Step | Detail |
|---|---|
| clone | `z ← latents.clone()` — escapes `inference_mode`, enables grad |
| **truncated forward** | `patch_embed` + `blocks[0..query_blocks−1]`; an early-exit hook raises `_EarlyExit` |
| probe | the `attn2` processors report `rel_mass` — `G` groups × `S` generated tokens |
| `L_sal` | `mean_g (1 − s_g)²`, where `s_g` = mean of the top `salience_top_frac` shares |
| `L_ord` | an event with a temporal window must concentrate mass on frames **inside** it |
| grad | `∇_z (w_sal·L_sal + w_ord·L_ord)` |
| step | `z ← z − lr · g/RMS(g)`, **masked to generated frames only**, `× inner_steps` |
| write | `callback_kwargs['latents'] ← z` |

`bidirectional` additionally steps the intention rows of `prompt_embeds`
toward what is generable. The main forward is never touched — guidance happens
entirely in the callback, on a clone.

**Placement** — the only plugin that wraps **cross**-attention.

| Element | Detail |
|---|---|
| wrapped | `blocks.0 … blocks.{query_blocks−1}` (= 6) `attn2` — `IntentCrossAttnProcessor`. `blocks.6 … blocks.39` are **never reached by the probe**; `attn1` is **not** wrapped |
| capture | transformer forward pre-hook records the cond call's `(args, kwargs)` **and which module ran**, so the probe replays through the **same** module |
| exit | forward hook on `blocks[query_blocks−1]` → `_EarlyExit` |
| edits | `latents` (generated frames only); `prompt_embeds` when `bidirectional` — *needs callback tensor support* |
| signals | raises `probe_active = true` on the blackboard, so the TeDiO recorder, UGFuture hooks and the BachVid branch counter ignore probe calls |

The probe runs **under whatever other processors are installed**, so it
stays consistent with the main forward — and costs a little more when
other attention plugins are on.

---

## 4. MemAlign

**Mechanism** — a bank of shallow-block attention **keys** (the model's own
retrieval index), plus a heavily-gated pull toward retrieved matches.

**Memory bank** (persists across chunks): capture `attn1` **KEY** features from
`probe_blocks` `[2, 4]` on a sparse step grid → `spatial_pool 4` → ~390
tokens/frame → evict, keeping chunk 0 + the last `keep_last_chunks`.

**Retrieval-gated loss** (guide mode, per guided step):

| Step | Detail |
|---|---|
| probe keys | truncated re-forward at `t_{s+1}` |
| similarity | `cosine(probe key, bank key)` |
| match | soft top-k (`k = 8`, `τ = 0.07`) |
| **gate** | `σ((s_max − s0 − ramp·age)/β) × mutual_NN × static` |
| loss | pull each generated token toward its gated soft matches |
| step | `z ← z − lr·g/RMS(g)`, generated frames only |

The three defenses inside the gate:

| Defense | Why |
|---|---|
| **age ramp** | stale memory must match harder — post-PNR the scene changed irreversibly |
| **mutual-NN** | repeated-texture defense |
| **static** | the top `motion_exclude_frac` by temporal difference are **never** anchored — the frozen-motion firewall |

The gate, the top-k indices and the softmax weights are **all detached**, so
only the probe/bank cosine carries gradient — guidance cannot open its own gate.

Keys, not outputs: BachVid caches attention *outputs* (mixtures over all
tokens); MemAlign banks *keys*, which is what the model itself matches
against.

**Placement**

| Element | Detail |
|---|---|
| wrapped | `blocks.2` · `blocks.4` (`probe_blocks`, shallow) `attn1` — `MemAlignKeyProcessor`. `blocks.5 … blocks.39` are never reached by the probe / clean re-forward |
| key flow | main forward → bank; probe forward → loss |
| capture | transformer forward pre-hook records the cond call **and which module**; MemAlign replays a probe re-forward (with grad) plus a clean re-encode (no-grad, diagnostic) through the **same** module |
| exit | forward hook on `blocks[max(probe_blocks)]` → `_EarlyExit` |
| bank | ~10–20 MB fp16 CPU per chunk, read/write, persists across chunks |
| edits | `latents` (generated frames only); publishes `probe_active = true` |
| chunk policy | chunk 0: **bank only** (nothing to retrieve). chunk 1+: retrieve + guide |

Same TTO skeleton as IntentAlign (truncated grad re-forward, early exit,
RMS-normalized masked steps) — a different probe and a different loss.

---

## 5. TeDiO

![TeDiO: band-diagonal vs fragmented similarity matrices, the Gaussian ruler, and the generated-only correction region](figures/tedio_diagonal.svg)

*What the plugin is actually looking at. `D(A)` measures how much of the
similarity mass sits near the diagonal, weighted by the Gaussian ruler on
the right — high for the smooth band (coherent motion), low for the
scattered one (jitter). Two things this makes concrete: `A` holds **cosine**
similarities, so it can be negative and the ratio is only a `[0, 1]` score
after a clamp; and the correction applies strictly to the generated tail,
because smoothing the context frames would blur footage the user already
has, plus the seam at `g0`.*

**Mechanism** — measure the temporal attention diagonal, smooth only when
it's fragmented, and only where generation happens.

| Phase | Step |
|---|---|
| **record** (every wrapped `attn1` call, active steps) | `hidden_states (B, seq, D)` → reshape `(1, F, spatial, D).mean(dim=2)` where `F = seq // spatial_tokens_per_frame` → cosine sim → `A (F × F)`, a cheap proxy for the temporal attention map |
| clamp | **`clamp(min=0)`** — cosine sims can be negative; the ratio is only a `[0,1]` score over a non-negative distribution |
| score | `D(A) = Σ A·W / Σ A` with `W[i,j] = exp(−(i−j)²/2σ²)`; per-frame rows `s_f` → published as `tedio/frame_smoothness` |
| store | `(score, n_frames)` |
| aggregate (`on_step_end`) | keep only **full-sequence** records (longest `n_frames`) — outer plugins may re-invoke on windows |
| gate | `avg D(A) < threshold`? no → no correction |
| **correct** (generated frames ONLY) | `g0 = T − (num_latent − context_latent)`; `gen ← (1−α)·gen + α·smooth_t(gen)` over `latents[:, :, g0:]` |
| optional gating | `ug_future/frame_alpha` from the blackboard → `α ← α · gate[g0:]`, per-frame |

Context frames `[0 : g0]` are the **real past** — smoothing them blurs the
boundary and the frames the user already has.

The signal in one line:

| Similarity matrix | `D(A)` | Meaning |
|---|---|---|
| fragmented — frame `f` attends scattered | low | jitter / flicker → **correct** |
| band diagonal — frame `f` attends to `f ± σ` | high | smooth, fluid motion |

**Placement**

| Element | Detail |
|---|---|
| wrapped | `blocks.i.attn1` (self) across all 40 main blocks (`target_layers: all`) — `TeDiOAttnProcessor` delegates, then records |
| state | `_current_scores: (score, n_frames)` · `_current_rows` |
| callback | edits `latents` (generated tail only); publishes `tedio/frame_smoothness` |
| loop | `tedio/frame_smoothness` → UGFuture (free coherence channel) → `ug_future/frame_alpha` → per-frame gate on TeDiO's α |
| guards | `probe_active` (TTO re-forwards) → the recorder skips; FreeLong wraps **outside** TeDiO, so its window sub-calls re-enter this recorder with short sequences — filtered by `n_frames` |

TeDiO and UGFuture form the one closed loop in the stack: TeDiO's rows
feed UGFuture's fusion, UGFuture's gate feeds TeDiO's α. The canonical
order (`ug_future` before `tedio`) means the gate a step uses was
published by the previous step.

---

## 6. FreeLong

> **⚠️ Out of use and known-broken** — see
> [GENERATION_PLUGINS.md § FreeLong](GENERATION_PLUGINS.md#freelong--dual-branch-spectral-fusion).
> The defect is described explicitly below.

**Mechanism — as designed.** Two branches over the same
`hidden_states (B, F·S, D)`:

| Branch | How |
|---|---|
| **global** | the original processor, full sequence |
| **local** | `compute_window_spans(F, window)` (50 % overlap, last span back-shifted) → slice tokens `hidden[:, ts:te]` → **slice `rotary_emb` to the same span** → re-run the original processor per window → average overlaps (counts) |

Then `SpectralBlend`: reshape `(B, F, S, D)` — the FFT is over **latent
frames**, not flat tokens — `rfft` along the frame axis, take the low
`freq_cutoff_ratio` from **global** and the rest from **local**, `irfft` and
flatten back. `fast_mode` replaces the blend with `α·global + (1−α)·local`
(cheaper, blunter).

**Mechanism — as it actually executes.** The defect chain:

| # | What happens |
|---|---|
| 1 | `WanAttention.forward` calls `processor(attn, hidden, encoder_hs, attention_mask, rotary_emb)` — **all positional** |
| 2 | `FreeLongAttnProcessor.__call__(attn, hidden, *args, **kwargs)` receives them in `args` |
| 3 | the local branch reads **`kwargs.get('rotary_emb')`** → **always `None`** (the value is in `args[2]`) |
| 4 | `_slice_rotary_emb` never runs |
| 5 | **windowed attention executes with NO RoPE** → the local branch has no position information → plausible root cause of the 2026-07-15 quality regression |
| 5′ | separately, the mask check reads `kwargs['attention_mask']` only, so a **positional** mask is neither detected nor forwarded |

**Fix before re-enabling:** normalize positional/keyword args, slice the
positional RoPE tuple, forward everything. See `freeloc.py` / `lvsa.py` —
they get this right.

**Placement**

| Element | Detail |
|---|---|
| wrapped | `blocks.i.attn1` (self) — `FreeLongAttnProcessor`; **2 attention passes per active step** |
| delegation | `× (1 + n_windows)` into the inner processor (`tedio → original`) |
| side effect | short sub-sequences re-enter the TeDiO recorder → filtered by `n_frames` |
| callback | active-range tracking only |
| conflict | a mask-injecting wrapper **outside** FreeLong (the retired FreeLOC/LVSA did this) means FreeLong cannot window safely → it falls back to global-only |

---

## 7. BachVid

**Mechanism** — cache identity features in chunk 0, blend them back in
chunks 1+.

**Which layers.** `cache_layers: auto` → the first 25 % + last 25 % of the 40
blocks = 20 identity-critical layers.

| Mode | Steps |
|---|---|
| **chunk 0 — CACHE** | take the attention **OUTPUT** `(B, seq, D)` → `offset = seq − num_latent·spatial` (*skip the PREPENDED reference tokens*) → `anchor = out[:, offset : offset + a·spatial]` → store under key **`(block, step, cfg_branch)`** |
| **chunks 1+ — INJECT** | take the attention OUTPUT → look up `(block, nearest cached step, cfg_branch)` → `out[off:off+a] ← (1−s)·out[off:off+a] + s·cached` |

The cache survives between chunks because `PluginStack` is persistent. Result:
the character/scene from the start of the segment stops wandering forward.

The three parts of the key each fix a real collision:

| Key part | Why it exists |
|---|---|
| **`block`** | 20 identity layers, each with its own features |
| **`step`** | taken from `step_index + 1` — storing `step_index` left the forwards of steps 0 and 1 both keyed to 0 |
| **`cfg_branch`** | a per-block call counter reset each step: `0` = cond (call ①), `1` = uncond (call ②). Without it the uncond call overwrote the cond entry and injection fed uncond features into **both** branches |

`probe_active` makes probe re-forwards skip the processor entirely — they must
not advance the branch counter.

**Placement**

| Element | Detail |
|---|---|
| sequence | `reference_images` → reference latents **PREPENDED** on the temporal axis → `[ ref tokens | video tokens ]` |
| wrapped | `blocks.i.attn1` for `i ∈` first/last 25 % — `BachVidCacheProcessor` delegates first, then caches/injects the **OUTPUT** |
| state | `_kv_cache {(block, step, branch): tensor}`, `move_cache_to_cpu` between chunks |
| callback | `_current_step = step_index + 1`; reset branch counters |
| requirement | `PluginStack` must persist across chunks — otherwise the chunk-0 cache never reaches chunk 1 |
| degenerate case | a single-chunk segment caches and never injects (no visible effect — the ablation script warns) |

---

## 8. MixExperts

**Mechanism** — two independent levers against mode collapse.

**① Particle-guidance repulsion** — needs latent batch `B ≥ 2`:

| Step | Detail |
|---|---|
| region | generated region only (shared context never perturbed) |
| flatten | each sample → `x (B, N)` |
| **Gram-matrix distances** | `‖xᵢ−xⱼ‖² = ‖xᵢ‖² + ‖xⱼ‖² − 2xᵢ·xⱼ` — `O(B²)`, not the old `O(B²·N)` `(B,B,N)` tensor |
| bandwidth | median heuristic, `h² = median(sq_dist)/log B` |
| push | `push = (rowsum·x − K·x)/h² = −∇ Σⱼ k(xᵢ,xⱼ)` |
| anneal | RMS-normalize + anneal to 0 across the active window — diversity is decided early; late repulsion = artifacts |

Gate: `latents.shape[0] ≥ 2`? **No** (`generate_continuation` makes ONE video)
→ **repulsion INACTIVE**, warns once if `repulsion_strength > 0`.

**② CADS condition annealing** — any batch size:

| Step | Detail |
|---|---|
| `γ(step_frac)` | ramps 0 → 1 by `cads_anneal_end` |
| corrupt | `prompt_embeds ← √γ·e_orig + √(1−γ)·noise·scale` |
| rescale | to the original mean/std (ψ = 1) |
| restore | the ORIGINALS exactly when the window ends — always re-derived from originals, **never compounded** |

Identity across futures is **not** this plugin's job — VACE
`reference_images` and BachVid pin *who*; MixExperts spreads *what
happens*.

**Placement** — callback only; never touches attention. MixExperts is **last**
in canonical order, so repulsion acts on the FINAL per-step latents (after
TeDiO / TTO edits).

| Lever | Target |
|---|---|
| ① repulsion (`B ≥ 2` only) | `latents` — generated region |
| ② CADS | `prompt_embeds` — requires it in `callback_on_step_end_tensor_inputs`; consumed by the next step's cond forward |

Two limits worth knowing:

- **Pipeline limit:** `WanVACEPipeline` takes ONE conditioning video per call,
  replicated across the batch → batched repulsion only while all futures share
  context (chunk 0).
- **Integration limit:** `generate_continuation` produces one video per call →
  repulsion never fires today.

---

## Lifecycle — the frame everything hangs on

| # | Actor | Action |
|---|---|---|
| 1 | `Wan22VACEModel` | `try:` — opens **before** setup |
| 2 | → `PluginStack` | `setup(pipe, geometry…, shared)` |
| 3 | → plugins | `setup()` **first → last**. Any raise → restore processors, teardown completed plugins **in reverse**, re-raise |
| 4 | → transformer(s) | install composed attn processors, **saving originals before mutating** — for *every* transformer (`transformer` + `transformer_2`) |
| 5 | → `WanVACEPipeline` | `pipe(**call_kwargs, callback_on_step_end=S.step_callback)` |
| 6 | per denoising step `s` | pipeline: cond forward (branch 0) → uncond forward (branch 1) → CFG combine + `scheduler.step` → `step_callback(pipe, s, t, {latents})` |
| 7 | → plugins | `on_step_end()` chained **first → last**; the state it prepares belongs to step `s + 1` |
| 8 | `Wan22VACEModel` | `finally:` → `teardown(pipe)` |
| 9 | → transformer(s) | restore original processors (all transformers) |
| 10 | → plugins | `teardown()` **last → first** |

---

## See also

- [GENERATION_PLUGINS.md](GENERATION_PLUGINS.md) — mechanisms, config,
  tuning, gotchas
- [OLD_GENERATION_PLUGINS.md](OLD_GENERATION_PLUGINS.md) /
  [OLD_GENERATION_PLUGINS_DIAGRAMS.md](OLD_GENERATION_PLUGINS_DIAGRAMS.md)
  — the retired FreeLOC/LVSA plugins
- [RUN_GENERATION.md](RUN_GENERATION.md) §3⅝ — running and ablating
- [GENERATION_TESTING.md](GENERATION_TESTING.md) — the testing that
  disabled FreeLong
