# Generation Quality Plugins

Training-free, **inference-time** modifications to the Wan DiT that improve
long-video V2V continuation without any fine-tuning. They target the three
failure modes of chunked long-video anticipation: motion/character
inconsistency, rough chunk transitions, and drift over length.

The full 8-plugin stack targets the **Wan2.2-VACE (V2V)** pipeline
(model key `wan22_vace`, `run_generation_v2v.py` / `run_generation_anticipation_guided.py`).
Backbone-specific ports also exist for **Cosmos3-Super**
(`models/vid_gen/plugins/cosmos_plugins/{tedio,bachvid,memalign}_cosmos.py`) and
**LTX-2.5** (`models/vid_gen/plugins/ltx_plugins/bachvid_ltx.py`); I2V models ignore
`generation.plugins`. For how to run and ablate them, see [RUN_GENERATION.md](RUN_GENERATION.md) §3⅝.
For tensor-level codeflows, see [codeflow/GEN_WAN_PLUGINS.md](codeflow/GEN_WAN_PLUGINS.md) and
[codeflow/GEN_COSMOS_PLUGINS.md](codeflow/GEN_COSMOS_PLUGINS.md).

📐 **Diagrams:** [GENERATION_PLUGINS_DIAGRAMS.md](GENERATION_PLUGINS_DIAGRAMS.md)
has a mechanism diagram and an architecture-placement diagram for every
plugin, plus a reference drawing of the Wan VACE pipeline and DiT.

🗄️ **Retired plugins:** FreeLOC and LVSA (the reduced-resolution-only
mask plugins) were retired on 2026-07-20 after the low-res test group
underperformed. Their docs moved to
[OLD_GENERATION_PLUGINS.md](OLD_GENERATION_PLUGINS.md) and their diagrams
to [OLD_GENERATION_PLUGINS_DIAGRAMS.md](OLD_GENERATION_PLUGINS_DIAGRAMS.md).

---

## Contents

- [Mental model](#mental-model) — how a plugin hooks into denoising
- [The token geometry every plugin depends on](#the-token-geometry-every-plugin-depends-on)
- [Plugin catalogue](#plugin-catalogue)
  - [RIFLEx](#riflex--rope-intrinsic-frequency-adjustment)
  - [IntentAlign](#intentalign--latentintention-alignment-experimental-off-by-default)
  - [TeDiO](#tedio--temporal-diagonal-optimization)
  - [FreeLong](#freelong--dual-branch-spectral-fusion)
  - [BachVid](#bachvid--identity-feature-caching)
  - [UGFuture](#ugfuture--model-intrinsic-uncertainty-guided-generation-experimental-off-by-default)
  - [MemAlign](#memalign--retrieval-gated-cross-chunk-memory-tto-experimental-off-by-default)
  - [MixExperts](#mixexperts--diverse-multi-future-sampling-experimental-off-by-default)
- [Status & overhead at a glance](#status--overhead-at-a-glance)
- [How plugins interact with the chunked pipeline](#how-plugins-interact-with-the-chunked-pipeline)
- [Gotchas & caveats](#gotchas--caveats)

---

## Mental model

A plugin is an [`InferencePlugin`](../models/vid_gen/plugins/base.py) with up
to three hook points:

| Hook | Method | When it runs | Used by |
|------|--------|--------------|---------|
| **Setup / teardown** | `setup()` / `teardown()` | once before / after denoising | all (RIFLEx patches RoPE here) |
| **Attention wrap** | `wrap_attn_processor()` | wraps each self-attention module of every transformer | TeDiO, FreeLong, BachVid, MemAlign (IntentAlign wraps `attn2`) |
| **Step callback** | `on_step_end()` | after every denoising step, can edit latents | TeDiO, BachVid, UGFuture, IntentAlign, MemAlign, MixExperts (FreeLong tracks range only) |

`on_step_end` fires *after* step `s` completes, so any state it prepares
is consumed by the forward of step `s + 1`. Plugins that key state to a
step index (BachVid's cache keys, TeDiO's and FreeLong's active-range
checks) therefore all store `step_index + 1`.

Plugins compose in a [`PluginStack`](../models/vid_gen/plugins/base.py) in a
fixed **canonical order**:

```
riflex → ug_future → intent_align → memalign → tedio → freelong
       → bachvid → freeloc → lvsa → mix_experts
```

(`freeloc` and `lvsa` are **retired** — see
[OLD_GENERATION_PLUGINS.md](OLD_GENERATION_PLUGINS.md) — but their slots
remain in the code's `CANONICAL_ORDER`, so the string above still matches
[`plugins/__init__.py`](../models/vid_gen/plugins/__init__.py).)

(RIFLEx first because it patches RoPE before any attention runs; the
UGFuture *estimator* before every consumer so its uncertainty maps are
published before any other `on_step_end` fires; the TTO plugins before
the latent-smoothing ones; mask-based plugins late because they modify
the attention pattern itself; MixExperts last so its diversity repulsion
acts on the final per-step latents.) The stack
is built by [`create_plugin_stack`](../models/vid_gen/plugins/__init__.py)
from the `generation.plugins` config and is **kept alive across chunks** so
stateful plugins (BachVid's cache, MemAlign's memory bank) retain memory
between `generate_continuation` calls (the stack is rebuilt only when the
plugins config itself changes).

**Setup is transactional.** If any plugin's `setup()` — or the attention
processor installation — raises, the stack restores the original
processors and tears down the already-initialized plugins in reverse
order before re-raising, so a partial failure never leaves hooks, RoPE
patches or wrapped processors on the pipeline. The VACE wrapper's
`try/finally` opens *before* `stack.setup()` for the same reason, so
teardown runs no matter where a failure happens.

**Every transformer is instrumented.** Wan 2.2 two-stage pipelines run a
second DiT (`pipe.transformer_2`) for part of the noise schedule.
Attention wrapping, RIFLEx's RoPE patch and the hook-based plugins
(UGFuture, IntentAlign, MemAlign) now cover every transformer the
pipeline exposes, via
[`iter_pipe_transformers`](../models/vid_gen/plugins/base.py) — otherwise
plugins would silently stop affecting generation after the model switch.
On the current single-transformer `wan22_vace` (Wan2.1-VACE-14B) this is
a no-op.

The stack also owns a **shared blackboard** (`PluginStack.shared`, passed
to every `setup()` as the `shared` kwarg): estimator plugins publish
namespaced per-step maps (`ug_future/frame_alpha`,
`tedio/frame_smoothness`) that consumer plugins read, and TTO plugins
raise the reserved `probe_active` flag around their gradient probe
re-forwards so capture hooks ignore probe transformer calls.

Enabling is opt-in per plugin via `enabled: true`. A disabled plugin is
never constructed.

---

## The token geometry every plugin depends on

This is the single most important thing to understand, because it is where
the previous implementation silently failed.

The DiT does **not** operate on pixel frames. Wan's VAE compresses:

- **Time 4×**: `81` pixel frames → `21` **latent frames**
  (`num_latent_frames = (pixel_frames − 1) // 4 + 1`).
- **Space 8× + patch 2**: an `H×W` frame → `(H/16)·(W/16)` **tokens**.
  For `832×480` that is `52·30 = 1560` tokens per latent frame.

So the transformer sees a sequence of `21 × 1560 = 32 760` tokens laid out
as `[frame0_tokens … frame20_tokens]`. Every temporal plugin must recover
the per-frame structure with:

```
n_latent_frames  = seq_len // spatial_tokens_per_frame
```

The VACE wrapper computes this real geometry
([`_latent_geometry`](../models/vid_gen/wan22_vace.py)) and passes
`num_latent_frames`, `spatial_tokens_per_frame`,
`native_num_latent_frames` and `context_latent_frames` into every
`setup()`. Plugins **guard on divisibility** and warn (once) instead of
silently mis-slicing — VACE also prepends reference-image tokens when the
identity anchor is active, so the sequence length can legitimately differ
from `n_frames × spatial`.

**Tail-alignment is the rule.** Because reference latents may be
*prepended*, the video's first latent frame is not necessarily the first
position. Any plugin that addresses specific frames resolves the video
span **from the end**, in whichever unit it works in:

```
# token sequences (B, seq_len, D) — e.g. BachVid's anchor span
offset = seq_len − num_latent_frames · spatial_tokens_per_frame
anchor = out[:, offset : offset + anchor_frame_count · spatial_tokens_per_frame]

# latent tensors (B, C, T, H, W) — e.g. TeDiO's correction region
g0  = T − (num_latent_frames − context_latent_frames)   # first generated frame
gen = latents[:, :, g0:]
```

This mirrors the wrapper's own tail-slice of the output frames, which
exists for exactly the same reason.

Plugins also only wrap **temporal self-attention** — cross-attention
(`attn2`, attends to the text prompt) and VACE conditioning blocks
(`vace_blocks.*`) are excluded via
[`is_temporal_self_attention`](../models/vid_gen/plugins/base.py).
**IntentAlign is the deliberate exception**: it wraps *only*
cross-attention (`attn2`) of the shallow blocks, because the text↔video
attention pattern is exactly the signal it measures.

---

## Plugin catalogue

### RIFLEx — RoPE Intrinsic Frequency adjustment

- **Fixes:** motion repetition / looping and deceleration when generating
  **beyond** the model's native length.
- **Reference:** Zhao et al., *"RIFLEx: A Free Lunch for Length
  Extrapolation in Video Diffusion Transformers"* (ICML 2025).
- **Source:** [`riflex.py`](../models/vid_gen/plugins/riflex.py)
- **Diagrams:** [mechanism + placement](GENERATION_PLUGINS_DIAGRAMS.md#1-riflex)

**Mechanism.** RoPE encodes each token position as a set of rotations at
geometrically-spaced frequencies. When you extrapolate past the trained
length, the lowest-frequency ("intrinsic") temporal component wraps past
one full period and the model starts repeating motion. RIFLEx finds that
intrinsic frequency index *k* and lowers it so the extrapolated length
stays within `safety_factor` of a single period:

```
θ'ₖ = safety_factor · 2π / L_test
```

**What the fix corrected.** Diffusers stores `WanRotaryPosEmbed.freqs` as a
complex table of shape `(max_seq_len, head_dim/2)` whose columns are the
concatenated temporal/height/width frequency blocks. The patch now
rewrites exactly **one temporal frequency column** with `e^{i·n·θ'}`
(previously it overwrote an entire *position row* with a real scalar,
corrupting RoPE on all three axes). `L_test` is measured in **latent**
frames, and the patch is **skipped entirely at or below native length**.
Newer diffusers builds that store real `freqs_cos` / `freqs_sin` tables
instead of the complex `freqs` table are also handled (both the
interleaved and the one-column-per-frequency widths); an unrecognised
RoPE layout is skipped with a warning rather than risking corruption.
On two-stage pipelines **every** transformer's RoPE table is patched (a
shared module only once), each with its own auto-detected `k`, and all
patches are restored in reverse on teardown.

**Activation.** In the default chunked pipeline every chunk is ≤ 81 pixel
frames (= 21 latent frames = native), so **RIFLEx stays dormant** — leaving
it enabled is harmless and free. It only engages if you deliberately raise
the per-chunk length beyond native.

**Config:**

```yaml
riflex:
  enabled: true
  k: "auto"                 # "auto" detects the intrinsic index, or an int
  safety_factor: 0.9        # stay within 90% of one period
  # native_latent_frames: 21   # optional override; else taken from the model
```

**Overhead:** zero at inference time (a one-time table edit, restored on
teardown).

---

### IntentAlign — Latent/Intention Alignment *(experimental, off by default)*

- **Fixes:** the anticipation failure mode where the model ignores the
  prompted future event and merely continues appearance — the generated
  latents are not aligned with the *intention tokens* (anticipated
  events) of the prompt.
- **References (mechanism precedents, images):** Chefer et al.,
  *"Attend-and-Excite"* (SIGGRAPH 2023); Epstein et al., *"Diffusion
  Self-Guidance"* (NeurIPS 2023).
- **Source:** [`intent_align.py`](../models/vid_gen/plugins/intent_align.py)
- **Diagrams:** [mechanism + placement](GENERATION_PLUGINS_DIAGRAMS.md#3-intentalign)

**Mechanism.** There is no pre-existing common space between Wan's video
latents and UMT5 text embeddings — the DiT's own **cross-attention
projections are the pretrained latent↔text bridge**. IntentAlign uses the
first `query_blocks` blocks' cross-attention as a differentiable probe
and takes gradient steps **on the latents themselves** (test-time
optimization; no weights are touched). Two losses over the generated
(white-mask) region only:

1. **Salience** — each intention token group (event phrase) must attain
   high *relative* attention mass on some generated-region tokens:
   `L_sal = mean_g (1 − s_g)²` where `s_g` is the mean of the top
   `salience_top_frac` token shares.
2. **Temporal ordering** — an event with a temporal window (fractions of
   the generated span) should concentrate its attention mass on latent
   frames inside that window — layout guidance in *time*.

Each guided step the callback re-runs a **truncated forward** (patch
embed + first `query_blocks` blocks, early-exited) with gradients
enabled on a latent clone, then applies `inner_steps` RMS-normalized
gradient steps restricted to the generated latent frames. The main
forward is untouched; the pipeline's `inference_mode` is escaped via
`torch.inference_mode(False)` + cloning.

**Where intention events come from** (per chunk, first match wins):

1. an explicit `events` list on the anticipation-JSON prompt entry
   (`{"phrase", "start", "end"}`, chunk-local fractions);
2. derived from the world-state JSON's `predicted_continuation`
   (+10s/+20s/+30s anchors, written by `run_context_compression.py`) —
   see `derive_event_windows`;
3. fallback: content-word keywords from the prompt (salience only, no
   ordering).

Event phrases are matched to prompt tokens by subsequence, falling back
to per-content-word matching; unmatched events are dropped with a
warning.

**Modes.** `mode: "guide"` (gradient guidance) or `mode: "diagnose"`
(capture-only: dumps per-event temporal attention profiles, no latent
edits). **Run the diagnostic first** —
`scripts/run_intent_attn_diagnostic.py` answers whether Wan's
cross-attention localizes intention semantics on your data at all; if
profiles are uniform there is no signal to amplify and guide mode should
stay off.

**Bidirectional option.** `bidirectional: true` additionally takes a
small step on the intention rows of `prompt_embeds` toward what is
generable (a latent-space negotiation between the anticipated and the
plausible future). Requires a diffusers build whose Wan pipeline accepts
`prompt_embeds` as a callback tensor input; silently skipped otherwise.

**Config:**

```yaml
intent_align:
  enabled: false
  mode: "guide"                   # "guide" | "diagnose"
  query_blocks: 6                 # shallow DiT blocks used as the probe
  guidance_lr: 0.1                # latent step on RMS-normalized gradient
  inner_steps: 1
  every_n_steps: 2                # guide every Nth denoising step
  active_step_range: [0.0, 0.5]   # structure forms early
  w_salience: 1.0
  w_ordering: 0.5
  salience_top_frac: 0.02
  max_auto_terms: 8               # keyword fallback cap
  spatial_pool: 4                 # probe query pooling (bounds graph memory)
  probe_heads: 16                 # evenly-strided heads probed (0 = all)
  bidirectional: false
  embed_lr: 0.001
  cfg_branch: "first"             # Wan runs the cond CFG branch first
  diagnostic_dir: "outputs/intent_attn_diagnostics"
```

**Tuning:** raise `guidance_lr` (0.2) or `inner_steps` (2) if events are
still ignored; shrink `active_step_range` ([0.0, 0.35]) or lower
`guidance_lr` if artifacts appear. Reduce `query_blocks` on OOM (the
plugin also auto-disables for the remainder of a chunk on OOM instead of
crashing).

**Requires:** sequential CFG branches (the default diffusers Wan
pipeline; batched-CFG inputs are detected and skipped) and the native
backend (`wan22_vace`). Latent-shape mismatches, missing geometry, or a
missing tokenizer deactivate the plugin with a logged warning — check
the log line `IntentAlign: setup ok (...)`.

On two-stage pipelines the capture pre-hook is registered on every
transformer and records **which module** produced the captured call; the
probe re-forward replays through that same module (replaying
`transformer_2`'s call through `transformer` would probe with the wrong
weights). `query_blocks` is clamped to the shallowest transformer's depth
so the early-exit block always exists.

**Overhead:** ~`(query_blocks/40) × 3` transformer cost per guided step
(truncated forward + backward) plus the VACE control stream — with
defaults ≈ +10–15% per chunk. `diagnose` mode adds ~5–10% (capture only,
no backward).

---

### TeDiO — Temporal Diagonal Optimization

- **Fixes:** motion jitter and flickering.
- **Reference:** Tursynbek et al., *"TeDiO: Temporal Diagonal Optimization
  for Training-Free Coherent Video Diffusion"* (CVPR 2026 Workshop).
- **Source:** [`tedio.py`](../models/vid_gen/plugins/tedio.py)
- **Diagrams:** [mechanism + placement](GENERATION_PLUGINS_DIAGRAMS.md#5-tedio)

**Mechanism.** Coherent motion shows a smooth band-diagonal temporal
self-attention pattern (each frame attends mostly to nearby frames);
jittery video shows a fragmented diagonal. Each active step, TeDiO pools
tokens **per latent frame** and builds a frame×frame cosine-similarity
matrix as a cheap proxy for the temporal attention map, scores its
band-diagonal smoothness `D(A)`, and if `D(A) < threshold` blends a
temporally Gaussian-smoothed copy of the **generated** latent frames
back in:

```
latents[:, :, g0:] ← (1 − α)·latents[:, :, g0:] + α·smooth_t(latents[:, :, g0:])
```

**What the fix corrected.** Token→frame pooling now uses the real
`spatial_tokens_per_frame` (previously the reshape threw on every step and
was swallowed by a bare `except: pass`, so the correction never fired).
Recording is restricted to self-attention and guarded on divisibility;
failures warn once. Three later corrections (2026-07-16):

- **Correction no longer touches context frames.** It previously smoothed
  the whole temporal latent tensor, blurring the real context frames and
  the context/generate boundary. It now applies only to the generated
  tail (`g0` from the tail-alignment rule above); with no geometry
  supplied it falls back to the old whole-tensor behavior.
- **The score is genuinely in `[0, 1]`.** The proxy matrix holds *cosine
  similarities*, which can be negative, so the `weighted/total` ratio
  could leave `[0, 1]` and skew the `threshold` comparison. Similarities
  are now clamped at 0 before normalizing.
- **Only full-sequence scores count.** If an outer plugin re-invokes
  attention on shorter sub-sequences (FreeLong's windows), those calls
  produce their own short-sequence rows and scores. TeDiO now tags each
  record with its frame count and aggregates only the longest — mixed
  lengths previously crashed the row `torch.stack` and diluted the
  scalar average.

The per-frame smoothness rows TeDiO publishes on the blackboard
(`tedio/frame_smoothness`, consumed by UGFuture) are clamped and filtered
the same way.

**Config:**

```yaml
tedio:
  enabled: true
  smoothness_sigma: 3.0            # diagonal bandwidth (latent frames)
  correction_alpha: 0.1           # blend strength 0–1 (higher = smoother)
  threshold: 0.3                  # correct when D(A) < threshold
  active_step_range: [0.15, 0.85] # fraction of denoising steps to act on
  target_layers: "all"            # "all" or a list of block indices
```

**Tuning:** lower `threshold` (e.g. `0.2`) or raise `correction_alpha`
(e.g. `0.2`) if jitter persists — but too much α over-smooths motion.

**Overhead:** ~10% per step.

---

### FreeLong — Dual-Branch Spectral Fusion

- **Fixes:** long-range temporal drift and loss of global consistency,
  while keeping crisp local motion.
- **Reference:** Lu et al., *"FreeLong: Training-Free Long Video Generation
  with SpectralBlend Temporal Attention"* (NeurIPS 2024) and *FreeLong++*
  (2025).
- **Source:** [`deprecated/freelong.py`](../models/vid_gen/plugins/deprecated/freelong.py)
  *(moved to the deprecated folder 2026-07-20; still registered so old
  variant specs parse)*
- **Diagrams:** [mechanism + placement](GENERATION_PLUGINS_DIAGRAMS.md#6-freelong)

> **⚠️ Not in use, and known-broken as written.** FreeLong is off and out
> of the active plugin set. Its local branch calls the wrapped processor
> with `**kwargs` only, but diffusers' `WanAttention.forward` passes
> `encoder_hidden_states`, `attention_mask` and `rotary_emb`
> **positionally** — so `kwargs.get("rotary_emb")` is always `None`, the
> rotary slicing described below never runs, and windowed attention
> executes **with no RoPE at all**. That is a plausible root cause of the
> 2026-07-15 quality regression that got it disabled. Fix this (normalize
> positional/keyword args, slice the positional RoPE tuple, forward
> everything) before re-enabling or benchmarking it. Compare
> [`freeloc.py`](../models/vid_gen/plugins/freeloc.py) /
> [`lvsa.py`](../models/vid_gen/plugins/lvsa.py), which handle the
> positional convention correctly.

**Mechanism.** Runs two attention branches per active step and fuses them
in the temporal-frequency domain:

- **Global branch** — full attention over all frames → stable low
  temporal frequencies (layout, identity, scene).
- **Local branch** — attention restricted to overlapping windows of latent
  frames → crisp high temporal frequencies (fine motion).

`SpectralBlend`: FFT along the **latent-frame axis**, take the lowest
`freq_cutoff_ratio` of frequencies from global and the rest from local.

**What the fix corrected.** The local branch is **true windowed
attention** — it re-runs the original processor on overlapping frame
windows (intending to slice both tokens **and** their rotary embeddings,
averaging overlaps) — instead of a Gaussian *blur* of the global output,
which is a low-pass filter and had no high frequencies to contribute. The
FFT now runs over actual latent frames (after a `(B, F, S, D)` reshape)
rather than the flattened token axis. When the window ≥ frame count the
local branch is skipped, avoiding wasted 2× compute. If an external
`attention_mask` is present (e.g. injected by a mask-based plugin such as
the retired FreeLOC/LVSA), windowing is unsafe and FreeLong falls back to
plain (global-only) attention with a warning.

**Still outstanding** (see the warning above): the rotary slicing is
written but unreachable, because the sliced embeddings are passed by
keyword while Wan supplies them positionally. The mask check has the same
blind spot — it inspects only `kwargs["attention_mask"]`, so a
positionally-supplied mask is neither detected nor forwarded.

**Config:**

```yaml
freelong:
  enabled: false
  local_window_size: 16      # local window in PIXEL frames (≈4 latent @ Wan)
  freq_cutoff_ratio: 0.25    # low-freq fraction taken from the global branch
  active_step_range: [0.2, 0.8]
  fast_mode: false           # true = weighted-avg fusion (cheaper, blunter)
  # num_bands: 2             # >2 (FreeLong++ multi-band) is NOT implemented —
  #                          # values above 2 fall back to 2-band fusion
```

**Overhead:** ~30–60% per active step (two attention passes + FFT); less
with `fast_mode: true`. This is the most expensive plugin — disable it
first if you are compute-bound.

---

### BachVid — Identity Feature Caching

- **Fixes:** character / background identity drift **across chunk
  boundaries**.
- **Reference:** *"BachVid: Training-Free Consistent Background and
  Character Video Generation"* (2025). Lightweight continuation variant.
- **Source:** [`bachvid.py`](../models/vid_gen/plugins/bachvid.py)
- **Diagrams:** [mechanism + placement](GENERATION_PLUGINS_DIAGRAMS.md#7-bachvid)

**Mechanism.** During **chunk 0** it caches self-attention **outputs** at
the anchor latent-frame positions of the video span, from
identity-critical layers (first/last 25% of blocks). During **chunks 1+**
it blends those cached features back into the same positions:

```
out[off:off+a] ← (1 − s)·out[off:off+a] + s·cached   # s = injection_strength
```

Cache entries are keyed `(block, denoising step, CFG branch)`. This pins
the character/scene established at the start of the segment so it does not
wander as generation rolls forward.

**What the fix corrected.** It now caches and injects in the **same
representation space** (attention *outputs* — previously it cached inputs
but injected onto outputs). Block counting uses the real `blocks` /
`transformer_blocks` module list (the old substring match over all
submodules counted thousands, wrecking layer selection). Anchor tokens are
latent-frame aligned. Crucially, the plugin stack is now **persistent
across chunks**, so the chunk-0 cache actually survives to chunk 1 —
previously a fresh stack was built per chunk and BachVid silently
deactivated itself.

Three cache-key corrections (2026-07-16), each of which was silently
corrupting or discarding cached identity:

- **Conditional and unconditional CFG calls no longer collide.** Wan runs
  the two CFG branches as *sequential* transformer calls, and the key held
  only `(block, step)` — so the uncond call overwrote the cond entry and
  injection later fed uncond-derived features into both branches. A
  per-block call counter, reset each step, now distinguishes them.
- **Steps no longer collide.** `on_step_end` stored the completed
  `step_index`, leaving the forwards of steps 0 and 1 both keyed to step
  0. It now stores `step_index + 1`, matching the general rule above; cache
  and inject share the convention so keys stay aligned across chunks.
- **Reference tokens are skipped.** Caching read the *leading* tokens,
  which are the prepended reference-image tokens when the identity anchor
  is active — so BachVid could pin reference positions instead of the
  video's anchor frame. The span is now tail-aligned (see the geometry
  section).

TTO probe re-forwards (IntentAlign, MemAlign) are ignored via the
blackboard's `probe_active` flag, so they cannot advance the branch
counter or pollute the cache.

**Requires multiple chunks.** On a segment short enough to generate in one
call there is no chunk 1 to inject into, so BachVid has no visible effect
there (it just caches). The ablation script warns when this is the case.

**Config:**

```yaml
bachvid:
  enabled: true
  cache_layers: "auto"       # "auto" = first/last 25% of blocks, or a list
  cache_every_n_steps: 3
  anchor_frame_count: 1      # leading LATENT frames to lock (frame 0 = pixel 0)
  injection_strength: 0.7    # blend factor 0–1
  move_cache_to_cpu: true    # offload cache between chunks (saves VRAM)
```

**Tuning:** raise `injection_strength` toward `1.0` for a firmer identity
lock; lower it (~`0.4`) if later chunks look frozen or over-constrained.

**Overhead:** ~5% (cache, chunk 0), ~8% (inject, chunks 1+).

---

### UGFuture — model-intrinsic Uncertainty-Guided generation *(experimental, off by default)*

- **Fixes:** consistency priors applied indiscriminately — the goal is
  character/scene-consistent futures that still respect legitimate
  motion dynamics, by concentrating consistency pressure where the
  model is *unstable*, never merely where the future is *diverse*.
- **References:** SAMG *"Delta Score Matters"* (2026); S-CFG (CVPR
  2024); Restart Sampling (NeurIPS 2023); pixel-wise aleatoric guided
  sampling (WACV 2025).
- **Source:** [`ug_future.py`](../models/vid_gen/plugins/ug_future.py)
- **Diagrams:** [mechanism + placement](GENERATION_PLUGINS_DIAGRAMS.md#2-ugfuture)

**Mechanism.** A transformer pre/post-hook pair captures the raw
tensors of the two sequential CFG forwards (`x_t`, `v_cond`,
`v_uncond`) — *before* any plugin's latent edits — and constructs three
free uncertainty signals: (1) per-region **CFG-delta conflict**
(`‖v_c − v_u‖²`, mean-normalized per step); (2) **x̂0-trajectory
variance** — the flow-matching clean estimate `x̂0 = x_t − σ_t·v̂` is
reconstructed every step and its Welford variance accumulated over the
*late* denoising window (late churn = the trajectory hasn't settled);
(3) TeDiO's **per-frame coherence rows**, read off the blackboard for
free. Signals 2+3 are rank-normalized and fused into a map `U`;
signal 1 stays separate as the conflict map `C` (different consumer).

**Actuators (guide mode, each togglable).** `tedio_gating` publishes a
per-frame `frame_alpha` gate that TeDiO multiplies into its correction
strength — smoothing concentrates on incoherent frames and confident
fast motion is left alone. `cfg_rescale` rewrites the uncond branch
output so the pipeline's fixed `u + g(c−u)` realizes a per-region
effective scale (high conflict → *lower* scale, SAMG's inverted
mapping, bounded by `omega_min/omega_max`). Driven strictly by the
signal each actuator can fix: temporal incoherence → smoothing;
conditioning conflict → guidance scale.

**Diagnose before you guide.** `mode: "diagnose"` estimates and dumps
(npz per chunk) without touching generation. Validate three gates
before enabling guide: the maps correlate with known artifact regions
(drift, seams, frozen patches), are stable across seeds, and do NOT
fire on legitimate fast motion (motion aliasing — content crossing the
fixed token grid — is the dominant confound).

**Config:**

```yaml
ug_future:
  enabled: false
  mode: "diagnose"                # "diagnose" | "guide"
  cfg_rescale: false              # per-region CFG actuator
  omega_min: 0.6                  # bounds on effective-scale ratio O/g
  omega_max: 1.2
  tedio_gating: true              # per-frame TeDiO alpha gate
  conflict_step_range: [0.1, 0.9]
  xhat_var_step_range: [0.4, 0.95]  # LATE window — early churn is normal
  conflict_ema: 0.7
  w_xhat: 0.6                     # fusion weights for U
  w_tedio: 0.4
  cfg_scale_fallback: 5.0
  cfg_branch: "first"
  diagnostic_dir: "outputs/ug_future_diagnostics"
```

**What the fix corrected.** `rank_normalize` assigned distinct ranks to
identical values, so a *constant* input map (no information) came back as
a full 0→1 gradient — a fabricated signal that both actuators would then
act on. Ranks are now tie-aware (ties share their average rank) and a
constant input returns a neutral all-`0.5` map. Fusion also guards against
a non-positive total weight (`w_xhat: 0` + `w_tedio: 0` previously divided
by zero) by returning no map instead.

**Requires:** sequential single-sample CFG (batched CFG or multi-sample
batches deactivate it with a warning) and a flow-matching scheduler
exposing `sigmas`. On two-stage pipelines the capture hooks are registered
on every transformer; per-step CFG call counting is unaffected because a
given step runs on exactly one of them.

**Overhead:** ~1% (elementwise ops; two fp32 Welford buffers ≈ 17 MB).

---

### MemAlign — retrieval-gated cross-chunk memory TTO *(experimental, off by default)*

- **Fixes:** cross-chunk forgetting — revisited or persistent scene
  content regenerates inconsistently with what was shown before.
- **Reference:** *"MemLearner: Learning to Query Context Memory for
  Video World Models"* (ECCV 2026) — training-free TTO recast.
  MemLearner's learned query tokens require full fine-tuning; this
  plugin reproduces the functional goal with a hand-crafted
  retrieval gate.
- **Source:** [`memalign.py`](../models/vid_gen/plugins/memalign.py)
- **Diagrams:** [mechanism + placement](GENERATION_PLUGINS_DIAGRAMS.md#4-memalign)

**Mechanism.** Two halves, both on shallow blocks (MemLearner's query
layers live at ~18% depth): a **memory bank** of spatially-pooled
self-attention **key** features cached from every chunk's main forward
(keys are the model's own retrieval index — unlike BachVid's attention
*outputs*, which are mixtures over all tokens), persistent across
chunks like BachVid's cache; and a **retrieval-gated consistency loss**
optimized on the latents with IntentAlign's exact TTO skeleton
(truncated grad-enabled re-forward, early exit after the last probe
block, RMS-normalized gradient steps on generated latent frames only).
Each generated token is pulled toward its soft top-k bank matches
through a hard gate:

```
gate = σ((s_max − s0 − ramp·age)/β) · mutual_NN · static
```

- `s0` similarity threshold — **calibrate from diagnose mode**, don't
  guess;
- the **age ramp** makes stale memory match much more strongly before
  it anchors anything (the post-PNR staleness defense: the scene
  changes irreversibly and old memory must not pull it back);
- **mutual-NN** — repeated-texture defense;
- **static** — the top `motion_exclude_frac` of tokens by latent
  temporal difference are *never* anchored (the frozen-motion
  firewall).

Gate, top-k indices and softmax weights are all detached — only the
probe-key/bank-key cosine carries gradient, so guidance cannot open
its own gate. Timestep consistency: the bank snapshots on a sparse
step grid and the probe (which replays at `t_{s+1}`) matches against
the nearest-step snapshot. Bank eviction keeps chunk 0 + the last
`keep_last_chunks`.

**Diagnose before you guide.** `mode: "diagnose"` records top-1
similarities, matched positions, mutual flags, motion scores, a
gate-pass-fraction curve over an `s0` grid, and pooled raw-latent
snapshots of all retained chunks for offline correspondence
verification. GO for guide mode only if cross-chunk matches for static
tokens land on genuinely corresponding content — if frozen shallow
keys don't localize correspondence on your data, there is nothing to
retrieve.

**Config:**

```yaml
memalign:
  enabled: false
  mode: "diagnose"                # "diagnose" | "guide"
  probe_blocks: [2, 4]            # shallow attn1 blocks (sweep 0–5)
  probe_heads: 8                  # strided head subset (0 = all)
  spatial_pool: 4                 # 390 pooled tokens/frame @ 832x480
  bank_capture_every_n: 4
  bank_step_range: [0.0, 0.55]
  guidance_lr: 0.05               # gentler than IntentAlign's 0.1
  inner_steps: 1
  every_n_steps: 2
  active_step_range: [0.0, 0.5]
  topk: 8
  tau: 0.07
  gate_s0: 0.55                   # CALIBRATE from diagnose dumps
  gate_beta: 0.03
  gate_s0_age_ramp: 0.02          # s0 += ramp per chunk of memory age
  mutual_match: true
  motion_exclude_frac: 0.25
  keep_last_chunks: 3             # bank eviction (chunk 0 always kept)
  move_bank_to_cpu: true
  cfg_branch: "first"
  diagnostic_dir: "outputs/memalign_diagnostics"
```

**Requires multiple chunks** (chunk 0 only fills the bank) and the
persistent PluginStack. Context-region tokens are never probed and
never updated. Overlaps BachVid's goal — compose or replace by
ablation; if "scene snaps back" artifacts appear, raise
`gate_s0_age_ramp` first. Like IntentAlign, on two-stage pipelines it
hooks every transformer, replays both its probe and its clean re-encode
through the module that produced the captured call, and clamps
`probe_blocks` to the shallowest transformer's depth.

**Overhead & memory notes (`_vace_prefix` fix + `guidance_lr` calibration):**
In `memalign.py`, the VACE conditioning prefix (`vace_blocks`) runs under
`torch.no_grad()` via `_vace_prefix`, building an autograd graph only over
the shallow main-DiT `probe_blocks` (avoiding an 80 GB OOM on chunk ≥ 1).
For multi-chunk runs (4–8 chunks), lower `guidance_lr` from `0.05` to `0.01`:
at `0.05` guided latents collapse across chunks, whereas `0.01` completes
8-chunk segments cleanly (~10–15% per-chunk overhead in `guide` mode, ~1–3%
in `diagnose` mode, ~10–20 MB fp16 CPU bank per chunk). Note that in paired
8-segment multi-chunk A/B tests at `lr = 0.01`, retrieval guidance
substantially alters guided frames (15–19 dB PSNR vs baseline) without
improving Axis L consistency scores.

---

### MixExperts — diverse multi-future sampling *(experimental, off by default)*

- **Fixes:** mode collapse across multiple sampled futures — N samples
  of the anticipated continuation converging onto the single modal
  future instead of covering distinct plausible ones.
- **References:** Corso et al., *"Particle Guidance: non-I.I.D.
  Diverse Sampling with Diffusion Models"* (ICLR 2024); Sadat et al.,
  *"CADS: Condition-Annealed Sampling"* (ICLR 2024).
- **Source:** [`mix_experts.py`](../models/vid_gen/plugins/mix_experts.py)
- **Diagrams:** [mechanism + placement](GENERATION_PLUGINS_DIAGRAMS.md#8-mixexperts)

**Mechanism.** Two independent levers, both restricted to the
generated region (the shared real context is never perturbed):

1. **Particle-guidance repulsion** (batch mode, `B ≥ 2`, i.e.
   `num_videos_per_prompt=N`): after each scheduler step, an RBF
   repulsion step pushes the N latent trajectories apart —
   `x_i ← x_i + η_t Σ_j k(x_i,x_j)(x_i−x_j)/h²` with the median-
   heuristic bandwidth. RMS-normalized and annealed to zero across the
   active window (diversity is decided early; late repulsion only adds
   artifacts).
2. **CADS condition annealing** (any batch size, incl. `B = 1` branch
   runs): scheduled Gaussian corruption of `prompt_embeds` in the
   earliest steps counters CFG-induced mode collapse across seeds.
   Corruption is always re-derived from the *original* embeddings
   (never compounded) and the originals are restored exactly when the
   anneal window ends. Needs a diffusers build exposing
   `prompt_embeds` as a callback tensor; skipped with one warning
   otherwise.

Character consistency across futures is deliberately NOT this plugin's
job — identity anchors (VACE `reference_images`, BachVid's cache) pin
*who*; MixExperts spreads *what happens*. Semantic diversity should
primarily come from multi-hypothesis prompts; MixExperts multiplies
noise-level diversity on top.

**Config:**

```yaml
mix_experts:
  enabled: false
  repulsion_strength: 0.05        # RMS-normalized push (B >= 2 only)
  rbf_bandwidth: "auto"           # median heuristic, or a float
  active_step_range: [0.05, 0.6]
  every_n_steps: 1
  cads_enabled: true
  cads_anneal_end: 0.4            # corruption reaches zero here
  cads_noise_scale: 0.1
  cads_rescale: true
```

**Important limitation (pipeline, not plugin):** diffusers'
`WanVACEPipeline` takes a *single* conditioning video per call,
replicated across the batch — batched repulsion therefore only applies
while all futures share identical context (chunk 0 in the chunked
driver). After branch contexts diverge, run branches as separate calls
and rely on CADS + per-branch seeds/prompts. `generate_continuation()`
produces one video per call, so **in this integration repulsion is
currently inactive**: with `repulsion_strength > 0` and a latent batch of
1 the plugin now says so once in the log rather than doing nothing
silently. Set `repulsion_strength: 0` to silence it.

**What the fix corrected.** The RBF push materialized a `(B, B, N)`
pairwise-difference tensor (`N` = flattened latent size — gigabytes at
video scale). Distances and pushes are now computed from Gram matrices,
`O(B²)` instead of `O(B²·N)`, with identical results.

**Overhead:** ~0% per step (elementwise ops); batching N samples
multiplies the transformer cost ~N× by itself.

---

## Status & overhead at a glance

| Plugin | Targets symptom | Overhead | Default | Activates when |
|--------|-----------------|----------|---------|----------------|
| **TeDiO** | motion jitter / flicker | ~10% | ✅ on | always (active step range) |
| **FreeLong** | long-range drift, global consistency | ~30–60% | ❌ off | **out of use** — disabled 2026-07-15 after generation testing showed quality regression at +25% cost. Its local branch runs without RoPE (positional-arg bug, confirmed 2026-07-16) — fix that before any retune or re-benchmark |
| **BachVid** | character identity across chunks | ~5–8% | ✅ on | **multi-chunk only** |
| **RIFLEx** | motion repetition on extrapolation | 0% | ✅ on | **only beyond native 81f** (else dormant) |
| **IntentAlign** | prompted events ignored / mis-ordered | ~10–15% | ❌ off | prompt + geometry resolved; guide mode also needs `context_latent_frames` |
| **UGFuture** | consistency priors fighting legitimate motion | ~1% | ❌ off | sequential single-sample CFG + flow-matching `sigmas` |
| **MemAlign** | cross-chunk forgetting / revisit inconsistency | ~10–15% guide, ~1–3% diagnose | ❌ off | **multi-chunk only** (chunk 0 fills the bank); geometry + `context_latent_frames` |
| **MixExperts** | mode collapse across sampled futures | ~0% | ❌ off | repulsion needs latent batch ≥ 2 (**inactive in this integration** — one video per call); CADS needs `prompt_embeds` callback |

"Default on" plugins address the three reported symptoms. The two mask
plugins (FreeLOC, LVSA) were retired on 2026-07-20 — they only run at
reduced resolution, and the low-res test group underperformed (see
[OLD_GENERATION_PLUGINS.md](OLD_GENERATION_PLUGINS.md)). FreeLong was
default-on until 2026-07-15 generation testing
(see [GENERATION_TESTING.md](GENERATION_TESTING.md)) showed a visible
quality regression on real PNR segments; a 2026-07-16 review found a
likely root cause (see its section). The three experimental
2026-07-15 additions (UGFuture, MemAlign, MixExperts) follow the
IntentAlign discipline: **run their diagnose modes / small ablations
first**, calibrate from the dumps, then enable guidance.

> **What the scored ablation cells actually contain (evaluation,
> 2026-09-06).** `scripts/run_plugin_ablation.py` builds the Cosmos-3 "all"
> stack from `COSMOS_DEFAULT_PLUGINS = ["tedio", "bachvid"]`, so the Cosmos
> `all` cell is TeDiO + BachVid with **no MemAlign**; the `memalign_diagnose`
> cell runs MemAlign in capture-only mode and its videos are byte-identical
> to `baseline` (md5-verified on captaincook). On Wan2.2 the
> `tedio+bachvid+memalign` captaincook cell had MemAlign OOM-self-disabled on
> nearly every chunk, and on oops 94 % of segments are single-chunk so no
> cross-chunk plugin acts at all. None of the scored cells therefore
> measures MemAlign in guide mode — see
> [METRICS.md §8.7](METRICS.md#87-no-scored-plugin-cell-contains-a-working-memalign)
> before attributing any delta to it. Under anchored scoring the two working
> plugins are trade-offs rather than improvements: TeDiO +E/+H_internal −B,
> BachVid +C −E/−H_internal ([METRICS.md §8.6](METRICS.md#86-what-the-anchored-ranks-say-about-the-current-cells-2026-09-06)).

---

## How plugins interact with the chunked pipeline

Several pipeline-level settings were fixed alongside the plugins and matter
for the results you'll see (all in `scripts.generation_v2v` /
[`run_generation_v2v.py`](../scripts/run_generation_v2v.py)):

- **`chunk_context_frames: 41`** — must be `≡ 1 (mod 4)` so the
  context/generate boundary lands on a latent-frame boundary. `41 ctx + 40
  gen = 81`. A misaligned value (the old `40`) put the boundary inside a
  latent frame and produced a seam at the start of every chunk.
- **`generation_fps: "native"`** — context is resampled to the model's
  training cadence (Wan = 16 fps) so it doesn't see motion at ~2× speed.
  Output videos are therefore written at 16 fps (real-time duration
  preserved).
- **In-memory chunk hand-off** — generated frames pass between chunks in
  memory instead of round-tripping through lossy H.264, which was
  compounding color/identity drift.
- **Default negative prompt + per-model guidance** — Wan's standard
  negative prompt is applied and VACE uses its tuned CFG (5.0).

Because BachVid and RIFLEx are cross-chunk / length-dependent, **evaluate
plugins on segments long enough to span more than one chunk** (post-PNR
clip ≳ 2.5 s at 16 fps). The ablation script flags single-chunk segments.

---

## Gotchas & caveats

1. **RIFLEx looking like a no-op is correct** at native length — it is
   designed to engage only when extrapolating beyond the trained window.
2. **BachVid needs >1 chunk** to inject. A short segment only fills the
   cache; nothing changes visually.
3. **Diffusers compatibility.** Plugins swap attention processors via
   `transformer.attn_processors` / `set_attn_processor`. If a future
   diffusers refactors Wan attention away from that API, the stack logs a
   loud `error` (it no longer silently degrades to a no-op). Check the log
   for `PluginStack: transformer does not expose attn_processors`.
   Attention processors are also **positional-argument sensitive**:
   `WanAttention.forward` calls its processor as
   `processor(attn, hidden_states, encoder_hidden_states, attention_mask,
   rotary_emb)`. Any wrapper that reads or rewrites those must handle both
   the positional and keyword forms — reading `kwargs` alone gets `None`
   and silently drops RoPE or the mask.
4. **Silent-failure is gone but check the logs.** Each plugin logs its
   resolved geometry at `INFO` on setup (e.g. `latent frames=21,
   tokens/frame=1560`) and warns once on any alignment problem. If a plugin
   isn't doing anything, the log will say why.
5. **These are quality tools, not correctness guarantees.** They bias the
   sampler toward smoother/consistent output; they can't invent content the
   base model can't produce. Extremely long generations still degrade.
6. **IntentAlign: diagnose before you guide.** Whether Wan's cross-attention
   localizes intention semantics is empirically untested — run
   `scripts/run_intent_attn_diagnostic.py` first. If per-event temporal
   profiles are near-uniform, gradient guidance has no signal to amplify
   (a learned alignment probe would be needed instead).
7. **IntentAlign losses can be satisfied adversarially.** High attention on
   "pours" does not guarantee visible pouring — keep guidance early
   (`active_step_range`) and moderate (`guidance_lr`), and validate output
   with the reference-free plausibility scorers rather than the loss value.
8. **IntentAlign runs the probe under the other plugins' processors.**
    The truncated re-forward passes through whatever attention wrappers are
    installed (FreeLong's dual branch included), so probe overhead grows
    slightly when they are enabled; behavior stays consistent with the main
    forward. Probe forwards now raise the blackboard `probe_active` flag,
    so TeDiO's recorder and the UGFuture estimator ignore them.
9. **UGFuture measures a mix, not pure error.** Every model-intrinsic
    signal blends trajectory instability, conditioning conflict and
    genuine future multimodality — post-PNR futures are *supposed* to be
    uncertain, and a naive "suppress uncertainty" loop converges to
    frozen video. The defenses are structural (per-frame TeDiO gating
    only, conflict-only CFG rescale, late-window x̂0 variance); validate
    with the diagnose dumps before enabling any actuator, and check the
    maps do not fire on legitimate fast motion.
10. **MemAlign's premise is empirically untested** — whether frozen Wan
    shallow-block keys localize cross-chunk correspondence on your data
    is exactly what diagnose mode measures. Calibrate `gate_s0` from the
    dumped similarity distributions (the JSON includes a
    gate-pass-fraction curve over an s0 grid); if matches for static
    background tokens are diffuse or land on wrong content, leave guide
    mode off. If later chunks "snap back" to a stale scene, raise
    `gate_s0_age_ramp` first.
11. **MemAlign vs BachVid — compose or replace by ablation.** They act
    on different objects (BachVid blends attention outputs at anchor
    positions in-place; MemAlign edits latents toward retrieved
    memory) and different grains (frame-0 identity lock vs
    anywhere-in-history retrieval). Run the 4-arm comparison (baseline /
    +memalign / memalign-replacing-bachvid / bachvid-only) before
    deciding.
12. **MixExperts' batched repulsion is chunk-0-only in practice** —
    `WanVACEPipeline` accepts one conditioning video per call, so
    batched samples must share identical context. And since
    `generate_continuation()` generates one video per call, repulsion
    does not currently run at all (it warns once). Its CADS half works
    in every configuration but silently requires `prompt_embeds` in the
    pipeline's callback tensor inputs (one warning if absent). CADS
    noise uses the global torch RNG — runs remain reproducible for a
    fixed seed, but changing unrelated RNG consumers changes the
    corruption stream.
13. **FreeLong is out of use and known-broken.** See its section: the
    local branch runs without rotary embeddings. Don't re-enable,
    benchmark or draw conclusions from it until the positional-argument
    handling is fixed. If you delete the plugin, also drop its entries
    from `PLUGIN_REGISTRY` and `CANONICAL_ORDER` in
    [`plugins/__init__.py`](../models/vid_gen/plugins/__init__.py) and
    its tests.
14. **Two-stage (Wan 2.2) support is code-complete but unexercised.**
    Every plugin now instruments `transformer_2` as well, and the TTO
    plugins replay their probe through whichever transformer produced the
    captured call. This is verified only by CPU unit tests against mock
    pipelines — the current `wan22_vace` model is single-transformer
    Wan2.1, so no real two-stage run has exercised it. Treat the first
    two-stage generation as a validation run, and watch for
    `IntentAlign`/`MemAlign` probe-block warnings if the two transformers
    have different depths (probe/exit indices are clamped to the
    shallower one).
