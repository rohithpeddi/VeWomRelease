# Retired Generation Plugins — Diagrams

Visual companion to [OLD_GENERATION_PLUGINS.md](OLD_GENERATION_PLUGINS.md).
These sections were moved out of
[GENERATION_PLUGINS_DIAGRAMS.md](GENERATION_PLUGINS_DIAGRAMS.md) when
FreeLOC and LVSA were retired (2026-07-20 — the reduced-resolution runs
they require underperformed). See that doc's
[Reference architecture](GENERATION_PLUGINS_DIAGRAMS.md#reference-architecture)
for the pipeline/DiT drawings and the color conventions.

All numbers are for the config the plugins were tested under:
`wan22_vace` (Wan2.1-VACE-14B), 832×480, 81 pixel frames, 40 DiT blocks —
at which both plugins **self-deactivate** (33k tokens >
`max_mask_seq_len` 16 384). They only ever ran in the 480×272 test group.

> **Figures.** This archive has no SVGs of its own — the shared reference
> figures live in
> [GENERATION_PLUGINS_DIAGRAMS.md](GENERATION_PLUGINS_DIAGRAMS.md). Mermaid
> sources were removed; the content is preserved as tables.

---

## Contents

- [1. FreeLOC](#1-freeloc)
- [2. LVSA](#2-lvsa)

---

## 1. FreeLOC

**Mechanism** — a tiered temporal attention mask: dense nearby, strided
far away.

Per query frame `f`, frame `j` is attended when it falls into any tier:

| Tier | Rule |
|---|---|
| **local** | `\|f − j\| < local_window` (8) — full attention |
| **mid** | every `mid_range_stride`-th frame (4) |
| **global** | every `global_stride`-th frame (16) |
| **self** | always |

That produces a boolean mask `(seq × seq)` (`True` = attend), expanded from
frames to tokens (`× spatial_tokens_per_frame`) and injected as the
processor's `attention_mask`.

**The size guard.** `seq > max_mask_seq_len` (16 384)? At 832×480×81 =
**32 760 tokens**, yes → **DEACTIVATE**: a dense mask would be multi-GB and
would also disable flash attention.

**Placement** — note the positional-argument handling FreeLong lacks.

| Check | Outcome |
|---|---|
| does the inner processor accept `attention_mask`? | no → **no-op + warn once** |
| is a mask already supplied? — **checks `kwargs` AND `args[1]`** | yes (e.g. LVSA wrapped outside) → never override → **silent no-op** |
| otherwise | inject: `args[1] = mask` if positional, else `kwargs['attention_mask']`, then call the inner processor |

LVSA is **later** in canonical order, so it wraps *outside* FreeLOC and its
mask arrives first — which is what triggers the silent no-op above.

---

## 2. LVSA

**Mechanism** — local window plus a small set of global anchors that
rotate, so every frame periodically sees global context.

| Component | Rule |
|---|---|
| **local** | `\|f − j\| < local_window` (16) |
| **anchors** | a small rotating set (4) — every frame attends to all of them |
| rotation | `compute_rotating_anchors(F, n_anchors, step, anchor_rotation_period)`, `shift = (step // period) % F` |
| step source | `on_step_end: _current_step = step_index + 1` — state is for the NEXT forward; storing `step_index` rotated anchors one step late |
| caching | rebuild the mask only when a period boundary is crossed; otherwise reuse the cached one |
| guard | the same dense-mask limit as FreeLOC → deactivates above `max_mask_seq_len` |

**The name is aspirational.** With a dense boolean mask SDPA does **not** run
faster. This is the QUALITY pattern (local + rotating anchors), not a compute
reduction — a real speedup needs a fused sparse kernel.

**Placement** — outermost attention wrapper in the stack (when enabled).

| Element | Detail |
|---|---|
| wrapped | `blocks.i.attn1` (self) — `LVSAAttnProcessor`, **OUTERMOST** (last attention plugin in canonical order) |
| injection | mask into `args[1]` / `kwargs`, then delegate to `freeloc → bachvid → freelong → tedio → original` |
| callback | `step + 1` → maybe invalidate the mask |
| state | `_current_mask`, cached until the anchors rotate |

**Conflict:** FreeLOC sees LVSA's mask and no-ops; FreeLong sees it and drops
to global-only. **Enable LVSA or the others, not both.**

---

## See also

- [OLD_GENERATION_PLUGINS.md](OLD_GENERATION_PLUGINS.md) — retired
  plugins' mechanisms, configs, and the archived low-res test group
- [GENERATION_PLUGINS_DIAGRAMS.md](GENERATION_PLUGINS_DIAGRAMS.md) — the
  active plugin set's diagrams and reference architecture
