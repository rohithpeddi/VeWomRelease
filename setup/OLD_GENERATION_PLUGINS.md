# Retired Generation Plugins

Plugins removed from the active set and from
[GENERATION_PLUGINS.md](GENERATION_PLUGINS.md). Their diagrams live in
[OLD_GENERATION_PLUGINS_DIAGRAMS.md](OLD_GENERATION_PLUGINS_DIAGRAMS.md).

**Why retired (2026-07-20).** FreeLOC and LVSA need a dense `(seq × seq)`
boolean attention mask and self-deactivate at full resolution
(832×480×81 ≈ 33k tokens > `max_mask_seq_len` 16 384), so they could only
ever be exercised in the reduced-resolution (480×272) test group.
Generation testing showed the low-res runs **were not performing well**,
so the whole low-res track — and with it both plugins — was dropped from
the running scripts, configs and active docs.

The implementation files
([`freeloc.py`](../models/vid_gen/plugins/freeloc.py),
[`lvsa.py`](../models/vid_gen/plugins/lvsa.py)) and their entries in
`PLUGIN_REGISTRY` / `CANONICAL_ORDER`
([`plugins/__init__.py`](../models/vid_gen/plugins/__init__.py)) are kept,
along with their CPU unit tests — to revive one, add its config block back
under `generation.plugins` (see the configs below) and re-add it to
`ALL_PLUGINS` in `scripts/run_plugin_ablation.py`. Both remain accepted as
*explicit* `--plugins` / `--variants` names in the ablation script so old
specs still parse.

---

## Contents

- [FreeLOC](#freeloc--tiered-sparse-attention)
- [LVSA](#lvsa--sparse-attention--rotating-anchors)
- [Retired gotchas](#retired-gotchas)
- [Archived: the reduced-resolution test group](#archived-the-reduced-resolution-test-group)

---

## FreeLOC — Tiered Sparse Attention

- **Fixes:** position/context out-of-distribution effects when the temporal
  extent grows.
- **Reference:** *"FreeLOC: Training-Free Context Length Extension via
  Relative Position Re-encoding and Tiered Sparse Attention"* (2025).
- **Source:** [`freeloc.py`](../models/vid_gen/plugins/freeloc.py)
- **Diagrams:** [mechanism + placement](OLD_GENERATION_PLUGINS_DIAGRAMS.md#1-freeloc)

**Mechanism.** Builds a tiered temporal attention mask — full attention
within a local window, strided attention at mid range, sparser strided
attention globally — and injects it via the processor's `attention_mask`.

**Important limitation.** It needs a **dense `(seq × seq)` boolean mask**.
At `832×480×81` the sequence is ~33k tokens, and the plugin **deactivates
itself** above `max_mask_seq_len` (default `16384`) rather than allocating
a multi-GB mask (which would also disable flash attention). It is useful
mainly at reduced resolution or with a raised, memory-aware limit.

**Config:**

```yaml
freeloc:
  enabled: false
  local_window: 8            # LATENT frames of full attention
  mid_range_stride: 4
  global_stride: 16
  # max_mask_seq_len: 16384  # deactivate above this token count
```

**Overhead:** ~5% when active; the plugin no-ops (with a warning) when the
processor doesn't accept an `attention_mask` or the sequence is too long.

---

## LVSA — Sparse Attention + Rotating Anchors

- **Fixes:** frozen/repetitive output on very long sequences.
- **Reference:** *"LVSA: Long Video Sparse Attention for Efficient
  Generation"* (2025).
- **Source:** [`lvsa.py`](../models/vid_gen/plugins/lvsa.py)
- **Diagrams:** [mechanism + placement](OLD_GENERATION_PLUGINS_DIAGRAMS.md#2-lvsa)

**Mechanism.** Each latent frame attends to a local window plus a small set
of **global anchor frames that rotate** every `anchor_rotation_period`
steps, so all frames periodically receive global context.

**What the fix corrected.** Anchors rotated one denoising step late:
`on_step_end` recorded the *completed* `step_index` and the mask was
rebuilt against it, so the next forward still used the previous step's
anchors. It now prepares state for `step_index + 1`.

**Important limitation.** Same dense-mask constraint as FreeLOC (deactivates
above `max_mask_seq_len`). Note the name is aspirational: **with a dense
boolean mask SDPA does not actually run faster** — a genuine speedup needs
a fused sparse kernel. This plugin currently provides the *quality* pattern
(local + rotating anchors), **not** a compute reduction.

**Config:**

```yaml
lvsa:
  enabled: false
  local_window: 16           # LATENT frames
  n_global_anchors: 4
  anchor_rotation_period: 5
  # max_mask_seq_len: 16384
```

**Overhead:** ~0 (quality pattern only; not the advertised −30%).

---

## Retired gotchas

Kept for anyone reviving the plugins:

1. **FreeLOC/LVSA deactivate at full resolution** (>16k tokens). Use
   reduced resolution or raise `max_mask_seq_len` deliberately, aware of
   the `O(seq²)` memory cost. Forcing LVSA at full resolution
   (`lvsa.max_mask_seq_len: 36000`) costs ~1.2 GB for the mask alone and
   disables flash attention — large slowdown and OOM risk.
2. **FreeLong + FreeLOC/LVSA don't stack.** The mask plugins wrap
   *outside* FreeLong and inject an `attention_mask` before its
   processor runs; FreeLong sees the mask, cannot window safely, and
   falls back to plain attention (warns once). (Only when a mask arrives
   by *keyword* — FreeLong's check misses the positional form Wan
   actually uses.)
3. **LVSA vs FreeLOC nesting.** LVSA is later in the canonical order, so
   it wraps *outside* FreeLOC and its mask arrives first — FreeLOC then
   sees a mask already present, declines to override it, and silently
   no-ops. Enable one or the other, never both.
4. **Positional `attention_mask` fix required.** Checkouts older than
   2026-07-16 crash with "got multiple values for argument
   'attention_mask'" the moment the mask activates at reduced
   resolution — the fix in `freeloc.py` / `lvsa.py` normalizes the
   positional/keyword argument forms.

---

## Archived: the reduced-resolution test group

The launch set removed from
[GENERATION_TESTING.md](GENERATION_TESTING.md). The group wrote to its
own subtree (`generation_testing/lowres_480x272/{method}/{iteration}`)
with its own baseline — results were never comparable across resolutions.
`summarize_generation_testing.py` still parses these trees.

```bash
# GPU 4 — reduced-res baseline (reference for this group)
CUDA_VISIBLE_DEVICES=4 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing/lowres_480x272 --width 480 --height 272 --variants baseline > gen_lowres-baseline_gpu4_$(date +%Y%m%d_%H%M%S).log 2>&1 &

# GPU 5 — LVSA alone
CUDA_VISIBLE_DEVICES=5 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing/lowres_480x272 --width 480 --height 272 --variants lvsa > gen_lowres-lvsa_gpu5_$(date +%Y%m%d_%H%M%S).log 2>&1 &

# GPU 6 — LVSA + TeDiO
CUDA_VISIBLE_DEVICES=6 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing/lowres_480x272 --width 480 --height 272 --variants lvsa+tedio > gen_lowres-lvsa-tedio_gpu6_$(date +%Y%m%d_%H%M%S).log 2>&1 &

# GPU 7 — LVSA + BachVid, then LVSA + TeDiO + BachVid (sequential on one GPU)
CUDA_VISIBLE_DEVICES=7 nohup /path/to/conda/envs/vewom_wan/bin/python scripts/run_plugin_ablation.py configs/generation/generation_pragya_wan.yaml --layout method --output-subdir generation_testing/lowres_480x272 --width 480 --height 272 --variants lvsa+bachvid,lvsa+tedio+bachvid > gen_lowres-lvsa-combos_gpu7_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```

Swap `lvsa` for `freeloc` in any of these to test FreeLOC the same way.
For a full-dataset low-res campaign, append
`--num-segments 0 --iteration 10 --skip-existing` to each command.

---

## See also

- [GENERATION_PLUGINS.md](GENERATION_PLUGINS.md) — the active plugin set
- [OLD_GENERATION_PLUGINS_DIAGRAMS.md](OLD_GENERATION_PLUGINS_DIAGRAMS.md)
  — retired plugins' diagrams
- [GENERATION_TESTING.md](GENERATION_TESTING.md) — the testing workflow
