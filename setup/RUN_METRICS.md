# RUN_METRICS — Capturing All Comparison Numbers

Step-by-step commands to produce every number defined in
[METRICS.md](METRICS.md) for the two comparisons:

- **(original, zero_shot)**
- **(original, textual_anticipation)**

and, from 2026-09-05, the **v4 anchored ladder** (§6) that produces the
per-axis Bradley–Terry tables (§2d) for the Cosmos-3 / Wan2.2 ablation
cells.

All commands run from the project root. Scoring itself is **CPU-only** and
reads only cached JSONs/NPYs — it can run anywhere the cache directory is
mounted. `--use-clip-text` (Axis F) loads the CLIP text encoder, which
defaults to CUDA but runs fine on CPU with `AXIS_F_CLIP_DEVICE=cpu`.

---

## 0. Prerequisites — tool caches must exist

Scoring consumes the per-video caches from the 19-step perception pipeline.
Verify coverage first:

```bash
python -m evaluation.evaluation_progress --config configs/evaluation/evaluation_utd.yaml
python -m evaluation.run_coverage       --config configs/evaluation/evaluation_utd.yaml
```

You need caches for **three** video sets per dataset:

| Set | run_tools invocation |
|---|---|
| Originals (full segments) | `--video-dir <segments_root>/<ds> --suffix original` |
| Generated, zero_shot | on the zero_shot output videos |
| Generated, textual_anticipation | on the anticipated-prompt output videos |

If any set is missing, run the pipeline (see `PIPELINE_RUN_ORDER.txt`
Phase 2), e.g. for originals:

```bash
python -m evaluation.run_tools \
    --video-dir /path/to/VideoWorldOOD/segments/oops \
    --dataset oops \
    --suffix original \
    --config configs/evaluation/evaluation_utd.yaml
```

and for each generated set either the open-source suffix scheme
(`--suffix gen --iteration N`) or the closed-source partitioned scheme
(config carries `generation_model` + `generation_setting`; caches land under
`{cache_dir}/{setting}/{model}/{dataset}/`).

**Schema 4.0 (2026-09-06):** `global_motion_ratio` reads the per-pair
`global_flow_time_series` that step 9 now writes. Caches extracted before
that date do not have it; re-run step 9 with `--force-steps 9` on every set
you intend to score (originals, cells, anchors), or accept the metric as
`missing` — which gates axis D under the strict default
([METRICS.md §9](METRICS.md#9-scorer-schema-40--the-metric-integrity-pass-2026-09-06)).

For Axis F you also need the anticipated-prompt JSONs
(`<output_dir>/anticipation/textual/<ds>/<segment>_anticipation.json`) —
already produced by the textual-anticipation generation step.

---

## 0b. Alignment sidecars (required for exact paired scoring)

Scoring reads each generated cache's `alignment.json` (comparison mode,
`gen_start` context offset, fps, PNR). New generations write it
automatically; for outputs generated before the sidecar contract, backfill
once per output set:

```bash
# open-source v2v (manifest records context_frames)
python scripts/backfill_alignment_metadata.py --kind v2v \
    --manifest <run>/v2v_generation_manifest.json \
    --segments-root /path/to/VideoWorldOOD/segments/oops \
    --cache-root ~/VideoWorldOODCache/oops --dry-run   # then re-run without --dry-run

# i2v (gen_start recomputed from the segment PNR)
python scripts/backfill_alignment_metadata.py --kind i2v \
    --manifest <run>/generation_manifest.json \
    --segments-root ... --cache-root ...

# closed models (full_video mode, gen_start = 0)
python scripts/backfill_alignment_metadata.py --kind runninghub \
    --outputs-dir .../ClosedVideoExtend/zero_shot/wan2.7 \
    --segments-root /path/to/VideoWorldOOD/segments \
    --cache-root .../ClosedVideoWorldOODCache/zero_shot/wan2.7
```

Pairs without a sidecar score with `alignment.exact: false`; gate paper
numbers with `--require-exact`.

## 0b2. Conform generated videos to the original resolution

**Do this before any pixel-space scoring**, or set
`strict_pair_checks.geometry: require` (§6.4 of METRICS.md) so the affected
axes fail instead of scoring garbage. The `paper_ablation` generation left
outputs at the model's native 832×480 while the originals vary, and axes
C/D/J plus the pose/track/flow comparisons all assume one pixel space.

Step 1 — resize the videos back to each segment's native `W×H`, staged so a
half-written file is never picked up by `run_tools`' recursive `**/*.mp4`
discovery (staged/quarantined files use non-video extensions):

```bash
python scripts/conform_generated_videos.py --mode stage   --root <ablation_root>
```

```bash
python scripts/conform_generated_videos.py --mode verify  --root <ablation_root>
```

```bash
python scripts/conform_generated_videos.py --mode swap    --root <ablation_root>
```

`swap` moves `<stem>.mp4` → `<stem>.mp4.old832` and promotes the staged
file. Run `--mode cleanup` to delete the quarantines **only after** scoring
has been validated. `.chunks_*` generation intermediates are skipped — their
stems never pair with an original segment.

Step 2 — the videos keep their exact paths, so cache keys still resolve, but
the cache *contents* were computed at the old resolution:

```bash
python scripts/rescale_generated_caches.py --root <cache_root> --dry-run
```

It rescales in place what is an exact affine pixel mapping (detector and
tracker boxes, centroids, mask areas, mask RLEs), quarantines to
`stale_832x480/` everything that is a function of the old pixels (depth, 3D
OBBs, pose, tracks, optical/scene flow, the geometry-derived computed tools,
CLIP, V-JEPA, pixel metrics, per-video VBench), and keeps the
resolution-agnostic VLM outputs with patched geometry metadata. **Re-run
phase 2 afterwards** to recompute the quarantined caches.

## 0c. Optional: pixel metrics (pipeline phase 5, GPU)

Paired LPIPS/SSIM/tLP + boundary-continuity metrics (axis J) come from
pipeline step 20, run on the **generated** sets after their caches exist:

```bash
python -m evaluation.run_tools \
    --video-dir <generated_videos_dir> --dataset oops --suffix gen --iteration 1 \
    --steps 20 \
    --original-videos-root /path/to/VideoWorldOOD/segments/oops \
    --segments-root /path/to/VideoWorldOOD/segments/oops \
    --config configs/evaluation/evaluation_pragya.yaml
```

Needs `pip install lpips` on the GPU host (SSIM/change proxies still
compute without it). Missing `pixel_metrics.json` simply leaves axis J
null — nothing else changes.

## 0d. Optional: V-JEPA 2 embeddings (pipeline phase 6, GPU)

Axis K (video-dynamics embedding distance) needs step 21 on **both** the
originals and each generated set (unlike step 20 it is a normal per-video
step — same invocation shape as any other perception pass):

```bash
# originals
python -m evaluation.run_tools \
    --video-dir /path/to/VideoWorldOOD/segments/oops --dataset oops \
    --suffix original --steps 21 \
    --config configs/evaluation/evaluation_pragya.yaml

# each generated set
python -m evaluation.run_tools \
    --video-dir <generated_videos_dir> --dataset oops \
    --suffix gen --iteration 1 --steps 21 \
    --config configs/evaluation/evaluation_pragya.yaml
```

Weights: `bash setup/download_perception_models.sh` now fetches
`facebook/vjepa2-vitl-fpc64-256` into `<model_dir>/vjepa2-vitl` (~1.2 GB).
Missing caches simply leave axis K null.

---

## 1. Score each setting

### 1a. Open-source scheme (originals and generated share one cache dir)

Originals are the `*_original` cache folders, generated the `*_gen_<iter>`
folders, matched by segment stem automatically:

```bash
# zero_shot
python -m evaluation.run_scoring \
    --original-cache  ~/VideoWorldOODCache/oops \
    --generated-cache ~/VideoWorldOODCache/oops \
    --iteration 1 \
    --setting zero_shot \
    --segments-root /path/to/VideoWorldOOD/segments/oops \
    --gen-fps 16 \
    --output results/scores_oops_zero_shot.json

# textual_anticipation (adds the prompts for Axis F)
python -m evaluation.run_scoring \
    --original-cache  ~/VideoWorldOODCache/oops \
    --generated-cache ~/VideoWorldOODCache/oops \
    --iteration 2 \
    --setting textual_anticipation \
    --anticipation-dir outputs/anticipation/textual/oops \
    --segments-root /path/to/VideoWorldOOD/segments/oops \
    --gen-fps 16 \
    --output results/scores_oops_textual_anticipation.json
```

(Use whichever `--iteration` numbers correspond to each setting's
run_tools pass.)

### 1b. Closed-source scheme (partitioned generated caches)

Generated caches are partitioned by setting/model; originals live in their
own `*_original` folders (hashing the segment paths under the base config):

```bash
# zero_shot
python -m evaluation.run_scoring \
    --original-cache  /path/to/VideoWorldOOD/ClosedVideoWorldOODCache/oops \
    --generated-cache /path/to/VideoWorldOOD/ClosedVideoWorldOODCache/zero_shot/wan2.7/oops \
    --setting zero_shot \
    --segments-root /path/to/VideoWorldOOD/segments/oops \
    --gen-fps 16 \
    --output results/scores_oops_wan27_zero_shot.json

# textual_anticipation
python -m evaluation.run_scoring \
    --original-cache  /path/to/VideoWorldOOD/ClosedVideoWorldOODCache/oops \
    --generated-cache /path/to/VideoWorldOOD/ClosedVideoWorldOODCache/textual_anticipation/wan2.7/oops \
    --setting textual_anticipation \
    --anticipation-dir outputs/anticipation/textual/oops \
    --segments-root /path/to/VideoWorldOOD/segments/oops \
    --gen-fps 16 \
    --output results/scores_oops_wan27_textual_anticipation.json
```

Repeat per dataset (`oops`, `captaincook`, …) and per generation model
(`wan2.7`, `pixverse`, or the open-source models).

### Useful flags

| Flag | Purpose |
|---|---|
| `--video-ids seg0 3670` | Score only segments whose stem contains a substring (single-video verification, like the rest of the pipeline). |
| `--limit 1` | Smoke-test on the first matched pair. |
| `--gen-fps` | FALLBACK generation fps for pairs without an `alignment.json` (**16** Wan, **24** LTX). The sidecar's `gen_fps` always wins. Wrong values skew per-second motion metrics and horizon seconds. |
| `--comparison-mode {future_only,full_video}` | FALLBACK comparison mode for pairs without an `alignment.json` — `full_video` for closed models scored whole-video vs whole-segment. Mixed modes in one run are rejected. |
| `--require-exact` | Skip pairs whose alignment is not exact (missing/backfill-inferred sidecar). Use for paper numbers. |
| `--weights configs/evaluation/scoring_weights.yaml` | Weights/thresholds file (this is the default; missing file → built-in defaults). `scoring_weights_v2.yaml` enables the anticipation-metric extensions (ADE/FDE, contact F1, horizon AUC, axis J) in the headlines. |
| `--use-clip-text --config configs/evaluation/evaluation_utd.yaml` | Axis F via the CLIP text encoder (local `clip-vit-l-14`); omit for the CPU lexical fallback. Use the **same** backend for every setting you intend to compare, and check `method` is constant across videos — a transient load failure silently degrades the rest of the run to lexical. Prefix `AXIS_F_CLIP_DEVICE=cpu` to keep the text encoder off the GPU. |
| `--iteration N` | Selects the single `_gen_N` cache to score in the open-source shared-dir scheme. Scoring stops if multiple generations exist for a stem and no unique iteration is selected. |
| `--weights configs/evaluation/scoring_weights_v4_anchored.yaml --anchors results/v4_<model>/anchors/anchors_<ds>.json` | **v4 anchored profile** (§6). Every metric is re-expressed per segment between its measured floor and ceiling before aggregation (`raw_score` is kept next to `score`); the anchors' content hash enters the compat key. Never pass `--anchors` when scoring an anchor cell itself. |
| `--anchor-role {ceiling,floor_frozen,floor_mismatch}` | Score an **anchor cell** raw (§6 step 3). `floor_mismatch` needs no videos: it re-pairs the given generated cache with another segment's original, `--mismatch-shift N` positions along the sorted stem list (siblings from the same source video are skipped). |
| `coverage.allow_partial: true` (weights YAML, not a flag) | Restores pre-4.0 renormalisation over whatever metrics survived. Exploratory only — a partial axis is not comparable across cells. Default false: incomplete evidence gates the axis. |
| `metric_params.contact_onset_tolerance_s` (weights YAML) | Onset tolerance for one-to-one contact matching (default 0.5 s). Part of the weights hash, so fix it once per task. |
| `--future-window-skip-frames N` / `--future-window-skip-s S` | Drop the first N generated frames (or S seconds) after the PNR from the compared window on BOTH sides (§6 step 5). Used for plugin cells so the first chunk, where cross-chunk plugins are inert, does not dilute the comparison. Part of the compat key; pairs left with no frames are listed under `skipped_short_window`. |

### Sanity checks after each run

The console summary prints the headline and axis means. In the JSON:

- `videos[i].alignment.exact` should be `true` — `false` means the
  alignment sidecar or segment metadata is missing (run the backfill in
  §0b / fix `--segments-root` before trusting paired numbers). Also check
  `alignment.mode` (future_only vs full_video), `alignment.gen_start`
  (nonzero for open-source outputs with prepended context) and
  `alignment.frame_interval_match` (false = the two caches used different
  `--frame-skip` values).
- `aggregate.exact_alignment_fraction` should be 1.0 for reported runs.
- `videos[i].sweep_stats` should show non-trivial check counts.
- `aggregate.mean_metric_scores` shows which metrics actually had data;
  a metric that is `null` everywhere usually means its tool cache is
  missing for one side (check `run_coverage`).
- Axis F's `method` should be the **same across every video**. A mix means
  the CLIP text backend failed partway through and the rest of the run fell
  back to lexical — the two are on different scales, so rescore instead of
  reporting the mix.
- With the v3 profile, check `gated_axes` / `gated_headlines` and
  `mean_axis_coverage` before reading any score — a gated axis was dropped,
  not scored badly (see [METRICS.md §6.4](METRICS.md#64-publication-mode--the-v3-ablation-profile)).
- With `--anchors`, read `aggregate.anchoring` first: `anchor_coverage`
  (fraction of metrics that had a stem-level anchor rather than the
  dataset-median fallback — per metric `anchor_source` is `stem`, `global`
  or `missing`), `dropped_uninformative` (metrics whose floor–ceiling span
  was below `anchoring.min_span`; axes A and G are expected here, see
  [METRICS.md §8.4b](METRICS.md#84b-what-the-anchors-measured-cosmos3-2026-09-05))
  and `headline_jnd`. Expect the plausibility headline and the composite to
  be gated on many pairs under v4 — that is the profile working, not a
  scoring failure.
- Since schema 4.0, read each metric's `status` (`ok` / `missing` /
  `not_applicable` / `failed`), `evidence_coverage`, `reason` and, for
  whole-clip summaries, `whole_clip_score` before reading `score`; a gated
  axis says `incomplete applicable metric evidence` and names nothing
  else, so the per-metric `reason` is where the cause is. `right_censored`
  on the divergence horizon means the pair never diverged inside the
  common window.
- With a window skip, check `alignment.window_start_gen` /
  `window_start_orig` on a few videos and the `skipped_short_window` list:
  a plugin table where most stems were skipped is measuring the long-clip
  minority only.

---

## 2. Compare the two settings (paired statistics)

```bash
python -m evaluation.run_setting_comparison \
    --scores results/scores_oops_wan27_zero_shot.json \
             results/scores_oops_wan27_textual_anticipation.json \
    --output results/comparison_oops_wan27.json
```

Output (console table + JSON), per headline and axis over the **common**
video set: per-setting means, mean paired delta (second − first), win rate,
Wilcoxon signed-rank p (scipy; exact sign-test fallback), a bootstrap 95 %
CI of the delta, a **source-video cluster bootstrap** p/CI, and
**Benjamini–Hochberg q-values** across the comparison's series. Add
`--include-metrics` for the per-metric breakdown (verbose), and `--labels A B`
to override the setting names.

> Quote `cluster_p` / `q_value_bh`, not the raw Wilcoxon p — segments from
> one source video are correlated, and many series are tested at once. See
> [METRICS.md §4](METRICS.md#4-comparison-protocol-zero_shot-vs-textual_anticipation).

The deltas are directional: positive means the **second** file
(textual_anticipation above) scored higher.

The driver **refuses to compare incompatible reports** — differing
`scorer_schema_version`, weights content hash, anchors content hash,
compared-window skip, `comparison_mode` or `samples_per_stem` is a hard
error. In particular an anchored report never compares with an unanchored
one, a whole-window plugin report never compares with a post-chunk one,
and a schema 3.0 report (everything under `results/v4_*` as of
2026-09-06) never compares with a schema 4.0 one. A differing `git_sha` warns; add
`--strict-provenance` to make that fatal too.

### 2b. Distribution metrics (set-level)

Complement the per-pair scores with set-level metrics per
(setting, model, dataset):

```bash
python -m evaluation.run_distribution_metrics \
    --original-cache  ~/VideoWorldOODCache/oops \
    --generated-cache ~/VideoWorldOODCache/oops \
    --iteration 1 --setting zero_shot \
    --segments-root /path/to/VideoWorldOOD/segments/oops \
    --output results/distribution_oops_zero_shot.json
```

Reports `frechet_clip` (Fréchet distance between true and generated
future-window CLIP embeddings, with a bootstrap 95% CI) and k-NN
`density`/`coverage`. Add `--embedding-space vjepa2` (needs step-21
caches on both sides) for the JEDi-style variant in the V-JEPA 2
video-dynamics space (`frechet_vjepa2`), or `--fvd
--original-videos-root ... --generated-videos-root ...` on a GPU host
for an r3d_18 FVD analogue.

### 2c. Ablation tables (paired, on the common intersection)

Never table `aggregate.mean_headlines` across ablation cells directly —
each cell's mean is over whatever segments it happened to generate
(n ≈ 18 … 1436), so the rows compare different segment populations. Rebuild
them paired:

```bash
python scripts/run_ablation_paired_comparison.py --results-dir results/ --dataset oops
```

Produces the **variant** table (conditioning fixed at `anticipation_text`,
each plugin stack vs `baseline`), the **conditioning** table (variant fixed
at FULL, each conditioning vs `anticipation_text`), and **add-on pairs**
(cells differing by exactly one trailing `+plugin`) — each on its own
intersection with the §2 paired statistics.

Then check the ordering is not an artifact of the weights:

```bash
python scripts/run_weight_sensitivity.py --results-dir results/ --dataset oops --iters 500
```

CPU-only — it re-aggregates the stored per-metric scores under perturbed
weights and reports per cell pair the fraction of perturbations preserving
the base ordering. **Near 1.0 = weight-robust; near 0.5 = do not claim it.**

Freeze the segment set *before* generating, so the cells are comparable by
construction rather than by intersection:

```bash
python scripts/compile_oops_paper_subset.py --n 120 --set-default
```

```bash
python scripts/compile_captaincook_paper_subset.py --ablation-root <root> --n 120 --set-default
```

The oops script defaults to a **pre-registered** seeded random draw from the
full allowlist, ignoring what exists — the only mode free of availability
selection bias. Segments a cell then fails to generate are reported as
generation failures, not silently replaced.

If a cell's score delta is going to be attributed to MemAlign, verify it was
actually active first — it fails soft by design (OOM self-disable,
single-chunk segments, zero-token gates), so a "FULL stack" cell can be
silently identical to `tedio+bachvid`:

```bash
python scripts/check_memalign_activity.py --logs '<run>/logs/*.log' --diagnostics <diag_dir>
```

> As of 2026-09-06 **no scored cell contains a working MemAlign** — the
> Cosmos-3 `all` stack is `tedio+bachvid` by construction, `memalign_diagnose`
> is byte-identical to `baseline`, and the Wan2.2 captaincook FULL cell had
> MemAlign OOM-self-disabled. See
> [METRICS.md §8.7](METRICS.md#87-no-scored-plugin-cell-contains-a-working-memalign).

### 2d. Per-axis pairwise Bradley–Terry (the v4 headline instrument)

`run_setting_comparison` and the §2c tables compare two cells at a time on
means. For the ablation grids the reported instrument is instead one rank
table per axis over *all* cells, built from per-segment pairwise
judgments:

```bash
# conditioning axis, one dataset (labels default to each report's `setting`)
python scripts/run_pairwise_bt.py \
    --scores results/v4_cosmos3/strict/scores_oops_guided_*.json \
    --jnd-cap 0.05 --bootstrap 500 \
    --output results/v4_cosmos3/anchored_capped/bt_oops_conditioning.json

# plugin axis, past the first chunk
python scripts/run_pairwise_bt.py \
    --scores results/v4_cosmos3/strict_postchunk/scores_captaincook_plugin__*.json \
    --jnd-cap 0.05 --bootstrap 500 \
    --output results/v4_cosmos3/anchored_capped/bt_captaincook_plugins_postchunk.json
```

For every common segment, every pair of cells and every axis/headline the
script records a win, loss or tie (tie when |Δ| ≤ the segment's anchoring
JND, floored by `--jnd` and capped by `--jnd-cap`), fits a Bradley–Terry
model per series (`axis/<X>`, `headline/<name>`, plus `metric/<X>/<name>` with
`--include-metrics`) and writes `ranking`, `strength`, `strength_ci95`
(source-video cluster bootstrap), `win_prob`, `tie_fraction` and
`jnd_used_median`.

> **Always pass `--jnd-cap` on anchored reports.** The per-segment JND is
> an upper bound on comparison noise
> ([METRICS.md §8.3](METRICS.md#83-pairwise-bradleyterry-scriptsrun_pairwise_btpy));
> uncapped, the measured JNDs reach 0.4–0.96 on some axes and every
> comparison ties. 0.05 is the value behind every table in
> `results/v4_*/anchored_capped/`. On unanchored reports `--jnd` alone sets
> the tie threshold. The script refuses to mix anchored with unanchored
> reports, or reports with different window skips, exactly like
> `run_setting_comparison`.

Read the tie fraction before the ranks: a series with ties above ~90 %
(the oops plugin cells, whose segments are single-chunk) carries no
ranking information, whatever the strengths say. Two cells differ on an
axis only when their `strength_ci95` intervals separate.

---

## 3. What to report

For each (dataset × generation model):

1. **Per-axis Bradley–Terry rank table** (§2d) on anchored v4 reports:
   strength with cluster-bootstrap CI per cell and tie fraction per axis.
   This is the headline instrument; keep the conditioning axis and the
   plugin axis in separate tables, each with its reference cell first.
2. **Headlines** per setting: Fidelity, Plausibility, Composite,
   median `divergence_horizon_s` — with `gated_headlines` and the anchoring
   coverage next to them. Under v4 the plausibility headline loses axes A
   and G (uninformative / inverted under anchoring, METRICS.md §8.4b), so
   it and the composite are gated on a large share of pairs.
3. **Per-axis paired deltas** (A–L) for two-cell comparisons, with win
   rate, `cluster_p` and `q_value_bh` from step 2.
4. **Axis F decomposition** for textual_anticipation:
   `prompt_correctness_orig` (was the anticipated text right?) vs
   `conditioning_realisation` (was correct text realised?).
5. **Cell composition** for every plugin row (METRICS.md §8.7): which
   plugins were configured, which actually acted, and on what fraction of
   segments a chunk boundary existed.
6. **Failure inventories** from the per-video JSONs:
   `axes.C.object_presence_f1.hallucinated / vanished`,
   `axes.G.*.per_skill.*.violations`,
   `axes.H_internal.cng_transition_legality.illegal_transitions`,
   `axes.I.verdict_agreement.disagreements`.

Expected signature of a *working* text-conditioning pipeline: B, E, I and
the divergence horizon improve with significant p and >60% win rate; A and
G stay flat. See METRICS.md §4 for interpretation.

---

## 4. End-to-end single-video verification

Mirrors the repo's `--limit 1` convention:

```bash
python -m evaluation.run_scoring \
    --original-cache  ~/VideoWorldOODCache/oops \
    --generated-cache ~/VideoWorldOODCache/oops \
    --iteration 1 --setting zero_shot \
    --segments-root /path/to/VideoWorldOOD/segments/oops \
    --gen-fps 16 --limit 1 \
    --output /tmp/scores_smoke.json
```

Then inspect `/tmp/scores_smoke.json` → one entry in `videos`, all nine
axes populated, `alignment.exact: true`.

---

## 5. Per-module scores + cache pruning

When only per-tool matching scores are needed (not the full axis report),
`run_module_scores` regroups the same paired metrics by perception module
(`optical_flow`, `scene_flow`, `point_tracks`, `pose`, `objects`,
`scene_graph`, ...) into one compact JSON, and can then delete the heavy
raw artifacts (`depth_maps/*.npy`, `clip_features/`, `viz/`, mask RLEs)
so complete tool outputs are not retained:

```bash
python -m evaluation.run_module_scores \
    --original-cache  ~/VideoWorldOODCache/oops \
    --generated-cache ~/VideoWorldOODCache/oops \
    --iteration 1 --setting zero_shot \
    --segments-root /path/to/VideoWorldOOD/segments/oops \
    --gen-fps 16 \
    --output module_scores_oops_zero_shot.json \
    --prune generated
```

`--prune generated` frees the generated side only; `--prune all` also
prunes originals — do that only after every setting/iteration has been
scored against them (originals are reused), and never before the tool
pipeline itself has finished (steps 4/13 read `depth_maps/`). Pruned
dirs keep every compact tool JSON, so all axis metrics except the
CLIP-based ones remain recomputable.

---

## 6. Anchored scoring ladder (v4)

The v4 profile
([METRICS.md §8](METRICS.md#8-anchored-scoring-and-pairwise-judgments-v4))
needs, per dataset and generation model, two extra **anchor cells** that go
through the same perception pipeline as the generated cells, plus one
re-pairing pass. The full command list is in
`scripts/commands/anchored_scoring_commands.txt`; the shape is:

```bash
DS=oops; GEN_FPS=24                                 # 16 for wan22
W=configs/evaluation/scoring_weights_v4_anchored.yaml
RES=results/v4_cosmos3                              # results/v4_wan22
ANCH=$OUT/anchors                                   # anchor videos ($OUT/anchors_wan for wan22)
```

**Step 1 — anchor videos (CPU, needs the segment mp4s + frames metadata).**

```bash
python scripts/build_anchor_videos.py \
    --segments-root $DATA/segments/$DS --frames-root $DATA/frames/$DS \
    --output-root $ANCH --dataset $DS --gen-fps $GEN_FPS --width 1280 --height 704 \
    --future-frames-json $RES/future_frames_$DS.json --only-listed \
    --shard 0/3 --manifest $ANCH/manifest_${DS}_0.json
```

`--future-frames-json` is **not optional in practice**: it truncates each
anchor's future to the number of aligned frames the cells actually
generated for that stem (`{"future_frames": {stem: N}}`, N = max over
cells of `alignment.num_aligned_frames` in their reports), so anchors and
cells span the same compared window. Without it the ceiling is measured
on a longer future than the cells and the anchors are wrong. `--shard K/N`
runs N processes in parallel. Output: `<root>/<role>/<ds>/<seg>.mp4` +
`<seg>.align.json` (`future_only`, `gen_start` = resampled context length,
`source: anchor:<role>`). Roles: `ceiling` (the original's own future,
re-encoded at the generation fps/resolution) and `floor_frozen` (last
context frame held).

**Step 2 — perception caches for both roles (GPU).** Same `run_tools`
flags as the cells — for example `--frame-skip 3 --suffix none --iteration 0`,
explicit `--video-dir`/`--cache-dir` per role × dataset and **no
`--dataset`** — into `<cache_dir>/anchors_<role>/<ds>` (Cosmos) or
`<cache_dir>/anchors_wan/<role>/<ds>` (Wan). Phase 1 is seeded by copying
the originals' `vlm_discovery.json` into the anchor cache ids (the anchors
contain the original's objects), then phase 2, then steps 15, 16, 18, 20,
21 for axes A/J/K. See
[RUN_EVALUATION.md § Anchor videos](RUN_EVALUATION.md#anchor-videos-v4-scoring).
Budget for SAM3: it dominates and scales with prompt count × frames. The
Cosmos anchor caches for both datasets took about 29 h of wall time on an
8×A100 node; the Wan captaincook anchors (median 193 frames) run 25–58 min
per video, the oops ones (median 37 frames) an order of magnitude faster —
run oops first when walltime is short.

**Step 3 — score the anchor cells raw (CPU).**

```bash
python -m evaluation.run_scoring --anchor-role ceiling \
    --original-cache $CACHE/$DS --generated-cache $CACHE/anchors_ceiling/$DS \
    --segments-root $DATA/frames/$DS --gen-fps $GEN_FPS --weights $W --require-exact \
    --setting anchor__ceiling --output $RES/anchors/scores_${DS}_anchor_ceiling.json
python -m evaluation.run_scoring --anchor-role floor_frozen \
    --original-cache $CACHE/$DS --generated-cache $CACHE/anchors_floor_frozen/$DS \
    --segments-root $DATA/frames/$DS --gen-fps $GEN_FPS --weights $W --require-exact \
    --setting anchor__floor_frozen --output $RES/anchors/scores_${DS}_anchor_frozen.json
# floor_mismatch re-pairs an EXISTING cell (use the baseline cell); no videos needed
python -m evaluation.run_scoring --anchor-role floor_mismatch --mismatch-shift 1 \
    --original-cache $CACHE/$DS --generated-cache <baseline cell cache>/$DS \
    --segments-root $DATA/frames/$DS --gen-fps $GEN_FPS --weights $W \
    --setting anchor__floor_mismatch --output $RES/anchors/scores_${DS}_anchor_mismatch.json
```

**Step 4 — compile.**

```bash
python scripts/build_anchors.py --dataset $DS \
    --ceiling $RES/anchors/scores_${DS}_anchor_ceiling.json \
    --floor-frozen $RES/anchors/scores_${DS}_anchor_frozen.json \
    --floor-mismatch $RES/anchors/scores_${DS}_anchor_mismatch.json \
    --output $RES/anchors/anchors_${DS}.json
```

Floor = min over the floor roles per stem/metric; dataset medians are the
`global` fallback. The script refuses already-anchored inputs and mixed
weights. Compare the per-axis anchor means it prints against
[METRICS.md §8.4b](METRICS.md#84b-what-the-anchors-measured-cosmos3-2026-09-05):
a ceiling below a floor on an axis (G) means that axis is not measuring
what its name says, and anchoring will drop it.

**Schema bumps invalidate the anchors.** The anchor-role reports carry
the scorer schema like any other report, and `build_anchors.py` compiles
whatever definitions produced them — so after the 4.0 metric-integrity
pass steps 3–4 have to be repeated on the same caches (CPU only) before
step 5. Do not reuse an `anchors_<ds>.json` compiled from 3.0 reports:
the anchor file format is unchanged, so nothing would refuse it, but the
floors and ceilings would be in the old units.

**Step 5 — re-score every cell anchored.** Add
`--anchors $RES/anchors/anchors_${DS}.json` to the §1 command of every
cell (same `$W`, `--require-exact`) into `$RES/strict/`. Plugin cells get
a second report with `--future-window-skip-frames <first chunk − context>`
(Cosmos: 200 at 24 fps for the 241-frame call; Wan: 81 − context at
16 fps) into `$RES/strict_postchunk/`. Whole-window and post-chunk reports
have different compat keys and never share a table.

**Step 6 — rank.** §2d, with `--jnd-cap 0.05`, one table per dataset ×
axis family (conditioning / plugins / plugins post-chunk).

**Result layout** (`results/v4_<model>/`): `anchors/` (raw anchor-cell
reports + `anchors_<ds>.json`), `strict/` (anchored whole-window cells),
`strict_postchunk/` (anchored, past chunk 1), `unanchored/` (v4 weights,
no anchors — for diagnosing the anchoring itself), `anchored_capped/`
(Bradley–Terry tables, cap 0.05) and `*_compact.json` (per-cell axis means
and n). Only the BT tables, the compiled
anchors and the compact files are committed (the compiled anchors and the
uncapped BT tables under `anchored/`, the capped ones under
`anchored_capped/`); the per-video reports stay on local storage.

---

## 7. File map

| Path | Role |
|---|---|
| `evaluation/run_scoring.py` | CLI: score one setting (per-video + aggregate JSON). |
| `evaluation/run_setting_comparison.py` | CLI: paired stats between two settings' score files. |
| `evaluation/run_module_scores.py` | CLI: per-module matching scores + optional heavy-artifact pruning. |
| `evaluation/scoring/module_scores.py` | Metric→module regrouping and `prune_heavy_artifacts`. |
| `evaluation/run_distribution_metrics.py` | CLI: set-level Fréchet / density / coverage (CLIP or V-JEPA 2 space). |
| `evaluation/scoring/axis_[a-f]_*.py` | Metric axes A–F. |
| `evaluation/scoring/skill_sweeper.py` | Question-free enumeration + execution of the logical skills. |
| `evaluation/scoring/axes_ghi.py` | Axes G (core physics), H (RCC-8 logic), I (paired logical agreement). |
| `evaluation/scoring/axis_j_pixel.py` | Axis J — pixel/perceptual fidelity + boundary continuity (step 20). |
| `evaluation/scoring/axis_k_vjepa.py` | Axis K — V-JEPA 2 dynamics embedding distance (step 21). |
| `evaluation/scoring/axis_l_consistency.py` | Axis L — long-range self-consistency, original-normalised drift match. |
| `evaluation/scoring/axis_m_artefacts.py` | Axis M — temporal/spatial artefact diagnostics for agentic corroboration. |
| `evaluation/scoring/alignment.py` | PNR/fps frame alignment, DTW, post-PNR fact slicing. |
| `evaluation/scoring/aggregate.py` | Metric → axis → headline composition, coverage + strict-pair gating, provenance. |
| `configs/evaluation/scoring_weights.yaml` | v1 — all weights, thresholds and normalisation constants. |
| `configs/evaluation/scoring_weights_v2.yaml` | v2 — enables axes J and K in Fidelity. |
| `configs/evaluation/scoring_weights_v3_ablation.yaml` | v3 — variant-ranking profile: axis L on, future-sensitive rebalance, integrity gates on. |
| `configs/evaluation/scoring_weights_v4_anchored.yaml` | v4 — anchored profile: `anchoring` block (min_span, min_jnd, fallback), saturated/inherited metrics zeroed (§6). |
| `evaluation/scoring/anchors.py` | Anchor compilation, `apply_anchors` (per-metric floor/ceiling rescale, uninformative drop, per-axis JND), anchors content hash. |
| `scripts/build_anchor_videos.py` | Build the `ceiling` / `floor_frozen` anchor videos + sidecars (§6 step 1). |
| `scripts/build_anchors.py` | Compile `anchors_<ds>.json` from the three anchor-role reports (§6 step 4). |
| `scripts/run_pairwise_bt.py` | Per-segment pairwise judgments → per-axis Bradley–Terry ranks with cluster-bootstrap CIs (§2d). |
| `scripts/commands/anchored_scoring_commands.txt` | The exact v4 command ladder. |
| `setup/METRICS.md` (§9) | Scorer schema 4.0 migration notes: changed definitions, strict evidence completeness, and 3.0/4.0 compatibility rules. |
| `evaluation/tests/test_metric_integrity.py` | Counterexample tests behind schema 4.0 (late/hallucinated contacts, lost instances, missing vs empty, incomplete aggregation, window clipping, censoring, fps normalisation). |
| `results/v4_cosmos3/`, `results/v4_wan22/` | Committed v4 outputs: compiled anchors, BT tables, compact per-cell summaries. |
| `scripts/conform_generated_videos.py` | Stage/verify/swap generated videos to the originals' resolution (§0b2). |
| `scripts/rescale_generated_caches.py` | Rescale or quarantine caches after conforming (§0b2). |
| `scripts/run_ablation_paired_comparison.py` | Ablation tables rebuilt on the common intersection (§2c). |
| `scripts/run_weight_sensitivity.py` | Are the ablation rankings weight-robust? (§2c) |
| `scripts/compile_{oops,captaincook}_paper_subset.py` | Freeze one canonical segment allowlist per dataset (§2c). |
| `scripts/check_memalign_activity.py` | Verify MemAlign actually ran before attributing a delta to it (§2c). |
| `scripts/sync_closed_scores_to_box.py` | Push closed-model score reports to Box. |
| `setup/METRICS.md` | Metric definitions (this file's companion). |
| `setup/RESTAR_LADDER_METRICS.md` | The Re* ladder charts + segment-level @K metrics. |
