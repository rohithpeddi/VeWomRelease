# METRICS — Comparative Scoring of Generated vs Original Videos

This document defines the scoring mechanism implemented in
`evaluation/scoring/` and driven by `evaluation.run_scoring` /
`evaluation.run_setting_comparison`. For run instructions see
[RUN_METRICS.md](RUN_METRICS.md).

The mechanism compares a **generated post-PNR continuation** against the
**original video** using only the per-video tool caches produced by the
22-step perception pipeline (`evaluation.run_tools`) — no video decoding
and no new GPU passes (one optional exception: the CLIP text encoder for
Axis F).

It supports the two comparison settings:

- **(original, zero_shot)** — generation conditioned on visual context only.
- **(original, textual_anticipation)** — generation additionally conditioned
  on anticipated text (per-chunk prompts from
  `anticipation/textual/<dataset>/<segment>_anticipation.json`).

Scores come in four weight **profiles** that are on different scales and
must never share a table: v1 (built-in constants), v2 (axes J/K in the
headlines), v3 (ablation: axis L + integrity gates, §6.4) and **v4
anchored** (§8), which replaces the fixed squash constants with
per-segment measured floors and ceilings and reports per-axis pairwise
Bradley–Terry ranks instead of composite means. v4 is the profile behind
every Cosmos-3 and Wan2.2 number from 2026-09-05 on.

Orthogonal to the profile, every report carries a **scorer schema
version**. The code writes **4.0** (the metric-integrity pass,
[§9](#9-scorer-schema-40--the-metric-integrity-pass-2026-09-06)); every
earlier result under `results/v4_*` written under **3.0** must be
re-scored before it is cited next to a 4.0 number.

---

## 1. Design principles

### 1.1 Two headline scores, not one

The original video is only **one** plausible future after the PNR frame. A
generated continuation can be physically sensible and semantically correct
yet diverge pixel-wise from the original. Every video therefore gets two
separable headline numbers:

| Headline         | Question answered                                   | Axes |
|------------------|-----------------------------------------------------|------|
| **Fidelity**     | How closely does the generation match what actually happened? | B, C, D, E, H_paired, I (paired, reference = original) — plus J, K, L at weight 0 under v1 (§6) |
| **Plausibility** | Is the generation a coherent, physically lawful video at all?  | A, G, H_internal (reference-free) |
| **Composite**    | Weighted blend of the two (default 50/50).           | — |

A third headline, the **divergence horizon** (seconds after the PNR before
the generation drifts from the original), is reported separately because it
is the single most anticipation-relevant scalar.

Axis F (text-conditioning faithfulness) is a **diagnostic** outside both
headlines: it scores the anticipated text and its realisation, not the
video itself.

### 1.2 Temporal alignment

The original cache covers the **full segment** (pre-PNR + post-PNR) at the
segment fps. The generated mp4's timeline depends on the generation path,
so every generated video carries an **alignment sidecar**
(`{stem}.align.json`, written at generation time by
`scripts/generation_alignment.py`, mirrored into the cache dir as
`alignment.json`, backfillable via
`scripts/backfill_alignment_metadata.py`) that records its
`comparison_mode`:

- **`future_only`** (open-source Wan2.2-based models and plugins): the mp4
  is `[prepended pre-PNR context] + [generated future]`; `gen_start`
  context frames sit at its head. Paired metrics compare only the future:

  ```
  orig_frame(g) = pnr_frame_relative + round((g - gen_start) * orig_fps / gen_fps)
  ```

- **`full_video`** (closed generation models: RunningHub Wan2.7,
  PixVerse): the **entire generated video is compared against the entire
  original segment** — no context-offset bookkeeping:

  ```
  orig_frame(g) = round(g * orig_fps / gen_fps)
  ```

  The PNR position mapped into both timelines is still exposed
  (`spec.pnr_gen_frame`) so horizon and boundary metrics can split
  pre/post-PNR behaviour. Scores from the two modes are **not comparable**
  (full_video includes the copied input); `run_scoring` refuses
  mixed-mode runs and stamps the mode into every report's `alignment`
  block.

`pnr_frame_relative` and `fps` come from the segment's `metadata.json`
(written by `dataloader/preprocess/extract_pnr_frames.py`), passed to the
scorer via `--segments-root`; the sidecar overrides them field-by-field
when present. `--gen-fps` and `--comparison-mode` on `run_scoring` are
**fallbacks only** for caches without a sidecar. Pairs without a sidecar
score with `alignment.exact = false` (the context offset is unknown) —
`--require-exact` gates paper numbers on backfilled alignment. Scoring
also asserts (as a warning) that both caches used the same
`frame_interval` subsampling.

Where a per-frame comparison is too strict for events that may unfold at a
slightly different tempo, metrics offer a **relaxed variant** (DTW with a
Sakoe–Chiba band for motion profiles; exponential onset-error decay for
contact events; run-length-compressed trajectory edit distance for RCC-8
sequences). The strict-vs-relaxed gap is itself diagnostic: "right physics,
wrong tempo".

### 1.3 Object matching across videos

Tool caches key objects inconsistently (`cup`, `cup_0`, `cup#2`). All
paired metrics normalise keys to the **bare lowercase label** before
matching. Detection-level metrics are additionally **instance-aware**:
within each semantic class, detections at aligned frames are matched
one-to-one (Hungarian via scipy when installed, greedy fallback) — on bbox
IoU for `instance_iou`, on nearest normalised center for
`geometric_agreement` (so displaced-but-corresponding instances still
pair). Unmatched instances on each side are reported, and `count_mae`
tracks per-class count errors. Track/material/OBB metrics remain
label-level — a deliberate trade-off given detector instability across a
generation boundary.

### 1.4 Normalisation and aggregation

- Every metric produces a score in **[0, 1]** using **fixed, documented
  constants** (never per-dataset statistics), so scores are comparable
  across settings and models. Constants live in
  `configs/evaluation/scoring_weights.yaml` (`metric_params`).
  Under the v4 profile (§8.1) these constants only produce the *raw*
  score; the score that is aggregated is re-expressed per segment between
  a measured floor and ceiling.
- Axis score = weighted mean over the axis's **applicable** metrics.
  Since schema 4.0 the evidence must be complete by default: a metric that
  is missing, non-finite, or reports `evidence_coverage < 1` invalidates
  the axis (`gated_axes: "incomplete applicable metric evidence"`) rather
  than silently moving its weight onto the metrics that survived. A metric
  with `status: not_applicable` (no positive events on either side) leaves
  the denominator instead. `coverage.allow_partial: true` in the weights
  file restores the old renormalising behaviour for exploration; partial
  scores are not comparable benchmark numbers.
- Headline = weighted mean over the axis scores, under the same
  completeness rule; no composite unless both headlines survive.
- Skill-based axes report **coverage** (fraction of checks that were
  determinate) separately from the score — a degenerate video that cannot
  even be evaluated must not score like a clean one.

---

## 2. The axes

Axes **A–I** are the base set and are described here; **J** (pixel /
perceptual), **K** (V-JEPA 2 dynamics) and **L** (long-range
self-consistency) are later additions that stay at weight 0 under the
default weights — see [§6](#6-anticipation-metric-extensions-v2-and-v3).

### Axis A — Intrinsic quality (reference-free)

Source: `vbench.json` (17-dimension aggregate; falls back to the five
`vbench_*` sub-caches).

| Metric | Definition |
|---|---|
| `quality_absolute` | Mean VBench score of the generated video. |
| `quality_retention` | Mean over dimensions of `min(1, gen/orig)` — the original's own score is the ceiling (real footage rarely scores 1.0 on MUSIQ/aesthetics). |

Per-dimension gen/orig/delta detail is stored under `_per_dimension`.

### Axis B — Semantic fidelity (paired)

Sources: `clip_features/features.npy` (T×768 L2-normalised CLIP ViT-L/14
frame embeddings), `video_captioner.json`, `frame_captioner.json`.

| Metric | Definition |
|---|---|
| `clip_trajectory_similarity` | Mean cosine between CLIP embeddings at aligned frames, clipped to [0, 1]. |
| `divergence_horizon` | Fraction of the compared window before the cosine first stays below `clip_divergence_tau` (default 0.80) for `divergence_patience` (3) consecutive frames. `horizon_s` = the same point in seconds after the PNR. Never diverges within the window → 1.0 with `right_censored: true` (the horizon is only known to exceed the observed overlap). |
| `video_caption_agreement` | Content-token F1 between the two grounded video captions. Catches "right objects, wrong event". **Whole-clip summary**: when the compared window is a proper sub-window (every `future_only` pair) the value is kept as `whole_clip_score` and the metric is `status: missing` — it cannot be cropped after extraction (§9). |
| `frame_caption_agreement` | Mean token F1 between frame captions at aligned frames (sampled every `caption_stride` frames). |
| `action_keyword_overlap` | Jaccard overlap of `action_keywords`. Whole-clip summary — same `whole_clip_score` treatment as `video_caption_agreement`. |

### Axis C — Entity fidelity (paired, object-centric)

Sources: `object_detector.json`, `point_tracker.json`,
`material_classifier.json`, `boxer_3d_obbs.json`.

| Metric | Definition |
|---|---|
| `object_presence_f1` | F1 between the label sets of the original **post-PNR window** and the generated video. Reports `hallucination_rate` (= 1 − precision: generated-only labels) and `vanishing_rate` (= 1 − recall: original-only labels) plus the offending label lists — the core object-permanence failure modes. |
| `geometric_agreement` | Over matched instances: 0.5·exp(−mean_center_err/`center_error_norm`) + 0.5·exp(−mean&#124;log(area_gen/area_orig)&#124;). Center error is normalised by the image diagonal (cache geometry, else a bbox proxy). The earlier linear clamp 1 − err/norm zeroed ~95 % of clips and was replaced by the exponential. |
| `visibility_agreement` | Fraction of aligned (frame, point) cells where point-tracker visibility flags agree. |
| `material_agreement` | Per common object, fraction of matching material properties (rigidity, transparency, surface, friction, material_type; restitution within ±0.2). |
| `size_3d_agreement` | min/max ratio of fused 3D OBB volumes per common label — physical size preservation in metres. |

### Axis D — Dynamics fidelity (paired)

Sources: `point_tracker.json`, `optical_flow_estimator.json`,
`scene_flow_estimator.json`, `motion_estimator.json`,
`depth_estimator.json` (camera poses), `vitpose_poses.json`.

| Metric | Definition |
|---|---|
| `track_similarity` | Per-object point-track RMSE score (reused from `run_compare`), objects re-keyed by bare label. |
| `flow_consistency` | Per-object optical-flow magnitude-ratio + direction-cosine score (reused from `run_compare`). |
| `scene_flow_agreement` | 3D analogue: 0.5·direction-cosine of mean 3D scene-flow vectors + 0.5·per-second magnitude ratio. |
| `motion_profile_correlation` | Pearson correlation of per-object speed time-series (resampled to a common length), mapped to [0, 1]; a DTW-relaxed variant (`dtw_score`) tolerates tempo shifts. |
| `global_motion_ratio` | min/max ratio of global mean flow magnitude over the *aligned* frame pairs of the compared window, from the per-pair `global_flow_time_series` (schema 4.0; caches extracted before it lack the series and report `status: missing` until step 9 is re-run), converted to px/second using `frame_interval / fps` per side. |
| `camera_agreement` | Per aligned step, direction-cosine + magnitude-ratio of camera translation deltas from the DA3 camera-to-world poses — separates "camera drifted" from "objects moved wrong". |
| `pose_fidelity` | Persons matched greedily by bbox IoU at aligned frames; mean confident-keypoint distance normalised by person bbox diagonal, mapped to [0, 1]. |

Unit note: `motion_estimator` speeds are computed at each video's native fps
(falling back to 30 only if fps detection fails), so the two sides can carry
different units; `motion_profile_correlation` uses a scale-invariant Pearson
correlation, so the unit cancels there regardless.

### Axis E — Relational & event fidelity (paired)

Sources: `scene_graph_builder(.vlm).json`, `spatial_relation.json`,
`contact_detector.json`.

| Metric | Definition |
|---|---|
| `scene_graph_triple_f1` | Per aligned frame, F1 between the (source_label, relation, target_label) edge sets; averaged over frames where at least one side has edges. Both-empty frames carry no positive evidence: they are skipped and counted in `both_empty_fraction` (schema 4.0; they used to score 1.0). `evidence_coverage` = fraction of aligned pairs with a graph on both sides. |
| `scene_graph_vlm_f1` | Same on the VLM-enriched graph, when cached. |
| `rcc8_frame_agreement` | Per aligned frame, fraction of common object pairs with an identical RCC-8 code. |
| `contact_event_score` | `event_recall` × mean onset-timing score. Contact events (`contact_detector`) are restricted to the compared window on both sides and matched one-to-one, **chronologically within each object-label pair**, a match requiring onset difference ≤ `contact_onset_tolerance_s` (0.5 s; fix it per task before comparing methods). Matched events score exp(−&#124;Δt&#124;/`tau_event_s`); a contact later or earlier than the tolerance is unmatched (FP + FN). |

### Axis F — Text-conditioning faithfulness (diagnostic)

Source: anticipated per-chunk prompts + cached CLIP features / captions.
Computed only when `--anticipation-dir` is supplied (i.e. the
textual_anticipation setting; you may also pass it for zero_shot to measure
what conditioning *would* have bought).

| Metric | Definition |
|---|---|
| `prompt_adherence_gen` | Does the **generated** video realise the anticipated text? The generated frames are split into one contiguous chunk per prompt; each prompt is scored against its chunk. |
| `prompt_correctness_orig` | Were the anticipated prompts **right**? The same prompts scored against the **original post-PNR window** (same number of chunks). This decomposes every failure: low correctness = bad anticipation text; high correctness + low adherence = bad generation of correct text. |
| `conditioning_realisation` | `adherence_gen / correctness_orig`, capped at 1 — how much of the (correct part of the) anticipated future was realised. |

Backends: with `--use-clip-text` (local `clip-vit-l-14`), prompts are
embedded by the **same CLIP model** that produced the cached frame features,
so text↔frame cosines live in one joint space; raw cosines are rescaled by
`clip_text_sim_range` (default [0.10, 0.35]). Without it, a CPU-only
lexical fallback scores content-token recall of the prompt in the grounded
frame/video captions. The `method` field records which backend produced
each number — do not mix backends across settings you intend to compare.

**The text encoder does not need a GPU.** Axis F only embeds a handful of
short prompt strings — the frame features are already cached — so the CLIP
*text* tower is cheap on CPU. The device defaults to `cuda`; set
`AXIS_F_CLIP_DEVICE=cpu` to run it on CPU, which also sidesteps CUDA-context
init failures on memory-saturated shared nodes.

**A backend failure degrades, it does not crash.** The backend is loaded
once per process and memoized on a separate "attempted" flag, so a load that
fails *transiently* mid-run (driver hiccup, momentary OOM) falls back to
lexical for the remaining videos rather than taking the process down. Watch
for this in the results: a run whose `method` field is not constant across
videos has silently switched backends partway through, and those numbers are
**not** comparable with each other — rescore rather than reporting the mix.

### Axis G — Core-knowledge physics (reference-free)

The deterministic logical skills (`evaluation/skills/`) are run
**exhaustively and question-free** on the generated video by the skill
sweeper (`evaluation/scoring/skill_sweeper.py`), which enumerates every
applicable check directly from the caches:

- every tracked object → `spatiotemporal_continuity` (no teleportation),
  `size_constancy` (physical size invariant under depth change)
- every occluded track → `object_permanence` (reappearance consistency),
  `solidity_violation` (object, candidate screen pairs from bbox overlap)

Per skill: **confidence-weighted pass rate** over determinate verdicts
(`consistent` / `violated`), with `coverage` = determinate/total reported
separately. Skills grouped into logical systems:

| Metric (system) | Member skills |
|---|---|
| `permanence_occlusion` | object_permanence, solidity_violation |
| `continuity_conservation` | spatiotemporal_continuity, size_constancy |

Each violation is listed with its explanation for qualitative inspection.
This axis catches teleporting objects, things vanishing behind short
occluders and impossible size changes — failure modes VBench-style metrics
are blind to. It is scored on the generated video's **own** entities, so
hallucinated objects still get physics checks.

### Axis H — Relational logic, RCC-8 (internal + paired)

Sources: `spatial_relation.json` (RCC-8 vocabulary: DC, EC, PO, EQ, TPP,
NTPP, TPPi, NTPPi) + the RCC-8 skills.

**Internal (reference-free, feeds Plausibility):**

| Metric | Definition |
|---|---|
| `rcc8_composition_consistency` | Pass rate of `rcc8_consistency` checks on relation triples of the generated video (RCC-8 composition-table contradiction detection). |
| `cng_transition_legality` | Per object pair, the relation sequence is run-length compressed; every transition must be an edge of the RCC-8 **Conceptual Neighbourhood Graph** (DC–EC, EC–PO, PO–TPP/TPPi/EQ, TPP–NTPP/EQ, TPPi–NTPPi/EQ). A pair jumping DC→NTPP without passing EC/PO is a topological teleport. Score = legal transitions / total; illegal transitions are listed. |

**Paired (feeds Fidelity):**

| Metric | Definition |
|---|---|
| `rcc8_trajectory_similarity` | Per common pair, 1 − normalised Levenshtein distance between the run-length-compressed RCC-8 relation sequences of original (post-PNR) and generated — the trajectory-level upgrade of Axis E's per-frame agreement, tolerant to tempo differences. |

### Axis I — Paired logical agreement (fidelity)

The sweeper enumerates one check list from the **original post-PNR window**
(the reference defines what must be tested) and runs it against **both**
fact bundles; the original's outcome acts as ground truth.

| Metric | Definition |
|---|---|
| `verdict_agreement` | Agreement rate of physics verdicts over checks determinate in **both** videos (object_permanence, spatiotemporal_continuity, size_constancy, solidity_violation, rcc8_consistency). Disagreements are listed. |
| `depth_ordering_concordance` | Pairwise-order concordance of the two front-to-back depth orderings over common labels (Kendall-τ-style). |
| `topology_forecast_agreement` | Do the CNG-based next-relation forecasts (`topological_forecasting`) agree between the two videos, per pair? |
| `material_consistency` | The natively cross-video `material_consistency` skill (generated facts under plain keys, original under `_gt` keys), scored on all common objects, all properties. |

This is the most anticipation-relevant axis: it asks whether the generation
preserved the **logical structure** of what actually happened, independent
of pixels.

Original-side facts are sliced to the post-PNR window before checks run
(frame-keyed caches re-indexed; tracker trajectories and events clipped) —
skipped in `full_video` comparison mode, where the full bundles are
compared. Sequence caches without absolute frame keys (point_tracker,
optical_flow, motion) pass through this slicer unchanged, but the paired
axes align them at the metric layer: point tracks and visibility are
indexed by the aligned frame-pair rows, flow/scene-flow entries are
matched by physical post-PNR time (`align_flow_pairs`), and motion
profiles are clipped at the suffix boundary (`slice_motion_post_pnr`).

---

## 3. Skills → logical systems map

| Logical system | Skills | Used by axis |
|---|---|---|
| Object permanence & occlusion | object_permanence, solidity_violation, (invisible_displacement, shell_game, tunnel_effect)* | G, I |
| Spatiotemporal continuity & conservation | spatiotemporal_continuity, size_constancy | G, I |
| Qualitative spatial logic (RCC-8) | rcc8_consistency, rcc8_transitive_closure*, topological_forecasting, depth_ordering, viewpoint_disambiguation, allocentric_spatial* | H, I |
| Naïve physics: support & containment | support_relation*, container_affordance* | — |
| Attribute & agent logic | material_consistency, efficiency* | I |

\* Not auto-enumerable from caches alone (they need semantic parameters the
caches don't contain: scenario booleans, tunnel geometry, support
fractions, 3D dims, alternative-action costs) and therefore excluded from
the sweep. They remain available through the question-driven QA pipeline
(`run_evaluation`). `viewpoint_disambiguation` is enumerated but usually
lands on `indeterminate`/`insufficient` unless depth and contact evidence
line up; it contributes to coverage accounting only.

---

## 4. Comparison protocol: zero_shot vs textual_anticipation

Both settings are scored on the **same segments**, so
`run_setting_comparison` uses paired statistics on the common video set.

> **The "same segments" guarantee is enforced, not assumed.** Ablation cells
> were sharded with different shard counts, so "stop at N generated" leaves
> every cell with a *different* N and the rows stop being comparable.
> [`scripts/compile_captaincook_paper_subset.py`](../scripts/compile_captaincook_paper_subset.py)
> freezes **one canonical set** of `{video_id}_seg{N}` keys and writes it as the
> dataset allowlist (`captaincook_paper<N>_video_ids.txt`, and with
> `--set-default` overwrites `captaincook_video_ids.txt` after backing it up),
> so every cell (re)generates exactly that set. Selection restricts the pool to
> segments present in all `--require-in-cells`, then ranks by how many cells
> already have each segment — minimising the leftover regeneration needed to
> converge every cell onto the identical set.

**OOPS uses the stronger, pre-registered version.**
[`scripts/compile_oops_paper_subset.py`](../scripts/compile_oops_paper_subset.py)
defaults to drawing N segments **uniformly at random (seeded, deterministic)
from the full dataset allowlist, ignoring what has been generated**. Freeze it
*before* (re)generating; cells then generate exactly those segments, and any
segment a cell fails to produce is reported as a **generation failure — an
outcome, not silently replaced**. This is the only mode free of availability
selection bias, and it matters here: the oops ablation cells were generated to
very different depths (baseline and FULL cover ~1434 segments, the partial
plugin stacks only ~230), so per-cell mean tables otherwise compare different
segment populations outright.

Given a common video set, the comparison reports:

- per-setting means, mean paired delta (B − A), win rate,
- Wilcoxon signed-rank p-value (scipy) with an exact sign-test fallback,
- 95 % percentile-bootstrap CI of the mean delta,
- a **source-video cluster bootstrap** p-value and CI, and
- **Benjamini–Hochberg adjusted q-values** across all series of one comparison.

> **Prefer `cluster_p` / `q_value_bh` over the raw Wilcoxon p.** Segments cut
> from the same source video are correlated, not independent; the Wilcoxon
> treats them as independent and is therefore anti-conservative on both oops
> and captaincook, where one video yields several segments. The cluster
> bootstrap resamples **clusters** (source videos) with replacement so those
> segments move together. And because a single comparison tests many
> axes/metrics at once, the BH q-value is the one to quote.

**Reports must be compatible before they are compared.** `check_report_compat`
raises rather than tabling incomparable numbers when `scorer_schema_version`,
the weights **content hash** (`provenance.weights_sha256`), `comparison_mode`,
or `generation_protocol.samples_per_stem` differ. A differing `git_sha` is a
warning by default — cells are often scored across several commits of
unrelated code — and a hard error under `--strict-provenance`.

Read the result **per axis**, because the expected effect is asymmetric:
text conditioning should lift **B, E, I** (semantics, events, logical
fidelity) and the **divergence horizon**, while **A, D** may be flat and
**G** is expected to be unchanged — core-physics violations come from the
video model, not the prompt. If G *also* improves under text conditioning,
that is a finding worth its own analysis, not a scoring artefact.

Axis F decomposes any textual_anticipation shortfall into anticipation-text
quality (`prompt_correctness_orig`) vs generation faithfulness
(`conditioning_realisation`).

---

## 5. Interpretation caveats

- **Fidelity ≠ quality.** A low Fidelity with a high Plausibility means "a
  different but coherent future" — for OOD anticipation that distinction is
  the point, which is why the headlines are never averaged away by default.
- **Label-level matching.** Entity metrics cannot distinguish two instances
  of the same class; per-instance errors show up in geometric/pose metrics
  instead.
- **Detector noise is symmetric.** Both videos pass through the same
  perception stack, so tool noise largely cancels in paired metrics but
  inflates variance; rely on the paired statistics, not single-video deltas.
- **Coverage matters.** Skill-axis scores over tiny check counts
  (`num_checks`, `num_compared`) are noisy; the aggregate report keeps the
  counts next to every score for exactly this reason.
- **fps flags.** Flow/scene-flow magnitudes are converted to per-second
  using the sidecar `gen_fps` (fallback `--gen-fps`) and the metadata fps —
  a wrong fps skews `global_motion_ratio`, `scene_flow_agreement` and the
  divergence horizon seconds (not the frame-fraction score).
- **Resolution must match, and fixing it is a two-step job.** The
  `paper_ablation` generation left outputs at the model's native 832×480
  while the originals vary (oops mostly 1280×720, captaincook 640×360).
  Every pixel-space paired quantity — axes C, D, J and the pose/track/flow
  comparisons — is unreliable across that mismatch.
  [`scripts/conform_generated_videos.py`](../scripts/conform_generated_videos.py)
  stretch-resizes each generated video back to its segment's native `W×H`
  (the exact inverse of the stretch applied to the context frames at
  generation time) through a staged `stage → verify → swap → cleanup`
  workflow that never leaves a half-written `.mp4` where `run_tools` would
  find it. Because the video paths are unchanged, the cache keys
  (`{stem}_{md5(path)[:8]}`) still resolve — but the cache *contents* were
  computed at the old resolution, so
  [`scripts/rescale_generated_caches.py`](../scripts/rescale_generated_caches.py)
  must follow: it rescales what is an exact affine pixel mapping
  (detector/tracker boxes, centroids, mask areas and RLEs), **quarantines to
  `stale_832x480/` everything that is a function of the old pixels** (depth,
  3D OBBs, pose, tracks, flow, scene flow, the geometry-derived computed
  tools, CLIP, V-JEPA, pixel metrics, per-video VBench) for a phase-2 rerun,
  and keeps the resolution-agnostic VLM outputs with patched geometry
  metadata. Set `strict_pair_checks.geometry: require` (§6.4) so a missed
  conform fails the axes instead of quietly scoring them.
- **Contact floods invalidate, they no longer truncate.** A degenerate
  detector flood — objects packed inside the 5 px threshold at native
  resolution can emit >200 k events for one long clip — used to be capped
  to the earliest onsets and scored. Since schema 4.0 a flood on either
  side sets all four contact metrics to `status: missing` (reason
  `contact detector flood`), which gates axis E for that pair under the
  strict default. Matching itself is bucketed by object pair and
  chronological, so it stays bounded on normal inputs.

---

## 6. Anticipation metric extensions (v2 and v3)

All metrics below are computed and reported by default but carry **weight
0.0** under `scoring_weights.yaml` — headline numbers are unchanged until
you score with `configs/evaluation/scoring_weights_v2.yaml`, which enables
them (and folds axes J and K into Fidelity), or with
`configs/evaluation/scoring_weights_v3_ablation.yaml`, which additionally
enables **axis L**, rebalances toward future-sensitive metrics and turns on
the publication integrity gates (§6.4).

Three corrections landed in the base axes and change what existing numbers
mean:

- **The divergence horizon is masked to post-PNR.** Divergence is an
  *anticipation* horizon and only makes sense after the PNR. In
  `full_video` mode the aligned pairs start at `g = 0`, so without the mask
  the "horizon" could land inside the copied context — and come out
  negative.
- **A one-sided caption/keyword list now drops the metric instead of
  scoring 0.** A missing captioner output on either side says nothing about
  agreement; scoring it as a hard 0 penalised every variant equally for an
  infrastructure gap.
- **Degenerate scene-graph self-edges are excluded.** When two distinct
  instances collapse onto one label, the resulting `s == t` edge is an
  artifact, not a scorable relation.

### 6.1 New paired metrics per axis

| Axis | Metric | Definition |
|---|---|---|
| B | `clip_horizon_auc` | Horizon panel over the aligned CLIP cosine series: means at 0.5/1/2/4 s after the PNR + time-weighted AUC over the future window (`evaluation/scoring/horizons.py`). Reveals "right immediately, drifts later". |
| B | `divergence_horizon.threshold_sweep` | Horizon at tau ∈ {0.6, 0.7, 0.8, 0.9} (details only; headline stays at 0.8). |
| C | `instance_iou` | Per aligned frame, same-label instances Hungarian-matched by IoU; score = Σ matched IoU / (matched + 0.5·unmatched_orig + 0.5·unmatched_gen), so lost and hallucinated instances count against localisation (schema 4.0). `matched_mean_iou` keeps the matched-only value. Frames absent from a detector cache are *unknown*, not empty, and lower `evidence_coverage`; an explicitly empty detection list is an observed empty frame. |
| C | `count_mae` | Per-class object-count MAE over aligned frames, scored `exp(-mae)`. |
| D | `ade_2d` / `fde_2d` | Normalised average / final displacement error of per-object centroid trajectories (shape-relative: anchored at each object's first compared position), scored `exp(-err/ade_scale)`. |
| D | `flow_angular_error` / `flow_magnitude_ratio` | The direction and magnitude components of flow agreement, separated (both matched by physical time, not raw `pair_idx`). |
| D | `scene_flow_epe` / `scene_flow_angular` | Per-aligned-step 3D scene-flow endpoint error (per-second units, relative) and angular error — step-wise, so back-and-forth motion no longer cancels. |
| D | `speed_mae` / `accel_mae` / `jerk_ratio` / `path_length_ratio` | Scale-normalised speed/acceleration MAE, mean-|jerk| ratio and path-per-second ratio over the compared window. |
| D | `camera_rotation_geodesic` | Geodesic distance between per-step relative camera rotations (camera_agreement is translation-only). |
| D | `pose_pck` / `pose_oks` | PCK@0.1 (person-diag-normalised) and COCO-sigma OKS for matched persons. |
| E | `contact_precision` / `contact_f1` / `contact_duration_iou` | Complement `contact_event_score`: precision over generated events, event-level F1, and Σ matched interval IoU / (TP + 0.5·FP + 0.5·FN) with `matched_mean_iou` as the conditional localisation quality. A valid empty original with generated contacts scores 0 (`status: ok`); both sides empty is `not_applicable`; a missing or failed contact cache is `missing` (unknown, never zero); a detector flood on either side invalidates all four contact metrics instead of truncating the event population. |
| E | `event_order_score` | Per object pair, run-length-compressed RCC-8 relation sequences compared by LCS similarity — same transitions in the same order score high even at a different tempo. |
| E | `scene_graph_triple_f1.graph_coverage` / `both_empty_fraction` | Diagnostics: an F1 over few covered frames or mostly both-empty frames (which score 1.0) is weak evidence. |

### 6.2 Axis J — pixel/perceptual fidelity + boundary continuity

Consumes the optional `pixel_metrics.json` cache from pipeline **step 20
(phase 5)**, which decodes temporally aligned frames of both videos
(see RUN_METRICS.md for the invocation). All-None when the cache is
absent.

| Metric | Definition |
|---|---|
| `lpips_future` | 1 − mean LPIPS (AlexNet) over aligned future frames. In full_video mode the context/future split is reported so closed-model scores expose how much agreement is the copied input. |
| `ssim_future` | Mean SSIM over aligned future frames. |
| `tlp_ratio` | Agreement of perceptual frame-to-frame change (temporal LPIPS of generated vs true future). |
| `boundary_lpips` | `exp(−|LPIPS(C₋₁, Ŷ₀) − LPIPS(C₋₁, Y₀)| / tau)` — does the generated future start with the same perceptual step as the real one (seam detection)? |
| `boundary_change` | Same with a mean-pixel-change proxy (available without the `lpips` package). |

Pixel metrics stay diagnostics under v1 weights and enter Fidelity at 0.10
under v2: the original is only one plausible future, so pixel agreement
must never dominate the headline.

### 6.2b Axis K — V-JEPA 2 embedding distance

Consumes the `vjepa2_extractor` caches from pipeline **step 21 (phase
6)**: per-video matrices of windowed V-JEPA 2 clip embeddings (sliding
windows over the sampled frames, mean-pooled patch tokens,
L2-normalised). Where axis B's CLIP metrics compare per-frame
*appearance*, these compare temporal *dynamics* — the representation
behind the JEDi metric. Step 21 must run on **both** the originals and
the generated set; axis K is all-None otherwise.

| Metric | Definition |
|---|---|
| `vjepa2_similarity` | Mean cosine between temporally matched original/generated windows within the compared range (windows matched by seconds-after-PNR, tolerance = half the window stride). Full-video mode matches everything; a future-only mean is reported in details. |
| `vjepa2_global_distance` | Cosine between the mean-pooled **future** window embeddings of the two videos — one number for "did the future evolve in the same dynamical direction" (future-restricted in both modes so copied context can't inflate it). |
| `vjepa2_horizon_auc` | Horizon panel (0.5/1/2/4 s + time-weighted AUC) over the matched-window cosine series. |

Window geometry lives in `configs/all_models/perception.yaml`
(`vjepa2:` block — `window_size`/`window_stride` in sampled frames,
`frames_per_clip` fed to the encoder). Weight 0.0 under v1; v2 folds
axis K into Fidelity at 0.08.

### 6.2c Axis L — long-range self-consistency (paired-normalised)

`evaluation/scoring/axis_l_consistency.py`. This is the axis that sees
what the **inference-time plugins** (TeDiO, BachVid, MemAlign) actually
change: whether the generated video stays self-consistent over time — no
identity drift of revisited content across chunk boundaries, no
frame-to-frame flicker.

Its construction is what makes it different from every other axis here.
Each metric is a **match between a self-similarity statistic of the
generated future and the same statistic of the real future**: the
original is the *normaliser*, not the target. Drift more than reality
(identity wandering, chunk-boundary snaps) and you are penalised; drift
*less* than reality (a static or frozen output) and you are penalised
symmetrically. Unlike SSIM/LPIPS or the permanence sweeps, **this axis
cannot be gamed by not moving.**

| Metric | Definition |
|---|---|
| `clip_longrange_drift_match` | For each lag in `longrange_lags_s` (default 1/2/4 s): mean CLIP cosine between frames `t` and `t + lag` inside the compared window on each side, giving `drift = 1 − mean_cos`. Per-lag score `exp(−\|drift_gen − drift_orig\| / longrange_drift_scale)`, averaged over lags with enough samples. |
| `clip_adjacent_jump_match` | The **5th percentile** of the short-lag CLIP cosine series — the "worst local jump", where chunk-boundary snaps and flicker live — matched between sides with the same exponential mapping (`adjacent_jump_scale`). The lag is the *coarser* side's frame step in seconds, so a 30 fps original and a 16 fps generation are compared over the same duration (a chunk snap is instantaneous; it survives any lag ≥ 1 frame). |
| `vjepa2_longrange_drift_match` | The same drift-match construction on the windowed V-JEPA 2 embeddings (dynamics persistence rather than appearance). Lags are 1× and 2× the coarser side's window stride **in seconds**, converted to each side's own window count. |

**Every lagged statistic is computed at near-equal wall-clock horizons on
both sides.** Comparing "one row" or "one window" per side would compare
different durations whenever fps, `frame_interval` or window stride
differ between the original and the generation — so a lag whose realised
per-side durations diverge by more than **25 %** is skipped and reported
with its two realised lengths, rather than silently scored. A lag also
needs at least 4 `(t, t+lag)` sample pairs per side to count.

All metrics return `None` when the feature caches are missing or either
side has too few samples in the compared window. `vjepa2_longrange_drift_match`
additionally needs the step-21 caches on both sides (§6.2b).

Axis L carries weight **0.0** under v1 and v2; it is enabled by
`scoring_weights_v3_ablation.yaml` (§6.4).

### 6.3 Distribution metrics

`run_scoring` uses exactly **one generated video per segment stem**.
For open-source shared-cache layouts, pass `--iteration N` to select the
single `_gen_<N>` cache to score. If multiple generated caches exist for
one stem and no unique iteration is selected, scoring stops instead of
silently choosing one.

- `run_distribution_metrics` compares the **sets** of true vs generated
  futures per (setting, model, dataset): Fréchet distance in the repo's
  CLIP embedding space (`frechet_clip`, with a bootstrap 95% CI) plus
  k-NN `density`/`coverage`; optional `--fvd` adds an r3d_18 FVD analogue
  (torch, GPU host).

**Deferred:** future-only VBench proxy variants (`vbench_future` /
`vbench_seam`) — the future-window quality signal is currently covered by
axis J; extending steps 15–19 to slice-aware scoring is tracked as a
follow-up.

### 6.4 Publication mode — the v3 ablation profile

`configs/evaluation/scoring_weights_v3_ablation.yaml` exists for one job
the v1/v2 composites cannot do: **rank generation *variants* of the same
base model continuing the same conditioning frames**. Under v1/v2 the
weight sits on metrics that are either saturated (CLIP / V-JEPA cosine,
the RCC-8 composition ceiling), inherited from the shared conditioning
past (presence, material, size), duplicated (horizon AUCs correlate
r ≈ 0.92–0.93 with their own series means), or biased toward static
output (SSIM/LPIPS, the permanence sweeps) — so the composite barely
moves when a plugin does.

v3 moves the weight onto metrics that require getting the **future**
right (ADE/FDE, contact recall × timing, instance IoU, LPIPS-future),
zeroes the horizon-AUC duplicates, and enables **axis L**.

> **Composites under v1 / v2 / v3 are on different scales. Never mix rows
> scored with different weight files in one table** — `run_setting_comparison`
> enforces this by refusing reports whose weights content-hash differs
> (§4).

v3 also turns on two **integrity gates** that are off in the built-in
weights. Both are opt-in precisely because they *remove* numbers:

**`strict_pair_checks`** — a failed pair check invalidates the affected
axes instead of merely warning:

| Check | Gates | Meaning |
|---|---|---|
| `geometry` | axes **C, D, J** | the two sides' resolutions differ, so every pixel-space paired quantity is unreliable (fix with the conform/rescale workflow, §5) |
| `frame_interval` | axes **C, D** | the two caches were subsampled differently, so frame-index pairing is wrong |

Each accepts `false`/absent (warn only), `true` (gate on a **known**
mismatch), or **`require`** (fail closed — gate unless the check is
explicitly true, because missing metadata means a mismatch cannot be
ruled out, which is not good enough for publication numbers).

**`coverage`** — an axis or headline computed from too little of its
intended weight is **dropped** rather than silently renormalised onto
whatever metrics survived:

| Key | Effect |
|---|---|
| `min_axis` (v3: 0.5) | drop an axis score built from < 50 % of its metric weight |
| `min_headline` (v3: 0.6) | drop a headline built from < 60 % of its axis weight |
| `require_both_headlines` (v3: true) | no composite unless both headlines survive — otherwise the composite silently equals the surviving (usually higher) headline for exactly the pairs with the least evidence |
| `allow_partial` (default **false** since schema 4.0) | `false`: an axis or headline with any applicable metric missing is gated (`incomplete applicable metric evidence`), `min_axis`/`min_headline` only matter for reporting. `true`: the pre-4.0 renormalisation — exploratory only, never for a comparison table. |

Coverage is reported either way, gates or no gates: `axis_coverage` and
`headline_coverage` per video, `mean_axis_coverage` (+ `_n`) in the
aggregate, and `gated_axes` / `gated_headlines` naming what was dropped
and why. Read those before reading any score.

**Provenance.** Every score report carries `scorer_schema_version`,
`provenance` (`scored_at_utc`, `git_sha`, **`git_dirty`**, `weights_sha256`)
and `generation_protocol` (`samples_per_stem`). These are what make a table
auditable — and what the comparison driver checks (§4).

> **`git_dirty: true` means the numbers cannot be tied to a commit.** The
> scoring code had uncommitted changes when the report was written, so the
> run is not reproducible from `git_sha` alone. Treat those numbers as
> provisional and rescore from a clean tree before publishing.

---

## 7. Other views on the same numbers

`run_scoring` is the axis/headline view. Four sibling entry points answer
different questions from the same data — none introduces a new metric.

### 7.1 Per-module scores (`evaluation.run_module_scores`)

[`evaluation/scoring/module_scores.py`](../evaluation/scoring/module_scores.py)
regroups the paired metrics from axes A–E by the **perception module** that
produced the underlying data, so each tool yields one compact matching score in
`[0, 1]`:

| Module | Built from |
|---|---|
| `optical_flow` | flow consistency + global motion ratio (MEMFOF) |
| `scene_flow` | 3D scene-flow agreement (ZeroMSF) |
| `point_tracks` | track similarity + visibility agreement (CoTracker) |
| `motion` · `camera` · `pose` | motion-profile correlation · camera trajectory agreement (DA3 poses) · pose fidelity (VitPose) |
| `objects` · `materials` · `size_3d` | presence F1 + geometric agreement (SAM3) · material property agreement · fused OBB volume agreement (BoxerNet) |
| `scene_graph` · `spatial_relations` · `contact_events` | triple F1 · RCC-8 per-frame agreement · contact recall + onset timing |
| `clip_semantic` · `captions` · `vbench` | CLIP trajectory + divergence horizon · caption/keyword agreement · per-dimension quality retention |

The point is **storage**: once these scores exist for a pair, the heavy raw tool
outputs can be pruned with `prune_heavy_artifacts`. Two cautions before pruning
— `depth_maps/*.npy` are consumed by steps 4 and 13, so prune only after the
tool pipeline has finished; and `clip_features/` plus the full caches are
consumed by `run_scoring` (axes A–I), so prune only when you will not re-run
axis scoring. Originals in particular are reused against *every* generation
setting and iteration.

### 7.2 Coverage (`evaluation.run_coverage`)

Report-only, dependency-light (no torch), and it never runs anything itself.
It reads the generation manifests under `output_dir`, maps every generated video
→ `(model, dataset)`, locates its cache directory, and reports which pipeline
steps have been computed — plus the exact `run_tools` commands to fill each gap
(optionally as a JSON report). Run it before trusting a comparison table: an
axis silently degrades when a cache is missing (§1.4), and coverage is how you
tell "the model did badly" apart from "the metric never ran".

### 7.3 Paired ablation tables (`scripts/run_ablation_paired_comparison.py`)

The honest version of the ablation table. Each cell's
`aggregate.mean_headlines` is a plain mean over whatever segments that cell
happened to generate — **n ranges from ~18 to ~1436 across cells** — so
reading them side by side compares different segment populations, not
different methods. This driver rebuilds both ablation tables on the **common
segment intersection** with the per-segment paired statistics of §4
(`run_setting_comparison.compare`):

| Table | Held fixed | Compared |
|---|---|---|
| **Variant** | conditioning = `anticipation_text` | every plugin stack vs `baseline`, on the stems all variant cells share |
| **Conditioning** | variant = `tedio+bachvid+memalign` (FULL) | every conditioning vs `baseline` (the plugins-only control with no prediction text, so each delta isolates what that family's anticipation text buys), on the stems all conditioning cells share |
| **Add-on pairs** | — | cells differing by exactly one trailing `+plugin` (e.g. FULL vs FULL+ug_future), each on its own two-way intersection |

### 7.4 Weight sensitivity (`scripts/run_weight_sensitivity.py`)

The v3 metric/axis weights are heuristic, so before reading anything into a
composite *ordering* of cells, check whether the ordering is a property of
the data or of the weights. This script re-aggregates the **stored
per-metric scores** in each cell's scores JSON under N randomly perturbed
weight configurations (multiplicative jitter on every nonzero metric, axis
and composite weight, renormalised) and reports, per cell pair, the fraction
of perturbations that preserve the base-weights ordering.

No caches and no GPU — only the aggregation is redone. Per-video gated axes
(§6.4) recorded in the reports are respected: a gated axis stays excluded
under every perturbation.

> Pairwise stability near **1.0** means the ordering is weight-robust; near
> **0.5** it is an artifact of the specific weight choice and **must not be
> claimed**. This complements — it does not replace — external validation on
> held-out pairs.

## 8. Anchored scoring and pairwise judgments (v4)

The 2026-09-03 review of the Cosmos-3 and Wan2.2 ablation tables found
that the per-axis measurements are sound but the way they become one
number is not: every raw distance is squashed by a hand-picked constant
(`exp(−d/τ)`, `(cos+1)/2`, min/max ratio) that is tied to nothing
observable, and three levels of weighted averaging over ~50 bounded
metrics compress every cell toward the same composite (range 0.015–0.028
across ten Cosmos-3 cells while single metrics move by 0.10–0.15). The
v4 profile (`configs/evaluation/scoring_weights_v4_anchored.yaml`)
replaces both.

### 8.1 Anchors (`evaluation/scoring/anchors.py`)

Per segment and metric, two references are measured with the SAME
perception pipeline as the cells:

| Role | Video | Meaning |
|---|---|---|
| `ceiling` | the original's own future, re-encoded at the generation fps / resolution | best any continuation could do; its shortfall from 1.0 is the pipeline noise on that segment |
| `floor_frozen` | last context frame held for the whole future | what "generate nothing" earns |
| `floor_mismatch` | another segment's generation (cross-source-video) | what unrelated content earns |

`scripts/build_anchor_videos.py` writes the first two as `future_only`
cells with `.align.json` sidecars; `evaluation.run_tools` caches them
like any generation; `run_scoring --anchor-role <role>` scores them raw
(`floor_mismatch` needs no video — it re-pairs existing generated caches
with `mismatch_pairs`, advancing past same-source siblings);
`scripts/build_anchors.py` compiles `anchors_<dataset>.json`
(floor = min over floor roles per stem/metric, plus dataset-level medians
as a fallback).

`run_scoring --anchors anchors.json` then rewrites every metric before
aggregation:

    s' = clip((s − floor) / (ceiling − floor), 0, 1)

keeping `raw_score`, `anchor_floor`, `anchor_ceiling` and `anchor_source`
(`stem` / `global` / `missing`) per metric. A metric whose span on a
segment is below `anchoring.min_span` is dropped as uninformative there
(coverage accounting applies). The per-axis **JND** — the ceiling's
shortfall in anchored units, weighted like the axis — is written under
`anchoring.axis_jnd` / `anchoring.headline_jnd`; it is the tie threshold
for §8.3. The anchors content hash enters the comparison compat key, so
anchored and unanchored reports refuse to be compared.

### 8.2 Compared-window skip (`--future-window-skip-frames / -s`)

Inference-time plugins that act only across generation-chunk boundaries
(TeDiO, BachVid, MemAlign) produce videos identical to the baseline for
the whole first chunk; averaging over that chunk dilutes whatever they
change. The skip excludes the first N generated frames after the PNR
position from the compared window on BOTH sides (`AlignmentSpec.
window_start_gen` / `orig_compare_start`, honoured by every axis and by
the G/H/I fact slicing); the PNR stays the time origin for horizons.
Pairs with no frames left are skipped (`skipped_short_window`). The
window is recorded in the report and in the compat key.

### 8.3 Pairwise Bradley–Terry (`scripts/run_pairwise_bt.py`)

Instead of cell means: for every common segment, every pair of cells and
every axis, a win / loss / tie (tie when |Δ| ≤ the segment's JND, floored
by `--jnd` and capped by `--jnd-cap`).

> **Always pass `--jnd-cap` on anchored reports (0.05 works).** The
> anchoring JND is the ceiling cell's shortfall from 1.0 in anchored
> units, which is an UPPER BOUND on comparison noise: most of that
> shortfall is each metric's systematic offset on identical content
> (scene-graph F1 never reaches 1.0 because of label matching; ADE never
> reaches 0 because of re-encode jitter). A systematic offset is shared by
> both cells and cancels in the paired difference. Measured on cosmos3 the
> raw values reach 0.96 (axis D), 0.61 (E) and 0.43 (L) on a 0-1 scale, so
> uncapped every comparison is a tie and the ranking is noise. Each series
> reports the threshold actually applied as `jnd_used_median`. A Bradley–Terry model per series gives one strength per
cell with a source-video cluster-bootstrap CI and the implied
head-to-head win probabilities. The table of ranks per axis is the
aspect-conditioned view: different axes are expected to rank cells
differently.

### 8.4b What the anchors measured (cosmos3, 2026-09-05)

Mean anchor scores per axis, and the span each axis actually has to work
with (ceiling minus the lower floor):

| Axis | oops ceiling / frozen / mismatch | span | captaincook span |
|---|---|---|---|
| B semantic | 0.976 / 0.905 / 0.343 | 0.633 | 0.393 |
| E relational | 0.631 / 0.616 / 0.023 | 0.608 | 0.456 |
| C entity | 0.830 / 0.807 / 0.291 | 0.539 | 0.419 |
| L long-range | 0.793 / 0.314 / 0.577 | 0.479 | 0.284 |
| J pixel | 0.973 / 0.534 / 0.637 | 0.439 | 0.471 |
| D dynamics | 0.723 / 0.503 / 0.433 | 0.290 | 0.246 |
| K V-JEPA | 0.953 / 0.839 / 0.712 | 0.241 | 0.185 |
| H_paired | 0.542 / 0.493 / 0.305 | 0.237 | 0.238 |
| I verdicts | 0.847 / 0.797 / 0.828 | 0.051 | 0.054 |
| H_internal | 0.344 / 0.295 / 0.327 | 0.049 | 0.072 |
| A quality | 0.745 / 0.744 / 0.747 | 0.002 | 0.017 |
| G permanence | 0.634 / **0.700** / 0.648 | **negative** | **negative** |

Two results decide what the axes are worth, and both replicate across the
two datasets independently:

* **Axis G is inverted.** A frozen last-context frame scores HIGHER than
  the real future (0.700 vs 0.634 on oops). Permanence and continuity
  checks pass trivially when nothing moves — the static-output bias the
  scoring review predicted. Its span is negative, so anchoring drops it.
* **Axis A carries no information.** Ceiling and both floors sit within
  0.002 (oops) / 0.017 (captaincook) of each other, below `min_span`, so
  it is dropped as well.

Consequence: the plausibility headline (A 0.40 + G 0.40 + H_internal 0.20)
loses most of its weight under anchoring and is gated on many pairs,
taking the composite with it (~83/119 composites survive on captaincook).
This is the honest publication-mode outcome and the reason the per-axis
Bradley-Terry table, not the composite, is the headline instrument.

Note also how much of the old raw scale was floor rather than signal: CLIP
trajectory similarity and V-JEPA cosine read 0.85-0.93 in the v3 tables,
but their ceilings are 0.976 and 0.953 — anchoring stretches the same
measurements across their real range.

### 8.5 Order of work (status 2026-09-06)

| # | Step | Cosmos-3 | Wan2.2 |
|---|---|---|---|
| 0 | **Schema 4.0 re-score** (§9): re-extract step 9 for `global_flow_time_series`, rebuild the three anchor-role reports and `anchors_<ds>.json`, re-score every cell, re-run the pairwise tables — after the profile has been reconciled with the strict completeness rule | pending; every number in §8.4b/§8.6 is schema 3.0 | pending (same) |
| 1 | `build_anchor_videos.py` per dataset (CPU) → `run_tools` on the two anchor dirs (GPU, same flags as the cells) → three `run_scoring --anchor-role` runs (CPU) → `build_anchors.py` | done, both datasets (`results/v4_cosmos3/anchored/anchors_<ds>.json`) | in progress (oops first, captaincook after); `results/v4_wan22/` holds v4-unanchored reports only |
| 2 | Re-score every cell with `--weights ..._v4_anchored.yaml --anchors`; plugin cells additionally with `--future-window-skip-frames <first chunk>` in a separate table | done (`strict/`, `strict_postchunk/`) | pending anchors |
| 3 | `run_pairwise_bt.py --jnd-cap 0.05` per dataset and axis family | done (`anchored_capped/`) | unanchored only (`bt_*.json`) |

See `scripts/commands/anchored_scoring_commands.txt` and
[RUN_METRICS.md §6](RUN_METRICS.md#6-anchored-scoring-ladder-v4) for the
exact commands.

### 8.6 What the anchored ranks say about the current cells (2026-09-06)

> Scorer schema **3.0** throughout this section. The 4.0 definitions (§9)
> change the contact metrics, `instance_iou`, the window clipping and the
> completeness rule, so these strengths will move — most on axes C and E.

Bradley–Terry strengths on the anchored Cosmos-3 reports, tie threshold
capped at 0.05, source-video cluster-bootstrap 95 % CIs in brackets where
they matter. Strengths are log-odds: 0.1 apart ≈ 52/48 head-to-head.

**Conditioning axis** (six text families, `baseline` plugin stack):

| Series | oops (1394 stems) | captaincook (116 stems) |
|---|---|---|
| Fidelity | event 0.12 [0.05, 0.18] · interaction 0.10 · sg 0.08 · detection 0.02 · **anticipation −0.02 [−0.09, 0.05]** · baseline −0.30 | detection 0.16 · event 0.15 · interaction 0.06 · sg 0.05 · **anticipation 0.02 [−0.13, 0.16]** · baseline −0.44 |
| B semantic | interaction 0.12 · event 0.09 · anticipation 0.05 [0.02, 0.09] · sg 0.04 · detection 0.03 · baseline −0.34 | interaction 0.27 · event 0.23 · detection 0.21 · anticipation −0.02 · sg −0.07 · baseline −0.63 |
| H_internal | sg 0.07 · baseline 0.04 · detection 0.01 · anticipation −0.03 · interaction −0.03 · event −0.07 (every CI crosses 0) | **anticipation 0.32 [0.16, 0.50]** · sg 0.14 · baseline 0.09 · detection −0.03 · event −0.21 · interaction −0.31 |
| L long-range | sg 0.20 · interaction 0.15 · anticipation 0.08 · event 0.05 · detection 0.01 · baseline −0.49 | **anticipation 0.25 [0.06, 0.40]** · sg 0.24 · baseline 0.11 · detection −0.09 · event −0.11 · interaction −0.41 |

* The one robust conditioning result is that **baseline (no anticipated
  text) is last on almost every fidelity-type axis on both datasets**, with
  CIs clear of every other family. Anticipated text helps; *which* text
  family is a coin flip on fidelity — the four informative families sit
  within ±0.15 of each other with overlapping CIs.
* Where the anticipation family does stand out (captaincook H_internal and
  L) it is on the *internal-consistency* axes, not on fidelity to the real
  future. That is the aspect-conditioned view §8.3 promised: families rank
  differently per axis, and a single composite hides it (composite ties
  40 %).
* The compared window is short: on oops the cells continue for a median of
  about 12 aligned frames past the PNR, so most future-sensitive metrics
  are computed on well under a second of video. Longer continuations, not
  more weight tuning, are what would separate the families.

**Plugin axis** (conditioning fixed at `anticipation_text`; captaincook 90
stems whole-window / 66 stems past the first chunk):

| Series | captaincook, whole window | captaincook, past chunk 1 |
|---|---|---|
| Fidelity | bachvid 0.05 · baseline 0.03 · memalign_diagnose 0.03 · all −0.05 · tedio −0.06 (tie 79 %) | tedio 0.05 · baseline 0.02 · memalign_diagnose 0.02 · bachvid −0.02 · all −0.07 (tie 70 %) |
| B semantic | baseline 0.16 [0.03, 0.31] · bachvid 0.12 · all −0.19 · **tedio −0.25 [−0.48, −0.06]** | baseline 0.16 · bachvid 0.06 · all −0.09 · tedio −0.29 [−0.54, −0.04] |
| C entity | **bachvid 0.19 [0.01, 0.35]** · tedio 0.15 · baseline −0.08 · all −0.13 | **bachvid 0.22 [0.05, 0.41]** · tedio 0.01 · all −0.06 · baseline −0.08 |
| E relational | **tedio 0.39 [0.17, 0.63]** · all 0.05 · baseline −0.12 · bachvid −0.32 [−0.53, −0.07] | **tedio 0.32 [0.05, 0.61]** · all 0.05 · baseline −0.06 · bachvid −0.27 |
| H_internal | **all 0.37 [0.09, 0.67]** · tedio 0.21 · baseline −0.16 · bachvid −0.27 [−0.55, −0.03] | **all 0.37 [0.10, 0.62]** · tedio 0.20 · baseline −0.19 · bachvid −0.20 |

* On oops (1436 stems) every plugin series ties at 91–100 %: 94 % of oops
  segments fit in one generation call, so cross-chunk plugins never act
  there. The oops plugin table is "no opportunity", not "no effect".
* On captaincook the working plugins are **trade-offs, not improvements**:
  TeDiO buys relational/contact fidelity (E) and internal RCC-8
  consistency at the cost of semantic fidelity (B); BachVid buys entity
  persistence (C) at the cost of E and H_internal; their union (`all`)
  inherits the H_internal gain and the B loss. No stack beats `baseline`
  on Fidelity, and the composite ties at 60–66 %.
* The post-chunk window (§8.2) does not change the picture. It removes the
  first chunk's dilution, but captaincook clips are long enough that the
  plugin effects were already visible on the whole window.

### 8.7 No scored plugin cell contains a working MemAlign

Before reading any "FULL stack" row as evidence about MemAlign:

| Model / cell | What actually ran | Evidence |
|---|---|---|
| Cosmos-3 `all` | `tedio + bachvid` only: `scripts/run_plugin_ablation.py` sets `COSMOS_DEFAULT_PLUGINS = ["tedio", "bachvid"]`, so MemAlign is not in the Cosmos "all" stack | code; the report row is labelled `tedio+bachvid (cosmos "all")` for this reason |
| Cosmos-3 `memalign_diagnose` | capture-only mode — the plugin records retrieval statistics and never edits latents; outputs are byte-identical to `baseline` | md5 on the first 40 captaincook stems: 40/40 identical to baseline (`all`/`tedio` differ on 38, `bachvid` on 40) |
| Wan2.2 captaincook `tedio+bachvid+memalign` | MemAlign self-disabled on nearly every chunk (98 % VRAM at the probe step, OOM guard); the cell is effectively `tedio+bachvid` | generation logs; `scripts/check_memalign_activity.py` |
| Wan2.2 oops `…+memalign` | 94 % of oops segments are single-chunk, so the memory bank is filled and never queried | segment lengths vs the 81-frame call |

The ablation tables therefore contain **no** measurement of MemAlign in
guide mode. The two ways to obtain one are (a) a pairwise table restricted
to the multi-chunk subset of Wan oops (~85 stems, the only cells where
guide mode both ran and had a chunk boundary to act on) or (b) a new
Cosmos-3 generation cell with `memalign.mode: guide`, which is a GPU
campaign. Until one exists, claims about MemAlign must stop at "not
evaluated".

---

## 9. Scorer schema 4.0 — the metric-integrity pass (2026-09-06)

The definitions above were tightened in one pass, tracked by
`SCORE_SCHEMA_VERSION = "4.0"` in `evaluation/run_scoring.py`. Comparison
tools refuse to mix 3.0 and 4.0 reports (`run_setting_comparison` raises
`ValueError`, `run_ablation_paired_comparison` exits 1, and `run_pairwise_bt`
skips mismatched files with a warning). What changed, and where it lands:

| Change | Where | Effect on numbers |
|---|---|---|
| **Complete evidence by default.** Missing / non-finite / `evidence_coverage < 1` metrics invalidate their axis; `not_applicable` leaves the denominator; `coverage.allow_partial` restores renormalisation for exploration. | `aggregate._axis_score` / `_headline`, §1.4, §6.4 | far more gated axes and headlines; no silent weight shifts |
| **Contact matching** is one-to-one, chronological per label pair, within `contact_onset_tolerance_s` (0.5 s). Late contacts are FP + FN; empty-original with generated contacts = 0; both-empty = `not_applicable`; missing cache = unknown; floods invalidate. | axis E | contact F1 drops for late/hallucinated contacts; fewer inflated 1.0s |
| **Duration IoU and instance IoU** use the detection-aware denominator `TP + 0.5·FP + 0.5·FN`; matched-only values kept as `matched_mean_iou`. | axes C, E | unmatched instances and events now cost score |
| **Missing vs empty.** A frame absent from a detector cache is unknown and lowers `evidence_coverage`; an explicit empty list is an observed empty frame. Empty scene graphs on both sides are no longer a perfect F1. | axes C, E | both-empty frames stop propping up F1 |
| **Half-open frame bounds** stop at the common physical duration (`AlignmentSpec.frame_bounds`). Contact events, label sets, motion series, frame-keyed facts, CLIP drift and V-JEPA windows are clipped; V-JEPA windows must fit entirely inside; flow pairs must lie inside the window including any skipped prefix. | alignment, axes B/C/D/E/G/H/I/K/L | the unshared tail of a longer side no longer leaks in |
| **Horizons are censored**: a divergence that never happens within the observed overlap reports `right_censored: true`. | axis B | horizon means are lower bounds on censored pairs |
| **Whole-clip summaries** (video caption, action keywords, material, fused 3-D size) cannot be cropped to a sub-window; they keep `whole_clip_score` and become `status: missing` on every sub-window pair. | axes B, C | see the profile note below |
| **Global motion** comes from the new per-pair `global_flow_time_series` (step 9 cache) restricted to aligned pairs; flow and scene-flow speeds use `frame_interval / fps`. | axis D, `optical_flow_estimator` | legacy caches report `missing` until step 9 is re-extracted |
| **Uncalibrated metrics** (no anchor for the stem or dataset) keep `raw_score` but have no `score`; raw and anchored units are never mixed. | `anchors.apply_anchors` | fewer metrics per axis on stems without anchors |

Regression tests: `evaluation/tests/test_metric_integrity.py` (16 cases)
plus the updated alignment / axis / anchored-pipeline tests; 97 pass
locally on synthetic caches.

### 9.1 What the strict default does to the v4 profile

Checked on 2026-09-06 with a synthetic `future_only` pair whose caches
were sampled at `--frame-skip 3` (the 3-frame stride setting) under
`scoring_weights_v4_anchored.yaml`:

| Axis | Metrics that fail the completeness rule | Strict result |
|---|---|---|
| B | `video_caption_agreement` (weight 0.20) is a whole-clip summary → `missing` on every sub-window pair | **gated on every pair** |
| C | `material_agreement`, `size_3d_agreement` (0.10 each) whole-clip → `missing`; `instance_iou`, `count_mae` report `evidence_coverage ≈ 0.33` because coverage is counted over every aligned native frame while detections exist only every third frame | **gated on every pair** |
| D | `global_motion_ratio` (0.02) `missing` until step 9 is re-extracted | gated until re-extraction |
| E | `scene_graph_triple_f1`, `scene_graph_vlm_f1` `evidence_coverage ≈ 0.33` for the same frame-grid reason | **gated on every pair** |

So the profile and the rule have to be reconciled before anything is
re-scored, otherwise the fidelity headline is empty everywhere. Two
decisions, both the operator's:

1. **Profile.** Zero the whole-clip metrics in the v4 profile
   (`video_caption_agreement`, `action_keyword_overlap`,
   `material_agreement`, `size_3d_agreement`) and rebalance B and C, or
   accept `allow_partial: true` and give up comparability. The migration
   note asks for one fixed profile for every method, never per-cell tuning.
2. **Evidence coverage vs. the frame grid.** Either `evidence_coverage`
   for frame-keyed metrics should be measured against the frames the tool
   was asked to sample (`frame_interval`), or every strict run must use
   frame-skip 0 caches. As written, any `--frame-skip > 0` cache fails the
   rule on C and E.

Until both are settled, §8.5 step 0 cannot start, and the tables in
§8.4b / §8.6 stay schema 3.0.

