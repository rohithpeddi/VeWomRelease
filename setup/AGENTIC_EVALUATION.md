# Agentic Evaluation — Planner / Verifier / Controller Design

**Status:** revision 4.1 (2026-09-19) — **generation v4, review-corrected**. Sections 0–5.8 are
the evaluator's design as of r3.22; **§5a is v4**, which adds no evaluation capability and instead
makes the existing measurements trustworthy: authoritative timelines, a frozen focal-actor
identity that CONTROLS scoring, a calibration bank isolated from the candidate pool and from the
local disk, an explicit directed outcome representation, corroborated artefact checks against the
real producer schemas, evidence-source voting, a versioned implementation and weight digest, and
the harness for the four-system validation milestone. r4.1 fixes the eight findings of the r4.0
review, all of which were in the CONNECTIONS between the new components and the execution path
(§5a.10). §9a records what is implemented (1074 tests pass; §5a's reliability layer HAS now run on
real caches and on GPU, via PRO's 2026-09-23 campaign, but §5a.9's acceptance set has not) and what is
not (the milestone itself, external validation, VQ floor videos, the open questions of §10).
**Every r4.x change moves numbers: `evaluator_version` differs from every earlier run and all
results must be re-run.**

**Revision history**
- r4.1 (2026-09-19) — **review corrections to v4** (§5a.10). Eight findings, none in a component
  and all in how a component was wired to the execution path. P1: (1) the frozen actor did not
  control scoring — matching ran AFTER `assemble()`, so the identity could only be reported, and
  identity / outcome read raw caches, bypassing the `cache_keys` repair every metric uses. The
  match is now resolved before any check executes, on normalised caches, pinned into
  `CheckContext` matching and into `end_pose_agreement`, enforced through a new metric capability
  `requires_actor` (an unresolved identity is `unresolved`, never a number over another object),
  and calibrated under the SAME identity in Phase A. (2) decoded timelines reached only originals;
  candidates and anchors now resolve their own decoded counts from the run's records, and
  eligibility is applied to anchors (refuse to calibrate) and candidates (refuse an unverified
  length; a short generated future stays a measured property, not an exclusion). (3) frozen-agenda
  fingerprints omitted the timeline, so adding `--timelines` reused anchors calibrated over the
  old windows; the authoritative timeline, the decoded count, the policy and every anchor's length
  are now Phase A inputs. (4) camera corroboration read schemas that do not exist
  (`motion_estimator` carries no camera motion at all; the flow series is
  `global_flow_time_series[{pair_idx, mean_magnitude}]` in pixels; depth is nested under
  `object_depths`), and compared a log AREA change with a log LINEAR scale, so a benign 2× zoom was
  a CONFIRMED deformation — adapters now read the real shapes with the frame diagonal and the flow
  stride, and area is compared against twice the linear scale. P2: (5) outcome relations lost their
  direction (`box above person` matched `person above box`) — predicates are inverted when the
  actor is the edge's target and matched directionally, and every predicate is actor-gated, not
  only the posture. (6) "end posture" was the median over the whole future — it is now a tail in
  seconds with a minimum sample count, `unknown` below it. (7) the bank filtered its frozen
  universe by locally available caches, so deleting a partner silently chose another — selection is
  from the immutable bank, and an absent partner is a published gap. (8) `model_revision` hashed
  only marker files, giving two fine-tunes the same identity, and the digest excluded the model
  loader — it now prefers an immutable snapshot id, else a weight manifest (or contents under
  `--verify-weights`), and `models/vlms/` is in the implementation digest. 19 integration
  regressions against producer-shaped caches (`test_agentic_v4_integration.py`).
- r4.0 (2026-09-19) — **generation v4** (§5a), after a review that found the measurement layer, not
  the agent layer, to be the bottleneck: run 15 left 14 of 20 candidates `undecidable`, and the
  `++` loop changed three verdicts while moving no interval. Seven changes, in the order in which
  they block each other. (1) **§5a.1 timelines** — one authoritative record per video
  (`decoded` > `cache_extent` > `claimed`, with all three kept), three distinguishable frame
  statuses (`processed` / `not_processed` / `past_end`), the alignment clipped to the real clip,
  and a declared `min_future_s` that excludes and *lists* short-future segments instead of
  averaging them in as thin coverage. (2) **§5a.2 actor identity** — an `ActorSpec` frozen in
  Phase A (grounded cues, reference crop, contact partners, an explicit ambiguity margin), matched
  across sides by multiple cues, hashed into `agenda_sha256`, and used for the inquiry crops; the
  actor is the focal-class track that is large *and moves*, never a background surface.
  (3) **§5a.3 calibration bank** — the `floor_mismatch` partner comes from a versioned bank keyed
  on the original segment, never from the current candidate pool (the §6.1 violation this review
  found); a missing anchor is published, not substituted. (4) **§5a.4 outcome predicates** — actor
  → initial state → interaction → resulting state over an audited vocabulary, derived from the
  original's own caches, reported per predicate as matched / failed / unknown, descriptive because
  it is uncalibrated. (5) **§5a.5 artefact corroboration** — every axis-M violation classed
  `confirmed` / `suspected` / `explained` with camera and depth compensation and sampling-aware
  bounds, both scores reported, plus video-level floors and six benign controls. (6) **§5a.6
  `semantic_rules_v3`** — the majority is over EVIDENCE SOURCES, so three CLIP-derived checks are
  one vote; `inquiry_v3` promotes a fallback for a demonstrated measurement problem, not for
  dissent. (7) **§5a.8 versioning** — `evaluator_version` now covers a content digest of the
  implementation and the exact checkpoint on disk.
- r3.22 (2026-09-19) — **merge**. Two lines of work ran in parallel on this evaluator and are now one
  tree, verified file by file (nothing of either line was lost) and by the full suite:
  | line | what it contributed |
  |---|---|
  | semantics / perception (r3.18, twelfth review) | time-matched contact onsets, unambiguous tempo anchors, `semantic_rules_v2` (per-check thresholds from each check's own floors), `run_tools --discovery-union-root` so a generated video is detected with the paired original's vocabulary, and the re-detection of all 20 pilot generations |
  | measurement / agency (r3.17, r3.19–r3.21) | the §5.7 generation-artefact set (axis M) with cache-edited PP floors and the `instance_appearance` cache, the frame-key repair extended to `object_tracker`, the §5.8 `++` inquiry loop (`inquiry_v2`), the sequential frame source, E.`end_pose_agreement` (plannable) and the decodability audit |
  Everything from here is scored under one `evaluator_version`; run 16 is the first pilot on the
  merged evaluator (all five segments × four cells, `--inquiry`).
- r3.21 (2026-09-19) — **end pose** (§5.6.1) and a **decodability audit** (§9a, fifteenth review), both
  from looking at the `++` loop's own evidence grids. (a) On OOPS 8714 the original ends with the man
  flat on the sand; wan2.7's continuation lands him on his feet and walks away. Contact onsets,
  relation sets and CLIP similarity all read that as the same event (RF 0.92) — none of them can tell
  a crash from a landing. E.`end_pose_agreement` compares the posture the focal actor ENDS in
  (log aspect, height, centre and bottom of its box over the last 0.2 s, median). Measured on the real
  caches it is **plannable, not fixed**: the perception layer cannot hold a stable actor identity on a
  crowd — the original re-encoded picks a different person than the original (8714 ceiling **0.32**) —
  and no person is tracked at all on four of the five pilot segments, so the gap on 8714 is an
  instance-identity problem upstream, not a missing metric. (b) The grids also showed that some originals
  decode FEWER frames than every cache and the segment metadata claim (OOPS 6369: 74 vs 115; 2447: 88
  vs 152). `scripts/audit_decodable_frames.py` audited both datasets: the mp4s are complete
  (decoded == duration x fps for 82 % of oops and 100 % of captaincook) and `pnr_frame_relative` is
  correct (it is `pnr_frame_ts x fps`, segment-relative, median 49 % of the clip) — what is wrong is
  `total_frames`, which overstates the real length on 89 % of oops and 99 % of captaincook segments
  (median real/claimed 0.74). Every cache inherits it, so the evaluator's clip END is past the end of
  the file: the surplus window is simply empty, which reads as thin coverage rather than wrong frames.
  The audit also measures the REAL post-PNR future, which is what made two pilot segments degenerate:
  2447 has 0.20 s of future (PNR at 93 % of the clip) and 6369 has 0.58 s (81 %), against 8714's 1.44 s.
  Dataset-wide 46 oops segments have under 0.5 s of future and 326 under 1 s; captaincook's median is
  6.7 s. Open: clip the alignment's frame counts to what the caches hold, and require a minimum real
  future when sampling segments (§10, question 000).
- r3.20 (2026-09-19) — the `++` loop revised from its first cell (run 13, §9a fourteenth table): a
  reading of the Verifier counts only when **two independently sampled looks agree** (an automatic
  confirmation look); the blind stage-1 readings block a tie-break by **confidence-weighted
  majority**, not unanimity; a confirmed reading contradicting a *decided* verdict **demotes** it to
  `undecidable` (never flips it); a primary that **dissents** from the other level-S checks may be
  replaced by its fallback (labelled); look grids carry a **crop of the focal actor** beside every
  frame and print each side's window in seconds; frames the source cannot decode are clamped away
  (`frames_unavailable`); `ask` returns the check's result detail (which relations / onsets each side
  showed). The inquiry prompts moved to `configs/prompts/agentic/inquiry/inquiry.yaml`, outside
  `evaluator_version`, so run 14 reuses run 13's frozen agendas and differs from it by the loop alone.
- r3.19 (2026-09-19) — the **`++` variant** (§5.8) is designed in full and implemented: a bounded
  inquiry loop after the base report. Typed actions only (`requery`, `look_again`, `ask`, `stop`);
  every fallback it may promote is a fixed check already in the frozen agenda (`role: fallback`,
  mass 0, calibrated in Phase A, executed for every candidate, never voting, never observed), so the
  agenda stays candidate-independent (§6.1) and the loop measures nothing new. The variant verdict is
  the §5.6.1 code rule re-applied with promotions; only a still-`undecidable` verdict may be broken by
  the Verifier's outcome reading, under confidence and blind-agreement guards. `--inquiry` is an
  execution option: the base report and `evaluator_version` are unchanged; the variant lives under
  `report.variants.pp` with its own `inquiry_version`. Files: `evaluation/agentic/inquiry.py`,
  `configs/evaluation/agentic_inquiry.yaml`, prompts `inquiry_round` / `inquiry_look`.
- r3.18 (2026-09-19) — twelfth review (§9a, twelfth table), from the second calibrated pilot (run 10):
  the frame-key repair left the numbers structurally honest but nothing ordered — 14/14 cells
  `undecidable`, the 8714 hover still at `event_onset_f1` 0.93. Four causes, all fixed and
  re-run: (1) `event_onset_f1` was a SET F1 over pair labels — onsets are now matched IN TIME
  (generated time ÷ estimated tempo, within `contact_onset_tolerance_s`); (2) the tempo's event
  anchors zipped raw flickering contact entries i-th to i-th and dragged the warp to 2.4× on
  6369 — anchors now come from merged spans and only from pairs with exactly one onset per side;
  (3) `semantic_rules_v1` applied one pair of thresholds to every check although a check's other
  floor sits anywhere in anchored units — `semantic_rules_v2` derives each check's thresholds
  from its own floors and lets a check with no headroom above its best floor abstain (closes open
  question 10); (4) step 1 discovers a generated video's vocabulary on that video alone, so
  wan2.7's caches never contained a person — `run_tools --discovery-union-root` unions the paired
  original's discovered objects into the step-2 prompts.
- r3.17 (2026-09-18) — two gaps raised after the third pilot. (a) **Generation artefacts** (§5.7):
  nothing measured the flaws every generator shows — objects appearing from nowhere, vanishing,
  deforming, changing colour, moving unsmoothly. The skills that touch them (`object_permanence`,
  `spatiotemporal_continuity`, `size_constancy`) are Planner-named and so rarely run. A fixed
  always-on PP phenomenon `artefacts` now runs five reference-free checks on every candidate
  (`scoring/axis_m_artefacts.py`, axis M), anchored against the re-encoded original and five
  **cache-edited** PP floors (`scripts/build_artefact_floors.py`); colour needs a new CPU-only cache,
  `instance_appearance` (run_tools step 22). The tracker's frame keys are now repaired too (they were
  not covered by r3.16). (b) **No analysis loop** (§5.8): Phase B is single-pass, so an `undecidable`
  verdict or an outcome conflict is recorded, never re-examined. A bounded, typed inquiry loop is
  specified as the `++` evaluator variant and is NOT implemented in this revision.
- r3.16 (2026-09-18) — tenth review, part 2 (§9a ninth table, items 8–10), found while validating the
  new semantic metrics against the real caches: the perception caches' frame keys are NOT native frame
  indices, so every frame-keyed metric addressed the wrong quarter of each clip. `evaluation/scoring/
  cache_keys.py` detects the key convention (`native` / `scaled` / `positional`) and repairs it behind
  an opt-in flag the agentic evaluator sets (`VideoPairContext.normalise_frame_keys`); an unrecognised
  layout becomes missing evidence rather than a score. Also: the Verifier was blind (the Qwen loader
  instantiated a text-only class), and three defects in the new metrics themselves (raw-event flood
  cap, per-frame contact entries, single-frame transition anchoring).
- r3.15 (2026-09-18) — tenth review (§9a ninth table), from the first GPU pilot: on OOPS 8714 a
  generation that hovered upside-down for its whole future out-scored one that landed, because the
  semantic level was built from SET metrics a frozen or hovering clip satisfies. The semantic level
  is now CHANGE-based (§5.6.1: contact ONSETS, relation TRANSITIONS and END STATE, F1 not recall,
  canonical labels, focal weighting, CLIP stasis penalty), the generated future it compares is capped
  at `orig_future × tempo` (§5.6.3; tempo is estimated BEFORE the semantic level), and the Verifier
  answers a blind OUTCOME question whose conflict with the code verdict is counted (§5.6.5).
- r1 — initial Planner / Verifier / Controller design over the existing tool caches, metrics and skills.
- r2 — Reflector→Planner feedback loop; re-planning changes scores through the agenda; closure across candidates.
- r3 — after design review: the **scoring agenda is frozen before any candidate is evaluated** and is
  built from the original plus calibration (anchor) evidence only; candidate-driven investigation moves
  to a separate **diagnostic mode** whose findings never enter benchmark scores. Missing evidence can no
  longer raise a score (four-way evidence status, score intervals, planned denominators). Score
  eligibility is decided by versioned code, not by the Verifier. Outputs are split by construct
  (reference fidelity, physical plausibility, visual/temporal quality, conditioning adherence).
  Phenomena carry fixed weight budgets with dependency groups. Temporal and object contracts are
  explicit (scored window vs evidence context, instance ids, timing error kept separate). The Verifier
  observes blind before it sees the number. Validation is split by source video and held-out generator.
- r3.1 — consistency pass on the scoring mathematics and contracts: unavailable mass enters the
  upper bound and the lower value is a lower bound, not a point estimate; calibration floors are
  per construct; the agenda example obeys the construct and weight rules; fixed `always_on` mass
  is reserved before Planner weights; compatibility is checked at dataset and segment level;
  dependency groups roll up per-check contributions without discarding mass; overlapping
  intervals abstain rather than tie; stage-1 evidence ids are blinded and stage-1 confidence is
  collected; `not_applicable` and `unmeasurable` are distinct at the freeze; Phase A pseudocode
  and cost accounting corrected.
- r3.2 — conditioning adherence is frozen text-free and computed per candidate in Phase B as a
  method-specific output (`prompt_correctness_orig` moves to the anticipation results);
  `ceiling_validated` status gives constructs without floors an explicit, provisional scoring
  path; fixed checks are appended and calibrated before the freeze, which asserts a record for
  every scored check; skill checks dispatch by construct (`agreement` for RF, `candidate_verdict`
  for PP) and eligibility dispatches on scope; win / tie / abstain rules are mutually exclusive;
  the example carries group and member weights; the sanity test asserts only the selected floor.
- r3.14 (2026-09-17) — ninth review fix (§9a eighth table, item 4): for semantic checks the
  Verifier's relation evidence is a TIMELINE (every relation with the spans it held, in seconds
  after the PNR) built from the raw frame graphs / RCC-8 relations, not the anticipation
  summariser's single latest-frame state (`evidence.relation_timeline_records`).
- r3.13 (2026-09-17) — eighth review fix (§9a eighth table, item 3): the evidence provider's
  fact summary samples its 64 frames evenly over the whole future, endpoints kept, instead of
  taking the first 64 (`EvidenceProvider.spread_frames`).
- r3.12 (2026-09-16) — seventh review fixes (§9a eighth table): dynamics metrics use the LOCAL
  warp slope and compare motion at corresponding times (`AlignmentSpec.local_tempo`); the tempo
  estimate simplifies the DTW path into least-squares straight segments (exact slopes for a
  uniform tempo, kinks kept, anchors forced); the Verifier's semantic evidence pairs the two
  complete futures by fraction (`independent_side_pairs`).
- r3.11 (2026-09-16) — sixth review fixes (§9a seventh table): semantic checks and the tempo
  estimate examine each side's COMPLETE future (`AlignmentSpec.independent_bounds`); warped
  dynamics metrics express generated rates on the original clock (`AlignmentSpec.tempo_ratio`);
  the CLIP path-tempo bound is on elapsed seconds, not row counts.
- r3.10 (2026-09-16) — §5.6 implemented (plan row P7, §9a sixth table): `level` on every metric,
  `warp` / `set` policies, three semantic metrics, `semantic_rules_v1`, open-end DTW tempo
  estimate with event anchors and a tempo cap, `AlignmentSpec.with_warp`, level-ordered Phase B,
  `not_comparable` mass, `status_rules_v4`. Four deviations from r3.9 recorded in §5.6 and §9a:
  the semantic level is a FIXED always-on RF phenomenon (mass 0.30) rather than a parser rule; an
  uncalibrated gate never gates (results flagged) rather than making detail checks unmeasurable;
  an out-of-range tempo overrides only a `same_event` reading; `event_order_score` stays at the
  dynamics level. 32 regression tests in `evaluation/tests/test_agentic_semantic.py`.
- r3.9 (2026-09-16) — design update: semantic-first evaluation under
  tempo differences (§5.6): three check levels (semantic → dynamics → appearance), a tempo-free
  semantic verdict from set/order/DTW checks, a bounded DTW+event tempo warp that maps windows
  into the generation, a `not_comparable` status that forfeits (never excuses) detail fidelity
  on a different outcome, `min_semantic_mass`, new validation corruptions; plan row P7.
- r3.8 (2026-09-16) — fifth review fixes (§9a fifth table): V-JEPA windows counted inside the
  interval with matched windows as samples; `count_mae` on the frames unit.
- r3.7 (2026-09-16) — fourth review fixes (§9a fourth table): generated-side contact window
  bound, event evidence vs matches, floor eligibility gate with recorded reasons.
- r3.6 (2026-09-16) — third review fixes (§9a third table): execution options out of the
  evaluator version, primary-cache evidence counting with processed frames, seed-frame one-to-one
  point-track association, unique-label instance exactness for pair caches, calibration under the
  Phase B eligibility gate, camera pose transitions as samples.
- r3.5 (2026-09-16) — follow-up review fixes (§9a second table): track-derived detections under
  instance scope, weakest-scope reporting, full-video start row, declared sample units with
  counted evidence, replicate-aware and common-population aggregation, per-call evidence
  providers from the pair's own videos, full Phase A fingerprints, overlapping-event slicing.
- r3.4 (2026-09-16) — implementation review fixes (§9a table): authoritative scored window in
  `AlignmentSpec`, loader-level scope enforcement, established correspondence, metric-owned
  sample counts, one-to-many candidates, real visual evidence, validated weights, manifest
  authority over capabilities, effective-config hashing with fingerprinted agenda reuse, applied
  CLI settings and integrity gates, cell-grouped aggregation, storage-side dependencies, full
  skill dispatch, native-timeline evidence context, metadata-driven discovery, scored fallback.
- r3.3 — `deferred_calibration` status lets a text-free CA check pass the freeze and be
  calibrated per candidate in Phase B (candidate-specific hash kept apart from segment anchors);
  metric data dependencies come from a manifest `sides` field, not from the construct (axis L
  and `quality_retention` read both videos, J boundary reads the seam triple); one `usable`
  predicate governs refinement triggers, the freeze and scoring eligibility.

**Scope:** replaces *what is evaluated* per (original, generated) pair. It does **not** replace the
perception tools (`evaluation/run_tools.py`), the metric implementations (`evaluation/scoring/axis_*.py`),
the deterministic skills (`evaluation/skills/`), or the anchoring machinery (`evaluation/scoring/anchors.py`).
It sits above them and decides which of them to run, on which objects, over which time windows, and
how much each finding should count — and it does so **before** it looks at any candidate.

---

## 0. Why: what is wrong with axis-level direct comparison

The current scorer (`evaluation/run_scoring.py`, documented in `setup/METRICS.md`) scores **every**
pair on **every** axis A–L, over **every** aligned frame of the compared window, then folds
~50 metrics → 12 axes → 2 headlines → 1 composite. The 2026-09-03 review found the consequences:

| Symptom | Cause |
|---|---|
| Composite range across methods ≈ 0.015–0.03 while single metrics move 0.10–0.15 | Three levels of weighted means over dozens of bounded metrics: central-limit compression. |
| Several metrics flat for every generator (`quality_retention`, `rcc8_composition_consistency`, `contact_duration_iou`, `action_keyword_overlap`) | They are computed whether or not the phenomenon they measure occurs in the segment. |
| Contact/relational axes dominated by detector floods or by pairs that never interact | Every object pair, every frame, is scored — not the pair the action is about. |
| Axis weights are hand-set and identical for a pour, a fall, an assembly step | Nothing conditions the evaluation on the segment's content. |
| Frame-level alignment penalises "right physics, wrong tempo" | Per-frame comparison over the whole future, even when only the 1 s after the PNR carries the causal content. |

Anchoring (v4) fixes **calibration** (what does 0 / 1 mean on this segment) but not **relevance**
(should this axis even be asked on this segment, on these objects, at this time). The observation
motivating this design is exactly that: **we should not compare all axes at every timestamp**; the
right comparison is segment-specific, object-specific and window-specific.

Two further points shape the design and were under-served in earlier revisions:

- **Relevance must be decided from the task, not from the candidates.** An evaluator that adapts
  its agenda to what it sees in a generation can change rankings for reasons unrelated to
  generation quality (which candidates were evaluated together, in what order). The benchmark agenda
  is therefore built from the original segment and calibration evidence only, then **frozen**.
- **Matching the recorded future and producing a plausible future are different objectives.** A ball
  on another physically valid trajectory fails reference alignment while remaining physically sound.
  The existing scorer keeps *fidelity* and *plausibility* as separate headlines for this reason; the
  agentic evaluator keeps them separate too, and adds visual/temporal quality and conditioning
  adherence as their own outputs (§5.3).

The agentic design therefore asks, per **segment** (before any candidate):

1. *What is this video about?* (objects, the interaction, the physical phenomena that must hold after the PNR)
2. *Which tools / metrics / skills can verify those phenomena, on those objects, in those windows,
   and which of them actually discriminate on this segment?* (checked on calibration videos)
3. *Freeze that agenda.*

and per **candidate**:

4. *Run the frozen checks on both videos, assign evidence status by rule, and have a Verifier
   read the evidence — blind first, then reconciled with the number.*
5. *Report construct-separated scores with intervals for unresolved evidence, per-check evidence,
   the agenda hash and the evaluator version.*

---

## 1. What exists today (the parts being reused)

### 1.1 Perception caches — `evaluation/run_tools.py` (steps 1–21)

Every video (original and generated) gets a cache directory `<cache_root>/<video_id>/<tool>.json`.
Steps and cache names (`STEP_CACHE_NAMES`):

| Step | Cache | Backing model |
|---|---|---|
| 1 | `vlm_discovery` | VLM object inventory |
| 2 | `object_detector`, `object_tracker` | SAM3 |
| 3 | `depth_estimator` | DepthAnything-3 |
| 4 | `boxer_3d_obbs` | BoxerNet |
| 5 | `vitpose_poses` | ViTPose |
| 6 | `motion_estimator`, `spatial_relation`, `contact_detector`, `scene_graph_builder` | geometric (from 2–4) |
| 7 | `material_classifier` | VLM |
| 8 | `point_tracker` | CoTracker3 |
| 9 | `optical_flow_estimator` | MEMFOF |
| 10 | `scene_graph_builder_vlm` | VLM |
| 11, 12 | `frame_captioner`, `video_captioner` | VLM |
| 13 | `scene_flow_estimator` | ZeroMSF |
| 14 | `clip_extractor` | CLIP ViT-L/14 |
| 15–19 | `vbench_*`, `vbench` | DINOv2 / CLIP / MUSIQ / aesthetic |
| 20 | `pixel_metrics` | LPIPS / SSIM (paired) |
| 21 | `vjepa2_extractor` | V-JEPA 2 |

The agentic evaluator **reads these caches**; it does not call the GPU backends directly. Where a
needed cache is missing, the Controller can request it (§4.4), but the default deployment assumes
the phase-2/3 caches already exist for both sides of a pair and for the anchor videos.

### 1.2 Metrics — `evaluation/scoring/axis_*.py`, `axes_ghi.py`

Twelve axes; each is a pure function `compute(ctx: VideoPairContext) -> {metric: score, ...}` over the
caches plus an `AlignmentSpec` (`alignment.py`) that maps generated frames to original frames in
`future_only` or `full_video` mode. The spec already carries a compared window
(`window_start_gen`, `window_skip_gen`, `frame_bounds`) — the agentic design generalises this to
**arbitrary scored windows with evidence context, and object/instance subsets** (§5.2).

### 1.3 Skills — `evaluation/skills/` + `evaluation/scoring/skill_sweeper.py`

Seventeen deterministic logic skills (`object_permanence`, `solidity_violation`, `size_constancy`,
`spatiotemporal_continuity`, `rcc8_consistency`, `rcc8_transitive_closure`, `topological_forecasting`,
`depth_ordering`, `container_affordance`, `support_relation`, `shell_game`, `material_consistency`,
`viewpoint_disambiguation`, `allocentric_spatial`, `invisible_displacement`, `tunnel_effect`,
`efficiency`). Today the sweeper enumerates every applicable check exhaustively for nine of them;
the agentic design lets the Planner **name** the checks (object, occluder, container, pair)
instead. Not all seventeen are usable from caches — four read no tool facts at all and depend
entirely on slot parameters. Appendix A.3 gives the per-skill status; only the "runnable from
caches" set is in the v1 Planner vocabulary.

### 1.4 The existing LLM planner — `evaluation/orchestrator/`

`orchestrator.py` already implements a two-stage loop for *question answering*: an LLM emits an
`EvaluationPlan` (task id S1–S16 / D1, skill, slots, ordered tool calls), the tool DAG is
topologically sorted (Kahn), the skill produces a `SkillResult`, and `_compare_verdicts` compares
original vs generated. `program_parser.py` (JSON repair + vocabulary validation) and
`prompt_templates.py` (manifest injection, few-shot examples) are directly reusable. The new
design turns this from *question-driven* into *video-driven*: the Planner generates the questions.

### 1.5 The existing reflection loop — `anticipation/common/tools_io.py`, `configs/prompts/detection/stage3_reflection.yaml`

The stage-3 reflection of the model_tools anticipation pipeline already does "pick 1–2 tools →
read distilled summaries → re-reason". Its tool summarisers (`summarize_tool`, `distill_evidence`,
`compact_evidence`) and the `tool_guide.yaml` block are reused for the Verifier's evidence view,
extended so every distilled fact carries a stable evidence id (§3.2).

### 1.6 The orchestrating VLM

`configs/evaluation/evaluation_pragya.yaml → orchestrator.model` selects `qwen36`
(`models/vlms/qwen36.py`, Qwen3.6-35B-A3B, transformers backend, `generate_text` /
`generate_from_video`, thinking-mode sampling presets) or `qwen25_vl`. This is the model the three
agents run on.

> **Assumption.** The request names "Qwen 3 28B". No 28B checkpoint is wired in the repo; the
> nearest wired model is `qwen36` (35B total / 3B active MoE, video-capable, tool-calling). The
> design is written against the `Qwen36Model` interface. Swapping in another Qwen3-family VLM is a
> config change (`agentic.model_key`) as long as it exposes `generate_text` and
> `generate_from_video`. If a specific 28B checkpoint is intended, add it under `models/vlms/` and
> `configs/all_models/` following the `qwen36` pattern.

### 1.7 Anchors — `evaluation/scoring/anchors.py`, `scripts/build_anchor_videos.py`

Per segment, three calibration videos exist or can be built today: the **ceiling** (the original
re-encoded at the generation's fps and resolution, scored against itself), and two **fidelity
floors** (a frozen last-context-frame video; a generation from a different segment). They are
ordinary videos with ordinary caches. Those two floors calibrate *reference fidelity* only: a
mismatched real video is physically lawful and visually clean, so it is not a floor for
plausibility or quality checks. This design adds **construct-specific floors** built by editing the
original (§3.3, `configs/evaluation/agentic_calibration.yaml`; Appendix A.5, item 13). All
calibration videos do double duty: they calibrate every check and they are the **only** videos the
Verifier may look at while the agenda is being refined (§3.3).

---

## 2. Design overview

Two modes, one deterministic execution layer.

| Mode | Purpose | Who influences the agenda | Where the output goes |
|---|---|---|---|
| **Benchmark** | Produce comparable scores for every candidate of a segment | Original segment, its metadata, its caches, and the calibration videos (ceiling + per-construct floors). **Never a candidate.** | per-construct intervals, coverage and masses — the benchmark tables |
| **Diagnostic** | Investigate a specific candidate: why did it fail, what did the agenda miss | The candidate, through Verifier feedback | a separate diagnostic report per candidate, and a *proposal file* for the next benchmark version — never the benchmark tables |

```
 PHASE A — AGENDA CONSTRUCTION (per segment, benchmark mode; no candidate exists yet)
 ┌────────────────────────────────────────────────────────────────────────────────────────┐
 │  original video + description + PNR + inventory ──► PLANNER ──► agenda r=0             │
 │                                                        ▲                │               │
 │        feedback digest (task-scoped, from anchors only)│                ▼               │
 │  VERIFIER on (original vs ceiling / the floors of each check's construct) ◄── EXECUTE   │
 │                                                            checks on calibration pairs  │
 │  … ≤ max_refine_rounds …  ──► FREEZE: agenda_sha, evaluator_version                     │
 └────────────────────────────────────────────────────────────────────────────────────────┘
                                          │ frozen agenda A_seg
                                          ▼
 PHASE B — CANDIDATE EVALUATION (per candidate; benchmark mode; agenda read-only)
 ┌────────────────────────────────────────────────────────────────────────────────────────┐
 │  EXECUTE frozen checks (both sides, scored window + evidence context)                  │
 │      ──► CheckResult (deterministic) ──► STATUS by versioned rule                      │
 │      ──► VERIFIER stage 1: blind observation (frames + evidence ids, no number)        │
 │      ──► VERIFIER stage 2: reconcile observation with CheckResult (advisory)           │
 │      ──► ASSEMBLE: construct scores + intervals + coverage + evidence + hashes          │
 └────────────────────────────────────────────────────────────────────────────────────────┘
                                          │ optional
                                          ▼
 PHASE C — DIAGNOSTIC INVESTIGATION (per candidate; diagnostic mode; separate report)
 ┌────────────────────────────────────────────────────────────────────────────────────────┐
 │  Verifier candidate-feedback ──► Controller digest ──► Planner diagnostic checks       │
 │      ──► EXECUTE + VERIFY ──► DiagnosticReport; proposals.jsonl for the next version   │
 └────────────────────────────────────────────────────────────────────────────────────────┘
```

| Agent | Role | Sees | Stochastic? |
|---|---|---|---|
| **Planner / Observer** | Phase A: watches the *original* segment, states what must hold after the PNR, proposes phenomena with weight budgets and the checks under each. Refines the agenda from anchor-derived feedback. Phase C: proposes diagnostic checks for one candidate. Owns phenomenon and check weights. | Original video, description, inventory, manifests; in refinement rounds, the task-scoped feedback digest. **Never a candidate video, never method-produced text.** | Yes, confined to the agenda; every revision hashed; frozen before Phase B |
| **Reflector / Verifier** | Phase A: reads anchor-pair evidence and says which checks discriminate, which windows or objects are wrong, which phenomena are missing — all derivable from the original and its anchors. Phase B: per check, observes blind, then reconciles with the number; advisory only. Phase C: candidate-specific feedback. | Windowed frames + evidence ids of both sides of the pair it is given | Yes, confined to text, confidence and feedback; never a number, never a status |
| **Orchestrator / Controller** | Runs both phases: dependency resolution, windowed execution, status assignment by rule, budgets, digest and refinement triggers in Phase A, the freeze, assembly, versioning, diagnostic routing. | — | No (pure code) |

Design rules:

1. **Every number is produced by deterministic code from cached facts.** The VLM decides *what to
   measure* (Phase A) and *how to read* the measurement (Phase B), never *what the measurement is*.
2. **Every benchmark score is a function of (caches, frozen agenda, evaluator version, frozen
   adjudications).** Nothing a candidate does changes the agenda of the version it is scored under.
3. **Missing evidence never improves a score.** Unresolved weight widens an interval; it does not
   move mass onto the checks that happened to succeed.
4. **Constructs are reported separately.** No single composite unless calibrated against held-out
   labels of a stated objective (§5.3, §6.5).
5. **Semantics before detail, tempo before timing.** Whether the generation depicts the same
   event is decided first, tempo-free, over the whole compared future; only then are dynamics and
   appearance compared, under an estimated and bounded tempo warp, and only when the event is
   the same (§5.6). A different outcome forfeits detail fidelity rather than excusing it.

---

## 3. Agent specifications

### 3.1 Planner / Observer

**Inputs (Phase A, round 0)**

| Input | Source |
|---|---|
| Original segment video (pre-PNR context + true future) | `segments_root/<dataset>/<stem>.mp4`, sampled at `agentic.planner_fps` (default 2) via `generate_from_video` |
| PNR timestamp, segment fps, duration, comparison mode | `metadata.json` (`pnr_frame_relative`, `fps`); the cell's alignment mode (`future_only` / `full_video`) |
| Text description | the **dataset's** step / modified description (captaincook, holoassist), the oops caption. **Not** any anticipated text produced by a method under test — conditioning adherence is scored separately (construct 4, §5.3) and must not shape the shared agenda. |
| Object inventory with instance ids | `vlm_discovery.json` + `object_detector.json` / `object_tracker.json` of the original: bare labels, per-label instance count, track ids (`label_trackId` keys) and their visible spans, so the Planner can name *instances* where it matters |
| Manifests | tool manifest (`ToolRegistry`), skill manifest (`SkillRegistry`, v1 vocabulary only), **metric manifest** (§5.1, with construct / scope / temporal-support fields), phenomenon → check table (§3.4), fixed `always_on` set (§3.4) |
| Budget | `max_phenomena`, `max_checks`, `max_windows` |

**Inputs (Phase A, refinement round r ≥ 1) — additional**

| Input | Content |
|---|---|
| Previous agenda `A^(r-1)` | with per-check calibration status from the anchor runs: `discriminates` / `collapsed_span` / `unavailable_on_original` / `not_applicable` |
| Anchor findings digest | per check: anchored ceiling and floor values, span, min_samples reached or not, instance-matching outcome on the ceiling pair |
| `RefineFeedback` digest | typed items from the Verifier's anchor reviews (§3.2), validated and de-duplicated by the Controller. All items are task-scoped by construction: the Verifier saw only original-vs-anchor pairs. |
| Remaining budget | checks, windows, rounds left |

**Output — `EvaluationAgenda`** (one JSON object, parsed by an extended `program_parser`).
Weights are allocated **per phenomenon first** (a budget within its construct), then distributed
among that phenomenon's checks; dependency groups are declared so correlated checks share one
slice (§5.3). From round 1 on it carries `revision`, `based_on`, and per-check `change`
(`kept | added | dropped | reweighted | rewindowed | rescoped`) with a `change_reason` citing a
feedback item id. Once frozen it carries `frozen: true` and `agenda_sha256`.

```jsonc
{
  "segment": "oops_1234_seg0",
  "revision": 0,
  "based_on": null,
  "frozen": false,
  "comparison_mode": "future_only",
  "focus": {
    "actors":   [{"label": "person", "instance": "person_3"}],
    "objects":  [{"label": "skateboard", "instance": "skateboard_1"}, {"label": "railing", "instance": "railing_0"}, {"label": "ground", "instance": null}],
    "interaction": "person attempts to grind a railing on a skateboard",
    "irrelevant": ["background pedestrians", "camera identity"]
  },
  "phenomena": [                            // Planner weights sum to 1 per construct over the Planner's own phenomena;
                                            // the Controller rescales them by (1 − fixed mass of the construct) at the freeze (§5.3)
    {"id": "p1", "type": "loss_of_support", "construct": "reference_fidelity",    "subjects": ["person_3", "skateboard_1"],
     "onset_s": 0.0, "duration_s": 1.0, "weight": 0.40, "essential": true},
    {"id": "p2", "type": "contact_event",   "construct": "reference_fidelity",    "subjects": ["person_3", "ground"],
     "onset_s": 0.6, "duration_s": 0.5, "weight": 0.60, "essential": true},
    {"id": "p3", "type": "object_permanence","construct": "physical_plausibility","subjects": ["skateboard_1"],
     "onset_s": 0.3, "duration_s": 2.0, "weight": 1.00, "essential": false}
  ],
  "checks": [                               // every check's construct equals its phenomenon's construct (parser-enforced)
    {
      "id": "c1", "phenomenon": "p2", "construct": "reference_fidelity",
      "dependency_group": "contact_detector:person_3__ground", "group_weight": 1.0, "member_weight": 0.6,
                                            // effective weight in the phenomenon = group_weight × member_weight = 0.6
      "kind": "metric", "axis": "E", "metric": "contact_event_score",
      "scope": "instance_pair", "objects": [["person_3", "ground"]],
      "window": {"start_s": 0.5, "end_s": 1.3, "ref": "pnr"},
      "temporal_support": "window_with_context", "context_before_s": 0.3, "context_after_s": 0.3,
      "min_samples": 4, "alignment_policy": "event",
      "tools": ["object_detector", "depth_estimator", "contact_detector"],
      "rationale": "the landing is the causal content of the segment; a generation that never lands is wrong"
    },
    {
      "id": "c1b", "phenomenon": "p2", "construct": "reference_fidelity",
      "dependency_group": "contact_detector:person_3__ground", "group_weight": 1.0, "member_weight": 0.4,
      "kind": "metric", "axis": "E", "metric": "event_order_score",
      "scope": "instance_pair", "objects": [["person_3", "ground"], ["skateboard_1", "railing_0"]],
      "window": {"start_s": 0.0, "end_s": 1.5, "ref": "pnr"},
      "temporal_support": "window", "min_samples": 2, "alignment_policy": "event",
      "tools": ["contact_detector"]
    },
    {
      "id": "c2", "phenomenon": "p1", "construct": "reference_fidelity",
      "dependency_group": "object_tracker:person_3", "group_weight": 1.0, "member_weight": 1.0,
      "kind": "metric", "axis": "D", "metric": "motion_profile_correlation",
      "scope": "instance", "objects": [["person_3"], ["skateboard_1"]],
      "window": {"start_s": 0.0, "end_s": 0.8, "ref": "pnr"},
      "temporal_support": "window_with_context", "context_before_s": 0.5, "context_after_s": 0.2,
      "min_samples": 6, "alignment_policy": "frame",
      "tools": ["object_tracker", "motion_estimator"],
      "rationale": "loss of support shows as a diverging person/skateboard speed profile right after the PNR"
    },
    {
      "id": "c3", "phenomenon": "p3", "construct": "physical_plausibility",
      "dependency_group": "object_tracker:skateboard_1", "group_weight": 1.0, "member_weight": 1.0,
      "kind": "skill", "skill": "object_permanence", "skill_mode": "candidate_verdict",   // PP: the candidate's own verdict (G); RF would use "agreement" (I)
      "scope": "instance", "params": {"object": "skateboard_1", "occluder": "person_3"},
      "window": {"start_s": 0.0, "end_s": 2.0, "ref": "pnr"},
      "temporal_support": "window_with_context", "context_before_s": 0.5, "context_after_s": 0.5,
      "min_samples": 4, "alignment_policy": "frame",
      "tools": ["object_tracker", "point_tracker"]
    }
  ],
  "planner_confidence": 0.8
}
```

Constraints enforced by the parser (not the prompt):

- Every `metric` must be a key of `axis_metric_weights` in the active weights profile (Appendix
  A.4); every `skill` must be in the **v1 Planner vocabulary** (Appendix A.3); every entry of
  `tools` must be a cache name from Appendix A.1/A.2, with `pose_estimator` accepted as an alias
  of `vitpose_poses`. Unknown names → warning + check dropped (never silently renamed).
- Every check carries a `construct` that must equal **both** its metric's manifest construct and
  its parent phenomenon's construct (a fidelity metric cannot be filed under plausibility; a
  phenomenon cannot mix constructs). A mismatch is rejected with the reason, never silently
  overridden; moving a check between constructs therefore requires moving or splitting its
  phenomenon and restating the weights.
- Planner phenomenon weights sum to 1 within each construct **over the Planner's own phenomena**;
  the fixed `always_on` mass of the construct is reserved first and the Planner's weights are
  rescaled by the remainder at the freeze (§3.4, §5.3). Within a phenomenon every check carries
  `group_weight` (equal for all members of one `dependency_group`; group weights sum to 1 over
  the groups of the phenomenon) and `member_weight` (sums to 1 over the members of the group);
  the effective check weight is their product (§5.3). Missing or inconsistent weights are
  rejected, not defaulted.
- A skill check names its `skill_mode`: `agreement` (RF, axis I: original vs candidate verdicts)
  or `candidate_verdict` (PP, axis G: the candidate's own verdict). The mode must match the
  construct.
- Windows are in **seconds relative to the PNR on the original clock**; the Controller converts to
  frame pairs through `AlignmentSpec`. A scored window outside the compared window of the
  alignment mode is clipped and flagged `window_clipped`; a window whose clipped length cannot
  reach `min_samples` at the coarser side's sampling is rejected.
- `objects` name instances from the inventory (`label_trackId`) or bare labels when the Planner
  states the instance is immaterial (`instance: null`). The parser resolves synonyms with
  `TextMatcher` and records the resolution.
- At most `max_phenomena` (default 4), `max_checks` (default 8), `max_windows` (default 4).
- The `always_on` set (§3.4) is appended by the Controller with fixed weights; the Planner does
  not list it, and it does not count toward `max_phenomena`, `max_checks` or `max_windows`.
- Every check inherits its `level` (`semantic | dynamics | appearance`) from the metric manifest;
  the Planner cannot change it (an attempt is logged and ignored, like any capability field). The
  semantic level is a FIXED always-on RF phenomenon (`semantic_correspondence`, fixed mass 0.30,
  §5.6.4): the Planner neither plans nor weights it, and may add further semantic checks of its
  own inside its phenomena.

**Prompting.** System prompt = existing `SYSTEM_PROMPT` skeleton with the manifests and the
phenomenon table injected; user turn = video + description + PNR + inventory + comparison mode +
budget. Thinking on, `preset: thinking`, `max_new_tokens: 4096`. Few-shot examples: one per
dataset (oops fall, captaincook pour/spill, holoassist assembly, assembly101 insertion).

### 3.2 Reflector / Verifier

The Verifier appears in three places with the same two-stage protocol and different inputs:

| Where | Pair it sees | What its feedback is for |
|---|---|---|
| Phase A (refinement) | original vs each anchor (ceiling, floor_frozen, floor_mismatch) | task-scoped agenda corrections; the only Verifier output that can change a benchmark agenda, and only before the freeze |
| Phase B (candidate) | original vs candidate | reading the evidence; advisory reconciliation with the number; no agenda feedback |
| Phase C (diagnostic) | original vs candidate | candidate-scoped feedback and diagnostic checks; never enters benchmark scores |

**Two-stage protocol** (both stages are separate VLM calls; stage 1 is cached per check-hash and
reused):

1. **Blind observation.** The Verifier receives the check spec (what is being tested, on which
   instances, in which window), the evidence frames of both sides, and the distilled facts of both
   sides — **without** the metric score, the anchored value, the threshold verdict, or the
   sides' roles. Sides are presented as `A` and `B`; the assignment is randomised per call and
   recorded (`display_order`), so position bias can be audited (§6.5). Evidence ids shown in this
   stage are **blinded** (`A:…` / `B:…`, see "Evidence ids" below) and mapped back by the Controller after
   the call. The Verifier writes a structured observation: what it sees on each side within the
   window, citing the blinded evidence ids, plus a **stage-1 confidence** in its own reading —
   this is the confidence that §6.5 calibrates, because it is the one formed before any number
   was seen.
2. **Reconciliation.** The Verifier receives its own stage-1 observation plus the `CheckResult`
   (score, anchored score, floor, ceiling, status assigned by code, timing error where relevant).
   It states whether the number is consistent with its observation, and if not, a mechanism.

Nothing in this design assumes the perception pipeline behaves the same on original footage and on
generated artifacts; the Verifier is told the opposite — detector behaviour on generated frames is
one of the mechanisms it should look for.

**Evidence ids.** Every distilled fact is stored as a record
`{"eid": "orig:contact_detector:person_3__ground:t=0.63", "side": "orig", "tool": "contact_detector",
"objects": ["person_3", "ground"], "t_s": 0.63, "value": "onset EC"}`. In stage 1 the Controller
shows a **blinded** copy: the `side` field is withheld and the eid prefix is replaced by the
display letter (`A:contact_detector:person_3__ground:t=0.63`), using the same random assignment
as the frames; the mapping `A/B → orig/gen` is kept by the Controller and applied to the parsed
output before storage. Stage 2 and the anchor review see the unblinded ids. Citations in the
Verifier's output are eids; the parser drops any citation that is not an eid it was shown, and
drops any claim with no surviving citation. Free-text sentences that merely look factual carry no
weight.

**Output — `CheckFinding`** (Phase B). It contains **no score field**. Scores live in
`CheckResult`, which the Controller attaches (§3.3).

```jsonc
{
  "check_id": "c1",
  "display_order": "gen_left",             // A = gen, B = orig for this call
  "observation": {                          // stage 1; stored after the Controller mapped A/B back to orig/gen
    "orig": {"summary": "person leaves the rail and lands on the ground", "cites": ["orig:contact_detector:person_3__ground:t=0.63", "orig:object_tracker:person_3:t=0.50-1.30"]},
    "gen":  {"summary": "person drifts off-frame; no landing visible", "cites": ["gen:object_tracker:person_3:t=0.00-0.90", "gen:optical_flow_estimator:global:t=0.85"]},
    "instance_match": "matched",           // matched | unmatched_gen | unmatched_orig | ambiguous
    "confidence_stage1": 0.8               // formed before any number was shown
  },
  "reconciliation": {
    "agreement": "agree",                   // agree | disagree | cannot_tell
    "mechanism": null,                      // when disagree: detector_flood | label_swap | resolution_mismatch | generated_artifact | other
    "note": "The low contact score matches the absence of any landing."
  },
  "verdict_reading": "fail",                // the Verifier's reading; advisory, never used for eligibility
  "confidence_stage2": 0.85,                // after seeing the number; reported, not calibrated against
  "feedback": []                            // Phase B: always empty. Phase A / C: RefineFeedback / DiagnosticFeedback items
}
```

**Feedback items** (Phase A and Phase C only; closed vocabulary):

| `type` | Meaning | Allowed in |
|---|---|---|
| `missing_phenomenon` | the original contains a phenomenon the agenda does not test | A, C |
| `window_shift` | the scored window misses or dilutes the event, or lacks `min_samples` | A, C |
| `object_fix` | the check names the wrong / an untracked instance; the tools track it under another id | A, C |
| `collapsed_span` | anchors show ceiling − floor < `min_span` for this check on this segment | A (also computed by code; the Verifier may add a reason) |
| `unavailable_on_original` | the evidence the check needs is absent on the original side | A (also computed by code) |
| `weight_evidence` | the phenomenon is more / less central to what happens after the PNR than planned | A |
| `contested_result` | the number disagrees with the observation, with mechanism | B (recorded, advisory), C |
| `candidate_observation` | something specific to this candidate the agenda cannot settle | C only |

Rules:

- The Verifier never produces, copies or edits a number, and never assigns a status.
- A `contested_result` in Phase B is **advisory**: it is recorded in the report and feeds the
  adjudication queue (§3.3), it does not change eligibility or weight.
- Every feedback item must cite at least one eid; items without a surviving citation are dropped
  and logged.
- Phase A feedback is task-scoped by construction (the Verifier has only seen original-vs-anchor
  pairs). The parser rejects any Phase A item that references a candidate.

### 3.3 Orchestrator / Controller

Pure Python. Two benchmark phases plus the optional diagnostic phase.

```
PHASE A (per segment)
INIT ──► OBSERVE(r=0) ──► VALIDATE ──► RESOLVE_DEPS ──► EXECUTE on anchor pairs ──► CALIBRATE ──► VERIFY(anchors) ──► DIGEST ─┐
                              ▲                                                                                              │
                              │            REFINE(r+1): Planner(A^(r), calibration, feedback)                                 │
                              └───────────────────────────── yes ◄── refine_trigger? ◄───────────────────────────────────────┤
                                                                                                                             │ no / budget / converged
                                                                                      FREEZE(agenda_sha, evaluator_version) ◄┘

PHASE B (per candidate; agenda read-only)
LOAD frozen agenda ──► RESOLVE_DEPS ──► EXECUTE ──► CheckResult ──► STATUS (rule) ──► VERIFY stage 1 ──► VERIFY stage 2 ──► ASSEMBLE

PHASE C (per candidate; optional; diagnostic mode)
VERIFY(candidate feedback) ──► DIGEST ──► Planner diagnostic checks ──► EXECUTE + VERIFY ──► DiagnosticReport + proposals.jsonl
```

**Calibration (Phase A).** Every check in the agenda except the `deferred_calibration` ones
(whose policy is frozen unexecuted, see the status table) is executed on the ceiling pair and on
the floor pairs **of its construct**. The floors are defined per construct in
`configs/evaluation/agentic_calibration.yaml`; a check is never required to reject a floor that
its construct does not claim to detect:

| Construct | Ceiling | Floors (calibration only; disjoint from the validation corruptions of §6.5) |
|---|---|---|
| reference fidelity (RF) | original vs itself re-encoded | frozen last-context frame; generation from a mismatched segment (both exist today) |
| physical plausibility (PP) | original vs itself re-encoded (the check must pass on real footage) | targeted physical violations edited into the original's future: object deleted while occluded (permanence), abrupt scale jump on one instance (size constancy), track teleport (continuity), relation jump DC→NTPP without EC/PO (CNG legality) |
| visual / temporal quality (VQ) | original vs itself re-encoded | quality degradations of the original's future: injected flicker, hard cut at the PNR seam, dropped frames |
| conditioning adherence (CA) | **no text at Phase A.** The CA check specs and the calibration *policy* are frozen text-free: ceiling = "the candidate's own text vs the original future", floor = "the candidate's own text vs the mismatched-segment generation". The values are computed in Phase B per candidate from that candidate's text (§5.3, method-specific output). | — |

The check must separate the ceiling from **at least one** floor of its construct by ≥ `min_span`;
which floors it separates is recorded. From those runs the Controller computes, per check:
ceiling, floor values, span, whether `min_samples` was reached on the ceiling pair, and (for
instance-scoped checks) the instance-matching outcome on the ceiling pair. It sets a
*calibration status*:

| Status | Meaning | Scored in Phase B? |
|---|---|---|
| `discriminates` | span ≥ `min_span` on at least one construct floor, samples ok, instance matched where the scope requires it | yes, anchored |
| `ceiling_validated` | the construct has no floor videos yet (`floors_missing`), the check passes on the ceiling pair (value ≥ `ceiling_pass` for its metric, or verdict `consistent` for a skill), samples ok | yes, **unanchored** raw value, flagged `provisional` |
| `deferred_calibration` | the check's calibration needs an input that only exists per candidate — today only CA, whose ceiling and floor are "the candidate's own text vs the original future / vs the mismatched generation". Phase A freezes the spec and the policy **without executing** the check. | yes: Phase B first computes the candidate-specific ceiling/floor from that candidate's text, then evaluates. Missing text → `unavailable: missing_text`; span < `min_span` → `unresolved: collapsed_span_candidate`. The candidate-specific calibration is hashed as `ca_calibration_sha` and stored with the candidate, never with the shared segment anchors. |

| `not_applicable` | the phenomenon's subjects are absent from the original in the window — the phenomenon does not occur here | no |
| `unmeasurable` | the phenomenon may occur but this check cannot measure it on this segment; reason ∈ {`collapsed_span`, `insufficient_samples`, `unavailable_on_original`, `unmatched_on_ceiling`, `fails_ceiling`} | no |

The **usable** predicate, used identically by the refinement triggers, the freeze and Phase B:

```
usable(check) = calibration_status(check) ∈ {discriminates, ceiling_validated}
deferred(check) = calibration_status(check) == deferred_calibration      # counted as planned, calibrated per candidate
```

`not_applicable` and `unmeasurable` are kept distinct throughout (freeze, denominators, report):
the first says the question does not arise, the second says it arose and could not be asked.
These statuses are computed by code; the Verifier's anchor review can add reasons and propose
fixes but cannot override them.

`ceiling_validated` is the explicit path for constructs whose floors do not exist yet (PP and VQ
until Appendix A.5 item 13 is done). Such checks are scored on their **raw** metric value (no
anchoring is possible without a floor), every interval built from them carries
`provisional: true`, and the aggregate keeps provisional constructs in a separate table from
calibrated ones — a provisional PP interval and a calibrated PP interval never share a column. A
check that fails on the ceiling pair is `unmeasurable: fails_ceiling` whether or not floors exist.

**Refinement trigger (Phase A).** A new round starts when budget remains and any of:

| Trigger | Condition |
|---|---|
| dead mass | Σ phenomenon-weighted mass of checks that are neither `usable` nor `deferred` ≥ `refine.dead_mass` (default 0.25) — `ceiling_validated` checks are usable and never count as dead |
| missing phenomenon | any `missing_phenomenon` item with severity ≥ `refine.min_severity` (default 0.5) |
| structural fix | any `window_shift` / `object_fix` on a check whose phenomenon weight ≥ 0.15 |
| thin agenda | fewer than `min_valid_checks` `usable` checks (deferred CA checks are excluded from the count on both sides) |

Rounds stop at `max_refine_rounds` (default 2), when no trigger fires, or when the revised agenda
is unchanged in substance (same check set, weight L1 shift < 0.05). Only checks whose spec changed
are re-executed on the anchors.

**Freeze.** After the last round the Controller reserves each construct's fixed `always_on` mass,
rescales the Planner's phenomenon weights by the remainder (§5.3), writes the agenda with
`frozen: true`, its `agenda_sha256`, and the `evaluator_version` (§6.3). From this point the
agenda is read-only for that evaluator version. The freeze **asserts that every scored check —
Planner-proposed and fixed `always_on` alike — has a calibration record**; a check without one
cannot be frozen — for a `deferred_calibration` check that record is the frozen policy, not
values. The scored set is the `usable` checks plus the `deferred` ones; `ceiling_validated`
checks mark their construct `provisional`. Checks with any other status remain in the frozen
agenda with that status recorded and are **not scored**.
Their weight is removed from the planned denominator (§5.3) — the decision was made from the
original and the calibration videos before any candidate existed — but it is reported as two
separate quantities, `not_applicable_mass_c` and `unmeasurable_mass_c` (with reasons). If every
check of an `essential` phenomenon is `unmeasurable`, the segment carries
`essential_unmeasurable_c: true` for that construct; every candidate's report for that construct
is then `pass_blocked` (§5.3) and the segment is listed in the aggregate's calibration-gap table
rather than silently scored on what remained.

**Status assignment (Phase B, by versioned rule).** For each check on a candidate:

| Status | Rule |
|---|---|
| `not_applicable` | frozen at calibration (above). Never decided per candidate. |
| `unavailable` | a required cache is missing or the tool failed on either side (`tool_failure` / `missing_cache` recorded as the reason). |
| `observed` | the check produced a value with the evidence its **scope and construct** require (table below), meeting `min_samples`. Verdict by threshold on the anchored score (`pass ≥ 0.66`, `partial ≥ 0.33`, else `fail`), or on the raw value for `ceiling_validated` checks. `observed_failure` is `observed` with verdict `fail`. |
| `unresolved` | the evidence the scope requires exists on the original but the candidate side does not meet the rule: a required instance is `unmatched_gen` or `ambiguous`, `min_samples` not reached, or a skill returned indeterminate on the candidate side only. The check's weight becomes unresolved mass `U` (§5.3). |
| `not_comparable` | an RF check at the dynamics or appearance level gated off by a `different_outcome` semantic verdict (§5.6.4). Not missing evidence: the candidate was measured and shows a different event, so its detail fidelity is forfeited. Counts as 0 in both bounds; reported as `not_comparable_mass`. |

**Evidence required for `observed`, by scope and construct** (the eligibility rule dispatches on
both; global and candidate-only checks never require cross-video instance matching):

| Check type | Sides needed | Instance matching | Value that enters the score |
|---|---|---|---|
| RF metric, `scope: instance` / `instance_pair` | per manifest `sides` (all RF metrics: both) | required (`matched`) | anchored paired metric |
| RF metric, `scope: label` / `label_pair` / `set` | both | label-level only (today's behaviour), recorded as `label_level` | anchored paired metric |
| RF metric, `scope: global` (camera, V-JEPA) | both | none | anchored paired metric |
| RF skill (axis I agreement) | both | as the skill's scope requires | `_compare_verdicts` outcome: 1 agree / 0 disagree; `None` → `unresolved` |
| PP skill (axis G pass rate) | **candidate only** | none across videos; the instance must exist on the candidate side (else `unresolved`) | the candidate's own verdict: 1 consistent / 0 violated; indeterminate → `unresolved` |
| PP metric, H_internal | candidate only | none | anchored (or raw if provisional) legality score |
| VQ metric | **per manifest `sides`** — construct does not determine data dependencies: A.`quality_absolute` candidate only; A.`quality_retention` both; L.`clip_adjacent_jump_match` and the two long-range drift matches **both** (the original's own statistic is the normaliser, `axis_l_consistency.py`); J.`boundary_lpips` / `boundary_change` the seam triple (last context frame, first generated frame, first original future frame) from the paired `pixel_metrics` cache | none | anchored (or raw if provisional) quality value |
| CA metric (`deferred_calibration`) | both, plus the candidate's own anticipated text | none | F metric anchored against the candidate-specific ceiling/floor computed in Phase B |

The `sides` field of the metric manifest (§5.1) is the single source of this column; the
Controller resolves caches per side from it and never infers sides from the construct.

The same skill can appear under RF and under PP in one agenda (for example `object_permanence`
as I.`verdict_agreement` and as a G pass-rate check); they are different checks with different
constructs, evidence rules and values, and the agenda names which one it wants.

**Absence is not automatically a failure and not automatically an exemption.** When an instance
that is present in the original window is not detected in the candidate window, exactly one check
is allowed to read that as an observed outcome: a *presence check* on that instance
(`C.object_presence_f1` or `C.visibility_agreement`, `scope: instance`) if the frozen agenda
contains one. Every other check that depends on that instance becomes `unresolved`. If the agenda
has no presence check for the instance, all dependent checks are `unresolved` and the report flags
`presence_untested`. This prevents a detector miss from being scored as physics and prevents a
vanished object from being scored as missing evidence.

**Adjudication.** `contested_result` items and `ambiguous` instance matches go to an adjudication
queue. An adjudication procedure (an independent second judge with swapped display order, or
offline adjudication) can change a check's status between `observed` and `unresolved`, never its value.
Adjudication decisions are written to `adjudications_<evaluator_version>.json`, hashed into the
compat key (§6.3), and applied identically on re-runs. Until adjudicated, the Verifier's
disagreement is advisory only and the code-assigned status stands.

**Essential phenomena.** If any phenomenon marked `essential: true` has all its checks
`unresolved` or `unavailable` on a candidate, or was `essential_unmeasurable` at the freeze, the
candidate's construct score for that construct is reported with `pass_blocked: true` and its
interval, never as a clean pass. The paper table shows the interval and the flag, not a point
value.

**Diagnostic phase (C).** Enabled with `agentic.mode: diagnostic` on top of a completed Phase B.
The Verifier re-reads the candidate's findings and emits `candidate_observation` and
`missing_phenomenon` items; the Planner proposes up to `max_diagnostic_checks` additional checks;
they are executed and verified with the same machinery and written to a `DiagnosticReport` that
is never merged into the benchmark report. Items that a reviewer accepts are appended to the
segment's `proposals.jsonl` for the next benchmark version's Phase A (they are then re-derived from
the original and anchors like any other check, not imported as-is).

**Experimental adaptive mode.** The r2 design (candidate-driven re-planning with closure) can be
kept as `agentic.mode: adaptive_experimental` for research on whether adaptation helps. If it is
ever used to produce a score, the report must record the **candidate cohort** (every candidate that
took part in closure, in processing order), and the run must include the order- and
addition-sensitivity tests of §6.5. Its scores never appear in a table with benchmark-mode scores.

**Responsibilities**

| Responsibility | Mechanism |
|---|---|
| Tool dependencies | Kahn topological sort from `orchestrator.py` over the *read* dependency set (Appendix A.3, column 3), not the declared one; cache names resolved through the alias map |
| Windowed, instance-scoped execution | builds a `CheckContext` (§5.2): scored window, evidence-context window, instance allow-list, cross-video instance matching with outcomes |
| Calibration + freeze | as above; per-construct floors from `agentic_calibration.yaml`; fixed-mass reservation and Planner-weight rescaling at the freeze |
| Status assignment | versioned rule set `status_rules_v1` (§6.3); every decision logged with the numbers that fired it |
| Budget | counts VLM calls (2 per check in Phase B, plus retries), refinement rounds, anchor executions, wall-clock and GPU tool seconds |
| Adjudication queue | as above |
| Fallback | if the Planner fails twice in a round, the previous agenda stands; if that happens at round 0, the segment is marked `agenda_failed`, its candidates are scored with the **full-axes** path (`score_video_pair`) and reported in a separate column flagged `fallback` — never in the agentic aggregate (§6.4) |
| Caching | agendas and calibration per segment; results, findings and reports per candidate; see §7 |
| Logging | one JSONL per phase per subject with every prompt, raw response, parsed object, digest, trigger evaluation, status decision and execution timing |

### 3.4 Phenomenon → check mapping (the "which tool for which content" table)

This table is what gives the design its point: the Planner ranks *phenomena*, the table gives the
verifiable *checks* for each, their construct, and their dependency group. It is injected into the
Planner prompt and used by the parser to fill defaults when the Planner names a phenomenon without
a full check.

All metric, skill and cache names below exist in the code today (verified against Appendix A;
metric names are the keys of `axis_metric_weights` in
`configs/evaluation/scoring_weights_v4_anchored.yaml`). Skills marked † are parameter-only
(Appendix A.3) and are **not** in the v1 Planner vocabulary. Constructs: **RF** reference fidelity,
**PP** physical plausibility, **VQ** visual/temporal quality, **CA** conditioning adherence.

| Phenomenon type | Typical trigger | Primary checks (construct) | Dependency group | Cache dependencies (step) |
|---|---|---|---|---|
| `contact_event` | hit, land, catch, place, touch | E.`contact_event_score`, E.`contact_f1`, E.`event_order_score` (RF) · G pass rate / I.`verdict_agreement` via skill `spatiotemporal_continuity` (PP / RF) | `contact_detector:<pair>` | `object_detector` (2), `depth_estimator` (3), `contact_detector` (6) |
| `loss_of_support` / `fall` | fall, tip, slip, drop, collapse | D.`motion_profile_correlation`, D.`ade_2d` on the falling instance (RF) · D.`pose_fidelity` / `pose_pck` when a person falls (RF) · skill `support_relation`† once a parameter deriver exists (PP) | `object_tracker:<instance>`, `vitpose_poses:<instance>` | `object_tracker` (2), `motion_estimator` (6), `vitpose_poses` (5) |
| `containment` / `pour` / `insert` | pour, fill, put in, insert, spoon | H_paired.`rcc8_trajectory_similarity` on the pair (RF) · E.`rcc8_frame_agreement` (RF) · I.`topology_forecast_agreement` via skill `topological_forecasting` (RF) · H_internal.`cng_transition_legality` on the pair (PP) · skill `container_affordance`† once a deriver exists (PP) | `spatial_relation:<pair>` | `spatial_relation` (6), `scene_graph_builder` (6), `object_tracker` (2) |
| `object_permanence` / `occlusion` | goes behind, hidden, covered | G pass rate via skills `object_permanence`, `solidity_violation` (PP) · I.`verdict_agreement` of the same (RF) · C.`visibility_agreement` (RF, presence check) | `object_tracker:<instance>` | `object_tracker` (2), `point_tracker` (8), `depth_estimator` (3) |
| `state_change` (cut, break, melt, mix) | cut, crack, mix, whisk, break | C.`object_presence_f1` on the affected labels (RF, presence check) · B.`frame_caption_agreement` in the window (RF) · E.`scene_graph_triple_f1`, E.`scene_graph_vlm_f1` (RF) | `object_detector:<label>`, `frame_captioner`, `scene_graph_builder:<pair>` | `frame_captioner` (11), `scene_graph_builder` (6), `scene_graph_builder_vlm` (10) |
| `rigid_motion` / `throw` / `roll` | throw, roll, slide, swing | D.`track_similarity`, D.`ade_2d`, D.`fde_2d` on the instance (RF) · D.`motion_profile_correlation` (RF) · G pass rate via skill `size_constancy` (PP) | `point_tracker:<instance>`, `object_tracker:<instance>` | `point_tracker` (8), `optical_flow_estimator` (9), `depth_estimator` (3) |
| `human_action` (whole-body) | jump, climb, kick, reach | D.`pose_fidelity`, `pose_pck`, `pose_oks` (RF) · C.`geometric_agreement` on the person instance (RF) | `vitpose_poses:<instance>` | `vitpose_poses` (5), `object_detector` (2) |
| `camera_motion` | egocentric datasets, pans | D.`camera_agreement`, `camera_rotation_geodesic`, `global_motion_ratio` (RF) | `scene_flow_estimator:global`, `optical_flow_estimator:global` | `scene_flow_estimator` (13), `optical_flow_estimator` (9) |
| `identity_persistence` | long horizons, plugin runs | L.`clip_longrange_drift_match`, L.`vjepa2_longrange_drift_match` (VQ) | `clip_extractor:global`, `vjepa2_extractor:global` | `clip_extractor` (14), `vjepa2_extractor` (21) |
| `material_behaviour` | liquid, cloth, glass | I.`material_consistency` via skill `material_consistency` (RF) · C.`material_agreement` (RF) | `material_classifier:<instance>` | `material_classifier` (7), `contact_detector` (6) |
| `depth_layout` | in front of, behind, stacking | I.`depth_ordering_concordance` via skill `depth_ordering` (RF) · C.`size_3d_agreement` (RF) | `depth_estimator:<set>`, `boxer_3d_obbs:<instance>` | `depth_estimator` (3), `boxer_3d_obbs` (4) |
| `conditioning` (textual-anticipation cells only) | — | F.`prompt_adherence_gen`, F.`conditioning_realisation` (CA) — spec and calibration policy frozen **without** any text; the candidate's own anticipated text is supplied only in Phase B, so CA is a **method-specific** output (§5.3). F.`prompt_correctness_orig` scores the anticipation *text* against the original future and is a property of the anticipation method, not the generator: it is reported with the anticipation results (`setup/TEXTUAL_ANTICIPATION_SCORING.md`), not here. | `clip_extractor:global` | `clip_extractor` (14), the candidate's anticipation JSON (Phase B only) |

**Fixed `always_on` set** (appended by the Controller to every agenda, not chosen by the Planner
and not counted toward the Planner's limits; the only definition of `always_on` in this document).
Each construct has a **fixed mass** `f_c` reserved before the Planner's weights are applied; the
Planner's phenomenon weights (which sum to 1 over its own phenomena) are rescaled by `1 − f_c` at
the freeze.

| Construct | Fixed mass `f_c` | Fixed phenomenon / checks | Relative weights inside the fixed mass | Planner share |
|---|---|---|---|---|
| PP | 0.45 | `topology_legality` (0.2): H_internal.`cng_transition_legality`, compared window, all tracked pairs · `artefacts` (0.8, §5.7): M.`unexplained_entry_rate`, M.`unexplained_exit_rate`, M.`shape_stability`, M.`colour_stability`, M.`motion_smoothness`, compared window, all tracks | 0.2 / 0.8; 0.2 each inside `artefacts` | 0.55 |
| VQ | 0.60 if the Planner adds `identity_persistence`, else 1.00 | `base_quality`: A.`quality_absolute` (whole generated clip), J.`boundary_lpips` (the PNR seam), L.`clip_adjacent_jump_match` (compared window) | 0.50 / 0.25 / 0.25 | 0.40 or 0 |
| RF | 0 (the fixed SEMANTIC level reserves 0.30 inside RF, §5.6.1) | — | onsets 0.20 · relation change 0.28 · trajectory 0.25 · **end pose 0.20** · caption 0.07 | 1.00 |
| CA | 1.00 (textual-anticipation cells only) | `conditioning`: F.`prompt_adherence_gen`, F.`conditioning_realisation` — text-free spec; values computed per candidate in Phase B | 0.60 / 0.40 | 0 |

The `f_c` values and relative weights live in `configs/evaluation/agentic_always_on.yaml` and are
part of `evaluator_version`.

The table is a YAML file (`configs/evaluation/agentic_phenomena.yaml`) so it can be edited without
touching prompts. It must be regenerated whenever Appendix A changes.

---

## 4. Control flow in detail

### 4.1 Phase A — per segment

```python
def build_agenda(seg, cfg) -> FrozenAgenda:
    calib_pairs = load_calibration_pairs(seg, cfg.calibration)   # ceiling + floors per construct (agentic_calibration.yaml)
    agenda = validate_agenda(
        planner.observe(seg.video, seg.description, seg.pnr, seg.inventory, manifests, cfg.budget), seg)
    if agenda.n_valid < cfg.min_valid_checks:
        agenda = validate_agenda(                          # one retry on validation errors only; the retry is validated too
            planner.observe(..., feedback=agenda.warnings), seg)
    if agenda.n_valid < cfg.min_valid_checks:
        return FrozenAgenda.failed(seg, reason="agenda invalid")     # candidates go to the fallback column

    agenda = validate_agenda(agenda.with_fixed(cfg.always_on, seg), seg)   # append the fixed set BEFORE calibration;
                                                                           # fixed checks are validated like any other
    calib, reviewed, anchor_findings = {}, set(), {}
    for r in range(cfg.max_refine_rounds + 1):
        for c in agenda.checks:                            # Planner checks AND fixed checks
            if c.hash not in calib:                        # execute only checks whose spec is new or changed
                if c.calibration == "deferred":            # CA: freeze the policy, execute nothing (needs candidate text)
                    calib[c.hash] = CalibrationRecord.deferred(c, policy=cfg.calibration[c.construct])
                    continue
                calib[c.hash] = calibrate_check(c, calib_pairs[c.construct])   # → calibration status + values
            if c.hash not in reviewed and not calib[c.hash].deferred:   # two-stage anchor review, once per check hash
                obs = verifier.observe_blind(c, evidence(calib_pairs[c.construct], c))
                anchor_findings[c.hash] = verifier.review_anchor(c, obs, calib[c.hash])
                reviewed.add(c.hash)
        digest = digest_feedback(anchor_findings, agenda, seg)   # task-scoped by construction; validate eids, dedupe, severity
        if r == cfg.max_refine_rounds or not refine_trigger(agenda, calib, digest, cfg.refine):
            break
        revised = validate_agenda(planner.refine(agenda, calib, digest, cfg.budget), seg, based_on=agenda)
        revised = revised.with_fixed(cfg.always_on, seg)   # the Planner cannot drop or re-weight fixed checks
        if revised.n_valid < cfg.min_valid_checks or revised.substantially_equal(agenda):
            break                                          # keep the last valid agenda
        agenda = revised

    assert all(c.hash in calib for c in agenda.checks)     # every check, fixed ones included, has a calibration record
    return freeze(agenda, calib, evaluator_version=cfg.evaluator_version)
    # freeze: reserve fixed mass, rescale Planner weights, select scored set (usable ∪ deferred),
    #         fix not_applicable / unmeasurable mass, flag essential_unmeasurable and provisional constructs
```

### 4.2 Phase B — per candidate

```python
def evaluate_candidate(frozen, gen_dir, seg, cfg) -> AgenticReport:
    results, findings = {}, {}
    cand_text = load_anticipation_text(gen_dir)            # the candidate's OWN text; used only by deferred (CA) checks, only here
    ca_calib = {}                                          # candidate-specific calibration; hashed separately (ca_calibration_sha)
    for check in frozen.scored_checks():                   # usable ∪ deferred
        if frozen.calib[check.hash].deferred:
            if cand_text is None:
                results[check.hash] = CheckResult.unavailable(check, reason="missing_text"); continue
            ca_calib[check.hash] = calibrate_deferred(check, seg, cand_text, cfg.calibration["CA"])   # ceiling/floor from this text
            if ca_calib[check.hash].span < cfg.anchors.min_span:
                results[check.hash] = CheckResult.unresolved(check, reason="collapsed_span_candidate"); continue
        ctx = build_check_context(seg.orig_dir, gen_dir, seg, check, sides=check.sides,
                                  text=cand_text if check.construct == "CA" else None)
        res = execute_check(ctx, check, anchors=ca_calib.get(check.hash) or frozen.calib[check.hash])
                                                           # CheckResult: value, anchored (or raw if provisional), timing fields, samples, match
        res.status = assign_status(res, frozen, cfg.status_rules)        # dispatches on scope + construct (§3.3)
        results[check.hash] = res
        obs = verifier.observe_blind(check, evidence(ctx))               # stage 1, randomised display order
        findings[check.hash] = verifier.reconcile(check, obs, res)       # stage 2, advisory
    apply_adjudications(results, load_adjudications(cfg.evaluator_version))
    ca_sha = save_ca_calibration(gen_dir, frozen.agenda_sha256, ca_calib)   # ca_calibration_<agenda_sha>.json; None when no CA checks
    return assemble(frozen, results, findings, seg, gen_dir, cfg, ca_calibration_sha=ca_sha)
                                                           # construct intervals, coverage, masses, flags, provenance hashes
```

### 4.3 Phase C — per candidate (diagnostic mode)

```python
def diagnose_candidate(report, frozen, gen_dir, seg, cfg) -> DiagnosticReport:
    fb = verifier.candidate_feedback(report, evidence_all(seg, gen_dir))   # candidate_observation, missing_phenomenon
    digest = digest_feedback(fb, seg, scope="candidate")
    extra = planner.diagnose(frozen, digest, cfg.max_diagnostic_checks)
    extra = validate_agenda(extra, seg, diagnostic=True)
    diag_results = {c.hash: execute_check(build_check_context(..., c), c) for c in extra.checks}
    diag_findings = {h: verifier.reconcile(c, verifier.observe_blind(c, ...), r) for h, (c, r) in ...}
    write_proposals(seg, extra, digest)                    # proposals.jsonl for the next benchmark version
    return DiagnosticReport(extra, diag_results, diag_findings)    # separate file; never merged into the benchmark report
```

### 4.4 Missing caches

Default: `compute_missing: false`. A check whose required cache is missing on either side gets
`status: unavailable` with reason `missing_cache` (or `tool_failure` when the cache exists but the
metric raised). Its weight stays in the planned denominator as uncovered mass; the report lists
which `run_tools` steps would unblock it. With `compute_missing: true` the Controller calls the
relevant step for that single video through the `run_tools` entry points (for the VLM-session
steps this means a `run_tools` invocation with a loaded VLM, Appendix A.5). Anchor caches must
exist before Phase A; Phase A refuses to run without them.

### 4.5 Budget defaults and cost

| Knob | Default | Notes |
|---|---|---|
| `max_phenomena` / `max_checks` / `max_windows` | 4 / 8 / 4 | agenda size after validation |
| `max_refine_rounds` | 2 | Phase A only |
| `refine.dead_mass` / `refine.min_severity` | 0.25 / 0.5 | Phase A triggers |
| `min_valid_checks` | 3 | below this → one retry, then `agenda_failed` |
| `verifier_frames` | 6 aligned pairs per side | plus overlays |
| `planner_fps` | 2 | `generate_from_video(fps=)` |
| `max_diagnostic_checks` | 3 | Phase C |
| `verifier_retries` | 1 | per stage, on parse failure |

**Cost accounting per segment** (VLM calls, before retries):

| Phase | Calls |
|---|---|
| A | 1 Planner + up to `max_refine_rounds` Planner refinements + **2** anchor-review calls (blind observation + review) per distinct check hash; calibration **executions** are (1 ceiling + floors of the construct) × distinct check hashes (deterministic, CPU/GPU-light on cached facts) |
| B, per candidate | 2 × scored checks (blind + reconcile) |
| C, per candidate (optional) | 1 feedback + 1 Planner + 2 × diagnostic checks |

No claim is made here about the agentic layer's cost relative to a perception step. The GPU pilot
(Appendix A.5, item 10) measures wall-clock and GPU seconds per segment and per candidate
for Phases A and B, including retries and anchor execution, and those measurements replace this
paragraph.

---

## 5. Scoring integration

### 5.1 Metric manifest (new)

A machine-readable list of every metric the Planner may name, generated from the axis modules and
the weights profile, with the temporal and object contract made explicit:

```yaml
- name: contact_event_score
  axis: E
  construct: reference_fidelity          # reference_fidelity | physical_plausibility | visual_quality | conditioning_adherence
  kind: paired
  needs: [object_detector, depth_estimator, contact_detector]
  sides: both                            # both | candidate | seam — which videos' caches the metric reads; independent of construct
  calibration: anchored                  # anchored | deferred (per-candidate input, e.g. CA text)
  scope: instance_pair                   # instance | instance_pair | label | label_pair | set | global
  temporal_support: window_with_context  # window | window_with_context | whole_clip
  context_before_s: 0.3
  context_after_s: 0.3
  min_samples: 4
  alignment_policy: event                # frame | event | dtw
  reports_timing: true                   # emits timing_error_s / order_reversed alongside the score
  dependency_group_key: contact_detector # combined with the objects to form the check's dependency_group
  answers: "does the original's contact between A and B happen in the generation, and when"
  flat_by_default: false
```

`temporal_support: whole_clip` marks metrics that cannot answer a window-specific question from
the cached representation (video-level captions, material and 3D-size agreement, whole-clip VBench
dimensions, mean-pooled V-JEPA distance). The parser rejects a windowed check on such a metric;
they can only be planned with `window: full`. `flat_by_default: true` marks metrics the v4 review
found uninformative when applied globally; they remain nameable because a windowed, scoped
instance may still discriminate, and calibration (§3.3) decides per segment.

### 5.2 Windowed, instance-scoped execution

**Scored window vs evidence context.** A `CheckContext(VideoPairContext)` carries two windows:
the *scored window* (the frame pairs whose values enter the score) and the *evidence-context
window* (scored window extended by `context_before_s` / `context_after_s`), from which derived
quantities are computed. Velocity, acceleration and jerk are computed on the context window and
then sampled inside the scored window; occlusion skills read tracks from before the disappearance
to after the reappearance even when only the occluded interval is scored; contact onset detection
looks back into the context so an onset at the window's first frame is not mistaken for a
pre-existing contact. `min_samples` is checked on the scored window at the coarser side's sampling
(`frame_interval`); below it the check is `unresolved`, not scored on a handful of frames.

**Instances, not labels.** Object tracker caches key tracks as `label_trackId`. The context
carries `instance_allow` (track ids on the original side) and performs explicit **cross-video
instance matching** for each: Hungarian matching within the label class on the first
`context_before_s` of the scored window (IoU and normalised centre, as `axis_c` does today), with
outcome `matched` / `unmatched_gen` / `unmatched_orig` / `ambiguous` (two candidates within the
matching margin). The outcome is part of `CheckResult` and drives status (§3.3). Label-level
metrics (`scope: label`) keep today's bare-label behaviour and say so in the manifest; the Planner
is told that they cannot distinguish two cups or two people.

**Timing is reported, never hidden by alignment.** For `alignment_policy: event` the Controller
matches events chronologically within `contact_onset_tolerance_s` as today, and `CheckResult`
carries `timing_error_s` (signed, generated minus original) and `order_reversed` (bool) next to
the score. For `alignment_policy: dtw` the warped score and the unwarped score are both kept, and
their gap is reported as `tempo_gap`. Narrowing a window is not treated as a solution to "right
physics, wrong tempo"; the timing fields are.

Axis functions are updated to consult `ctx.instance_allow` / `ctx.pair_allow` and the two windows
(`None` keeps today's behaviour). `AlignmentSpec` gains `window_end_gen` and
`context_bounds`. Skills are called through `SkillInput(parameters=check.params, facts=context_facts)`
with facts sliced to the evidence-context window and re-keyed by instance id.

### 5.3 Construct-separated scores with intervals

**Weights.** Within each construct `c` the frozen agenda gives, after the fixed-mass reservation
of §3.4, phenomenon weights `W_p` that sum to 1 over all phenomena of `c` (fixed and Planner's:
`W_p = f_c · r_p` for a fixed phenomenon with relative weight `r_p`, `W_p = (1 − f_c) · w_p` for a
Planner phenomenon with Planner weight `w_p`). Within a phenomenon the Planner assigns a weight
`u_g` per dependency group (sum 1 over the groups of `p`) and, inside each group, a weight `m_i`
per member check (sum 1 over the members of `g`), so the effective check weight is
`v_i = u_g · m_i`. Adding a check to a group splits `u_g` among more members; adding a group to a
phenomenon splits `W_p`; neither increases the phenomenon's influence, and agreement among members
of one group (same upstream detector on the same instances) is never counted as independent
corroboration because their combined mass is bounded by `u_g`.

**Per check.** Each check `i` (status `x_i`, value `s_i`) yields one contribution and at most one
uncertainty term, all carrying its own effective weight. `s_i` is dispatched by construct and kind
(§3.3, evidence table): an anchored metric value (raw when `provisional`); for an RF skill check
the original/candidate agreement `1 / 0` from `_compare_verdicts`; for a PP skill check the
**candidate's own** verdict `1 consistent / 0 violated` — never an agreement value:

```
obs_i  = W_p · v_i · s_i   if x_i = observed     else 0
unr_i  = W_p · v_i         if x_i = unresolved   else 0
una_i  = W_p · v_i         if x_i = unavailable  else 0
```

Members of a group are rolled up by **summing** these per-check terms (so a group with one
observed member and one unavailable member contributes the observed member's `obs` and keeps the
other member's mass in `una` — no member's mass is discarded and no average silently re-weights
the members). Group roll-ups are reported for interpretability; they are not a separate
computation.

**Per candidate, per construct:**

```
planned_c    = Σ_{p∈c} W_p · Σ_{i∈p, scored at freeze} v_i           # 1 − not_applicable_mass_c − unmeasurable_mass_c
S_c          = Σ_i obs_i
U_c          = Σ_i unr_i                                              # unresolved mass (evidence exists on the original; candidate side undecidable)
V_c          = Σ_i una_i                                              # unavailable mass (missing cache / tool failure on either side)
N_c          = Σ_i nc_i                                               # not-comparable mass: RF detail checks forfeited by a different_outcome verdict (§5.6.4)
lower_c      = S_c / planned_c                                        # LOWER BOUND: every non-observed check counted as 0
upper_c      = (S_c + U_c + V_c) / planned_c                          # UPPER BOUND: unresolved / unavailable counted as 1; not-comparable stays 0
interval_c   = [ lower_c , upper_c ]
coverage_c   = (planned_c − U_c − V_c) / planned_c                    # observed share of the planned denominator (forfeited mass IS covered)
```

There is no point estimate. `lower_c` is the number to sort by when a single value is needed,
and it is labelled a lower bound wherever it appears. Unresolved and unavailable mass are kept
separate in the report (`unresolved_mass_c`, `unavailable_mass_c`, each with per-check reasons)
because they call for different remedies — adjudication or a presence check for the first, a
`run_tools` step for the second — but both widen the interval: neither is evidence of failure.

The denominator is the **planned** mass, fixed at the freeze. A check whose evidence vanishes on
one candidate does not hand its weight to the checks that survived. The example that motivated
this rule: two equal checks at 0.9 and 0.1 give [0.5, 0.5]; if the second becomes unresolved or
unavailable the report reads [0.45, 0.95], coverage 0.5 — not 0.9.

**Degenerate cases.** `planned_c = 0` (no scored phenomenon in the construct on this segment,
whether `not_applicable` or `unmeasurable`) → the construct is absent for the segment (`None`),
not 0 and not 1, with the two masses reported. `coverage_c = 0` → `interval_c = [0, 1]`,
`lower_c = 0`, and the candidate is flagged `no_evidence` for that construct.

**Essential phenomena** (§3.3): if an essential phenomenon has no `observed` group,
`pass_blocked_c: true`.

**Outputs per candidate** (all reported; none combined by default):

| Output | Construct | Notes |
|---|---|---|
| `interval_rf` = [`lower_rf`, `upper_rf`], `coverage_rf`, `unresolved_mass_rf`, `unavailable_mass_rf` | reference fidelity | paired metrics + paired skill agreement (axis I) |
| `interval_pp`, `coverage_pp`, masses | physical plausibility | reference-free skills on the candidate (axis G), RCC-8 legality (H_internal); a candidate on a different but lawful trajectory scores low here only if it breaks a law |
| `interval_vq`, `coverage_vq`, masses | visual / temporal quality | the fixed VQ set + `identity_persistence` when planned |
| `interval_ca`, `coverage_ca`, masses | conditioning adherence | textual-anticipation cells only; computed from the **candidate's own** anticipated text under the frozen text-free policy. **Method-specific**: it says how well this generator realised this method's text, and is reported per (anticipation method, generator) — never as a shared-task comparison across anticipation methods, and never in the same column as RF/PP/VQ. |
| `provisional_c` | per construct | true when the construct's scored checks include `ceiling_validated` ones (floors missing); provisional and calibrated intervals are tabulated separately |
| `not_applicable_mass_c`, `unmeasurable_mass_c`, `essential_unmeasurable_c` | per construct | frozen at calibration; identical for every candidate of the segment |
| per-phenomenon and per-group roll-up | — | `p2: [0.21, 0.21] observed_failure`, `p1: [0, 1] unresolved (person_3 unmatched_gen)`, … — the interpretable unit |
| per-check `CheckResult` + `CheckFinding` | — | value, anchored value, floor, ceiling, status + reason, timing fields, instance match, Verifier observation, reconciliation, display order |
| `verifier_confidence_stage1_mean`, `contested_count` | — | reported, not multiplied in |
| `agenda_sha256`, `evaluator_version`, `adjudications_sha256` | — | reproducibility contract (§6) |

**Combined score.** No composite is defined in this document. A combined number may be published
only when calibrated against held-out labels of a clearly specified objective (for example "which
continuation is the more faithful?" versus "which is the more physically plausible?") on held-out
data (§6.5), with the fit's version in `evaluator_version`. Dimension-specific reporting with
per-dimension validation is the approach VBench takes and the one this evaluator follows.

**Across candidates and segments.** All candidates of a segment share the frozen agenda, so
within-segment comparisons (zero-shot vs textual-anticipation, plugin cells, models) are on identical
checks. Across segments, agendas differ by construction; the aggregate report gives per-dataset
means of `lower_c` and of interval width with bootstrap CIs resampled at the **source-video**
level (§6.5) and, preferably, feeds the per-pair construct intervals into the pairwise
Bradley–Terry driver (`scripts/run_pairwise_bt.py`) with a three-way outcome per comparison:

| Outcome | Rule (evaluated in this order; the rules are mutually exclusive) |
|---|---|
| **abstain** (coverage) | either candidate has `coverage_c < min_compare_coverage` (default 0.8), or the construct is `provisional` on one side only |
| **A wins** | `lower_A > upper_B + JND` (every value A could have exceeds every value B could have by more than the JND); **B wins** symmetrically |
| **tie** | the whole possible difference lies within ±JND: `upper_A − lower_B ≤ JND` and `upper_B − lower_A ≤ JND` |
| **abstain** (uncertainty) | anything else — the possible difference straddles the JND on at least one side |

`JND` is the construct's anchor JND for the segment (`min_jnd` floor). With two fully observed
values 0.50 and 0.51 and JND 0.02, only the tie rule fires; with 0.50 and 0.60, only the win rule.

Abstained comparisons are excluded from the Bradley–Terry fit and counted per candidate
(`abstain_rate`), so a candidate with no evidence neither wins, loses nor ties — it is reported
as unevaluated. Uncertainty is never read as equality.

**Fallback scores** (§6.4) are reported in their own column and are never aggregated with agentic
scores.

### 5.4 Anchors

Anchoring is kept and gains a second role. Anchor caches are ordinary video caches, so a check
executed on (original, anchor) yields the check's floor/ceiling **for that scored window and
instance set**, and the calibration status of §3.3. Floors are per construct (§3.3): the existing
frozen-frame and mismatched-segment videos remain the RF floors; PP gets **cache-edited** floors
(§5.7: the ceiling's own caches with one violation written in, `scripts/build_artefact_floors.py`)
and VQ gets edited-original floor videos built by an extension of `scripts/build_anchor_videos.py`
(Appendix A.5, item 13). The
anchored value of a check uses the ceiling and the floors of **its** construct only. Because the
agenda is per segment, the calibration runs happen once per distinct check hash. `min_span` /
`min_jnd` semantics are unchanged. Calibration videos must not double as validation evidence: the
corruption types used as floors here are disjoint from the held-out corruption set of §6.5.

### 5.5 Alignment modes

`future_only` (open-source) and `full_video` (closed) are honoured as today; windows with
`ref: pnr` map into both modes through `AlignmentSpec.pnr_gen_frame`. Pre-PNR scored windows are
only meaningful in `full_video` mode (in `future_only` the context is a copy); the Controller
clips them and the Planner is told the mode. Evidence-context windows may extend into the copied
context in `future_only` mode (that is what it is for), but nothing inside the copied context is
ever scored.

---

### 5.6 Semantic-first evaluation under tempo differences (r3.9 design update)

**Problem.** A generation can play the same event slower or faster than the original, and it can
depict a different event altogether. The design so far handles neither at the agenda level:

- windows are given in seconds after the PNR on the original clock and mapped into the
  generation by the fps ratio alone (§5.2), so a slower generation has its events fall outside the
  windows meant for them, and per-frame metrics compare the wrong moments;
- tempo tolerance exists only inside individual metrics (DTW on motion profiles, onset tolerance
  on contacts, run-length edit distance on RCC-8 trajectories); `alignment_policy` records an
  intent but nothing estimates the tempo;
- every check runs unconditionally, so appearance and flicker comparisons happen at aligned
  times even when the generation shows a different outcome, where comparing boxes or pixels at
  the same timestamp measures nothing.

**Principle.** Establish *what happened* before measuring *how it looked*. Evaluation proceeds in
three levels; each level's result conditions the next.

| Level | Question | Time handling | Evidence |
|---|---|---|---|
| **semantic** | does the generation depict the same event and outcome as the original? | tempo-agnostic: order and set comparisons over the whole compared future | whole-future captions, the set and order of contact events, scene-graph triplet sets, CLIP / V-JEPA trajectory matching under DTW |
| **dynamics** | do the objects move and interact the way they did? | warped: the estimated tempo warp maps original-clock windows onto the generation; timing error reported separately | motion profiles, contact onsets, RCC-8 trajectories, skills |
| **appearance** | do the objects look and persist the way they did? | warped | instance geometry, pose, materials, presence, pixel fidelity |

Physical plausibility (PP) and visual/temporal quality (VQ) are reference-free and run at every
level regardless of the semantic verdict: a flicker or a physics violation is meaningful whatever
the outcome. Only reference-fidelity (RF) checks at the dynamics and appearance levels are gated.

**5.6.1 Semantic correspondence (level S).**

> **End pose (r3.21).** E.`end_pose_agreement` — **plannable, deliberately not in the fixed set**
> (see the fifteenth review) — measures the posture the FOCAL actor ends in. Per side, the largest track of the Planner's focal class (`person` by default) inside the
> compared future contributes the median of `log(w/h)`, `h/H`, `cy/H` and `y1/H` over the last
> `end_pose_tail_s` (0.2 s, at least 3 samples) — a tail in seconds, because "how it ended" is a
> moment, and a fraction of a 10 s future would average over seconds of action. The score is the
> weighted mean of `exp(-|Δ| / scale)` per feature (aspect 0.50, height 0.20, centre-y 0.15,
> bottom 0.15), and the detail carries a readable `orig_posture` / `gen_posture`
> (`upright` / `compact` / `flat`). It is tempo-free by construction: a fall at 40 % or at 95 % of the
> generated future both end on the ground. The actor is the biggest track of the focal class that
> MOVES (mean box area × (1 + centre displacement in frame widths) over the compared window), because a
> crowd scene has a dozen person tracks and the largest is as often a bystander near the camera.
> Missing evidence — never zero — when the focal class has no track in a side's end window; the
> vocabulary gate applies as for the other label-based checks.
>
> **Why it is not fixed.** On the pilot caches the check is measurable on exactly one of five segments:
> OOPS 2447 and 6369 and both captaincook segments have no `person` track at all in the original's end
> window (SAM3 labels the gymnast `potted plant`/`glass window` company, and a kitchen has `hand`s, not
> people). On 8714, where it is measurable, the CEILING scores 0.32: the original and the original
> re-encoded select different members of the crowd (`man_18` vs `man_22`, one at the bottom of the
> frame, one at the top), and the selection also changes with the comparison mode. A fixed check whose
> ceiling fails is dropped as `fails_ceiling` anyway (§3.3) — making it fixed would only add noise. The
> measurement stands: what 8714 needs is a stable actor identity (the Planner's named instance, matched
> across sides), which is an instance-matching problem in Phase A, not another metric.

Level-S checks are RF metrics whose manifest `level` is `semantic` and whose alignment policy is
`set` or `dtw`, all `whole_clip`. Since r3.15 the FIXED semantic set is **change-based**: a
frozen or hovering continuation keeps the PNR's contacts and relations, so any metric that asks
"does the generated future CONTAIN what the original's contains" reads it as the same event (the
8714 failure: a hover satisfied `event_set_recall` and most of `scene_graph_set_f1`). The fixed
checks therefore compare what STARTS, what CHANGES and how the future ENDS:

- `event_onset_f1` (axis E): F1 over contact PAIRS whose contact BEGINS inside each side's future
  (a contact already present at the PNR is carried over, not an onset), a pair counting as matched
  only when its FIRST onset in the generation falls within `contact_onset_tolerance_s` (0.5 s) of
  its first onset in the original, generated time divided by the estimated tempo (r3.18: as a
  label-set F1 it gave the 8714 hover 0.93 for naming the right pairs at the wrong moments). F1,
  not recall: a longer or busier generation pays for the pairs it invents. Contacts shorter than
  `min_contact_s` (0.1 s) are detector flicker and ignored; pairs are on CANONICAL labels
  (`scoring.common.canonical_label`: every person word — man, woman, people, player, skater … —
  collapses to `person`, a few aliases such as cell phone → phone), so "man" on one side and
  "beach volleyball player" on the other are one class, and two DISTINCT instances of one class
  (`man_18`–`man_20`, the actual 8714 collision) are a real pair, not a degenerate self-pair.
  Only pairs touching a person or a FOCAL label count (`semantic_pair_filter: person_or_focal`,
  falling back to every pair when the original has no such onset), and pairs involving a focal
  label weigh `focal_weight` (3.0). The focal labels are the canonical classes of the subjects of
  the Planner's non-fixed RF phenomena, attached to the fixed semantic checks' `params` at the
  freeze (`Controller.focal_labels`) so they are hashed per segment.
- `relation_transition_f1` (axis E): F1 between the sets of relations GAINED (absent at the window
  start, present in ≥ `transition_persist_frames` later frames) and LOST (present at the start,
  absent in the last such frames), on canonical labels, same focal filter and weight. A frozen
  clip has no transitions and scores 0 against any original in which something changes.
- `end_state_relation_f1` (axis E): F1 between the relation sets of the last `end_state_fraction`
  (25 %) of each side's future — did the generation ARRIVE where the original did.
- `clip_trajectory_dtw` (axis B): mean CLIP cosine along the best monotone open-end warp, rejected
  as `path_tempo_out_of_range` when the path's own tempo, measured in ELAPSED SECONDS on each side,
  exceeds the cap, and since r3.15 multiplied by a STASIS ratio — the generated trajectory's energy
  (summed feature displacement over the matched span) over the original's, capped at 1 — so a
  trajectory that barely moves cannot earn the cosine a matching moment gives it
  (`raw_mean_cosine`, `stasis_ratio` and both energies are reported).
- `end_state_clip_similarity` (axis B): cosine between the mean CLIP features of the last 25 % of
  each side's future (with `orig_start_end_cosine` as the diagnostic of how much the original
  itself changed).
- `video_caption_agreement` (axis B), unchanged.

`event_set_recall`, `scene_graph_set_f1` and `vjepa2_global_distance` remain plannable semantic
metrics (the Planner may add them) but no longer carry fixed mass. Level-S checks are executed on
the whole future of EACH side independently
(`AlignmentSpec.independent_bounds`: the original's future is never truncated to a shorter or
faster generation's duration, as the common-duration window would do), never on a sub-window,
never warped, and BEFORE any other RF check; the generated side is capped at the span that
corresponds to the original's future under the tempo (§5.6.3). The tempo estimate reads
the same independent bounds, and so does the Verifier's evidence for a level-S check: its facts
and frame grid pair the two complete futures by FRACTION of each side's own duration
(`independent_side_pairs`), so a 1.5 s generation is shown against all of a 3 s original; the
fact summary handed to the Verifier samples at most 64 frames EVENLY over that span with both
endpoints kept (`EvidenceProvider.spread_frames`), never the first 64. Frame-keyed relation
caches (scene graphs, RCC-8) are rendered for a semantic check as a TIMELINE — one record per
relation with the spans over which it held — because the anticipation summariser keeps one
decision-point state (its latest frame) and would drop every earlier relation the set metrics
score; dynamics and appearance checks keep the state summary, which is what a short window
needs. `event_order_score` (run-length order of relation
transitions) is tempo-invariant by construction but keeps a Planner window, so it stays at the
dynamics level; the per-frame `scene_graph_triple_f1`, `clip_trajectory_similarity` and
`vjepa2_similarity` are their warped, moment-by-moment counterparts.

The Controller folds their results into one **semantic verdict** by a versioned rule
(`semantic_rules_v2`, part of `evaluator_version`):

```
same_event         : ≥ min_agree of the voting level-S checks score ≥ their tau_same (min_agree 0.6)
different_outcome  : ≥ min_agree of the voting level-S checks score ≤ their tau_diff
undecidable        : otherwise, or fewer than min_s_checks (default 2) level-S checks voting
```

Each check votes against ITS OWN thresholds, derived from its calibration record on the segment
(r3.18). Anchored scores put the check's worst floor at 0 and the ceiling at 1, but the other
floor lands anywhere between — on OOPS 6369 the mismatched-segment floor of `clip_trajectory_dtw`
sits at 0.41, the frozen frame at 0.86 on `end_state_relation_f1` — so one global pair of
thresholds cannot mean the same thing across checks (under v1 every CLIP check voted `same` in
the mismatch floor's territory and every label check voted `different` below any reachable
`same`; 14/14 pilot cells were `undecidable`). With `a_hi` the highest floor in anchored units:
`tau_diff = a_hi + floor_margin` (0.05), `tau_same = a_hi + same_fraction · (1 − a_hi)` (0.5); a
check whose `1 − a_hi` is below `min_same_band` (0.2) has no room in which `same` could mean
anything and does not vote; a check without a discriminating record keeps the global placeholders
(`tau_same` 0.6 / `tau_diff` 0.3). The per-check thresholds and their source are recorded in the
verdict (`check_thresholds`).

The verdict is a code decision from deterministic scores. The Verifier reads the level-S evidence
blind (stage 1) and reconciles with the verdict (stage 2) exactly as for any check; its
disagreement is advisory and goes to adjudication (§3.3).

**5.6.2 Tempo estimate and warp.**

From the level-S evidence the Controller estimates how the generated future is stretched relative
to the original:

- a **warp path** `w: t_orig → t_gen` from DTW over the CLIP feature trajectories of the two
  futures (existing `clip_extractor` caches; V-JEPA windows as a fallback), monotone and
  piecewise-linear;
- **event anchors**: onsets of contact events matched by pair and order refine the path
  (the path is forced through matched onsets when they exist);
- a scalar **tempo ratio** `r = duration_gen(matched span) / duration_orig(matched span)`, plus
  the residual `tempo_gap` = mean |warped − linear| in seconds.

Bounds: `r` is clipped to `[1/tempo.max_ratio, tempo.max_ratio]` (default 3). Outside that range,
or when the DTW cost exceeds `tempo.max_cost`, the estimate is `out_of_range` and no warp is
used; a `same_event` reading is then forced to `undecidable` (a same-event claim with an
implausible tempo is not trusted), while a `different_outcome` verdict stands — a different event
naturally has no usable tempo. A warp can otherwise be stretched to make almost anything align;
the cap and the reported gap are what stop that. The DTW is **open-ended** (the path may stop
early on either side: a slower generation covers only part of the original's future, a faster one
runs past it) and runs **without a Sakoe-Chiba band** — a band would forbid exactly the tempos the
cap is meant to judge, so the cap bounds the path after the fact. `r`, `tempo_gap`, the DTW cost,
the anchors and the warp hash are recorded in every report (`tempo_<agenda_sha>.json`) and per
check in `CheckResult` (`warped`, `tempo_ratio`).

The estimate is deterministic from caches and candidate-specific (like the deferred CA
calibration, §3.3): it is computed in Phase B, stored per candidate (`tempo_<agenda_sha>.json`),
and hashed into the candidate's provenance. It never enters Phase A: the agenda is frozen on the
original and its calibration videos, whose tempo is 1 by construction (ceiling) or undefined
(frozen-frame floor, which the semantic level must classify as `different_outcome`).

**5.6.3 Windows under the warp.**

`alignment_policy` gains the value `warp`, the default for every RF check at the dynamics and
appearance levels. Under `warp`, a window `[t0, t1]` on the original clock maps to generated
frames `[w(t0), w(t1)]`, and the aligned pairs inside it are the warp-matched pairs rather than the
fps-ratio pairs (`AlignmentSpec.with_warp(knots)`: `seconds_to_gen_frame`, `gen_to_orig`,
`windowed`, `pairs_for` and `frame_bounds` all map through the warp, and `gen_time_s` reports a
generated frame on the ORIGINAL clock so onsets, window centres and horizons of the two sides are
compared on one clock; `gen_time_native_s` keeps the raw clock; evidence-context edges are warped
the same way). `frame` stays available as the strict policy; a check may be planned under both,
and the strict-minus-warped difference is the tempo diagnostic for that check
(`clip_trajectory_dtw` also reports `strict_mean_cosine` for the same purpose). `event` and `dtw`
are warped like `warp`: the warp is already forced through every matched contact onset, which is
what snapping to the named event would do. Skill checks are dynamics-level and warped. A warp
changes frame correspondence but not cached RATES: motion-estimator velocities, optical- and
scene-flow magnitudes and camera translations are stored per generated second, so a 2x slower
replay of the same motion would read as half the speed. Under a warp every generated rate is
therefore multiplied by the LOCAL slope of the warp at its own moment
(`AlignmentSpec.local_tempo(t)`, generated seconds per original second on the segment containing
`t`) before comparison, and motion profiles are compared at corresponding original-clock times
(the generated speed profile is sampled at the original rows' moments through the warp), never
by the span average `tempo_ratio`, which is reported only: a generation that is slow for one
second and normal afterwards is not uniformly slow. Positions, poses, boxes and relations need no
scaling. Because a local slope is sensitive to knot error, the estimate (§5.6.2) turns the
integer-row DTW path into straight segments (Douglas-Peucker at `tempo.knot_tolerance_s`, about
two frames) each refitted by least squares, with matched onsets as forced breakpoints. Timing error is always reported next to the score,
never absorbed (§5.2 rule kept).

Under `same_event` the warp is used. Under `undecidable` the detail levels run under the warp
when one exists and under `frame` otherwise, and every such result carries
`semantic_undecided: true`. Under `different_outcome` no warp is meaningful (see gating).

**The generated future under the semantic level (r3.15).** The tempo is estimated FIRST in Phase
B (it is deterministic from caches and does not depend on the verdict). When it is `estimated`,
the semantic checks compare the original's whole future against the first
`orig_future_s × tempo.ratio` seconds of the generated future (`AlignmentSpec.gen_future_cap_s`,
set on the base context by `Controller._gen_future_cap` and honoured by `frame_bounds` under
`independent_bounds` only); a 4.2 s generation of a 1.4 s original at tempo 1 is compared on its
first 1.4 s, and whatever it goes on to do afterwards is neither rewarded (set recall grew
monotonically with window length) nor punished. Without a usable tempo (`none`, `out_of_range`)
there is no cap. The Verifier's semantic evidence pairs the same capped span.

**5.6.4 Gating and the `not_comparable` status.**

| Semantic verdict | RF dynamics / appearance checks | PP and VQ checks |
|---|---|---|
| `same_event` | executed under the warp | executed |
| `undecidable` | executed (warp if available), flagged `semantic_undecided` | executed |
| `different_outcome` | **not executed**; status `not_comparable`, reason `different_outcome` | executed |

`not_comparable` is a fifth Phase-B status (§3.3). It is not missing evidence and not an
exemption: the generation was measured and found to show a different event, so its detail
fidelity to the original is **forfeited**. In the interval arithmetic (§5.3) not-comparable mass
counts as 0 in BOTH bounds — it neither widens the interval nor moves weight onto the surviving
checks — and is reported separately as `not_comparable_mass_c` so a reader sees that the detail
mass was lost to the semantic verdict rather than measured. The planned denominator stays fixed
at the freeze and identical for every candidate (§6.1 holds).

Because the verdict itself is a fidelity finding, the semantic level must carry weight: it is a
FIXED always-on RF phenomenon, `semantic_correspondence` (`configs/evaluation/agentic_always_on.yaml`,
`fixed_mass: 0.30`, six checks in three dependency groups: contact onsets 0.25; relation
transitions + end-state relations 0.35; CLIP DTW + end-state CLIP 0.30; caption 0.10), reserved
first like every fixed mass (§3.4) and rescaling the Planner's
RF phenomena by 0.70. A different-outcome generation is therefore scored low by the semantic
checks and not merely gated, and the Planner can neither drop nor dilute them (r3.9 had this as a
parser rejection of `min_semantic_mass`; the fixed set is the same guarantee without a new rule).

**5.6.5 Agenda, manifest and prompt changes.**

- Metric manifest (§5.1): a `level` field (`semantic | dynamics | appearance`), authoritative like
  the other capability fields and part of the check hash; `alignment_policy` values
  `frame | event | dtw | set | warp`. New metrics `event_set_recall`, `scene_graph_set_f1` and
  (r3.15) `event_onset_f1`, `relation_transition_f1`, `end_state_relation_f1` (axis E),
  `clip_trajectory_dtw` and (r3.15) `end_state_clip_similarity` (axis B), all RF, semantic,
  `whole_clip`. Every RF metric
  below the semantic level is `warp` (or `event` / `dtw`, warped alike); PP / VQ / CA metrics keep
  `frame` (nothing to warp against).
- Checks (§3.1) inherit `level` from the manifest; the Planner may not change it. The semantic
  level is the fixed `semantic_correspondence` phenomenon (§5.6.4); the Planner may add semantic
  checks of its own but never needs to.
- Execution order (§3.3 Phase B, r3.15): tempo estimate first (it sets the generated cap); level S
  on the capped futures; semantic verdict; then the dynamics and appearance levels under the gate.
  The controller writes `semantic_<sha>.json` and `tempo_<sha>.json` per candidate.
- Prompts (§8): the Planner system prompt states the three levels and that semantic checks are
  compared tempo-free over the whole future; the Verifier's stage-1 prompt for level-S checks
  shows whole-future evidence of both sides and tells the model the sides may run at different
  speeds; stage 2 for level-S checks includes the semantic verdict and tempo ratio.
- The OUTCOME question (r3.15): stage 1 of a semantic check asks, blind, whether side A reaches
  the same END STATE as side B (`same | different | stalled | unclear`; other checks answer
  `unclear`). A continuation can look right frame by frame and still never arrive; the question
  names that directly. `Observation.outcome` is parsed, shown to the model again at stage 2 as
  `outcome_reading`, recorded in `finding.reconciliation` with `outcome_conflict` =
  `verifier.outcome_conflicts(outcome, verdict)` (`stalled`/`different` against `same_event`,
  `same` against `different_outcome`), and the report counts `outcome_conflicts`. Advisory: it
  never changes a score; it is the adjudication signal for a wrong gate.

**5.6.6 Calibration and validation.**

- Calibration (Phase A) runs level-S checks on the ceiling and floors like any other check, then
  scores them as Phase B would (anchored) and applies the verdict rule to each calibration pair
  (`Controller.calibrate_gate`). The gate is **calibrated** on a segment when the ceiling reads
  `same_event`, no floor reads `same_event`, and at least one floor reads `different_outcome`
  (the gate must be able to fire on a video known to show a different future). A floor that comes
  out `undecidable` does not disqualify it — a frozen frame keeps the PNR's relations, so set
  metrics legitimately land in the middle — because `undecidable` never forfeits anything. The
  result is frozen into the agenda's capabilities (`semantic_gate`, with both verdicts); on a
  segment where the gate is NOT calibrated Phase B never gates: the verdict is still computed and
  reported, no detail check is forfeited, and every RF detail result carries
  `semantic_undecided: true`. (r3.9 proposed making the detail checks `unmeasurable` instead; that
  would have removed most of the RF construct on every segment whose floors lack semantic caches,
  which is a calibration gap to report, not a reason to discard measurable evidence.)
- Held-out validation (§6.5) gains three corruptions that are calibration-disjoint: **speed
  change** of the true future (0.5× and 2×), which must be `same_event` with `r` recovered within
  tolerance and detail scores unchanged relative to the 1× run under `warp` while the strict
  `frame` scores degrade; **event reordering**, which must fail `event_order_score` while
  `event_set_recall` passes; and **outcome swap** (the future of another segment of the same
  activity), which must be `different_outcome`.
- Reproducibility (§6.2): the semantic verdict and the warp are deterministic from caches under
  `semantic_rules_v1` and the tempo configuration, both hashed into `evaluator_version`.

**5.6.7 Reporting.**

Per candidate: `semantic_verdict`, the level-S check scores, `tempo_ratio`, `tempo_gap`,
`tempo_status` (`estimated | out_of_range | none`), per-level roll-ups of RF (`rf_semantic`,
`rf_dynamics`, `rf_appearance`, each an interval with its own coverage), `not_comparable_mass_rf`,
and for every warped check the strict-minus-warped gap when both were planned. Across candidates
the aggregate reports the distribution of `tempo_ratio` per cell and the share of
`different_outcome` verdicts per cell as descriptive statistics; the pairwise comparison still
runs on the RF construct interval, which now embeds the semantic level.

### 5.7 Generation artefacts (r3.17)

The flaws every video generator shows were not measured. `object_permanence`,
`spatiotemporal_continuity` and `size_constancy` exist as skills but are Planner-named, so on most
segments they never run; `identity_persistence` is one global CLIP-drift number; VBench's subject
consistency is one number per clip. Nothing was reference-free on entry / exit, shape, colour or
smoothness. Axis **M** (`evaluation/scoring/axis_m_artefacts.py`) adds five checks that read the
candidate's own tracks, run on every candidate as the fixed PP phenomenon `artefacts` (§3.4), and
are never gated by the semantic verdict (a morphing object is an artefact whatever the outcome).

| flaw | metric | evidence | rule |
|---|---|---|---|
| appears from nowhere | `unexplained_entry_rate` | `object_tracker` | a track that BEGINS inside the window, after the warm-up, with its first box away from the frame border and not covered (≥ 25 %) by a non-background object's box within two frames of that frame — nothing could have hidden it |
| disappears | `unexplained_exit_rate` | `object_tracker` | the mirror: ENDS inside the window before the cool-down while interior and uncovered |
| deforms | `shape_stability` | `object_tracker` (bbox + `mask_area_px`) | consecutive-step \|log aspect\| or \|log area\| above a class-tier bound: rigid classes 0.30 / 0.45, unknown labels 0.45 / 0.60, people / animals / cloth 0.70 / 0.90 |
| changes colour | `colour_stability` | **`instance_appearance`** (new, A.2) | ΔE*ab between consecutive masked frames of one object with the global luma change removed, above 10 / 14 / 18 by tier, or hue-histogram L1 > 0.6; a first-to-last drift > 20 halves the track's score |
| moves unsmoothly | `motion_smoothness` | `object_tracker`, `contact_detector` (optional) | velocity change between consecutive sampled steps > 0.5 bbox diagonals / frame with one step faster than 0.35 (a teleport), or a reversal > 120° at speed; steps within two frames of a contact ONSET involving the track are exempt — not the whole contact span, which on 8714 covers the window |

Every metric is a weighted pass fraction over the tracks in the scored window; the weight is the
fourth root of a track's mean box area as a fraction of the frame, so a large object popping in
matters most and a fragment barely counts. Two things make this a measurement rather than a
heuristic:

- **Fragments are merged first.** SAM3 gives 197 tracks on a 163-frame clip; same-class tracks where
  one ends and the next begins within 0.25 s at an overlapping box are one object. Without this every
  id switch reads as an exit followed by an entry.
- **The ceiling is the noise floor.** Real footage re-encoded fragments too, so each check is anchored
  per segment (§3.3) and a check the tracker cannot hold on real footage is `fails_ceiling` there.

**Floors are cache edits, not videos.** Each PP floor is the ceiling directory with one cache
rewritten to contain exactly the violation its check must detect, so it is exact, free, and cannot
disagree with the tracker: `floor_pp_entry` (a copy of each of the K largest tracks starts mid-window
at an interior, uncovered position), `floor_pp_exit` (they end mid-window while interior), `floor_pp_shape`
(every other entry jittered), `floor_pp_colour` (every other appearance row shifted in a*/b*, hue
histogram rolled), `floor_pp_teleport` (every third entry displaced by two diagonals). Edits are
applied in the cache's own key space; only the window start is mapped through `cache_keys`. The
corruption names (`unexplained_entry`, `unexplained_exit`, `shape_jitter`, `hue_shift`,
`track_teleport`) are calibration-only and disjoint from the validation set (§6.5).

**Caveats.** The checks see what the tracker sees: an object that vanishes while the tracker also
loses it is an exit; an object that changes colour under a mask the tracker mis-drew is a colour
change. A frozen generation passes all five (nothing enters, leaves, deforms or moves) — PP is
reference-free plausibility; stasis is the semantic level's job (§5.6.1).

### 5.8 Inquiry loop — the `++` variant (r3.19)

**Why.** Phase B is single-pass: execute → blind observation → one reconcile call → assemble. On
8714 (third pilot) wan2.7 read `undecidable` because its label metrics were vocabulary-gated, and
pixverse's `same_event` carried `outcome_conflicts = 1` — both recorded, neither re-examined. The
`++` variant adds one bounded second look per candidate. It is an **evaluator variant**, not a
change to the evaluator: the base report is produced first and never modified, and base and `++`
numbers never share a column.

**5.8.1 Ownership and invariants.**

| invariant | how it is kept |
|---|---|
| the agenda stays candidate-independent (§6.1) | the loop can only *select* among checks already in the frozen agenda; it adds, edits and re-weights nothing |
| numbers stay deterministic from caches (§6.2) | `requery` promotes a **fallback check** that was executed and calibrated in Phase A like every fixed check; no metric is recomputed with new parameters at inquiry time |
| the VLM authors no score | the variant verdict is the §5.6.1 code rule re-applied; the Verifier's outcome reading may only break a residual `undecidable`, under the guards of 5.8.4, and is labelled `verdict_source: verifier_inquiry` |
| bounded cost | `max_rounds` Verifier turns (default 2) + at most `max_looks` grids (default 1); every call is counted in `budget_used` and logged |
| base untouched | `--inquiry` is an execution option (`execution_options`, not `effective_config`): `evaluator_version` and every base field are identical with or without it; the variant is under `report.variants.pp`, the log under `report.inquiry` and `inquiry_<sha>.json` |

**5.8.2 Fallback checks.** The fixed semantic set (§3.4) gains `role: fallback` entries, each
naming the primary it may stand in for (`fallback_for`), with `group_weight` / `member_weight` 0:

| fallback | metric | stands in for | when it makes sense |
|---|---|---|---|
| `fb_vjepa2_global` | K.`vjepa2_global_distance` (label-free whole-future dynamics distance) | `fixed_event_onset` | the generated side's vocabulary lacks the actors (`label_vocabulary_mismatch`), so contact onsets cannot be named |
| `fb_relation_transitions_scene` | E.`relation_transition_f1` with `semantic_pair_filter: all`, no focal weighting, no vocabulary gate | `fixed_relation_transitions` | same; the rest of the scene's relation changes still discriminate |
| `fb_end_state_relations_scene` | E.`end_state_relation_f1`, same params | `fixed_end_state_relations` | same |

Fallbacks are executed on every candidate (numbers only: no blind observation, no anchor review),
calibrated on the same anchors, and carry no mass and no vote unless promoted. `semantic_checks()`
excludes them, so the base verdict, the gate calibration (§5.6.6) and the Planner's focal
attachment (`scene_only` params are left alone) are unaffected by their presence. A promotion is
only *eligible* when the primary is unresolved / unavailable for a named reason
(`unresolved_reasons` in `agentic_inquiry.yaml`) and the fallback was observed on this candidate.

**5.8.3 Triggers and actions.** The loop runs when any of: the base verdict is `undecidable`; a
blind stage-1 outcome reading contradicts the code verdict (`outcome_conflict`); a primary
semantic check has an eligible fallback. Each round the Verifier sees the code-owned semantic
state (per-check anchored scores, thresholds, statuses and reasons, eligible fallbacks, the blind
outcome readings, earlier looks, any facts it asked for) and answers with a JSON list of typed
actions, executed in order:

| action | payload | effect |
|---|---|---|
| `requery` | `check` (primary id), `with` (fallback id) | records the promotion if eligible; rejected otherwise (logged with the reason) |
| `look_again` | `start_frac`, `end_frac`, `frames` | a fresh **blind** grid over that fraction of BOTH futures (fraction-matched pairs of the semantic alignment, A/B order randomised) with a **crop of the focal actor** beside every frame (`crop_actor`; the Planner's focal labels, the largest such track near the frame, grey when untracked), answered with the outcome question (one call); frames the source cannot decode are clamped away and reported as `frames_unavailable` (VFR-truncated clips); at most `max_looks` including the confirmation look |
| `ask` | `checks` (≤ 4 ids) | the check's **result detail** (which relations / onsets each side showed, which the generation missed, stasis ratio, vocabulary overlap) plus its distilled cached facts, appended to the next round (no call) |
| `stop` | `outcome`, `confidence`, `note` | ends the loop; a missing `stop` falls back to the last look's reading |

**5.8.4 The variant verdict** (`inquiry_v2`, code-owned).

1. Re-apply `semantic_rules_v2` with each promoted fallback's result and calibration record under its
   primary's id, then `apply_tempo`.
2. A **confirmed reading** is the outcome two looks agree on (`same` → `same_event`; `different` /
   `stalled` → `different_outcome`), each at confidence ≥ `min_confidence` (0.7), with independent
   frame samples and A/B orders, and not contradicted by a decisive `stop`. The second look is taken
   automatically whenever a first look or a `stop` is decisive (`require_second_look`). One look, one
   `stop`, or two disagreeing looks confirm nothing.
3. If the code verdict is `undecidable`, the confirmed reading breaks the tie unless the blind stage-1
   readings of the level-S checks block it by **confidence-weighted majority** (`stage1_rule`: the
   summed stage-1 confidence of readings against the target exceeds that of readings for it; the r3.19
   unanimity rule vetoed a 0.9-confidence look on 6369 with one 0.7 reading of a relation check whose
   grid never showed the end) or an out-of-range tempo blocks `same_event`. Source: `verifier_inquiry`.
4. If the code verdict is **decided** and the confirmed reading contradicts it, the variant **demotes**
   it to `undecidable` (`allow_demotion`): the loop may widen uncertainty on a decided verdict, it may
   never flip one. This is the 8714 hover case — a `same_event` with a confirmed `stalled` reading.
5. Detail checks the base run forfeited under a `different_outcome` gate are executed (numbers only)
   when the variant un-gates them, and listed under `executed_late`.

**Dissent promotions.** A primary that is *observed* but votes against ≥ 60 % of the other voting
level-S checks (`dissenting`) is eligible for promotion of its fallback, labelled
`promotion_reason: dissent` (versus `unresolved`). On 6369 the two person-filtered relation checks
(0.32 / 0.46) voted against CLIP end state and trajectory (0.92 / 0.97); their scene-only fallbacks
ask the same question without the pair filter whose flips ride on detector jitter.

**5.8.5 Reporting.** `report.inquiry` = the `InquiryRecord` (triggers, eligibility with reasons,
rounds with every action and its acceptance, looks with their images / windows in seconds / crops /
clamping, `confirmed_reading`, promotions with reasons, stop, base and variant verdicts, source,
reason, Verifier calls). `report.variants.pp` = the variant's `semantic`, `promotions`,
`constructs` (the §5.3 intervals recomputed with promotions and the variant gate), `levels` and
`inquiry_version` (hash of `agentic_inquiry.yaml` and the two inquiry prompts). Aggregates report the
`++` table beside the base table and the number of candidates whose verdict the loop changed, split by
`verdict_source`.

**5.8.6 Validation (§6.5).** The loop is judged only by what it changes: agreement with held-out outcome
labels on the candidates it re-decided, split by source; the held-out corruption set must not gain
`same_event` verdicts through the tie-break (a `frozen_mid_clip` corruption that the loop reads as
`same` is a defect of the prompt, not of the rule).

---

## 5a. Generation v4 — the reliability layer (r4.0)

**Premise.** The architecture of §§1–5.8 is developed: candidate-independent planning, separated
constructs, explicit missing evidence, a deterministic verdict, artefact checks, a bounded second
look. What is not yet established is that any of it *measures what it claims to*. Run 15 — the
last local table — is the evidence: 20 candidates, 14 `undecidable` at the base; the `++` loop
changed three verdicts, promoted no fallback and left every reported fidelity interval identical
(`results/agentic_pilot_2026-09-18/run15_r20/base_vs_pp.md`). That is a working orchestration, not
a working evaluation. Three reviews in a row then traced the same root causes, and all three are
in the perception and bookkeeping layers rather than in the agent layer:

| symptom | root cause | where it was found |
|---|---|---|
| thin coverage, degenerate futures, windows that read empty | `total_frames` overstates the real clip on 89 % of oops and 99 % of captaincook; every cache inherits it | r3.21 audit |
| a crash and an upright landing score RF 0.92; `end_pose_agreement`'s own ceiling is 0.32 | no stable actor identity: the original and the original re-encoded select different people | r3.21, fifteenth review |
| per-check thresholds that decide every verdict | Phase A could calibrate against a generated cache drawn from the **current candidate pool** | §6.1 violation, found in r4.0 review |
| axis M cannot tell a deleted object from a lost track | every artefact check is a proxy with no corroboration | §5.7 caveats, unresolved |
| a 0.6 majority of level-S checks | three of them are CLIP features of the same frames | r4.0 review |

r4.0 therefore adds no new evaluation capability. It makes the existing measurements trustworthy,
in the order in which they block each other, and it makes the remaining untrustworthiness visible
instead of averaging it away. **Everything in §5a changes numbers, so it is a version bump and a
re-run**; nothing in it is optional at run time except where said.

### 5a.1 The timeline is a prerequisite for scoring

Every number is addressed in frames: windows, coverage, tempo, endpoint selection, evidence grids.
Until r4.0 the frame count came from `metadata.total_frames`, and the r3.21 audit measured what
that claim is worth — median real/claimed 0.74. The surplus window is simply empty, so a wrong
timeline reads as **thin coverage** rather than as an error. That is the worst possible failure
mode: silent, and pointing at the generation rather than at the evaluator.

One authoritative record per video (`evaluation/scoring/timeline.py`, `timeline_v1`):

| field | meaning |
|---|---|
| `n_frames` + `source` | the length, and where it came from: `decoded` > `cache_extent` > `claimed` |
| `decoded_frames` / `cache_extent` / `claimed_frames` | all three kept side by side, so a disagreement is a fact in the report rather than a silent choice |
| `tools[t].frames` / `.interval` | the native frame keys each cache actually holds, after the `cache_keys` repair |
| `pnr_frame`, `future_frames`, `future_s` | the REAL post-PNR future |
| `warnings`, `trusted` | a length that is unverified metadata is reported and never called measured |

`frame_status(tool, f)` returns the three cases the old code could not distinguish:
`processed` (the tool looked here — an empty result is evidence of absence), `not_processed` (it
never looked) and `past_end` (the video ended). Absence of evidence stops being evidence of
absence.

**The clip is clipped.** `timeline.clip_alignment` points `AlignmentSpec.orig_num_frames` /
`gen_num_frames` at the authoritative counts before any check runs (`Controller.clip_to_timeline`,
on by default: `timeline.clip_alignment`). What changed is recorded in `report.timeline` and
written to `timeline_<sha>.json`, because a shortened window changes published coverage.

**Selection.** The benchmark takes a declared minimum real future: `timeline.min_future_s` (1.0 s).
Segments below it are **listed under `skipped` with their measured future**, never averaged in as
thin coverage — two of the five pilot segments are in that class (OOPS 2447 at 0.20 s, 6369 at
0.58 s), and dataset-wide 326 oops segments have under a second. Video duration is never inferred
from the last successful detection: that is exactly the quantity `cache_extent` reports and
`source` labels.

**Every side, not only the original (r4.1).** The records reach the Controller, which resolves a
decoded count by stem for candidates and calibration anchors too; eligibility is applied to
anchors (an anchor with an unverified length calibrates every threshold on the segment, so it is
refused with `anchor_timeline:*`) and to candidates (an unverified length is refused; a short
generated future is kept and measured — see §5a.10). The authoritative timeline is also a Phase A
input fingerprint, so adding or correcting `--timelines` rebuilds the agenda instead of reusing
anchors calibrated over the previous windows.

Decoding happens once per dataset (`scripts/build_timeline_records.py`, wrapping the r3.21 audit)
and is handed to the runner with `--timelines`. Without it the record still works one rung lower
(`cache_extent`) and says so; `timeline.require_trusted` refuses those rows outright.

### 5a.2 Focal-actor identity, resolved before any outcome metric

`end_pose_agreement` exposed the problem rather than causing it: on OOPS 8714 the original and the
original *re-encoded* select different members of the crowd (`man_18` vs `man_22`), so the check's
own ceiling is 0.32 and a real difference — a crash versus an upright landing — is
indistinguishable from a tracker coin-flip. Every metric that names an actor inherits that ceiling,
so more outcome metrics on an unstable identity add noise, not resolution.

Identity is resolved **once, in Phase A, on the original**, and frozen
(`evaluation/agentic/identity.py`, `actor_identity_v1`):

- **`ActorSpec`** — the track, the canonical classes it may be called by, a reference frame and
  box (the crop), a grounded cue vector (size, log aspect, position, bottom, motion energy, visible
  span, contact partners, mean CIE L\*a\*b\* when `instance_appearance` exists), and the **margin**
  between the best candidate and the runner-up. Selection is *salience* = focal-class match ×
  area^¼ × (1 + 2 · motion) × visible span: the actor is the focal-class track that is large **and
  moves**, because a crowd scene's largest `person` is usually a bystander near the camera.
  Background surfaces (`ground`, `counter`, `cutting board`, …) are never the actor however focal
  the Planner's subject list makes them — they are what the actor acts on.
- **Ambiguity is an answer.** Below `actor_min_margin` (0.15) the spec is `ambiguous`; the segment
  says so and no check that needs the actor is scored on a guess.
- **`match_actor`** matches the spec into the ceiling, each floor and each candidate by the same
  cues (weighted: label 0.20, size 0.20, aspect 0.15, position 0.15, motion 0.15, partners 0.10,
  colour 0.05), never by track id and never by "the largest one". A best score below
  `actor_min_match_score` is `absent`; a thin margin is `ambiguous`. Both are missing evidence.

**Identity controls scoring (r4.1).** The match is resolved before any check executes and is
enforced three ways: it replaces the per-check IoU assignment in `CheckContext` (a local,
per-check assignment could otherwise name two different objects "the actor" on one candidate),
it pins `end_pose_agreement` to that track on both sides, and a check whose metric declares
`requires_actor` is `unresolved:identity_unresolved:*` when the spec is ambiguous or the match
fails — missing evidence that widens the interval (§5.3), never a number computed over whichever
track was largest. Phase A calibrates those checks under the same identity, so a check whose
actor cannot be matched onto the ceiling is unmeasurable ON THAT SEGMENT rather than anchored to
a scale built from two different objects. Focal *weighting* is not gated: see §5a.10.

The spec's digest rides in the fixed semantic checks' `params`, so it is inside `agenda_sha256`:
no candidate can move the actor. The match is stamped onto every semantic result's `detail`
(`actor_match`), which is what lets the `++` loop see an unresolved identity as a measurement
problem (§5a.6), and the inquiry look grids crop **that** object on both sides instead of the
largest person on each.

**Vocabulary.** `required_labels(spec)` is the set a detection vocabulary must contain for the
actor to be findable at all — the actor's classes plus its contact partners. It is reported per
candidate beside what the candidate's own perception knows (`report.actor.vocabulary_present`),
and it is what `run_tools --discovery-union-root` should be given: the union of a video's *own*
discovery cannot recover a class the original's discovery never named. r4.0 reports the gap; it
does not re-run perception.

**Acceptance criterion.** The same actor is selected across re-encoding, resizing and sampling
changes (`evaluation/tests/test_agentic_v4.py::test_actor_survives_reencoding_resizing_and_resampling`).
Until 8714's ceiling passes it on real caches, `end_pose_agreement` stays plannable-only and its
per-segment ceiling decides.

### 5a.3 Calibration is isolated from the candidate pool

§6.1 says the frozen agenda is a function of the original, its caches and the anchors. One path
broke it: with no `floor_mismatch` directory, `run_agentic_scoring.mismatch_partner` picked *a
generated cache of another stem in the current candidate pool*. Phase A then calibrated against a
video chosen by which candidates happened to be scored together, and since `semantic_rules_v2`
derives every per-check threshold from that floor, the pool could move every verdict. Freezing
afterwards records that dependence; it does not remove it.

The **calibration bank** (`evaluation/agentic/calibration_bank.py`,
`configs/evaluation/agentic_calibration_bank.yaml`, `calibration_bank_v1`) replaces it:

1. an explicit `partners` entry, else
2. a derivation from the original segment's identity alone — a stable digest of the stem indexes a
   **frozen `universe`**, excluding the segment's own source cluster — else
3. nothing: `anchor_missing`, published as a calibration gap (`anchor_gaps` in the run output) and,
   under `--require-anchors` / `calibration.require_anchors`, a refusal to score the segment.

Selection is from the immutable bank alone (r4.1): filtering the universe by "which caches happen
to exist here" reintroduces the same dependence one level down, because deleting the selected
partner's cache would silently select a different one and silently change every threshold derived
from it. An absent partner is a published gap (`unavailable_partner`), not a substitution.

The partner is a segment *identity*; its caches come from that segment's own **original** cache
(`calibration.mismatch_source: original`), which exists independently of any candidate, or from an
explicit `--mismatch-pool`. The universe is frozen with the bank's version: adding segments changes
derived partners, so it is a version bump and a re-run — an anchor change is as visible as a metric
change.

**Acceptance criterion (invariance).** Adding, removing or reordering candidates leaves the
segment's agenda and calibration unchanged: `calibration_bank.pool_invariant` and
`test_partner_does_not_depend_on_the_candidate_pool`. `agenda_sha256` equality across a stem's
candidates (§6.3) then means what it says.

### 5a.4 The outcome is represented explicitly

Similarity and relation overlap do not say what happened. On 8714 "person contacts ground" is true
of the original *and* of the continuation that lands on its feet; "the actor ends lying on the
sand" is true of one. For cooking the endpoint is whether something was opened, transferred or
placed inside something — none of which is a similarity.

Per segment the evaluator freezes a small structured description
(`evaluation/agentic/outcome.py`, `outcome_v1`):

```
actor  ->  initial state  ->  interaction  ->  resulting state
```

each step a short list of **predicates** over a closed, audited vocabulary
(`configs/evaluation/agentic_outcome_vocabulary.yaml`: 35 relation spellings mapping onto nine
predicate names, plus four postures). Predicates are **derived from the original's own caches**,
not from model text — relations holding at the window start, contact pairs whose onset is inside
the future, relations of the end window, and the focal actor's end posture — so the description is
deterministic and candidate-free. The Planner may *add* a predicate the vocabulary already
contains; anything outside it, or naming a different actor, is rejected and recorded
(`add_planner_predicates`).

Predicates are **directed** (r4.1). An edge whose target is the actor is restated actor-first with
the relation INVERTED through the vocabulary's `inverses` table — `box above person` becomes
`person below box`, never `person above box` — and matching is directional, so a candidate that
reverses the pair fails the predicate and the report says "the pair is related the OTHER way
round". A relation with no recorded inverse cannot be stated actor-first and keeps the edge's own
direction, with a warning.

Existing metrics are the evidence: each predicate names the channel that decides it (`relation`,
`contact`, `posture`). Per candidate, `evaluate` reports each predicate as

- **matched** — the generated side shows it;
- **failed** — the channel has evidence there and the predicate is not in it;
- **unknown** — the channel has no usable evidence (cache missing, actor unmatched, the object
  outside the generated vocabulary). Never agreement, never a failure. Every derived predicate
  names the actor, so an unmatched identity makes ALL three channels unknown (r4.1), not only the
  posture: a relation answered from whichever track carries the actor's label is a statement
  about a different object.

The posture is the actor's TERMINAL one (r4.1): the last `end_pose_tail_s` (0.2 s) with at least
three boxes, `unknown` below that. The median over the whole future — which r4.0 used — averages
the ending away, so a clip that stands for eight frames and lies flat for two "ends upright".
Bounding-box posture *supports* a predicate; it is never definitive evidence by itself, which is
why the posture predicate is one of several and why an unmatched actor makes it `unknown` rather
than `failed`.

**The report is descriptive, deliberately.** `outcome.scored: false`: the predicates have no floors
and no ceiling yet, and §6.2 forbids uncalibrated numbers from entering a construct. What they do
is make a verdict directly auditable — the prerequisite for §6.5 held-out validation
that would calibrate them. `report.outcome` carries the per-predicate table and a one-line summary
(`"person ends flat: failed"`); `outcome_<sha>.json` carries the whole thing.

### 5a.5 Artefacts are separated from perception failure

Axis M measures the tracker, not the world: a dropped track looks like a deleted object, a
perspective change like deformation, two overlapping boxes like occlusion, a pan like a teleport.
r3.17 listed those as caveats. r4.0 makes the distinction part of the measurement
(`evaluation/scoring/artefact_corroboration.py`, `artefact_corroboration_v1`). Every candidate
violation is classed:

| class | meaning | counted? |
|---|---|---|
| `confirmed` | positive corroborating evidence — an exit while the rest of the scene's tracks continue past that frame; a size jump that survives the camera's own scale change; a displacement beyond the camera's own motion; a chromatic change with the global illumination removed | always |
| `suspected` | no corroboration and no counter-explanation — the check fired, nothing either way | under `confirmed_and_suspected` (default) |
| `explained` | a counter-explanation exists — most of the scene's tracks end or begin at that frame (a cut or a total tracking loss), the camera's zoom accounts for the area change, the pan accounts for the displacement, the object was occluded | never |

Both numbers are reported: `score` under the configured strictness and `score_confirmed_only`
beside it, plus the per-class tally, so a reader sees how much of a result rests on uncorroborated
firing. The default counts `suspected` so the §5.7 cache-edited floors stay detectable — a cache
edit leaves the rest of the scene intact and is therefore `confirmed` anyway — while
`confirmed_only` is what the validation suite compares.

**Camera and depth compensation.** `camera_track` reads the shapes the tools actually write
(r4.1): `optical_flow_estimator.global_flow_time_series` — `{pair_idx, mean_magnitude}` in pixels
over SAMPLED pairs, converted to frame diagonals with that cache's own `frame_interval` and the
frame geometry — and `depth_estimator.frame_depths[f].object_depths[*].median_depth` (there is no
frame-level median), falling back to `depth_range` and then to the 4x4 `camera_poses`.
`motion_estimator` records **no** camera motion at all, only per-object motion, and is not a
camera source. When none of them is present the track is *unknown*, and a size or motion
violation can then only ever be `suspected` — the honest answer, not a confident one.

**Units.** `CameraTrack.scale` is a log LINEAR step and a shape violation is a log AREA change, so
the comparison doubles the former: a benign 2x zoom is log 2 of camera scale and log 4 of object
area, and comparing them directly (as r4.0 did) classed that zoom as a CONFIRMED deformation — a
false positive on exactly the footage the compensation exists for.

**Sampling-aware thresholds.** A per-step bound calibrated at stride 1 is too tight at stride 4:
four frames of real motion arrive as one step. Bounds scale by √stride — sub-linear, because real
motion is correlated and because a teleport must still be a teleport at stride 4.

**Video-level floors and benign controls.** Cache edits bypass perception, so they are component
tests and are now labelled as such. `scripts/build_artefact_video_floors.py` renders the other
half as real mp4s that go through `run_tools` like any other video: five **violations**
(`vid_delete_object`, `vid_insert_object`, `vid_teleport_object`, `vid_morph_object`,
`vid_recolour_object`) and six **benign controls** (`ctl_camera_pan`, `ctl_camera_zoom`,
`ctl_lighting`, `ctl_occlusion`, `ctl_impact`, `ctl_reencode`) — the false-positive half that a
cache edit cannot test at all. Each output carries a sidecar naming the frames and the **track**
the violation touched, so the evaluation asserts that the right object was flagged, not merely that
something was. These names are a third set, disjoint from both the calibration and the held-out
validation corruptions, and they calibrate nothing.

### 5a.6 Inquiry investigates uncertainty instead of rewarding consensus

Two problems with the r3.20 loop, both of which reward agreement rather than truth.

**Correlated evidence counted as independent.** `semantic_rules_v2` takes a 0.6 majority over
level-S *checks*, but `relation_transition_f1` and `end_state_relation_f1` are both scene-graph
edges and `clip_trajectory_dtw`, `end_state_clip_similarity` and `clip_trajectory_similarity` are
all CLIP features of the same frames. Three CLIP-derived checks agreeing is one measurement
agreeing with itself — and it is enough to carry a verdict. **`semantic_rules_v3`** groups votes by
**evidence source** (`contact`, `relation`, `clip`, `vjepa`, `caption`, `pose`, and `axis_<x>` for
anything new): a source folds its own checks first (majority inside the group, a self-contradicting
source abstains), and the verdict needs `min_sources` (2) independent sources and the same 0.6
majority over *them*. Per-check thresholds (r3.18) are unchanged and still used; `semantic_rules_v2`
remains selectable via `semantic.rules_version`. The source votes are recorded in the verdict
(`source_votes`, `n_sources_*`).

**Promotion on dissent.** The r3.20 rule replaced a primary that *disagreed* with the other
level-S checks. But the dissenting check may be the one that saw the real failure — on 6369 the two
dissenters were precisely the person-filtered relation checks, and their scene-wide fallbacks
answer a question about the rest of the room. `inquiry_v3` promotes on a **demonstrated measurement
problem** (`measurement_problem`): unresolved for a named reason, a vocabulary overlap below
`min_label_overlap`, an unresolved or ambiguous actor identity (§5a.2), fewer usable samples than
the check's own `min_samples`, or no reference evidence at all (zero onsets / transitions / edges on
the original side). `dissent_promotions` is off by default and still implemented behind the flag.

**Looks.** Two looks from the same model can repeat the same mistake, so a reading still needs two
independently sampled looks (r3.20) — but the loop now chooses *what to look at* to distinguish
competing explanations rather than to re-ask the same question: the grids crop the frozen actor on
both sides (§5a.2), and the typed `look_again` window is the endpoint, the occlusion boundary or
the contact interval the state payload names.

**How the loop is judged.** By corrected decisions, newly introduced errors, remaining abstentions
and cost, against independent labels — `scripts/agentic_validation_suite.py inquiry` reports exactly
those four and refuses to call a change an improvement without a label
(`"no measured effect (changes without labels do not count)"`). Fewer abstentions is not success.

### 5a.7 The validation plan is the next milestone, not another layer

§6.5 already specifies the right experiments. Finishing them is worth more than more evaluator
machinery, and r4.0 ships the harness (`scripts/agentic_validation_suite.py`).

**The sample.** The five segments every review has looked at (OOPS 8714 / 6369 / 2447, captaincook
112 / 190) stay as **development regressions** and are excluded from the benchmark. A separate
locked set is stratified by dataset, event type, crowding, occlusion, camera motion and future
duration (`benchmark.stratify_by`), with source-video and generator holdouts, and is written once
(`agentic_validation_suite.py sample`) so it cannot drift.

**Four systems on identical rows** (`benchmark.systems`), compared only on the rows all four
produced:

| system | what it is |
|---|---|
| `full_axis_scorer` | the existing scorer: every axis, every aligned frame (`evaluation/run_scoring.py`) |
| `fixed_check_pool` | a fixed, content-specific pool of checks — no planner |
| `agent_agenda` | the frozen agent-planned agenda (`run_agentic_scoring`) |
| `agent_agenda_inquiry` | the same plus the `++` loop (`--inquiry`) |

**What is measured**, per system and per construct: agreement with independent labels *separately
for each construct* (a construct score is a claim about its own question); **confidently wrong**
decisions — a decided verdict or a decided pairwise preference that contradicts the label, the
number "fewer abstentions" hides; abstention and coverage; Planner-seed ranking stability (Kendall
τ across seeds); and GPU cost as model calls and executions per candidate. Bootstrapping is at the
source-video level throughout. **Missing-evidence bounds are labelled apart from statistical
confidence intervals**: a construct interval `[lower, upper]` is the unmeasured-mass bound of §5.3,
and the bootstrap CI around a cell mean is a separate field — they are never printed as one number.
External validation uses independent held-out labels (§6.5): synthetic pilot exports are not used.

### 5a.8 What `evaluator_version` must cover

Two components were missing, both silent. Editing a metric, the executor or the alignment changed
every number while the evaluator identity stayed the same, so two incompatible tables could be
merged without the §6.3 refusal firing. And a "rule version" is a promise about behaviour that only
its author keeps: `semantic_rules_v2` named a rule, not the code implementing it.
`evaluation/agentic/versioning.py` adds:

- **`implementation`** — a content digest of every source file that produces a number
  (`evaluation/agentic/*.py`, `evaluation/scoring/*.py`, `evaluation/skills/*.py`,
  `run_agentic_scoring.py`). Any edit is a new evaluator version, and a stale frozen agenda is
  rebuilt rather than reused. `implementation_manifest()` gives per-file digests to diff when two
  runs disagree.
- **`model_revision`** — an identifier for the checkpoint actually on disk. Marker files alone are
  NOT one (r4.1): two fine-tunes of a base model ship byte-identical `config.json` and tokenizer
  files, so a marker digest gives different weights the same name. The ladder is an immutable
  snapshot / recorded revision id (`@hf:<sha>`, `@rev:<id>`), else a digest of the WEIGHT MANIFEST
  — every shard's path and byte size — with the markers (`@w<digest>`), else the weight CONTENTS
  under `--verify-weights` (`@wv<digest>`), else an explicit `@markers:` / `@nomarkers` /
  `@unknown`. `models/vlms/` is inside the implementation digest for the same reason: the r3.16
  defect was a loader that instantiated a text-only class while configuration, prompts and weights
  stayed identical.

`component_versions()` collects every named rule version in one place, and `effective_config()` is
built from it, so a new component can no longer be added without entering the hash.

### 5a.9 Order of work, and what v4 does not claim

The order matters because each step blocks the next: an actor cannot be matched over a window that
runs past the end of the file, and calibration cannot be trusted while the anchor moves with the
pool.

| # | step | acceptance criterion | state in r4.0 |
|---|---|---|---|
| 1 | timelines | the scored window ends where the video does; short-future segments are excluded and listed | implemented; needs a decode pass per dataset |
| 2 | actor identity | the same actor across re-encoding, resizing and sampling, AND that identity controls what is scored | implemented + asserted; r4.1 wired it into execution, `CheckContext` matching, `end_pose_agreement` and Phase A calibration; **8714's ceiling is still the real test** |
| 3 | calibration bank | agenda and calibration invariant to the candidate pool | implemented; the universe is empty until `write-bank` is run |
| 4 | outcome predicates | a human can read the verdict and check it | implemented, descriptive only |
| 5 | artefact corroboration | violations survive camera/scene explanations; controls do not fire | implemented against the real producer schemas (r4.1), with log-area/log-linear units corrected; the control videos are built but unmeasured |
| 6 | evidence-source voting, inquiry on measurement problems | correlated checks cannot carry a verdict; promotions have a named defect | implemented |
| 7 | the four-system comparison | agreement, confidently-wrong, abstention, stability, cost on a locked sample | harness only — **the milestone itself is not done** |

r4.0 does **not** claim: that any construct is externally validated yet; that the outcome predicates are calibrated (they are descriptive); that axis M's false-positive
rate is known (the controls are built, not run); or that the numbers in any existing table are
comparable with r4.0's (they are not — the implementation digest alone guarantees a new
`evaluator_version`, and every result must be re-run).

**Files.**

| area | new | changed |
|---|---|---|
| §5a.1 | `evaluation/scoring/timeline.py`, `scripts/build_timeline_records.py` | `controller.clip_to_timeline`, `run_agentic_scoring` (`--timelines`, `--min-future-s`, `skipped`), `scoring/context.py` |
| §5a.2 | `evaluation/agentic/identity.py` (`terminal_posture`) | `controller.resolve_actor` / `original_context` / `resolve_candidate_actor` / `_anchor_base`, `agentic/context.py` (actor-pinned matching), `scoring/axis_e_relational.py` (`_end_pose` pinned), `evidence.actor_box`, `Check.requires_actor` in `schema`/`parser`/`freeze`/`agentic_vocabulary.yaml` |
| §5a.3 | `evaluation/agentic/calibration_bank.py`, `configs/evaluation/agentic_calibration_bank.yaml` | `run_agentic_scoring.mismatch_partner` (`--mismatch-pool`, `--require-anchors`, `anchor_gaps`) |
| §5a.4 | `evaluation/agentic/outcome.py`, `configs/evaluation/agentic_outcome_vocabulary.yaml` | `controller.freeze_outcome`, `schema.AgenticReport.outcome` |
| §5a.5 | `evaluation/scoring/artefact_corroboration.py`, `scripts/build_artefact_video_floors.py` | `scoring/axis_m_artefacts.py` |
| §5a.6 | — | `agentic/semantic.py` (`semantic_rules_v3`), `agentic/inquiry.py` (`inquiry_v3`), `configs/evaluation/agentic_inquiry.yaml`, `agentic_calibration.yaml` |
| §5a.7 | `scripts/agentic_validation_suite.py`, `configs/evaluation/agentic_v4.yaml` | — |
| §5a.8 | `evaluation/agentic/versioning.py` | `controller.AgenticConfig.effective_config` |
| tests | `evaluation/tests/test_agentic_v4.py` (29), `test_agentic_v4_integration.py` (19, producer schemas) | `test_agentic_semantic.py`, `test_agentic_review11.py`, `test_agentic_inquiry.py`, `test_agentic_controller.py` |

---

### 5a.10 Review corrections (r4.1)

The r4.0 review ran the suite and then probed the code directly. Every finding was in a
CONNECTION — a component that worked in isolation and was not actually wired to the path that
produces numbers. That is the failure mode this project keeps hitting (§9a's review tables are
mostly the same shape), so the corrections below each ship with an integration regression that
uses PRODUCER cache schemas and the real Controller, not a plausible shape
(`evaluation/tests/test_agentic_v4_integration.py`).

| # | finding | correction |
|---|---|---|
| 1 (P1) | the frozen actor did not control scoring: matching ran after `assemble()`, so it could only be reported; identity and outcome read raw caches, bypassing the `cache_keys` repair every metric uses | `resolve_candidate_actor` runs BEFORE any check, on the normalised pair context; the match is pinned into `CheckContext` instance matching (`actor_enforced`) and into `end_pose_agreement` (`actor_source: frozen`); a new metric capability `requires_actor` makes an unresolved identity `unresolved:identity_unresolved:*` instead of a number over another object; Phase A calibrates those checks under the SAME identity, and where the actor cannot be matched onto an anchor the check is unmeasurable on that segment; `original_context` gives Phase A normalised caches |
| 2 (P1) | decoded timelines reached originals only; candidates and anchors fell back to cache extent even when records were supplied | `Controller.timeline_records` resolves a decoded count for EVERY side by stem; `timeline_eligible` is applied to anchors (refuse to calibrate: `anchor_timeline:*`) and to candidates (refuse an unverified length). A candidate's SHORT future is deliberately not an exclusion — that is a property of the generation, and excluding it would let a model that emits short clips escape evaluation; it stays in coverage and in the interval |
| 3 (P1) | frozen-agenda fingerprints omitted the timeline, so adding or correcting `--timelines` changed the scored window while `load_frozen` accepted anchors calibrated over the old one | the authoritative timeline, `decoded_frames`, the timeline policy and every anchor's own length are Phase A input fingerprints |
| 4 (P1) | camera corroboration read schemas that do not exist, and compared incompatible units | adapters for the real shapes: `optical_flow_estimator.global_flow_time_series[{pair_idx, mean_magnitude}]` (pixels, sampled pairs → frame diagonals via the cache's own `frame_interval` and the frame geometry), `depth_estimator.frame_depths[f].object_depths[*].median_depth` (falling back to `depth_range`), `depth_estimator.camera_poses` 4×4 matrices. `motion_estimator` carries **no** camera motion — only per-object motion — and is no longer consulted, which the record states. Units: `CameraTrack.scale` is a log LINEAR step and `corroborate_shape` compares the log AREA change against **twice** it, so a benign 2× zoom (log 2 linear, log 4 area) is `explained` rather than a confirmed deformation |
| 5 (P2) | outcome relations lost their direction (`person above box` matched by `box above person`), and only the posture predicate was actor-gated | the vocabulary gains `inverses`; an edge whose TARGET is the actor is restated actor-first with the relation inverted (a relation with no recorded inverse keeps the edge's direction and says so), matching is directional, and the `observed` field reports "the pair is related the OTHER way round". `channel_available` requires `actor_matched` for every kind, because every derived predicate names the actor |
| 6 (P2) | "end posture" was the median log aspect over the whole future | `identity.terminal_posture`: the last `end_pose_tail_s` (0.2 s) with at least `actor_end_min_samples` (3) boxes, `unknown` below that. Frozen on the spec as `end_posture`, computed the same way on the candidate. Eight upright frames followed by two flat ones now end **flat** |
| 7 (P2) | the bank filtered its frozen universe by locally available caches, so removing the selected partner silently chose another | `CalibrationBank.resolve` takes no availability argument: selection is from the immutable bank, and an absent partner is `anchor_missing` with `unavailable_partner` named |
| 8 (P2) | `model_revision` hashed configuration files, so two fine-tunes of one base model had the same identity; the implementation digest excluded the model loader | the ladder is an immutable snapshot / recorded revision id → a WEIGHT MANIFEST digest (every shard's path and size) → weight CONTENTS under `--verify-weights` → an explicit `@markers:` / `@unknown`. `models/vlms/` is in `IMPLEMENTATION_GLOBS`, because the r3.16 defect was a loader that instantiated a text-only class while configuration, prompts and weights stayed identical |

Two decisions inside these corrections are worth stating because they could reasonably have gone
the other way:

- **A candidate's short future is measured, not excluded** (finding 2). `min_future_s` is an
  evaluator-side window check, so it gates originals and anchors. Applying it to candidates would
  remove a generator's worst clips from its own score.
- **Focal WEIGHTING is not actor-gated** (finding 1). `requires_actor` covers checks that name the
  actor. The fixed semantic checks only *weight* pairs involving focal classes, so an unresolved
  identity degrades them rather than invalidating them; their results carry `actor_match` and the
  `++` loop reads it as a measurement problem (§5a.6). Gating them too would empty the semantic
  level on every crowded segment, which is a coverage loss, not a correctness gain.

---

## 6. Correctness and reproducibility requirements

### 6.1 The benchmark agenda is independent of the candidates

For a given `evaluator_version`, the frozen agenda of a segment is a function of the original
segment, its metadata and caches, the anchor videos, and the Planner/Verifier prompts and models.
No candidate video, no candidate score, and no method-produced text enters Phase A — including
for the conditioning construct, whose specs and calibration policy are frozen text-free and whose
values are computed per candidate in Phase B from that candidate's own text (§3.3, §5.3).
Consequently:
adding a generator to a study cannot change previously published scores; evaluating candidates in
a different order cannot change them; a candidate cannot influence its own agenda. The aggregate
step asserts `agenda_sha256` equality across every candidate **of the same stem** and refuses to
tabulate that stem otherwise (§6.3). Candidate-discovered checks (Phase C) can only reach a **new** `evaluator_version`,
through the proposals file and a re-run of Phase A from the original and anchors, and a version
bump re-scores every candidate.

### 6.2 Numbers and eligibility are deterministic given (caches, frozen agenda, evaluator version, adjudications)

`CheckResult` (value, anchored value, timing fields, instance-match outcome, samples) is produced
by deterministic code from cached facts. `status` is assigned by the versioned rule set from
`CheckResult` and the frozen calibration. `CheckFinding` (the Verifier's observation and
reconciliation) is stored separately and is advisory: it influences nothing in the score unless an
adjudication decision, itself frozen and hashed, changes a status. Re-running the Verifier can
change the text of the report and the adjudication queue; it cannot change a score. Re-running
with `agentic.verifier: off` reproduces every number.

### 6.3 Versioning and compat keys

Two keys, kept separate:

- `evaluator_version` (global): hash of the Planner and Verifier prompts, the manifests and
  vocabulary, the phenomena table, the `always_on` set, `status_rules`, the weights profile, the
  anchor configuration, the planner/verifier model ids, and the calibrated weight profile version if any
  — **and, since r4.0 (§5a.8), a content digest of the implementation
  (`versioning.implementation_sha256`: every file that produces a number) and the exact checkpoint
  on disk (`versioning.model_revision`, `<key>@<digest>`)**. Without those two an edit to a metric,
  or a different set of weights under the same key, changed every number while the evaluator
  identity — and therefore the compatibility check below — stayed the same. Every named rule
  version is collected by `versioning.component_versions()`, so a new component cannot be added
  without entering the hash.
- `agenda_sha256` (per segment): hash of the frozen agenda produced under that evaluator version.
  It now also covers the frozen focal actor (§5a.2), which rides in the fixed semantic checks'
  `params`.

Compatibility is checked at two levels, because agendas and anchors are per segment while a table
spans a dataset:

| Level | Components that must be equal | Scope of the equality |
|---|---|---|
| **dataset** | `evaluator_version`, `status_rules` version, weights profile hash, `always_on` hash, calibration policy hash, scorer schema, adjudication *procedure* version | every report in one table |
| **segment** | `agenda_sha256`, per-segment `anchors_sha256` (shared calibration caches), per-segment adjudication decisions | every candidate of the same stem |
| **candidate** (provenance only) | `ca_calibration_sha` — the deferred CA calibration computed from this candidate's own text | never compared; recorded per row |

The aggregate refuses a table on any dataset-level mismatch, and refuses a *stem* on any
segment-level mismatch among its candidates (the stem is dropped and listed, the table proceeds).
Segment-level hashes are carried into every row as provenance; they are never compared across
stems. `run_scoring`'s existing refusal on weights/anchors/schema maps onto the dataset level.

### 6.4 Fallback is separate

A segment whose Phase A failed twice is scored with the full-axes path and reported in a
`fallback` column with the fallback rate. Fallback numbers are on a different scale and are never
averaged with agentic scores, nor placed in the same column.

### 6.5 Validation of the evaluator itself

Calibration data (anchors, weight fitting) and evaluation data are kept apart throughout.

> **r4.0.** This table is now the **next milestone**, not a future appendix (§5a.7): the five
> segments every review has inspected are development regressions and are excluded from the
> benchmark; a separate locked sample is stratified by dataset, event type, crowding, occlusion,
> camera motion and future duration; and the four systems of `benchmark.systems`
> (`full_axis_scorer`, `fixed_check_pool`, `agent_agenda`, `agent_agenda_inquiry`) are compared on
> the rows all four produced. `scripts/agentic_validation_suite.py` is the harness
> (`sample` / `write-bank` / `compare` / `inquiry`). Two reporting rules apply throughout: agreement
> is reported **per construct**, and the §5.3 missing-evidence bounds are labelled apart from the
> bootstrap confidence intervals — they are never printed as one number.

| Test | Question | Method |
|---|---|---|
| **Four-system comparison (r4.0)** | Does the agent layer earn its cost, on data none of the systems was developed against? | the four `benchmark.systems` on the locked sample's common rows; per construct: label agreement, **confidently wrong** decisions (a decided verdict or preference that contradicts the label), abstention and coverage, Planner-seed Kendall τ, and cost as calls / executions per candidate; bootstrap at the source-video level; source-video and generator holdouts preserved |
| **Artefact true / false positives (r4.0)** | Does axis M detect real artefacts, and does it stay quiet on benign footage? | the video-level floors and the six benign controls of §5a.5, through the full perception pipeline, asserting the flagged TRACK; reported for both `score` and `score_confirmed_only` |
| **Inquiry value (r4.0)** | Does the `++` loop improve decisions? | corrected / newly wrong / still abstaining / cost against independent labels (`agentic_validation_suite.py inquiry`); a change without a label counts as nothing |
| Held-out corruptions | Does the evaluator detect failures it was not calibrated on? | corruption types disjoint from **every** calibration floor of §3.3: temporal reversal, speed change, object swap between segments, chunk-boundary cut, identity swap, frozen mid-clip, added blur / noise, a second instance inserted. The calibration corruptions (frozen frame, mismatched segment, occluded-object deletion, scale jump, track teleport, relation jump, flicker, seam cut, dropped frames) are excluded from this test. The two lists live in `agentic_calibration.yaml` and `agentic_validation.yaml`, and a test asserts they are disjoint. |
| Uncertainty | Are CIs honest? | bootstrap at the **source-video** level whenever several segments or generations share a source; report the effective N. |
| Ranking stability across Planner seeds | Does the evaluator's *ranking* of candidates survive re-planning? | 5 Planner seeds per segment on a 50-segment sample; report Kendall τ of candidate rankings across seeds per construct, in addition to agenda overlap (Jaccard over phenomena, checks, instances; window overlap). |
| Verifier calibration | Is `confidence_stage1` meaningful? | reliability diagram of the stage-1 confidence (collected before any number is shown, §3.2) against **independent** annotations (an independent reference judge that did not see the number). `confidence_stage2` and agreement with the threshold verdict the Verifier was later shown are circular and are not used. |
| Position bias | Does display order change the observation? | re-run stage 1 on a sample with the two sides swapped; report the flip rate per check type; audit disagreements offline. |
| Sanity floors and ceilings | Does each check reproduce its own calibration under the frozen agenda? | scoped by calibration status: **anchored** (`discriminates`) checks must score the ceiling at 1 and the floor **selected at calibration** at 0; **provisional** (`ceiling_validated`) checks must pass the ceiling (≥ `ceiling_pass`) — they have no floor to assert; **deferred** (CA) checks run the ceiling/floor assertion only after their candidate-specific calibration in Phase B. Required, but it is calibration self-consistency, not validation. Responses to the other floors of the construct are recorded per check (`floor_responses`) and reported, not asserted. |
| Separation (descriptive) | How far apart do methods land? | reported as a description of the score distribution. Greater separation is **not** evidence of a better evaluator and is never used as a selection criterion. |
| Loop value (Phase A refinement) | Does anchor-driven refinement improve agreement? | `max_refine_rounds: 0` vs `2`, same cells, judged on held-out reference agreement and corruption detection only. |
| Adaptive-mode sensitivity (only if `adaptive_experimental` is ever scored) | Do rankings depend on cohort or order? | re-run with candidate order permuted and with one candidate added/removed; report rank changes; record the cohort in every report. |
| Fallback separation | Are fallback rows isolated? | aggregate step asserts no fallback row in an agentic column. |

---

## 7. Data contracts and layout

```
<cache_root>/agentic/<evaluator_version>/
  <stem>/
    agenda_r0.json                            # Phase A round 0 (+ validation warnings)
    agenda_r<r>.json                          # refinement revisions (+ change list, feedback ids)
    calibration_r<r>.json                     # per-check ceiling/floor values by construct, span, samples, match, calibration status + reason
    anchor_findings_r<r>/<check_hash>.json    # Verifier anchor reviews (stage 1 + 2) and RefineFeedback
    digest_r<r>.json                          # validated, de-duplicated feedback + trigger evaluation
    agenda_frozen_<agenda_sha>.json           # the frozen agenda; read-only
    actor.json                                # r4.0 §5a.2: the frozen ActorSpec (cues, crop, margin, runners-up)
    outcome_spec.json                         # r4.0 §5a.4: the frozen outcome predicates + their sha
    proposals.jsonl                           # Phase C proposals for the NEXT evaluator version
    <gen_video_id>/
      results_<agenda_sha>.json               # CheckResult per check (deterministic) + status + reason
      timeline_<agenda_sha>.json              # r4.0 §5a.1: both sides' authoritative timelines + what the clipping changed
      outcome_<agenda_sha>.json               # r4.0 §5a.4: per-predicate matched / failed / unknown (descriptive)
      ca_calibration_<agenda_sha>.json        # candidate-specific CA ceiling/floor from this candidate's text; ca_calibration_sha
      findings_<agenda_sha>/<check_hash>.json # CheckFinding per check (stage 1 cached, stage 2), display_order
      report_<agenda_sha>.json                # AgenticReport
      diagnostic_<agenda_sha>.json            # DiagnosticReport (Phase C), separate
      log.jsonl                               # every prompt / response / decision / timing
      evidence/<check_id>/*.jpg               # frames shown to the Verifier, with display order in the filename
  adjudications.json                          # frozen adjudication decisions for this evaluator version
```

`AgenticReport` fields: `segment`, `gen_video_id`, `evaluator_version`, `agenda_sha256`,
`anchors_sha256`, `adjudications_sha256`, `comparison_mode`, `alignment` (copied from the pair),
`checks` (spec + `CheckResult` + status + reason + `CheckFinding`), `phenomena` and `groups`
(roll-ups with status), per construct `interval` (= [`lower`, `upper`]), `coverage`,
`unresolved_mass`, `unavailable_mass`, `pass_blocked`, `no_evidence`, `floors_missing`; per
construct frozen `not_applicable_mass`, `unmeasurable_mass`, `essential_unmeasurable`;
`verifier_confidence_stage1_mean`, `contested_count`, `adjudicated_count`, `budget_used`,
`ca_calibration_sha` (`None` when the agenda has no deferred checks), and since r4.0 `timeline`
(§5a.1: the clip both sides were really scored over, and what the clipping changed), `actor`
(§5a.2: the frozen spec's digest, this candidate's match with its per-cue scores and margin, the
required labels and which of them the candidate's perception knows) and `outcome` (§5a.4: the
per-predicate table — descriptive, never a construct). `actor` also carries `enforced_on` (the
scored checks whose execution the identity gated) and `end_posture` for both sides. There is no `fallback` field: fallback
reports are a different type (`FallbackReport`) in a different column.

The run output carries two lists that are part of the result rather than a log: `skipped`
(segments excluded by §5a.1's `min_future_s` / untrusted timelines or by a missing anchor, each
with the measurement that excluded it) and `anchor_gaps` (§5a.3).

---

## 8. Prompts (drafts)

### 8.1 Planner / Observer — system (Phase A, round 0)

```
You are the observer of a video physical-reasoning benchmark. You will watch the ORIGINAL video
of a segment that contains a point of no return (PNR) at {pnr_s} s and read the dataset's
description of the activity. You have not seen, and will never see, any generated continuation.
Decide WHAT a continuation after the PNR must get right, separately for three constructs:
reference fidelity (does it match what actually happened), physical plausibility (does it obey
physical law, whatever happens), and, if the segment is long or repetitive, identity persistence
(visual/temporal quality). Produce an evaluation agenda:

1. The actors and objects that matter, named by the instance ids in the inventory when the
   distinction between instances matters, otherwise by label.
2. At most {max_phenomena} physical phenomena that must hold after the PNR, each with construct,
   subjects, onset and duration in seconds after the PNR, and a WEIGHT within its construct
   (weights within a construct sum to 1). Mark a phenomenon essential if a continuation that
   gets it wrong is wrong regardless of anything else.
3. Under each phenomenon, at most {max_checks} verifiable checks in total, each naming one metric
   or one skill from the manifests, the instances it applies to, a scored window, and its weight
   within the phenomenon (summing to 1 per phenomenon). Respect each metric's temporal support:
   whole-clip metrics may only be planned with window = full.

Prefer few, specific checks over many generic ones. Do not select checks whose phenomenon does
not occur in this video. Do not add checks for image quality; those are fixed.

## Inventory (labels, instance ids, visible spans)  {inventory}
## Tools  {tool_manifest}
## Metrics (with construct, scope, temporal support)  {metric_manifest}
## Skills (available ones only)  {skill_manifest}
## Phenomenon → check guide  {phenomena_table}
## Comparison mode  {alignment_mode_note}

Respond with ONE JSON object matching the EvaluationAgenda schema. No markdown.
```

### 8.2 Verifier — stage 1, blind observation (Phases A, B, C)

```
Check {check_id}: {kind} {metric_or_skill} on {instances} in the scored window [{start_s}, {end_s}] s
after the PNR (evidence shown from [{ctx_start_s}, {ctx_end_s}] s). What it tests: {rationale}.

You will see aligned frame pairs from the evidence window. Side A is on the left, side B on the
right; which side is the original is not told to you. You will also see distilled tool facts for
each side; every fact has an evidence id (eid) beginning with A: or B:. The perception tools may
behave differently on real footage and on generated frames; treat detector output as evidence,
not as truth.

Describe what happens on side A and on side B inside the scored window with respect to this
check, citing eids for every claim. State whether the instance(s) named by the check are the
same physical objects on both sides (matched / unmatched / ambiguous) and why. State your
confidence in this reading. Do not guess a score. Respond with ONE JSON object matching the
Observation schema.
```

### 8.3 Verifier — stage 2, reconciliation (Phase B)

```
Your observation for check {check_id} was: {observation}. Side A was the {side_a_role}.

The deterministic result is: value={value}, anchored={anchored} (floor={floor}, ceiling={ceiling}),
status={status} ({status_reason}), timing_error_s={timing_error_s}, order_reversed={order_reversed}.

Is this result consistent with what you observed? If not, name the most likely mechanism
(detector_flood | label_swap | resolution_mismatch | generated_artifact | other) and cite the eids
that support it. State your confidence in your own reading. You cannot change the value or the
status; your answer is recorded next to them and may be sent for adjudication. Respond with ONE
JSON object matching the CheckFinding schema.
```

### 8.4 Verifier — anchor review (Phase A)

```
You are reviewing the evaluation agenda for segment {stem} using calibration videos only: the
original against a re-encoded copy of itself (the ceiling) and against two continuations that
contain no information about the future (a frozen frame; a clip from another segment). For each
check you see its calibration: {calibration}. Your task is to tell the planner what is wrong with
the agenda as a description of THIS ORIGINAL: a phenomenon in the original that no check tests;
a scored window that misses or dilutes the event or cannot reach its minimum samples; an
instance the tools track under another id; a check that cannot separate the ceiling from the
floors here; a phenomenon that is more or less central than its weight says. Every item must
cite eids from the original or the calibration pairs. Respond with ONE JSON object matching the
RefineFeedback schema.
```

### 8.5 Planner — refinement turn (Phase A, round r ≥ 1)

```
This is revision {r} of the agenda for segment {stem}. Below is your previous agenda with each
check's calibration status, and the reviewer's feedback derived from the original and its
calibration videos only.

## Previous agenda A^(r-1)  {agenda_with_calibration}
## Feedback digest          {digest}
## Budget left              {budget}

Revise the agenda. For every check state change = kept | added | dropped | reweighted |
rewindowed | rescoped and cite the feedback item id that justifies any change. Drop or re-specify
checks that cannot discriminate on this segment unless you can state why the calibration is
misleading. Keep phenomenon weights summing to 1 within each construct and check weights summing
to 1 within each phenomenon. Respond with ONE JSON object matching the EvaluationAgenda schema
with revision = {r}.
```

### 8.6 Verifier — candidate feedback (Phase C only)

```
You have the full benchmark report for candidate {gen_video_id} on segment {stem}, and all
evidence for both sides. This is a diagnostic pass: nothing you say changes the benchmark score.
Report what the frozen agenda could not settle about THIS candidate and what it may have missed
about the original, as typed feedback items with eids. Respond with ONE JSON object matching the
DiagnosticFeedback schema.
```

---

## 9. Implementation plan

New package `evaluation/agentic/` (no changes to `run_tools`, additive changes to scoring).

**First milestone (recommended by the review, adopted):** a frozen, original-conditioned agenda
with reliable windowed and instance-scoped execution, explicit missing-evidence handling with
intervals, construct-separated outputs, and held-out validation. Phase A refinement, Phase C
and the experimental adaptive mode come after, and are justified only if §6.5 "loop value" shows a
gain on held-out validation.

| Phase | Work | Files | Reuses |
|---|---|---|---|
| **P0 — contracts** | `EvaluationAgenda`, `Check`, `CheckResult`, `CheckFinding`, `AgenticReport`, `DiagnosticReport`, `FallbackReport` dataclasses; extend `program_parser` with agenda/observation/finding parsing, eid validation, construct and weight-sum validation; metric manifest generator with the §5.1 fields; phenomena YAML; `always_on` YAML; `status_rules_v1`; **vocabulary gate** built from Appendix A | `evaluation/agentic/schema.py`, `evaluation/orchestrator/program_parser.py`, `evaluation/agentic/manifests.py`, `evaluation/agentic/status_rules.py`, `configs/evaluation/agentic_phenomena.yaml`, `configs/evaluation/agentic_always_on.yaml`, `configs/evaluation/agentic_vocabulary.yaml` | `program_parser` JSON repair, registries' manifests, `STEP_CACHE_NAMES`, weights-profile keys |
| **P1 — windowed, instance-scoped scoring** | `CheckContext` with scored + context windows; `instance_allow` / `pair_allow`; cross-video instance matching with outcomes; `min_samples`; timing fields (`timing_error_s`, `order_reversed`, `tempo_gap`); `window_end_gen`, `context_bounds` in `AlignmentSpec`; whole-clip guard | `evaluation/scoring/context.py`, `evaluation/scoring/alignment.py`, `evaluation/scoring/axis_*.py`, `evaluation/scoring/axes_ghi.py`, `evaluation/agentic/context.py`, `evaluation/agentic/identity.py` | `frame_bounds`, `window_skip_gen`, `axis_c` Hungarian matching, `contact_onset_tolerance_s`, DTW in `axis_d` |
| **P2 — Planner + calibration + freeze (Phase A, no refinement)** | `Planner.observe`; per-construct calibration pairs; calibration statuses with `not_applicable` / `unmeasurable` split; fixed-mass reservation and weight rescaling; freeze with hashes; PP/VQ floor-video builder | `evaluation/agentic/planner.py`, `evaluation/agentic/calibration.py`, `evaluation/agentic/freeze.py`, `scripts/build_anchor_videos.py` (extended), `configs/evaluation/agentic_calibration.yaml` | `anchors.py`, `build_anchor_videos.py` |
| **P3 — Phase B** | execution over the frozen agenda; status assignment; per-check contributions, group roll-ups, construct intervals with planned denominators; Verifier stage 1 (blinded eids, stage-1 confidence) + stage 2 with randomised display order and A/B mapping; adjudication file; assembly | `evaluation/agentic/controller.py`, `verifier.py`, `evidence.py`, `scoring.py`, `adjudication.py` | `tools_io.summarize_tools_for_frames` (extended with eids), `tool_guide.yaml`, `viz_utils` |
| **P4 — runner + aggregate** | `evaluation/run_agentic_scoring.py` (`--original-cache`, `--generated-cache`, `--segments-root`, `--anchors`, `--weights`, `--evaluator-version`, `--mode` with values `benchmark`, `diagnostic`, `adaptive_experimental`, `--compute-missing`); two-level compat check; aggregate with source-video bootstrap; BT adapter with win / loss / tie / abstain; calibration-gap table; fallback column | `evaluation/run_agentic_scoring.py`, `scripts/run_pairwise_bt.py` (adapter) | `run_scoring` pair matching, compat key, anchors |
| **P5 — validation** | held-out corruption generator; seed-stability and ranking-stability sweep; position-swap audit; split-aware validation suite | `scripts/agentic_validation_suite.py`, `evaluation/tests/test_agentic_*.py` | source-video / generator holdout splits |
| **P6 — Phase A refinement, Phase C, adaptive_experimental** *(planned)* | anchor review, refinement triggers, proposals; diagnostic phase; the r2 loop behind a flag with cohort recording | *(planned — not yet created; Phase B/inquiry handled in `evaluation/agentic/controller.py` and `evaluation/agentic/inquiry.py`)* | P2–P4 |
| **P7 — semantic-first levels and tempo (§5.6)** — DONE (§9a sixth table) | `level` + `warp`/`set` policies in the vocabulary; `event_set_recall`, `scene_graph_set_f1`, `clip_trajectory_dtw`; fixed `semantic_correspondence` phenomenon; `semantic_rules_v1` verdict + gate calibration; open-end DTW warp estimate with event anchors, cap and hash; `AlignmentSpec.with_warp`; level-ordered Phase B with the `not_comparable` status and `N_c`; per-candidate `semantic_*.json` / `tempo_*.json`; prompts; speed-change / reorder / outcome-swap validation corruptions | `evaluation/agentic/semantic.py`, `tempo.py`, `evaluation/scoring/alignment.py`, `axis_b_semantic.py`, `axis_e_relational.py`, `controller.py`, `scoring.py`, `status_rules.py`, `parser.py`, `freeze.py`, `schema.py`, configs and prompts | P1–P4; CLIP / V-JEPA / contact caches |

Tests that run without GPU: parser round-trips including eid, construct-consistency and
weight-sum validation; agenda validation against a synthetic cache; `CheckContext` windowing
equivalence (full window == today's numbers) and context/scored separation; instance matching
outcomes; status rules on synthetic `CheckResult`s including the absence cases; interval
arithmetic with the 0.9/0.1 example for both unresolved and unavailable; group roll-up with mixed
member statuses preserving mass; fixed-mass reservation and rescaling; planned-denominator
invariance; comparison outcomes are mutually exclusive on a grid of interval pairs, including
the 0.50/0.51 and no-evidence cases; two-level compat refusal (dataset vs stem);
calibration/validation corruption lists disjoint; fallback isolation; A/B eid blinding
round-trip; fixed checks present in the calibration record at the freeze; `ceiling_validated`
checks scored raw and flagged provisional; skill dispatch yields the candidate verdict for PP
and the agreement value for RF on the same synthetic facts; CA checks freeze as
`deferred_calibration` without executing in Phase A, calibrate per candidate in Phase B, and
yield `unavailable: missing_text` / `unresolved: collapsed_span_candidate` on the two failure
paths; the `usable` predicate is the same function in the trigger, freeze and scoring code
paths (a `ceiling_validated` check never fires the dead-mass or thin-agenda trigger); the
manifest `sides` field drives cache resolution and the axis L / `quality_retention` / J
boundary checks refuse to run with a single side.
Model-in-the-loop tests run on a GPU node, on the 50-segment stability sample first.

---

## 9a. Implementation status (2026-09-16, r4.0 section first)

### r4.0 / r4.1 — the reliability layer (§5a), implemented 2026-09-19

Pure Python, no torch, injected VLM, as with everything else in this package.

> **Updated 2026-09-23.** This section said "nothing here has run on a GPU node or on real
> caches". That is no longer true: PRO's first campaign (983 segments, 16 A100-80GB — see
> `AGENTIC_EVALUATION_PRO.md` §18.6) exercised §5a's timelines, frozen actor identity,
> calibration bank, exposure universe and outcome predicates on real caches, because PRO builds
> on them rather than reimplementing them. Two §5a components are now measured rather than
> asserted: the timeline's frame statuses drove every `E_unknown` in that run, and the calibration
> bank's per-category `measured` map is what made `anomaly_quality` report `not applicable`
> (PRO §16.2e). What has still NOT run on real footage is §5a.9's acceptance set — 8714's actor
> ceiling, the artefact controls and the four-system comparison — and the anomaly family itself,
> which never got an evidence grid because the generated mp4s were absent from the cluster.

**§5a.11 — cache resolution across roots (added by PRO r0.7, in the SHARED layer).**
The same segment is cached under different directory names in different roots: the run that wrote
`VideoWorldOODCache` and the one that wrote `VideoWorldOODContextCache` each stamped their own
8-hex path hash, and only the first appends `_original`. Two shared-layer functions now join them,
and because both are inside the shared implementation digest, **they move `evaluator_version` for
this evaluator too, not only for PRO**:

| what landed | where | note |
|---|---|---|
| `index_by_stem(cache_root)` | `scoring/cache_io.py` | `stem_of(dirname) -> directory` for every per-video cache under a root. `stem_of` strips exactly `_original` and the trailing 8-hex hash, so it is the join key BETWEEN roots. A stem appearing twice keeps the first in sorted order and logs it — silently picking one of two caches for one segment is how a run becomes unreproducible. |
| `build_timeline(..., dir_for=)` | `scoring/timeline.py` | per-TOOL directory resolution instead of one directory per video, so a timeline can span roots. Resolution is a UNION per tool, never a choice of root: picking one root wholesale drops whatever the other holds. |

**The join key is not the pairing key.** `stem_of` joins the same video across roots; the
ORIGINAL↔GENERATED pairing uses `seg_base_of`, because a generated clip carries its own end
timestamp and an `__extNs` tag (`..._338p910_344p433__ext11s` pairs with
`..._338p910_349p308_..._original`). Using `stem_of` there reports every pair as unmatchable.

**A measured caveat on overlays.** Overlaying `VideoWorldOODContextCache` onto the originals
recovers 8 tool caches on a CaptainCook segment but unblocks only 3 rules — the ones gated on
cache PRESENCE. Its caches carry `metadata.context_truncation` and stop at the cutoff (166 of 313
frames on `captaincook_103`), so frame-keyed rules still fail the 0.9 coverage gate, correctly. It
is the context the generator was conditioned on, not a full-clip evaluation cache.

| §5a | what landed | asserted by |
|---|---|---|
| 1 timelines | `scoring/timeline.py` (`Timeline`, `ToolTimeline`, `TimelinePair`, `clip_alignment`, `validate_pair`, `load_records`); `Controller.clip_to_timeline` on every pair context; `run_agentic_scoring --timelines / --min-future-s`, `skipped` in the output; `scripts/build_timeline_records.py` | 5 tests: measured length beats the claim; the real future of the 6369 case; three frame statuses; the window is clipped; an unverified length is reported |
| 2 identity | `agentic/identity.py` (`ActorSpec`, `ActorCues`, `match_actor`, `salience`, `required_labels`); `Controller.resolve_actor` freezes it into the agenda hash; the match is stamped on every semantic result and drives the inquiry crops (`evidence.actor_box(track_id=…)`) | 4 tests: the moving actor over the larger bystander; invariance to re-encoding / resizing / resampling; twins are `ambiguous`; a missing class is `absent` |
| 3 bank | `agentic/calibration_bank.py`; `run_agentic_scoring.mismatch_partner` resolves through it (`--mismatch-pool`, `--require-anchors`, `anchor_gaps`) | 3 tests + the rewritten controller test: pool invariance; same-source refusal; order invariance |
| 4 outcome | `agentic/outcome.py` (`SideEvidence`, `derive_spec`, `add_planner_predicates`, `evaluate`); `configs/evaluation/agentic_outcome_vocabulary.yaml`; `Controller.freeze_outcome` + `_actor_and_outcome`; `report.outcome` | 4 tests: derivation is deterministic; the 8714 landing fails the posture predicate while the contact predicate still matches; missing evidence is `unknown`; the Planner cannot invent a relation |
| 5 artefacts | `scoring/artefact_corroboration.py`; axis M reports `score`, `score_confirmed_only` and the per-class tally; camera/depth compensation; √stride bounds; `scripts/build_artefact_video_floors.py` (5 violations + 6 benign controls, with per-track sidecars) | 5 tests: a scene-wide cut is `explained`; a witnessed exit is `confirmed`; zoom and pan explain their own jumps; stride scaling; axis M emits both scores |
| 6 sources / inquiry | `semantic_rules_v3` (source-grouped majority, `source_votes` on the verdict); `inquiry_v3` (`measurement_problem`, `dissent_promotions: false`) | 5 tests: correlated CLIP checks no longer carry a verdict; one source cannot decide; promotion needs a named defect; dissent alone does not promote; the r3.20 rule still works behind the flag |
| 8 versioning | `agentic/versioning.py` (`implementation_sha256`, `model_revision`, `component_versions`); `effective_config` built from them | 3 tests: the version covers the code and the checkpoint; the digest moves when a file changes; an absent checkpoint is `@unknown` |

490 tests pass (`evaluation/tests/`, excluding `test_evaluation.py`, whose 7 failures pre-date
this work: it imports a missing `evaluation.benchmark_spec`). 48 of them are new: 29 component
tests (`test_agentic_v4.py`) and 19 integration regressions against PRODUCER cache schemas
(`test_agentic_v4_integration.py`), one per r4.0 review finding plus the Phase A identity
calibration path. Four existing test classes were
updated rather than deleted: the r3.18 per-check verdict tests now pin `semantic_rules_v2`
explicitly (v2 is still selectable, and v3 reuses its per-check thresholds), and the dissent
promotion test asserts the new refusal while a second test keeps the old rule covered behind its
flag.

**r4.1 corrections (§5a.10).** The r4.0 review found eight defects, all in the CONNECTIONS
between the new components and the execution path rather than in the components: identity did not
control scoring and read unrepaired caches; decoded timelines reached only originals; a corrected
timeline reused stale calibration; the camera adapters read schemas that do not exist and compared
log-area against log-linear; outcome relations lost their direction and only the posture was
actor-gated; "end posture" was the whole-future median; the bank re-selected a partner when a cache
was missing; and the model identity could not distinguish two checkpoints. All eight are fixed and
each has an integration regression that reproduces the review's own counterexample.

**Open from r4.0/r4.1** (all in §5a.9): the calibration bank's universe is empty until
`agentic_validation_suite.py write-bank` is run against a real cache root; the decode pass has not
been run on either dataset; the artefact control videos have not been rendered or scored; the
8714 actor ceiling has not been measured on real caches; and the four-system comparison — the
milestone — has not been run at all.

### r3.x status

The P0–P4 contracts are implemented as pure-Python modules that import without torch; the VLM is
injected. (Status note, corrected in r4.0: this sentence dated from 2026-09-16. Six GPU pilot runs
on five closed segments have since run under r3.15–r3.22 — see the pilot tables below and
`results/agentic_pilot_2026-09-18/`. What has NOT run on a GPU is r4.0's §5a layer.)

**Implementation review fixes (docs/AGENTIC_IMPLEMENTATION_REVIEW.md, 2026-09-15 → fixed 2026-09-16).**
All sixteen findings and the follow-up gaps were addressed; each has a regression test that
reproduces the review's probe through the real executor on synthetic caches
(`evaluation/tests/test_agentic_integration.py`, `agentic_fixtures.py`):

| Finding | Fix |
|---|---|
| 1 windows not enforced | `AlignmentSpec` gained explicit `scored_start_gen` / `scored_end_gen` (`windowed()`); `pairs`, `frame_bounds`, `orig_compare_start`, `window_start_gen` all derive from them, so every axis reads the same sub-window. Axis J future metrics are marked `whole_clip` (cached means). |
| 2 scope is metadata | `CheckContext.orig()/gen()` return scope-filtered caches: exact track ids on the tracker (original: requested; candidate: matched), labels on label-keyed caches, label pairs on relation caches. Skill slot objects join the scope. `scope_level` records what was actually enforced. |
| 3 correspondence skipped | `MATCH_NOT_PERFORMED` is distinct from "not required"; required correspondence must be `matched` (label-level or not-performed → unresolved). One-to-one Hungarian assignment across the requested instances. `object_tracker` added to every instance-scoped metric's `needs`. |
| 4 theoretical samples | `usable_samples()` takes the metric's own count (`num_samples`, `num_compared`, `num_pairs`, …) or `evidence_coverage × pairs`; the pair count is the last fallback and the source is recorded. |
| 5 one generation per stem | `match_candidates()` is one-to-many (stem, then seg-base) and reports discovered / paired / unpaired / evaluated / rejected counts. |
| 6 no visual evidence | `EvidenceProvider` + `VideoFrameSource` extract aligned frames and render the A/B grid in the same order as the blinded facts; frame and global-cache records get eids; the anchor review receives floor evidence; `visual_evidence` is reported. |
| 7 negative weights | every weight, window bound, sample count and threshold is validated finite and in range before the sum checks; violations reject the agenda. |
| 8 Planner overrides | temporal support, sides, calibration, presence semantics, alignment policy and required caches come from the manifest; the Planner may only narrow a scope, raise `min_samples`, extend context, add tools. Overrides are logged. |
| 9 stale frozen agendas | `evaluator_version` hashes the effective configuration (`gen_fps`, metric params, strict checks, comparison mode, frame interval); frozen agendas carry input fingerprints and capabilities (`has_ca`, comparison mode, planning mode) that `load_frozen` validates before reuse. |
| 10 CLI settings unapplied | `--weights` is loaded into metric params and strict pair checks; `--comparison-mode` is forwarded into the alignment; geometry / frame-interval / alignment-exactness gates are applied per check (`integrity_gate`). |
| 11 aggregation | stem-level compatibility on agenda, anchor and adjudication hashes; summaries grouped by experimental cell on a common segment set; source-video bootstrap CIs; pairwise win / loss / tie / abstain; CA never compared across cells; calibration-gap table. |
| 12 storage sides | `cache_storage` in the vocabulary (pixel metrics live under the generated video); camera metrics depend on the depth cache. |
| 13 skills never invoked | the executor dispatches through the full `SkillRegistry`; a test invokes every advertised v1 skill. |
| 14 context cannot reach pre-PNR | the evidence context is built from the native timelines with `pairs_for` (may enter the copied context, never scored); skill facts are sliced in every mode; events are re-indexed with tracks. |
| 15 discovery | video path from segment metadata or `--video-root`; frame count from `total_frames`; descriptions from `--descriptions` or metadata; text-only planning is flagged in the capabilities and logged. |
| 16 fallback without score | `fallback()` computes the full-axes baseline with the loaded profile (or says why it could not). |
| follow-ups | diagnostics use an explicit raw path (`raw=True`, never a benchmark number) and run the Verifier; evidence ids populate results; `alignment_policy` is recorded and its non-support noted; `substantially_equal` includes check weights; `--replay --no-verifier` is a model-free path; the mismatch floor is derived by cross-source re-pairing when no directory exists. |

**Follow-up review fixes (docs/AGENTIC_IMPLEMENTATION_REVIEW_2026-09-16.md → fixed 2026-09-16).**
Regression tests: `evaluation/tests/test_agentic_review2.py`.

| Finding | Fix |
|---|---|
| 1 same-label instances in detector-based metrics | under an instance scope the detector cache is RE-DERIVED from the selected tracks (`detections_from_tracks`), motion entries are kept by `track_id`, point tracks are tied to a track through `seed_bbox`; `scope_level` is the weakest level among the caches the check reads, and an instance check whose caches could only be filtered by label is `unresolved: instance_scope_not_enforced`. Invariance test perturbs the other instance. |
| 2 full-video motion start row | `series_start_row` honours `scored_start_gen` in every mode. |
| 3 sample units | every metric declares `sample_unit` (frames / events / windows / objects / clip); counts the metric reports are read only in that unit (`num_objects` is never a frame count); otherwise evidence is COUNTED from the scoped caches inside the scored window on every required side; calibration applies the same rule (no full / seam bypass). |
| 4 replicate overwrite | replicates (`gen_N`) are aggregated per (cell, segment) by a documented order-invariant rule (mean bounds, OR-ed flags); the cell carries the generator identity. |
| 5 common population | per construct, an explicit common ELIGIBLE population (not absent, not pass-blocked, not essential-unmeasurable, not no-evidence, coverage ≥ floor) drives both the headline means and the pairwise outcomes; all-rows descriptives and exclusion counts are reported separately; `compare` abstains on calibration-gap rows. |
| 6 evidence provider leakage | providers are built PER CALL from the pair's own videos: Phase A from the original and its calibration videos (`SegmentInputs.calibration_videos`, floors get grids too), Phase B/C from the candidate; the controller logs every provider it built and a two-segment test asserts identity. |
| 7 reuse fingerprints | fingerprints cover segment metadata, description, original and calibration video files and caches; `planning_mode` and calibration roles are compared on reuse; the evaluator version includes planner fps, verifier frames, seed and verifier state. |
| 8 events crossing the window | events overlapping the context window are kept, clamped and flagged `truncated_start` / `truncated_end`; all frame fields are re-indexed. |

**Third review fixes (six findings, 2026-09-16).** Regression tests: `evaluation/tests/test_agentic_review3.py`.

| Finding | Fix |
|---|---|
| 1 replay cannot find verified agendas | `evaluator_version` hashes only agenda-building configuration; execution options (`verifier_enabled`, `mode`, diagnostic limits) are excluded, recorded in the frozen agenda's `anchor_review` capability and in every report's `budget_used`. `--replay --no-verifier` now lands in the same directory as the verified run. |
| 2 unrelated caches inflate samples | evidence is counted from the metric's PRIMARY cache only (its `dependency_group_key`), never from every cache the check lists. |
| 3 confirmed absence = insufficient evidence | frames the tool processed with an empty result count as observations (`_frames_processed`); a candidate with valid empty detections on every frame is an observed failure, not unresolved. |
| 4 point-track association | association is made at the seed frame (`seed_frame`, default 0) and is one-to-one (Hungarian); a trajectory passing through another object's start box no longer captures its point track. |
| 5 calibration accepts what execution rejects | a label filter is instance-exact when every scoped label has a single track on that side (pair-keyed contact / relation caches carry labels only), so instance-pair contact checks reach `instance` level when labels are unique; contact events stored as list pairs survive the filter; `calibrate_check` applies the Phase B eligibility rules (scope enforcement, correspondence, samples) to the ceiling result and records the same reason. |
| 6 camera checks get zero samples | `num_steps` is a recognised frame-unit count and the fallback counts camera-pose transitions from the depth cache. |

**Fourth review fixes (three findings, 2026-09-16).** Regression tests: `evaluation/tests/test_agentic_review4.py`.

| Finding | Fix |
|---|---|
| 1 contact windows include earlier generated events | axis E bounds the generated side by the effective compared window (`window_start_gen`), not the PNR; an earlier generated contact no longer enters a later scored window. |
| 2 missing contacts read as insufficient evidence | the events sample unit counts available event EVIDENCE (`num_orig_events`, else the counted original events in the window), never `num_matched`; zero generated contacts against four original ones is an observed failure. |
| 3 calibration floors bypass the minimum | every floor result passes the same Phase B eligibility gate as a candidate; an unusable floor contributes no value and its reason is kept (`floor_reasons`), and a check whose floors exist but are all unusable is `unmeasurable: floor_unusable:…`, never provisional. |

**Fifth review fixes (two findings, 2026-09-16).** Regression tests: `evaluation/tests/test_agentic_review5.py`.

| Finding | Fix |
|---|---|
| 1 V-JEPA counts windows outside the interval | the windows unit reads `num_matched_windows` first, and the counted fallback uses axis K's own window selection (windows lying inside the scored interval on each side), never every embedding of the video. Feature caches count as present only when their matrix loads; a metric that reports "missing" while its caches are present is `unresolved: no_usable_evidence_in_window` (starved), not `unavailable`. |
| 2 count agreement on the wrong unit | `count_mae` is a frames-unit metric (it reports per-frame count comparisons as `num_samples`), no longer an objects-unit one. |

**Semantic-first / tempo implementation (P7, §5.6, 2026-09-16).** Regression tests:
`evaluation/tests/test_agentic_semantic.py` (32 tests; the three §5.6.6 validation corruptions are
exercised in-process on synthetic caches with the real executor).

| Item | Where | What was built |
|---|---|---|
| levels and policies | `configs/evaluation/agentic_vocabulary.yaml`, `manifests.py`, `parser.py`, `freeze.py`, `schema.py` | every metric carries `level`; RF detail metrics are `warp` (or `event` / `dtw`); `level` is authoritative, hashed into the check, and skills are dynamics-level |
| semantic metrics | `evaluation/scoring/axis_e_relational.py`, `axis_b_semantic.py`, `common.canonical_label` | change-based (r3.15): `event_onset_f1`, `relation_transition_f1`, `end_state_relation_f1`, `end_state_clip_similarity`; `clip_trajectory_dtw` (open-end DTW, path-tempo bound, stasis ratio, `strict_mean_cosine` diagnostic); set metrics `event_set_recall`, `scene_graph_set_f1` kept as plannable only |
| fixed semantic level | `configs/evaluation/agentic_always_on.yaml` | `semantic_correspondence`, fixed mass 0.30 (deviation from r3.9's parser rule, §5.6.4) |
| verdict + gate | `evaluation/agentic/semantic.py`, `controller.py` (`calibrate_gate`) | `semantic_rules_v2` (r3.18: per-check thresholds from the check's own floors, no-headroom abstention); gate calibrated on ceiling + floors and frozen into capabilities; an uncalibrated gate never gates (deviation, §5.6.6); an out-of-range tempo overrides only `same_event` (deviation, §5.6.2) |
| tempo | `evaluation/agentic/tempo.py`, `evaluation/scoring/alignment.py` (`dtw_path`, `AlignmentSpec.with_warp`, `gen_time_native_s`) | open-end unbanded DTW over CLIP rows, event anchors forced into the knots, ratio / gap / cost / hash, cap `[1/3, 3]`, `max_cost 0.5`; knots warp every alignment property |
| Phase B order | `controller.py` (`evaluate_candidate`) | level S first (stage 2 of its Verifier calls deferred until the verdict exists), then verdict + tempo, then detail levels under the gate and the warp; `not_comparable` never executes; PP / VQ / CA never gated; `semantic_<sha>.json`, `tempo_<sha>.json` |
| scoring | `scoring.py`, `status_rules.py` (`status_rules_v4`) | `N_c` counted as 0 in both bounds and covered; per-level RF roll-ups (`ConstructScore.levels`); `not_comparable` passes through the status rules untouched |
| reporting | `schema.py` (`AgenticReport.semantic`, `.tempo`), `run_agentic_scoring.aggregate` | verdict shares, tempo-ratio distribution and mean forfeited RF mass per cell (descriptive only) |
| prompts | `configs/prompts/agentic/planner.yaml`, `verifier.yaml` | level paragraph for the Planner; stage-1 level note; stage-2 semantic/tempo note |
| validation | `configs/evaluation/agentic_validation.yaml` | `event_reordering`, `outcome_swap` added next to `speed_change`; still disjoint from the calibration list |

**Sixth review fixes (three findings on §5.6, 2026-09-16).** Regression tests:
`evaluation/tests/test_agentic_review6.py` (each reproduces the reviewer's probe: 0.667 relation-set
F1 for a faster, shorter generation; `speed_mae` 0.607 and `path_length_ratio` 0.5 under a correct
2x warp; `path_tempo_out_of_range` for the original sampled every third frame).

| Finding | Fix |
|---|---|
| 1 faster, shorter generations truncate the original during semantic evaluation | `AlignmentSpec.independent_bounds`: for semantic checks (`build_check_context`) and the tempo estimate, `frame_bounds` returns each side's complete future instead of the common duration; the original's relation / event / feature sets are whole. |
| 2 warped dynamics metrics still penalise playback speed | `AlignmentSpec.tempo_ratio` (1.0 without a warp); axis D multiplies generated motion-estimator speeds, optical- and scene-flow magnitudes, global motion and per-second camera translation by it, and `flow_consistency` receives the generated period on the original clock. A correct 2x warp now gives `speed_mae`, `accel_mae` and `path_length_ratio` of 1.0. |
| 3 the CLIP tempo bound confuses sampling density with speed | `clip_trajectory_dtw` bounds the path tempo on elapsed seconds per side (feature rows x extraction interval / fps) and reports `orig_span_s` / `gen_span_s`; identical motion sampled at 10 vs 30 rows/s is observed with ratio 1. |

**Seventh review fixes (two findings on §5.6, 2026-09-16).** Regression tests:
`evaluation/tests/test_agentic_review7.py` (an exact "2x slower, then normal" warp of identical
motion; a 1.5 s generation against a 3 s original in the Verifier's evidence).

| Finding | Fix |
|---|---|
| 1 variable-speed correction used one span-average multiplier | `AlignmentSpec.local_tempo(t)`; axis D rescales every generated flow / scene-flow / global-flow entry and camera step by the local slope at its own moment, and compares speed profiles at corresponding original-clock times (`_speeds_on_orig_clock`, interpolation onto the original rows) instead of index resampling. The estimate now simplifies the DTW path into least-squares straight segments (`simplify_warp`, `tempo.knot_tolerance_s`) so local slopes are exact for a uniform tempo (the raw integer-row knots gave ±10%). `accel_mae` no longer normalises by a vanishing acceleration scale (floored at 5% of the speed scale). Identical motion under the exact piecewise warp scores 1.0 on speed, path length, acceleration, flow magnitude, flow consistency and global motion; the span-average warp of the same data does not. |
| 2 the semantic Verifier saw the paired (truncated) window | `independent_side_pairs`: for a semantic check the scored and context pairs join the two complete futures by fraction of each side's duration; facts, frame grid and the prompt's window bounds cover the whole original. Dynamics / appearance checks keep the paired window. |
| 3 (eighth review, 2026-09-17) the provider's text evidence still took the FIRST 64 frames, so a 90-frame future was summarised as frames 30–93 | `EvidenceProvider.spread_frames`: at most 64 frames spread evenly over the whole set with first and last kept; the regression test spies on the summariser call and asserts frames 30–119 for the original and the late relation's frames among them. |
| 4 (ninth review, 2026-09-17) scene-graph text summaries kept only the latest sampled frame's state, so an early `person above ground` vanished from the Verifier's evidence while the set metric scored it | `evidence.relation_timeline_records` (scene graphs, VLM scene graphs, RCC-8 relations): one record per relation with `holds_s` spans and a readable note, ordered by onset; the provider uses it in place of the summariser for these caches on semantic checks only (`_TIMELINE_TOOLS`); the anticipation summariser is untouched (three other pipelines rely on its state semantics). Tests assert the returned evidence CONTENT: the early and the late relation, with timestamps, on both sides. |

**Tenth review fixes (from the first GPU pilot, 2026-09-18; §5.6.1, §5.6.3, §5.6.5).** Regression
tests: `evaluation/tests/test_agentic_review8.py` (a hover candidate against a landing candidate
on every new metric and end to end; the cap; canonical labels and same-class pairs; focal
weighting; the outcome question; Phase-B order). On OOPS 8714 (detection cell) pixverse hovered
inverted for its whole 4.17 s future and out-scored wan2.7, which landed.

| Finding | Fix |
|---|---|
| 1 set metrics reward a frozen / hovering future (`event_set_recall` 1.0 for a clip whose contacts never change; the frozen floor read `same_event`, so the gate never calibrated on real segments) | fixed semantic set replaced by `event_onset_f1`, `relation_transition_f1`, `end_state_relation_f1`, `clip_trajectory_dtw` (with stasis) and `end_state_clip_similarity`; the frozen floor now reads `different_outcome` on the synthetic scene and the gate calibrates. |
| 2 recall is monotone in window length: pixverse's 142 pairs / 46,647 events over 4.17 s (114 pairs free) | F1 everywhere; generated future capped at `orig_future × tempo` (`gen_future_cap_s`); tempo estimated before the semantic level. |
| 3 the degenerate same-label filter dropped `man__man`, the actual collision | `_canon_pair` / `tempo._event_pair` drop only identical raw keys; distinct instances of one class are a pair. |
| 4 label drift (`man` / `people` / `beach volleyball player`) split one class across sides | `canonical_label` (person-word collapse + aliases) on every semantic metric and the tempo anchors. |
| 5 `clip_trajectory_dtw` rewards stasis (a static trajectory matches one instant well) | stasis ratio (generated / original trajectory energy, ≤ 1) multiplies the cosine. |
| 6 detector clutter (chairs, tables, nets) diluted the person's event | `person_or_focal` pair filter; focal labels from the Planner's RF subjects with weight 3.0. |
| 7 the Verifier had no way to say "it never lands" | blind OUTCOME question; `outcome_conflicts` counted per report. |

| 8 the semantic level read the PRE-PNR CONTEXT of every clip: the caches key each entry `i * frame_interval` (OOPS 8714: 122 entries keyed 0…484 for a 122-frame clip; anchors 97→384; wan 120→476; pixverse 163→648), so a window of native frames [79,122) selected keys 80…120 = frames 20–30. Both sides were distorted alike, so nothing errored — the ceiling and the frozen floor scored IDENTICALLY (0.21 / 0.75) because both only ever showed the shared context, which is why the gate never calibrated and set recall could not tell a hover from a landing | `evaluation/scoring/cache_keys.py`: `detect_convention` infers the stride from the keys themselves (these caches declare no `frame_interval`) and classifies `scaled` (keys `i*k` hold native frame `i` — the old seek-based sampler trusted `CAP_PROP_FRAME_COUNT`, which over-reports on VFR files, and a seek past the end returns the next sequential frame), `positional` (key `i` is native frame `i*k`) or `native`; `remap` rewrites frame maps, event frame fields and durations. Wired behind `VideoPairContext.normalise_frame_keys`, which only the agentic controller sets, so the legacy scoring path is untouched; `CACHE_KEYS_VERSION` enters `evaluator_version`. An unrecognised layout yields `frame_keys_unrecognised` — missing evidence, never a number. Verified on 8714: all 122 entries distinct, 1–2 px motion between consecutive keys, the landing's `man` detections at keys 400–484, and after the repair the anchors finally ORDER (ceiling 0.77 / frozen 0.44 / mismatch 0.00 on contact onsets). |
| 9 the flood cap silenced `event_onset_f1` exactly on crowded scenes (8714's original holds 8083 mostly one-frame events, above the 6000 cap) and the duration filter discarded every contact, because this detector writes ONE ENTRY PER FRAME (`duration_frames: 1`, the same pair recurring 39 times) rather than merged spans | raw cap raised to a pure compute bound (`_MAX_SEMANTIC_RAW_EVENTS`) with the meltdown test moved onto the number of distinct CANONICAL pairs (`max_semantic_pairs`); `_contacts_in` merges entries of one instance pair that are at most `contact_merge_gap_s` apart into spans before the duration filter, and an onset must begin after the window opens (a contact present in the window's first sample is carried over — the frozen floor reported every one of its held contacts as newly begun and scored 0.77). |
| 10 a relation TRANSITION was anchored on a single frame, so detector jitter on a re-encoded ceiling invented gains and losses (the ceiling disagreed with the original about its own transitions, F1 0.20, and the check was dropped as `fails_ceiling`) | `_smooth_states`: majority filter over `2*persist+1` frames per relation before start state, end state and transitions are derived. |
| 11 a generation whose detector never found the focal class scored 0.0 on every label-based metric — on 8714 wan2.7's caches contain no `person` at all (labels: cooler, flag, hand, object, shorts, truck), so the generation that LANDS scored 0.0 while the hovering one, whose cache did contain a person, scored 0.4 | `_vocab_gate`: when the focal / person classes are absent from the generated side's inventory while the rest of the scene corresponds (label Jaccard >= `min_label_overlap`), the metric returns missing evidence with reason `label_vocabulary_mismatch`; a genuinely different scene (the mismatch floor: closet, mirror, tennis racket) shares almost nothing and is still scored 0. The executor keeps that reason in `CheckResult.reason` instead of flattening it to "no usable evidence", because it names a cache defect a reader must act on. |

**Merged state (r3.22, 2026-09-19).** What one run of the evaluator now does, in order:

| stage | what runs | added by |
|---|---|---|
| caches | `run_tools` steps 1–22; generated videos detected with the paired original's vocabulary (`--discovery-union-root`); frame keys repaired on read for every frame-keyed cache including `object_tracker` (`scoring/cache_keys.py`) | r3.18 · r3.16/r3.17 |
| Phase A | Planner agenda + fixed sets: semantic level (6 checks), `topology_legality`, `artefacts` (5 checks, axis M), `base_quality`; calibration on ceiling + RF floors + five **cache-edited** PP floors; gate calibration | r3.15 · r3.17 |
| Phase B | tempo → semantic verdict under `semantic_rules_v2` (per-check thresholds, time-matched onsets) → dynamics / appearance under the gate and warp → PP / VQ always → Verifier two-stage per check | r3.18 · r3.9/r3.15 |
| `++` (opt-in) | the §5.8 inquiry loop: typed actions, pre-declared fallbacks, two agreeing looks with actor crops, weighted-majority stage-1 guard, demotion of a contradicted verdict; `report.variants.pp` only | r3.19–r3.20 |
| diagnostics | `scripts/audit_decodable_frames.py` (clip length vs claim, real post-PNR future), `end_pose_agreement` (plannable) | r3.21 |

**Eleventh review — generation artefacts and the missing loop (2026-09-18; §5.7, §5.8).**
Regression tests: `evaluation/tests/test_agentic_artefacts.py`.

| Gap | Fix |
|---|---|
| 1 no check looked at objects appearing, vanishing, deforming, recolouring or jittering; the skills that touch these are Planner-named and rarely run | axis M (`scoring/axis_m_artefacts.py`): five candidate-only metrics over the tracker (§5.7), fixed PP phenomenon `artefacts` (0.8 of a PP fixed mass raised 0.10 → 0.45), executor dispatch `"M"`, vocabulary entries with `sample_unit: objects` |
| 2 nothing cached looked at pixels per instance | `instance_appearance` cache (run_tools step 22, `evaluation/tools/instance_appearance.py`), a `main` for staging roots, native keys by construction |
| 3 `object_tracker` was not covered by the r3.16 frame-key repair (it keys nothing at the top level) so tracker-reading metrics still addressed stretched frames | `cache_keys` derives the key list from the trajectories and remaps `trajectory[].frame`, `frames_visible / occluded`, `first_seen / last_seen` |
| 4 PP had no floors (`exists: false`), so every PP check was `provisional` | cache-edited floors (`scripts/build_artefact_floors.py`, five roles, `exists: true`); a floor that cannot be built for a segment simply leaves the check provisional there |
| 5 the tracker's fragmentation (197 tracks / 163 frames) would read as churn | fragment merging by class + gap + IoU before any metric; area-weighted pass fractions |
| 6 no way to re-examine an `undecidable` verdict or an outcome conflict | §5.8 specification of the `++` inquiry loop; deferred by decision (run §5.7 first) — implemented in r3.19, see below |

**Thirteenth review — the `++` inquiry loop implemented (2026-09-19; §5.8).** Regression tests:
`evaluation/tests/test_agentic_inquiry.py`.

| Item | Implementation |
|---|---|
| 1 typed actions, bounded rounds | `evaluation/agentic/inquiry.py` (`run_inquiry`, `_parse_actions`), `Verifier.inquire` / `Verifier.look`, prompts `inquiry_round` / `inquiry_look` |
| 2 fallbacks in the frozen agenda | `Check.role` / `Check.fallback_for`; `_fixed_check` carries `role`, `fallback_for`, `params`; three `fb_*` checks in `agentic_always_on.yaml`; `semantic_checks()` excludes fallbacks; Phase A skips their anchor review, Phase B their observation |
| 3 variant scoring | `scoring.check_terms(..., promotions, verdict, gate_calibrated)`: the promoted fallback's result scores the primary's mass; idle fallbacks have no term; the variant gate re-applied |
| 4 verdict rule with guards | `inquiry.variant_verdict` (confidence, blind-agreement, tempo guards; `stalled` → different_outcome) |
| 5 base untouched | `AgenticConfig.inquiry_enabled` is an execution option; `--inquiry` in the runner; `report.inquiry`, `report.variants.pp`, `inquiry_<sha>.json`; a failing loop logs an error into `report.inquiry` and leaves the base report intact |

**Fifteenth review — what the loop's evidence grids showed (run 14, 2026-09-19 06:00 IST; §5.6.1, r3.21).**
Regression tests: `evaluation/tests/test_agentic_endpose.py`.

| Finding | Fix |
|---|---|
| 1 on OOPS 8714 wan2.7 scores RF 0.92 and `same_event` although its actor lands on his feet and walks off while the original's ends flat on the sand — the metric set has no notion of the posture an actor ENDS in | E.`end_pose_agreement` (§5.6.1): the median box posture of the moving focal actor over the last 0.2 s of each future, tempo-free, with `upright`/`compact`/`flat` in the detail |
| 2 …but measured on the real caches it cannot be a FIXED check: 8714's ceiling is 0.32 (the original and its re-encode pick different members of the crowd) and four of five pilot segments track no person at all | left `plannable`; the fixed semantic weights are unchanged from r3.20. The 8714 gap is recorded as an instance-identity problem (the Planner names a subject; Phase A must match it across sides) rather than a missing metric — open question 11 |
| 3 `VideoFrameSource` decoded only part of some originals, so no grid had ever shown their end (6369: 73 of 120 requested) | sequential decode (r3.20, item 5 of the fourteenth review) — and the audit below, because the same shortfall is in the CACHES |
| 4 the caches and `metadata.total_frames` claim more frames than decode (6369: 115 / 74; 2447: 152 / 88) | audited both datasets (`scripts/audit_decodable_frames.py`, job 69478): the VIDEOS are complete and the PNR index is correct; `total_frames` is the wrong number (89 % of oops, 99 % of captaincook, median real/claimed 0.74) and every cache inherits it, so the scored window promises frames that do not exist and coverage reads thin. Two consequences, both open: clip `AlignmentSpec` to the frames the caches actually hold, and select segments by REAL future length — 2447 (0.20 s of future, PNR at 93 %) and 6369 (0.58 s, 81 %) were degenerate draws, not victims of a metric bug |

**Fourteenth review — the loop's first cell (run 13, 2026-09-19 03:00 IST; §5.8.3–5.8.4, r3.20).**
Regression tests: `evaluation/tests/test_agentic_inquiry.py`.

| Finding | Fix |
|---|---|
| 1 on 6369 a 0.9-confidence look reading `same` was vetoed by one stage-1 reading of `different` (confidence 0.7, from a relation check's 6-frame grid that never showed the end) | confirmation by two independently sampled looks (`require_second_look`), stage-1 readings block by confidence-weighted majority (`stage1_rule`) |
| 2 a decided `same_event` with an outcome conflict (the 8714 hover) could not be touched | `allow_demotion`: a confirmed contradicting reading demotes to `undecidable`, never flips |
| 3 promotions only for unresolved primaries; observed-but-split primaries (6369's relation checks) had no recourse | `dissenting` + `promotion_reason: dissent`; `ask` returns the result detail (which relations flipped) |
| 4 whole-frame 320 px grids ask "same end state" without showing the actor | `evidence_grid_with_crops` + `actor_box`: a crop of the focal actor beside each frame; windows in seconds in the record |
| 5 on 2447 `look_again` failed with "no frames available" (VFR-truncated clip) | `max_decodable` clamps the pair set to what the source serves and reports `frames_unavailable` with the decodable range |
| 6 the r3.19 inquiry prompts lived in `verifier.yaml`, so revising the loop changed `evaluator_version` and forced a Phase A rebuild | prompts moved to `configs/prompts/agentic/inquiry/inquiry.yaml`, loaded over `verifier.yaml`, hashed into `inquiry_version` only; run 14 reuses run 13's frozen agendas. The superseded r3.19 entries still in `verifier.yaml` are dead text kept only to hold that version fixed; removing them is a version bump |
| 8 the Verifier "described" frames it never saw (hallucinated on scalar-only checks despite `visual_evidence=True`) | GPU probe 2026-09-18: `Qwen36Model` loaded the `Qwen3_5ForConditionalGeneration` checkpoint through `AutoModelForCausalLM`, which instantiates the TEXT-ONLY `Qwen3_5ForCausalLM` (language weights via key remapping, **zero vision parameters**, no error); a red-square / blue-circle test image was "read" as the word "soul", the 8714 grid as a handstand. Fix in `models/vlms/qwen36.py`: `AutoModelForImageTextToText` whenever the config has a `vision_config`, and a hard `RuntimeError` when the loaded model has no vision parameters. Every Planner video observation and Verifier frame grid of the first pilot was therefore text-only; the first pilot's Verifier numbers are void. |

**Twelfth review — the second calibrated pilot (run 10, 2026-09-18 → 19; §5.6.1, §5.6.2).**
Before / after the r3.16 repair on the same five segments: the gate calibrated on 9 of 14 reports
(0 of 20 before), 2447's bogus point values disappeared, 6369 kept wan2.7 > pixverse — but every
verdict read `undecidable`, pixverse's 8714 RF was unchanged (0.68) with `event_onset_f1` 0.93 for
the hover, wan2.7's label checks were all `unresolved`, and the 6369 zero-shot tempo ratios had
doubled. Regression tests: `evaluation/tests/test_agentic_review11.py`; the offline recomputation
of run 10 under v2 is `results/agentic_pilot_2026-09-18/recompute_verdicts_v2.py`.

| Finding | Fix |
|---|---|
| 1 `event_onset_f1` was a SET F1 over pair labels (`alignment_policy: set`): the 8714 hover brushes every object (47,934 raw contact entries, 17 person pairs beginning at once) and scored 0.93 ≥ the ceiling for naming the right pairs at the wrong moments | pairs are matched IN TIME: a pair counts only when its first onset in the generation lies within `contact_onset_tolerance_s` (0.5 s) of its first onset in the original, generated time divided by the estimated tempo (`AlignmentSpec.estimated_tempo`, set by the Controller with the tempo cap); precision over every generated pair still pays for invented ones; `matched_pairs` / `mistimed_pairs` (with Δt) are reported |
| 2 `tempo.event_anchors` read the RAW contact entries and zipped a pair's i-th original entry with its i-th generated one; before r3.16 those entries sat outside the window (inflated keys) and did nothing, after it the per-frame flicker produced dozens of "onsets" per pair, and `merge_anchors` ("anchors win") dragged the warp: 6369 zero-shot 1.14 → 2.39 (pixverse), 0.98 → 1.95 (wan2.7) with an unchanged DTW cost | anchors come from the semantic level's merged spans (`_contacts_in`: flicker merged, carried-over contacts excluded) and only from pairs with exactly ONE onset on each side |
| 3 `semantic_rules_v1` voted every check against one global `tau_same` / `tau_diff` in anchored units, where a check's OTHER floor sits anywhere: the mismatch floor of `clip_trajectory_dtw` at 0.41 on 6369 (so CLIP checks could never vote `different`), the frozen frame at 0.86 on `end_state_relation_f1` (so label checks could never vote `same`); 14/14 cells `undecidable`, and cc 112 failed to calibrate | `semantic_rules_v2` (§5.6.1): per-check thresholds from the check's own floors (`floor_margin`, `same_fraction`), a check without headroom above its best floor (`min_same_band`) abstains, the global pair is only the fallback; the Controller passes the calibration records to both the gate calibration and Phase B; recorded as `check_thresholds`. Offline on run 10: 13 → 9 `undecidable`, wan2.7 `same_event` on 6369 (both cells), 8714 and cc 190; every floor reads `different_outcome` and cc 112 calibrates |
| 4 wan2.7's caches contain no person because step 1 discovered `bottle, cooler, cup, flag, hand, table, truck` on that video and step 2 never searched for one; every person-level check was `unresolved` (coverage 0.55 on 8714), so the comparison could only abstain | `run_tools --discovery-union-root <original cache root>` (`evaluation/tools/discovery_union.py`): step 2 detects a generated video with the union of its own discovered objects and the paired original's (`{video}_seg{N}` join, canonical-class de-duplication so `man` beside `people` does not double-detect); the 20 pilot generations are re-detected in place (steps 2, 3, 4, 6, 9 + `instance_appearance`), the previous detector-family caches kept under `~/tmp/agentic5/redetect_backup`. Follow-up: the union can only carry over what the ORIGINAL's discovery named, and four of the five pilot originals named no person either (6369 `barbell, floor, glass window`; 2447 `basket`; cc 112 `package`; cc 190 `sink, faucet, spatula`) although a person is the subject of every OOPS clip — `--always-prompts person,hand` adds a standing vocabulary to every video of a run under the same canonical de-duplication. It changes what the caches contain, so it must be constant across a comparison; the pilot caches were NOT rebuilt with it. |

Not built in P7: a strict-and-warped double run of the same check (the Planner may plan both, the
Controller does not add the strict twin); `event`-policy window snapping as a separate mechanism
(subsumed by anchors in the warp); V-JEPA as the tempo source (`tempo.source` accepts it, untested);
thresholds and the cap remain the §10 placeholders.

The seven failures in `evaluation/tests/test_evaluation.py` (missing `evaluation.benchmark_spec`,
missing `transformers`, three skill verdict tests) predate this work (recorded 2026-09-03) and lie
in files this implementation does not touch.

Still open: label-keyed caches without a tie to a track id
(flow, scene flow, depth per-object, materials, 3-D boxes) enforce instance scope at label level
unless the label is unique on that side, and say so; PP/VQ floor videos (A.5 item 13); the GPU
pilot (A.5 item 10).

| Component | Where | Status |
|---|---|---|
| Semantic-first / tempo (§5.6) | `evaluation/agentic/semantic.py`, `tempo.py`, `scoring/alignment.py` warp | done; 32 + 6 + 7 tests (`test_agentic_semantic.py`, `test_agentic_review6.py`, `test_agentic_review7.py`) |
| Vocabulary / phenomena / always_on / calibration / validation configs (Appendix A, §3.4) | `configs/evaluation/agentic_*.yaml` | done; tests assert phenomena and fixed-set names exist in the vocabulary and the corruption lists are disjoint |
| Prompts (§8) | `configs/prompts/agentic/planner.yaml`, `verifier.yaml`, `inquiry/inquiry.yaml` | exercised against Qwen3.8-27B in the pilots (runs 10–16); the inquiry prompts sit outside `evaluator_version` |
| Contracts + hashes (§3, §5, §7) | `evaluation/agentic/schema.py` | done |
| Manifests + `evaluator_version` (§6.3) | `evaluation/agentic/manifests.py` | done |
| Planner / Verifier parsing, vocabulary + construct + weight validation, eid citation validation, A/B mapping (§3.1, §3.2) | `evaluation/agentic/parser.py` | done |
| `status_rules_v1` incl. scope/sides dispatch and absence propagation (§3.3) | `evaluation/agentic/status_rules.py` | done |
| Per-construct calibration, `ceiling_validated`, `deferred_calibration`, anchoring (§3.3, §5.4) | `evaluation/agentic/calibration.py` | done |
| Fixed set, fixed-mass reservation, freeze with masses and assertion (§3.3, §3.4) | `evaluation/agentic/freeze.py` | done |
| Per-check terms, group / phenomenon roll-ups, intervals, coverage, degenerate cases (§5.3) | `evaluation/agentic/scoring.py` | done |
| Win / loss / tie / abstain (§5.3) | `evaluation/agentic/comparison.py` | done |
| Scored vs context windows, samples, instance matching, fact filtering (§5.2) | `evaluation/agentic/context.py` | done; axis modules see the scored window through `align.pairs`, instance filtering is applied to skill fact bundles — the per-axis `instance_allow` filters inside `axis_*.py` (§9 P1) are **not** yet added |
| Evidence ids, blinding, frame grids (§3.2) | `evaluation/agentic/evidence.py` | done; grids need frames on disk |
| Metric / skill execution with construct dispatch (§3.3) | `evaluation/agentic/executor.py` | done; exercised on the pilot's real caches since run 10 |
| Adjudications (§3.3, §6.2) | `evaluation/agentic/adjudication.py` | done |
| Layout (§7) | `evaluation/agentic/storage.py` | done |
| Planner / Verifier wrappers (§8) | `evaluation/agentic/planner.py`, `verifier.py` | done; text + video/image calls, model injected |
| Controller: Phase A (observe → calibrate → anchor review → refine → freeze), Phase B, Phase C, fallback | `evaluation/agentic/controller.py` | done; `adaptive_experimental` (§9 P6) is not implemented and the runner refuses it rather than falling back to benchmark mode |
| Runner + two-level compat aggregate (§9 P4) | `evaluation/run_agentic_scoring.py` | done; `--compute-missing` refuses with a pointer to `run_tools`; `--dry-run` validates configs |
| GPU-free tests (§9) | `evaluation/tests/test_agentic_{contracts,scoring,context,controller}.py` | 94 tests pass locally (fake VLM, fake executor) |

Before a demonstration: Appendix A.5 items 10–13 (GPU pilot on one fully cached segment, instance
ids on the original side, whole-clip guards, PP/VQ floor videos), plus the per-axis instance filters.

---

## 10. Open questions

000. **Clip length and segment selection (r3.21).** ADDRESSED in r4.0 (§5a.1): `scoring/timeline.py`
   is the authoritative record, `clip_alignment` clips both frame counts to it, and
   `timeline.min_future_s` (1.0 s) excludes and lists short-future segments. Still open: the decode
   pass has not been run on either dataset, so today's records rest on `cache_extent` rather than on
   a measured decode; and `min_future_s` is a placeholder that the §5a.7 sample should set from the
   measured distribution, not from the two segments that motivated it.
00. **Actor identity (r3.21).** ADDRESSED in r4.0 (§5a.2): the actor is frozen in Phase A from
   grounded cues with an explicit ambiguity margin, matched across sides by multiple cues, and
   hashed into the agenda. Still open: the criterion that matters is 8714's CEILING — the original
   against the original re-encoded — and that needs real caches. Until it passes,
   `end_pose_agreement` stays plannable-only. Also open: `require_vocabulary` is reported, not
   enforced — a run_tools pass with the actor's classes in the discovery union is a separate job.
0. **Inquiry loop (`++` variant, §5.8, §5a.6).** Open: whether a promoted score may ever enter the
   benchmark table (today: only the `++` table). Resolved since r3.19: a tie-break needs two
   independently sampled looks (r3.20), and a promotion needs a demonstrated measurement problem
   rather than dissent (r4.0, `inquiry_v3`).
1. **Model.** Confirm the planner/verifier checkpoint: `qwen36` as wired, or a specific Qwen3 28B
   variant to be added under `models/vlms/`. Everything else is model-agnostic.
2. **Adjudication procedure.** Second independent judge (same model, swapped order, no number) vs
   offline adjudication vs both; and whether adjudication is allowed to flip `observed` → `unresolved`
   only, or both directions (proposed: both, always logged).
3. **Window granularity.** Seconds after PNR (proposed) vs phases (`boundary`, `immediate`,
   `late`) as in `horizons.py`. Seconds are more expressive; phases are more stable across seeds
   (§6.5 ranking-stability test decides).
4. **Agenda authorship.** Fully LLM-authored agendas vs LLM-ranked agendas drawn from a fixed
   per-dataset check pool. The pool variant is more reproducible; supporting both via
   `agentic.planner: free|pool` costs little.
5. **Skills coverage.** The v1 vocabulary is the eleven "runnable from caches" skills of Appendix
   A.3; `rcc8_transitive_closure` and `tunnel_effect` need slot values the Planner must supply.
   Confirm, and decide whether `allocentric_spatial` should be wired (pose alias) for v1.
6. **External validation.** Synthetic pilot exports must not be used for validation;
   construct-specific reference checks are required before any agreement number is reported.
7. **Parameter-only skills.** `container_affordance`, `support_relation`, `shell_game`,
   `invisible_displacement` need a deriver (Appendix A.5, gap 1). v1 ships without them.
8. **Construct assignment of paired skill agreement.** Axis I is filed under reference fidelity
   (agreement with the original's verdict), axis G under plausibility (the candidate's own pass
   rate). Confirm this construct assignment before freezing v1.
9. **Instance ids in older caches.** Track ids exist in `object_tracker` caches; confirm the
   original caches to be used carry them for every dataset, or the instance contract degrades to
   labels there (recorded per segment).

10. **Semantic verdict thresholds (§5.6.1).** RESOLVED in r3.18 by `semantic_rules_v2`: each
    check's thresholds come from its own ceiling and floors on the segment (`floor_margin`,
    `same_fraction`, `min_same_band` in `agentic_calibration.yaml`); `tau_same` / `tau_diff` are
    only the fallback for a check without a discriminating record. Still open: the three new
    constants are placeholders, and external validation should include a same-event /
    different-outcome check to calibrate them.
11. **Tempo cap (§5.6.2).** `tempo.max_ratio` 3 and `tempo.max_cost` are placeholders; the
    speed-change validation corruption fixes them. Implemented: an out-of-range tempo overrides a
    `same_event` reading to `undecidable` and leaves `different_outcome` alone; whether it deserves
    its own verdict is still open.
12. **Forfeit vs exclude (§5.6.4).** Not-comparable mass counts as 0 in both bounds (forfeited)
    to keep the planned denominator fixed across candidates. The alternative, excluding it from
    the denominator, would let the RF score of a different-outcome generation be set by the
    semantic level alone; rejected here because it makes the denominator candidate-dependent.
13. **Outcome predicates (§5a.4).** They are descriptive in r4.0 because they have no floors and no
    ceiling. Open: whether the resulting-state predicates should become a calibrated, weighted check
    inside reference fidelity (they would need anchors of their own, and §6.5 held-out validation to
    decide the weighting), and how large the audited vocabulary should grow before it stops being
    auditable.
14. **Artefact strictness (§5a.5).** The default counts `suspected` violations so the cache-edited
    floors stay detectable. Open: whether the benchmark should report `confirmed_only` instead, which
    the control videos will decide — if the controls fire on `suspected` at any rate, the default is
    measuring the camera.
---

## Appendix A — Availability inventory (audited against the code on 2026-09-15)

This appendix is the ground truth for what the Planner may name. It was compiled by reading
`evaluation/tools/__init__.py` (`get_all_tools`), every `evaluation/tools/*.py` and
`evaluation/skills/*.py` class (`name`, `required_tools`, the fact keys actually read),
`evaluation/run_tools.py` (`STEP_CACHE_NAMES`, `ALL_STEPS`), `evaluation/scoring/skill_sweeper.py`
(`_SKILLS`, `VERDICT_SKILLS`, `ANSWER_SKILLS`) and
`configs/evaluation/scoring_weights_v4_anchored.yaml` (`axis_metric_weights`). No tool or skill
class contains a placeholder body (`_placeholder_warning` is unused). Nothing here was executed
locally: this machine has no torch / vLLM, so availability means "wired and reachable", not
"exercised in this session". Items to exercise on a GPU node before a demonstration are listed in A.5.

### A.1 Registry tools (`ToolRegistry.auto_discover` → 15 tools)

"Cache" is the file `run_tools` writes; "on demand" means the tool can also be executed through
`BaseTool.run` by the existing orchestrator (needs the backend weights on the GPU node).

| Tool name | Declared `required_tools` | Cache written by `run_tools` | Status for the agentic evaluator |
|---|---|---|---|
| `object_detector` | — | `object_detector.json` (step 2; includes `mask_rle` per detection) | runnable from cache |
| `object_tracker` | `object_detector` | `object_tracker.json` (step 2; `mask_rle` stripped; tracks keyed `label_trackId`) | runnable from cache; source of instance ids |
| `depth_estimator` | — | `depth_estimator.json` (step 3) | runnable from cache |
| `pose_estimator` | `object_detector`, `depth_estimator` | **`vitpose_poses.json`** (step 5) — name differs; alias in `anticipation/common/tools_io.TOOL_ALIASES` | runnable from cache via alias |
| `motion_estimator` | `object_tracker` | `motion_estimator.json` (step 6) | runnable from cache |
| `spatial_relation` | `object_detector` | `spatial_relation.json` (step 6) | runnable from cache |
| `contact_detector` | `object_detector`, `depth_estimator` | `contact_detector.json` (step 6) | runnable from cache (flood gating applies, METRICS.md §5) |
| `scene_graph_builder` | `object_detector`, `spatial_relation` | `scene_graph_builder.json` (step 6) | runnable from cache |
| `material_classifier` | `object_detector` | `material_classifier.json` (step 7) | runnable from cache; whole-clip |
| `point_tracker` | `object_detector` | `point_tracker.json` (step 8) | runnable from cache |
| `optical_flow_estimator` | `object_detector` | `optical_flow_estimator.json` (step 9) | runnable from cache; `global_flow_time_series` only in caches produced after schema 4.0 |
| `scene_flow_estimator` | `object_detector` | `scene_flow_estimator.json` (step 13) | runnable from cache |
| `clip_extractor` | — | `clip_extractor/features.npy` (step 14) | runnable from cache; per-frame rows, so windowable |
| `segmentation` | `object_detector` | **no standalone cache**; masks live in `object_detector.mask_rle` | on demand only; no skill reads a `segmentation` fact (A.3) |
| `geometry` | — | **no cache** (pure Shapely / NumPy computation) | on demand only; no skill reads a `geometry` fact (A.3) |

### A.2 Caches produced by `run_tools` that are not registry tools

These cannot be executed on demand through `ToolRegistry`; they exist only if the corresponding
`run_tools` step has been run for the video. `compute_missing` (§4.4) must call the step, not a tool.

| Cache | Step | Produced by | Consumed by | Temporal support |
|---|---|---|---|---|
| `vlm_discovery` | 1 | VLM object discovery (`VLMBackend`) | Planner inventory; step 2 prompts | — |
| `boxer_3d_obbs` | 4 | BoxerNet lifting | C.`size_3d_agreement`; `spatial_relation` 3D path | whole clip (fused) |
| `vitpose_poses` | 5 | ViTPose | D pose metrics; alias target of `pose_estimator` | per frame |
| `scene_graph_builder_vlm` | 10 | VLM relation labelling | E.`scene_graph_vlm_f1` | per sampled frame |
| `frame_captioner` | 11 | VLM (helper module, 4 functions, no `BaseTool` class) | B.`frame_caption_agreement`; Axis F lexical fallback | per sampled frame |
| `video_captioner` | 12 | VLM (helper module) | B.`video_caption_agreement`; `vbench_semantic` | whole clip |
| `vbench_consistency`, `vbench_quality`, `vbench_alignment`, `vbench_motion`, `vbench_semantic` | 15–19 | registry-style tools (`VBench*Tool`) that read other caches; aggregated into `vbench.json` | Axis A | whole clip |
| `pixel_metrics` | 20 | paired LPIPS / SSIM (helper module with one non-tool class) | Axis J; generated sets only, needs the original mp4 and frames | per aligned frame (+ seam) |
| `vjepa2_extractor` | 21 | V-JEPA 2 windows (registry tool `vjepa2_extractor`, not in `get_all_tools`) | Axis K, L | windowed embeddings; `vjepa2_global_distance` is whole clip |
| `instance_appearance` | 22 (r3.17) | `evaluation/tools/instance_appearance.py`: per track, per sampled frame, mean L*a*b* and an 8-bin hue histogram of the detection's mask (COCO RLE from `object_detector`), plus whole-frame luma; CPU only, reads the video once; keys are NATIVE whatever the detector used | M.`colour_stability` | per sampled frame |

### A.3 Skills (`ALL_SKILLS` → 17) and their status

"Facts read" is what the `evaluate` body actually accesses, which is narrower than the declared
`required_tools` in every case. "Sweeper" = enumerated question-free by `skill_sweeper` today.

| Skill | Declared `required_tools` | Facts actually read | Sweeper | Status for the agentic evaluator |
|---|---|---|---|---|
| `object_permanence` | object_detector, spatial_relation, object_tracker, point_tracker | object_tracker, point_tracker | verdict | **runnable from caches** — v1 vocabulary |
| `spatiotemporal_continuity` | object_detector, object_tracker, motion_estimator, point_tracker, optical_flow_estimator | object_tracker, optical_flow_estimator, point_tracker | verdict | **runnable** — v1 |
| `size_constancy` | object_detector, depth_estimator | object_detector, depth_estimator | verdict | **runnable** — v1 |
| `solidity_violation` | object_detector, depth_estimator, segmentation, geometry, object_tracker | object_detector, object_tracker | verdict | **runnable** — v1 (declared segmentation/geometry are unused) |
| `rcc8_consistency` | object_detector, spatial_relation, scene_graph_builder | spatial_relation | verdict | **runnable** — v1 (flat ≈0.98 globally; only worth naming on a specific triple) |
| `depth_ordering` | object_detector, depth_estimator | depth_estimator | answer | **runnable** — v1 |
| `topological_forecasting` | object_detector, spatial_relation, object_tracker | spatial_relation | answer | **runnable** — v1 |
| `viewpoint_disambiguation` | object_detector, depth_estimator, contact_detector | contact_detector, depth_estimator | yes | **runnable** — v1 |
| `material_consistency` | object_detector, contact_detector, material_classifier, geometry | material_classifier, material_classifier_gt | paired | **runnable** — v1 (dual-video; Controller merges the original's facts under `_gt` as `orchestrator.py` does); whole-clip |
| `rcc8_transitive_closure` | object_detector, spatial_relation | spatial_relation | no | runnable from caches given a chain of pairs — **v1 vocabulary, Planner must supply the chain** |
| `tunnel_effect` | object_detector, object_tracker, motion_estimator, optical_flow_estimator | motion_estimator, optical_flow_estimator | no | runnable from caches — v1 vocabulary, Planner supplies object + occluder |
| `efficiency` | object_detector, object_tracker, pose_estimator, motion_estimator, point_tracker | motion_estimator, point_tracker | no | runnable from caches — **excluded from v1** (measures action efficiency, not physical consistency) |
| `allocentric_spatial` | object_detector, depth_estimator, pose_estimator, segmentation | pose_estimator | no | reads the `pose_estimator` key — needs the `vitpose_poses` alias applied to the fact bundle; **excluded from v1** until that is wired and tested |
| `container_affordance` | object_detector, segmentation, geometry | **none** — `params` only (`object_dims`, `container_inner_dims`, `aperture_dims`) | no | **parameter-only**; not runnable from caches without a deriver (A.5 gap 1) |
| `support_relation` | object_detector, spatial_relation, contact_detector, geometry | **none** — `params` only (`support_fraction`, `stability_threshold`) | no | **parameter-only**; same |
| `shell_game` | object_detector, object_tracker | **none** — `params` only (`interactions` list) | no | **parameter-only**; same |
| `invisible_displacement` | object_detector, object_tracker | **none** — `params` only (enter/exit flags) | no | **parameter-only**; same |

**v1 Planner skill vocabulary (11):** `object_permanence`, `spatiotemporal_continuity`,
`size_constancy`, `solidity_violation`, `rcc8_consistency`, `rcc8_transitive_closure`,
`depth_ordering`, `topological_forecasting`, `viewpoint_disambiguation`, `material_consistency`,
`tunnel_effect`. The other six are listed in the manifest as *unavailable* with the reason, so
the Planner does not propose them and the parser rejects them if it does.

Construct filing for skill checks: a skill's pass rate on the candidate alone is **physical
plausibility** (axis G); agreement between the candidate's and the original's verdicts is
**reference fidelity** (axis I). A check names which of the two it wants.

### A.4 Metrics the Planner may name (keys of `axis_metric_weights`, v4 profile)

Weight-0 entries in the profile are diagnostics under global scoring; they remain nameable here
because a windowed, scoped instance may be informative (§5.1), and calibration (§3.3) decides per
segment. The construct and temporal-support columns are what the metric manifest (§5.1) carries.

| Axis | Metrics | Construct | Temporal support / notes |
|---|---|---|---|
| A | `quality_absolute`, `quality_retention` (w=0) | VQ | whole clip; `sides`: `quality_absolute` candidate only, `quality_retention` both (`vbench.json` on both sides) |
| B | `clip_trajectory_similarity`, `divergence_horizon`, `clip_horizon_auc` (w=0), `frame_caption_agreement` | RF | per aligned frame (windowable); dynamics level, warped |
| B | `clip_trajectory_dtw` (new, §5.6) | RF | whole future, semantic level: CLIP cosine along the best open-end monotone warp, path tempo bounded |
| B | `video_caption_agreement`, `action_keyword_overlap` (w=0) | RF | whole clip (schema 4.0: status missing on sub-windows) |
| C | `object_presence_f1`, `geometric_agreement`, `instance_iou`, `count_mae`, `visibility_agreement` | RF | per aligned frame; `object_presence_f1` / `visibility_agreement` are the designated presence checks (§3.3) |
| C | `material_agreement`, `size_3d_agreement` | RF | whole clip |
| D | `track_similarity`, `ade_2d`, `fde_2d`, `flow_consistency`, `flow_angular_error`, `flow_magnitude_ratio`, `scene_flow_agreement`, `scene_flow_epe`, `scene_flow_angular`, `motion_profile_correlation`, `speed_mae`, `accel_mae`, `jerk_ratio`, `path_length_ratio`, `global_motion_ratio`, `camera_agreement`, `camera_rotation_geodesic`, `pose_fidelity`, `pose_pck`, `pose_oks` | RF | per frame with context (derivatives need `context_before_s`); pixel-space metrics require matching resolution (`strict_pair_checks.geometry`) |
| E | `scene_graph_triple_f1`, `scene_graph_vlm_f1`, `rcc8_frame_agreement` | RF | per aligned frame; dynamics level, warped |
| E | `event_set_recall`, `scene_graph_set_f1` (§5.6) | RF | whole future, semantic level: set comparisons, time- and order-free; plannable, no fixed mass since r3.15 (a frozen future satisfies them) |
| E | `event_onset_f1`, `relation_transition_f1`, `end_state_relation_f1` (r3.15, §5.6.1) | RF | whole future (generated side capped at orig_future × tempo), semantic level, fixed: what STARTS, what CHANGES, how it ENDS; canonical labels, person-or-focal filter, focal weight |
| E | `contact_event_score`, `contact_f1`, `contact_duration_iou` (w=0), `event_order_score`, `contact_precision` (w=0) | RF | event-aligned; report `timing_error_s` / `order_reversed`; gated by flood detection |
| G | `permanence_occlusion`, `continuity_conservation` pass rates (from sweeper) | PP | reference-free; coverage reported separately |
| H_internal | `rcc8_composition_consistency` (w=0), `cng_transition_legality` | PP | per pair over the window |
| H_paired | `rcc8_trajectory_similarity` | RF | per common pair, run-length trajectories; tempo-relaxed |
| I | `verdict_agreement`, `depth_ordering_concordance`, `topology_forecast_agreement`, `material_consistency` | RF | paired skill agreement |
| J | `lpips_future`, `ssim_future`, `tlp_ratio` | RF | per aligned frame; step-20 cache, generated sets only |
| J | `boundary_lpips`, `boundary_change` | VQ | the PNR seam only; `sides: seam` (last context frame, first generated frame, first original future frame, from the paired step-20 cache) |
| K | `vjepa2_similarity`, `vjepa2_horizon_auc` (w=0) | RF | windowed embeddings (window ≥ one V-JEPA window) |
| K | `vjepa2_global_distance` | RF | whole clip |
| L | `clip_longrange_drift_match`, `clip_adjacent_jump_match`, `vjepa2_longrange_drift_match` | VQ | compared window, lag-based; `sides: both` — the original's own drift / jump statistic is the normaliser (`axis_l_consistency.py`) |
| F | `prompt_adherence_gen`, `conditioning_realisation` | CA | textual-anticipation cells only; spec frozen text-free, values computed in Phase B from the candidate's own text; method-specific output |
| F | `prompt_correctness_orig` | — | scores the anticipation text, not the video; reported with the anticipation results, not by this evaluator |

Metric names used anywhere in this document that are **not** in this table were errors in the
first draft and have been corrected (`object_motion_profile` → `motion_profile_correlation`,
`point_track_similarity` → `track_similarity`, `camera_trajectory_agreement` → `camera_agreement`,
`A.subject_consistency` → a VBench dimension inside `quality_absolute`, not a metric).

### A.5 Gaps and items to audit before a demonstration

1. **Parameter-only skills** (A.3): `container_affordance`, `support_relation`, `shell_game`,
   `invisible_displacement` compute nothing from caches. To use `support_relation` for the
   `loss_of_support` phenomenon, a deriver must compute `support_fraction` from
   `boxer_3d_obbs` / `object_detector` boxes through `GeometryTool.support_fraction`; none exists.
   v1 ships without these four.
2. **Name mismatches** that the parser must map: `pose_estimator` (tool, skill facts) ↔
   `vitpose_poses` (cache); `vbench` (aggregate) vs the five `vbench_*` sub-caches.
3. **Declared vs read dependencies**: every skill declares more `required_tools` than it reads.
   The Controller's dependency resolution must use the *read* set (A.3, column 3), otherwise
   `solidity_violation` would be blocked on a `segmentation` cache that never exists.
4. **No on-demand path for VLM caches**: `frame_captioner`, `video_captioner`,
   `scene_graph_builder_vlm`, `vlm_discovery`, `material_classifier` require the vLLM session
   steps (`VLM_SESSION_STEPS = {1, 7, 10, 11, 12}`) — `compute_missing` for these means a
   `run_tools` invocation with a loaded VLM, not a `BaseTool.run`.
5. **Schema 4.0 gating** (METRICS.md §9): with the strict default, B and C are gated on every
   `future_only` pair by the whole-clip caption/material/size metrics, and C/E on every
   frame-skip-3 cache by `evidence_coverage`. Under this design whole-clip metrics are separate
   checks with `window: full` (§5.1), so they cannot gate windowed checks; the `evidence_coverage`
   requirement is replaced per check by `min_samples` at the coarser side's sampling. The profile
   decision for `run_scoring` remains the user's.
6. **Legacy caches** lack step-9 `global_flow_time_series`; `global_motion_ratio` is missing on
   them. Anchor caches must be built with the same `run_tools` version as the candidates.
7. **Existing orchestrator tests**: 7 pre-existing failures in the orchestrator test group were
   reported on 2026-09-03 (`evaluation/tests/test_evaluation.py`, missing-module case). They
   must be triaged before the agentic layer reuses `program_parser` and the registries.
8. **Planner few-shots** in `prompt_templates.py` cover only S1, S2, S8, S10; the agentic
   Planner needs new few-shots per dataset (§3.1) and none exist yet.
9. **Model**: `qwen36` is wired for text and video; the "28B" checkpoint named in the request is
   not (§1.6). `generate_from_video` with side-by-side evidence frames (§3.2) is untested.
10. **Nothing in this appendix has been executed in this session.** Before a demonstration, run
    on a GPU node, on one segment with full phase-2/3 caches on both sides and its calibration
    videos (ceiling, the two RF floors, and the PP/VQ floors once item 13 is done): (a) `ToolRegistry` / `SkillRegistry` auto-discovery and manifest rendering, (b) each
    v1-vocabulary skill through the sweeper-style fact bundle, (c) each axis `compute` on a
    `CheckContext` with a non-trivial scored window, context window and instance allow-list,
    (d) `Qwen36Model.generate_from_video` with the Planner prompt, (e) one full Phase A
    (observe → calibrate → freeze) and one Phase B (execute → status → blind observe → reconcile),
    and (f) record wall-clock and GPU seconds per phase to replace the cost paragraph in §4.5.
11. **Instance ids on the original side**: confirm that `object_tracker` caches for every dataset's
    originals carry stable `label_trackId` keys over the compared window; where they do not, the
    instance contract degrades to labels for that segment and the report says so.
12. **Whole-clip embeddings**: `vjepa2_global_distance`, `video_caption_agreement`,
    `material_agreement`, `size_3d_agreement`, `quality_absolute` cannot answer window-specific
    questions from the cached representation; the manifest marks them `whole_clip` and the parser
    enforces `window: full`.
13. **Construct-specific floor videos do not exist.** `scripts/build_anchor_videos.py` builds the
    ceiling and the two RF floors only. The PP floors (occluded-object deletion, scale jump,
    track teleport, relation jump) and VQ floors (flicker, seam cut, dropped frames) of §3.3
    require editing the original's future with the detector masks and tracks already in the
    caches, then running the perception pass on the edited videos. Until they exist PP and VQ
    checks take the `ceiling_validated` path (§3.3): scored on raw values, flagged
    `provisional`, tabulated apart from calibrated results, with `floors_missing` on every
    report for those constructs.
