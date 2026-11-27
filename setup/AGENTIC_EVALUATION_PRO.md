# Agentic Evaluation PRO (r0.7.1) — Anomaly / Interaction / Event layers with causal plausibility and explanation-based comparison

**Status:** design r0.3, **implemented at r0.7.1** (2026-09-23) in `evaluation/agentic_pro/`,
`configs/evaluation/agentic_pro*.yaml`, `configs/prompts/agentic_pro/` and
`evaluation/tests/test_agentic_pro_*.py` + `test_pro_invariants.py` (1074 tests).
`pro_implementation` = `71fec5c5c5dbf517`; the r0.7.0 build (`0f930cb5f3f3a5da`) is superseded and
its records are orphaned by that hash, deliberately (§16.2e).

**A GPU run HAS now happened** — and it is the source of §16.2e and §18.6. 983 segments were
scored across 16 A100-80GB on 2026-09-23. What it established, in one line each: the prompts do
answer at scale (0 failures in 7 h); `semantic_fidelity` carries real signal (265 distinct
headlines over 0–0.857); **`anomaly_quality` produced nothing at all** because the generated mp4s
are not on the cluster, so no evidence grid can be rendered and L1 confirmation never runs; and
the measured cost is **413 GPU-s per video**, not the 47–91 s §18.3 projects from a vLLM
benchmark. No number in §8's anomaly family has yet been produced from real footage. The
requirement → code → test checklist is §16; what is still open is §16.3. It is written against
the code as it stands after `setup/AGENTIC_EVALUATION.md` r4.x (the Planner / Verifier / Controller
evaluator, uncommitted) and reuses that evaluator's reliability layer wholesale: the timeline
record, the frozen focal-actor identity, the calibration bank, the outcome predicates, the artefact
corroboration classes, evidence-source voting and the implementation digest in `evaluator_version`.
PRO does not replace that evaluator. It adds the three things it does not produce: **human-readable
anomaly annotations in a fixed taxonomy**, **interaction- and event-level structure over time**,
and an **explanation-based semantic comparison** of what happened in the original against what
happened in the generation.

**Revision history**

- r0.7.1 (2026-09-23) — after the first real GPU campaign. One code fix (`scan_enabled` was wired
  into `process_video` but not `annotate_bank`, so `--no-l1-scan` ran different proposers on the
  bank and the candidates) and three findings that change how the evaluator must be OPERATED, not
  what it computes: §16.2e. The implementation digest moves, so r0.7.0 records are orphaned.
- r0.7 (2026-09-22) — the throughput revision: reuse what is already on disk, batch what is not,
  and make the L1 scan switchable. §16.2d. Believed at the time to change no score; §16.2e records
  that this was wrong for `--no-l1-scan`.
- r0.3 (2026-09-19) — after the second review, which found the r0.2 fixes right in direction and
  wrong in the mathematics and the execution order. (1) **Anomaly rates are now bounded by
  construction** (§8.1): the unit is an (entity, frame) cell of a **fixed evaluation exposure**
  that covers the whole region whether processed or not, a cell counts at most once with the
  largest severity multiplier touching it, multipliers are ≤ 1, and observed / unknown mass are
  computed from the timeline, not from records; the excess propagates both sides' bounds
  (`excess_lower = max(0, gen_lower − orig_upper)`, `excess_upper = max(0, gen_upper −
  orig_lower)`); the headline of a lower-is-better score is its **upper** bound — the rule is
  "headline = conservative endpoint", not "headline = lower". (2) **Lineage no longer
  broadcasts** (§7.4): a judgement votes once, in its primary family; lineage only decides which
  judgements are the *same* evidence; an invariant asserts one judgement can never satisfy
  `min_sources`. (3) **Phase 0 is an explicit bootstrap** (§9.1): preliminary participant
  discovery → freeze → bank *statistics* in declared units at fixed bootstrap settings →
  thresholds → final annotation; every calibrated rule names its statistic and unit (§3.6).
  (4) **Unknown interaction mass is defined from the timeline** (§8.2): unprocessed windows carry
  an expected count from the original's own processed density, `known_empty` is distinct from
  `not_observed`, and a component becomes `not_applicable` only for *structural* emptiness under
  full coverage. (5) **Fidelity uses the full reference horizon** (§3.1): the original's future
  is the horizon on both clocks via the warp; a generation that ends before it has the remainder
  `not_reached`, which is observed absence, never unknown; common exposure is used for paired
  anomaly rates only. (6) **Validation no longer edits the metric on test** (§13): a `dev` split
  with generated examples and reference preferences freezes category eligibility and weights; the
  originals-only bank calibrates noise; a failed gate on `test` blocks release or qualifies the
  report. (7) **Ablation tables are declared** (§9.3): benchmark tables require profile equality;
  an ablation table names the varied settings and requires equality on everything else. Smaller:
  the status enum is four values with an `outcome` sub-field on `observed`; an unmet `requires` is
  `unobservable` everywhere and `not_applicable` is reserved for a failed `applies_when` or an
  exception; the brief-defect fixture now tests the `event_breaking` count that exists for it;
  an L4 verdict whose back-linked annotation is `omitted` stays `undetermined`; the r0.2 history
  entry's GPU figure is corrected to §9.2's.
- r0.2 (2026-09-19) — after design review. The review found that perception failures and repeated
  model judgements could become confident benchmark scores through six paths, all of which are
  closed here: (1) §5.3 discarded the effect-before-cause links that §6.2 needed to detect
  `effect_before_cause` — links are now **mechanism hypotheses** with signed latency, kept and
  evaluated; (2) §7.1 asked a monotone DTW path for order inversions it cannot represent —
  matching is now a **participant-aware assignment** with explicit unmatched entries, precedence
  violations are counted among matched pairs, and DTW is kept for tempo only; (3) "missing evidence
  never raises a score" was a sentence, not a mechanism — every entry now carries one of **four
  evidence statuses** (`observed`, `unobservable`, `unresolved`, `omitted`), unknown mass
  enters the **bounds** rather than leaving the denominator, the headline is the lower bound, and
  a test asserts that removing evidence cannot improve it; (4) §7.4 added PRO channels as new
  voting sources although they descend from the same caches — every derived record now carries
  **evidence lineage** and votes are grouped by lineage family; (5) the pre-checks and rubrics
  stated universal physical expectations that are not universal — every rule now declares
  **required observations, applicability conditions and exceptions**, and an unmet requirement is
  `not_applicable`, never `implausible`; (6) budget caps changed which failures were evaluated
  while staying outside the version — an **execution-profile hash** now rides on every cache key
  and report, and comparisons are like-profile only. Also: provisional visual entities for
  detector blind spots (§3.4), matched-interval calibration with a floor *distribution* from the
  bank rather than one original (§3.6), participant correspondence as a prerequisite (§4.2, P1),
  severity split into perceptual extent and functional impact with dedup by defect identity
  (§2.3), complete soft-match accounting with precision *and* recall (§8), `anomaly_burden`
  renamed `anomaly_quality` (it was a quality), the "reference-free" label replaced by "paired
  excess" where the number depends on the original, the budget arithmetic corrected (12 candidates
  ⇒ 24 looks; L4-created candidates budgeted; 500 generations ≈ 65–100 GPU-hours before originals),
  `no_response` filed under C4 in the validation table, and §13 rewritten with blind reference
  annotation, separated annotation resolutions, locked holdouts, ablations, invariant fixtures and
  predeclared release gates.
- r0.1 (2026-09-19) — first design.

**Review disposition (r0.3).** Every item of the second review was accepted; none needed a
qualification. The first review's two qualifications stand.

**Review disposition (r0.2).** Every item of the review was accepted. Two are accepted with a
qualification: two independently sampled looks stay in the protocol as a **consistency check** and
are labelled as such (they are not evidence of independent correctness, and a second model does not
make them so — §15 q7); and execution caps stay outside `evaluator_version` as r4.0 decided, but
enter a separate **execution profile** that every comparison must match (§9.3).

**Scope.** One (original, generated) pair at a time, on the perception caches written by
`evaluation/run_tools.py` (steps 1–22) plus decoded frames, with one multimodal LLM
(Qwen3.8-27B, `--model-key qwen38_27b`, loaded through the wired `Qwen36Model` path in
`evaluation/run_agentic_scoring.py`). Outputs are per-video annotation records, per-pair
comparison records and per-model score tables. Every number is produced by versioned code from
the records; the MLLM writes annotations, never scores (§0.3).

---

## 0. Principles carried over, and the ones PRO adds

### 0.1 What the r4.0 evaluator already gives, and where it stops

The r4.0 evaluator answers *"how far is this generation from the recorded future, and is it
physically sound?"* with construct-separated intervals. It stops short in three places that PRO is
built for:

| gap | what r4.0 has | what PRO adds |
|---|---|---|
| **annotation** | axis M rates (`unexplained_entry_rate`, `shape_stability`, …) and skill pass rates: numbers per window, with flagged track ids as a side channel | a list of **anomaly annotations** in the eight-category taxonomy of §2, each with its own label, span, objects, mechanism, evidence and severity — structured per-instance records so category-level precision and recall can be audited |
| **temporal structure** | one scored window per check; the semantic level compares onsets / transitions / end state as sets over the whole future | a **1 s sliding-window interaction layer** and an **event layer** over larger spans, each a typed record with evidence, on both sides |
| **explanation** | the Verifier's blind stage-1 reading of one check, and a one-line outcome summary (`"person ends flat: failed"`) | a **causal plausibility verdict per interaction** and an **explanation-based diff** of the two event structures — what matched, what was substituted, what is missing, what was hallucinated, and why |

### 0.2 Rules that do not change

These are the r3/r4 rules that made the existing numbers trustworthy; PRO inherits them, and r0.2
makes three of them executable rather than stated.

1. **Nothing candidate-dependent decides how a candidate is judged.** Taxonomy, rubrics,
   vocabularies, window sizes and thresholds are frozen per evaluator version; per-segment
   thresholds come from the original plus the calibration bank (`calibration_bank_v1`), never from
   the current candidate pool (r4.0 §5a.3).
2. **Missing evidence never raises a score — as an invariant.** Every entry that a score reads
   (anomaly candidate, window, interaction, link, diff entry, predicate) carries an
   `evidence_status` from exactly four values, the first with an `outcome` sub-field:

   | status | meaning | enters |
   |---|---|---|
   | `observed` (`outcome: present` / `absent`) | the channel looked and found it / looked and found nothing (`known_empty`) | the point estimate and both bounds |
   | `unobservable` | the channel never looked: `Timeline.frame_status ∈ {not_processed, past_end}`, cache missing, participant unmatched, object outside the detection vocabulary, a rule's `requires` unmet, `perception_gap` | the **optimistic** bound only (r4.0 §5.3 convention: unavailable mass is possible credit, never earned credit) |
   | `unresolved` | the channel looked and the interpretation did not settle: looks disagree, precedence ambiguous, rubric split | the optimistic bound only |
   | `omitted` | a budget cap stopped the work (§9.3) | the optimistic bound only, and the cap is named in the report |

   Every score is a triple `(conservative, point, optimistic)`; the **headline is the
   conservative endpoint** — the lower bound of a higher-is-better score, the **upper** bound of
   a lower-is-better one (an anomaly rate, a timing residual). The observed-only point estimate
   is a diagnostic printed beside it with its coverage. Unknown mass is defined **from the
   timeline** (which cells and windows were never processed, §8.1, §8.2), never from the records
   that missing evidence failed to create. A test (`test_pro_invariants.py::
   test_removing_evidence_never_improves_headline`) deletes caches, windows, looks and budget from
   fixtures, runs the **whole pipeline** (record creation, component eligibility, aggregation)
   and asserts the headline of every score is monotone in the conservative direction.
3. **The MLLM observes blind before it sees any number or role**, sides are lettered A/B in random
   order, every claim cites evidence ids, and a reading counts only when two independently sampled
   looks agree (r3.20). Two looks are a **consistency check on one judge**; they are not evidence
   of independent correctness and are never counted as two votes (§0.3 rule 11).
4. **Every tool-derived detection is a proxy** and is classed `confirmed` / `suspected` /
   `explained` with camera and depth compensation (r4.0 §5a.5). PRO extends the classes from axis M
   to all eight anomaly categories.
5. **The timeline is authoritative.** Windows are laid over `Timeline.n_frames`, never over
   `metadata.total_frames`; segments under `timeline.min_future_s` are listed, not averaged in.
6. **Versioning covers the implementation.** Prompts, rubrics, vocabularies and every source file
   that produces a number enter `evaluator_version` (`evaluation/agentic/versioning.py`).

### 0.3 Rules PRO adds

7. **Annotations are the unit; scores are derived.** The MLLM and the tools produce typed
   records (`AnomalyAnnotation`, `InteractionRecord`, `EventRecord`, `CausalLink`,
   `PlausibilityVerdict`, `SemanticDiff`). Scores are functions of those records computed by code,
   so a score can always be traced to the annotations that produced it, and an annotation can be
   audited by a human without reading a number.
8. **Concreteness is enforced by the parser, not requested in the prompt.** An annotation without
   a category, a frame span inside the timeline, at least one grounded entity (§3.4), a mechanism
   from the closed list and at least one cited eid is rejected and re-asked once; a second failure
   is recorded as `ungrounded` and excluded. "The motion looks unnatural" is not an annotation.
9. **One defect, one annotation.** Two annotations are the same defect when they share a
   mechanism, a participant and overlapping evidence (§2.2); category and span overlap alone never
   merge them, so two different mechanisms on one object in one second stay two annotations.
10. **The original is annotated by exactly the same pipeline** on the common exposure (§3.1),
    and its rates are the paired baseline of every excess measure. Numbers that subtract or
    threshold on the original are **paired**, and are labelled so; only the raw per-video rates
    are reference-free.
11. **Every derived record carries its evidence lineage** — the set of evidence *families* it
    descends from (`tracker`, `depth`, `contact`, `relation`, `flow`, `appearance`, `pose`,
    `clip`, `vjepa`, `caption`, `material`, `mllm`) — propagated through every layer. Lineage
    records **dependency**; it is not a vote. A judgement votes **once**, in its single
    `primary_family` (the family whose evidence decided it; `mllm` for anything an MLLM reading
    decided), and lineage is used only to recognise two judgements as the same evidence (§7.4).
    Invariant: one judgement, whatever its lineage, can never satisfy `min_sources` alone. A
    layer is never a new source.
12. **Every physical rule declares what it needs to be true before it may fire**: the
    observations it requires, the conditions under which it applies, and the legitimate
    exceptions. An unmet requirement means the rule **could not look**: the instance is
    `unobservable` for that rule. A failed `applies_when` or a present exception means the rule
    **does not apply**: `not_applicable`. Neither ever makes the instance `implausible`
    (§6.2, §6.3), and the two are never conflated, because only the first carries unknown mass.

---

## 1. Design overview

```
                       ┌──────────────────────────────────────────────────────────────┐
  caches (steps 1–22)  │  L1  ANOMALY ANNOTATION      (per video)                      │
  + decoded frames     │      tool-triggered candidates  ⟶  MLLM confirm (2 looks)      │
  + Timeline           │      MLLM window scan           ⟶  grounding  ⟶ corroboration  │
  + participant set    └──────────────┬───────────────────────────────────────────────┘
                                      │ anomaly ids, spans, entities, lineage
                       ┌──────────────▼───────────────────────────────────────────────┐
                       │  L2  INTERACTION DETECTION   (per video, 1 s window, 0.5 s stride) │
                       │      tool proposals per window  ⟶  MLLM tuple(s) per window   │
                       │      merge across windows into interaction spans              │
                       └──────────────┬───────────────────────────────────────────────┘
                                      │ interaction spans
                       ┌──────────────▼───────────────────────────────────────────────┐
                       │  L3  EVENT DETECTION         (per video, change-point windows) │
                       │      boundaries from interaction/relation change points       │
                       │      EventRecord: participants, preconditions, outcome         │
                       │      CausalLink: mechanism HYPOTHESES with signed latency      │
                       └──────────────┬───────────────────────────────────────────────┘
                                      │
                       ┌──────────────▼───────────────────────────────────────────────┐
                       │  L4  CAUSAL PLAUSIBILITY     (per video, per interaction/link) │
                       │      applicability gate ⟶ pre-checks ⟶ MLLM rubric ⟶ verdict │
                       │      links each implausible verdict to L1 anomaly ids         │
                       └──────────────┬───────────────────────────────────────────────┘
                                      │  original side ⇄ generated side
                       ┌──────────────▼───────────────────────────────────────────────┐
                       │  L5  SEMANTIC COMPARISON     (per pair)                       │
                       │      tempo (DTW, time only) ⟶ participant-aware assignment    │
                       │      precedence + timing reported apart ⟶ SemanticDiff        │
                       │      outcome predicate agreement ⟶ verdict + explanation      │
                       └──────────────┬───────────────────────────────────────────────┘
                                      │
                              SCORES (code only): bounds first, point estimates as
                              diagnostics; per video ⟶ per model, bootstrap CIs
```

Layers L1–L4 run on **each video independently** (original and every generation), so the original
gets its own anomaly list, interaction spans, events and plausibility verdicts. That is what makes
L5 a comparison of two explanations rather than a similarity, and what makes the original's own
annotation rate the paired baseline (§0.3 rule 10).

What is code and what is the MLLM:

| step | code | MLLM (Qwen3.8-27B) |
|---|---|---|
| L1 candidates | axis M, skills, topology legality, contact / motion / depth rules (§3.3) | window scan of frame grids with participant crops (§3.4) |
| L1 confirmation | grounding, dedup, corroboration, extent bounds | two blind looks per candidate, mechanism and impact reading |
| L2 | windowing, contact onsets, relation transitions, motion onsets, merge | interaction tuple(s) per window |
| L3 | change-point boundaries, predicate derivation (`outcome.derive_spec`), link validity fields | event description, boundary confirmation, mechanism hypotheses |
| L4 | applicability gates, pre-checks, verdict from rubric answers | rubric answers per `state_change_type` |
| L5 | tempo estimate, assignment, precedence, timing, outcome evaluation, diff bookkeeping | explanation of each `substituted` / `missing` / `hallucinated` entry |
| scores | everything | nothing |

---

## 2. The anomaly taxonomy (Layer 1 vocabulary)

### 2.1 Categories

The eight categories are the annotation vocabulary and are frozen in
`configs/evaluation/agentic_pro_taxonomy.yaml`. Each carries a definition, an *exclusion* (what it
is not), the mechanisms it may be filed with, and the evidence channels that may propose it.

| id | category | definition (as annotated) | mechanisms (closed list) |
|---|---|---|---|
| **C1** | Object permanence violation | an entity unexpectedly appears, disappears, duplicates, or changes identity without a physically plausible cause | `appear`, `vanish`, `duplicate`, `identity_swap`, `merge` |
| **C2** | Temporal coherence breakdown | a persistent entity is rendered inconsistently across adjacent frames: texture, geometry detail or fine structure changes abruptly without physical cause — **excluding** appearance, disappearance or identity change (C1) | `texture_flicker`, `detail_morph`, `part_drift`, `colour_shift`, `outline_jitter` |
| **C3** | Material / state inconsistency | implausible material properties or state transitions: liquids behaving like solids, unnatural deformation, a state change with no agent | `wrong_phase`, `implausible_deformation`, `spontaneous_state_change`, `reversed_state_change`, `material_swap` |
| **C4** | Contact / interaction failure | missing, incorrect or physically implausible interaction between objects: no contact response, hovering, passing through a hand, a grasp without closure | `hover`, `no_response`, `phantom_grasp`, `contact_without_effect`, `missing_support` |
| **C5** | Causal sequence violation | cause–effect order or timing is violated: an effect precedes its cause, a response is delayed or inconsistent with its trigger | `effect_before_cause`, `delayed_response`, `effect_without_cause`, `inconsistent_response` |
| **C6** | Force & motion inconsistency | basic dynamics are violated: gravity, inertia, acceleration, momentum | `antigravity`, `sudden_stop`, `sudden_start`, `speed_inconsistency`, `momentum_violation`, `trajectory_kink` |
| **C7** | Geometric / collision violation | physically impossible geometry or collision: interpenetration, inconsistent structure, impossible size change | `interpenetration`, `structure_inconsistency`, `size_violation`, `impossible_pose`, `topological_jump` |
| **C8** | Other failures | a perceptual violation of physical realism that fits none of C1–C7 | `other` (free text mechanism, ≤ 12 words, **always** `mllm_proposed`, routed to the proposals queue §12) |

### 2.2 Precedence and defect identity

**Precedence** is applied by code after confirmation, in this order; the first rule that matches
decides the category of *one* defect.

1. If the entity **ceases to exist, comes into existence, doubles or is another object** → C1,
   never C2 (C2's exclusion clause).
2. If two objects **overlap in a way their depth order forbids** → C7 `interpenetration`, never
   C4 (C4 is about a *missing* or *wrong* interaction, not an impossible one).
3. If the object **moves as if unsupported** and is stationary → C4 `hover`; if it moves as if
   unsupported and is *accelerating wrongly* → C6 `antigravity`.
4. If a response is present but **timed wrongly** relative to its cause → C5; if the response is
   present, timed plausibly, but **dynamically wrong** → C6; if absent → C4 `no_response`.
5. If a change of shape is a **material** matter (cloth, liquid, dough) → C3; if it is a rigid
   object changing geometry → C7 `structure_inconsistency`; if it is fine detail only → C2.
6. Anything left → C8, with the proposer's free-text mechanism recorded.

**Defect identity** decides when two annotations are one. Two records are the same defect iff
they share the **mechanism** (after precedence), share at least one **participant** (same track
or reconciled provisional entity, §3.4) and their **evidence** overlaps (span IoU ≥ 0.3 *and* at
least one common eid or one common proposer check). Then the later record is merged into the
earlier (evidence and looks appended, `proposer: both` when the proposers differ). Two records
with the same category and overlapping spans but different mechanisms, or different participants,
remain two annotations: a cup that both hovers and flickers in the same second is two defects.

### 2.3 Severity: extent and impact

Severity is two fields, recorded separately and never collapsed before scoring.

| field | values | who decides | definition |
|---|---|---|---|
| `extent` | 1 / 2 / 3 | code, from the record | perceptual extent: 1 = span ≤ 0.3 s **and** entity weight (area^¼ fraction, as axis M) < 0.15; 3 = span ≥ 1.0 s **or** weight ≥ 0.5; 2 otherwise |
| `impact` | `none` / `interaction` / `event` | code, after L2–L4 | functional impact: `interaction` if the defect's participants and span intersect an L2 interaction span; `event` if additionally the L4 verdict on that interaction or its event is `implausible` **and** the verdict's `anomaly_ids` names this defect |

The MLLM proposes neither. The scoring multiplier of an annotation is `w_extent[extent] ×
w_impact[impact]` with **every factor ≤ 1**: `w_extent = {1: 1/3, 2: 2/3, 3: 1}`,
`w_impact = {none: 0.4, interaction: 0.6, event: 1}` (placeholders, §15 q2), so the per-cell
contribution of §8.1 can never exceed the cell's weight. Duration still enters the exposure-based
rate, so a brief defect stays small *there*; what makes a brief event-breaking defect count is
the separate `event_breaking` count of §8.1, which is a count of defects with `impact: event`
and does not scale with duration or size. L1 records leave `impact` empty; L4 stamps it.

---

## 3. Layer 1 — Anomaly annotation

### 3.1 Inputs and regions

- the video's caches (Appendix A of `AGENTIC_EVALUATION.md`), read through
  `VideoPairContext` with `normalise_frame_keys` so frame keys are native (`cache_keys.py`);
- its `Timeline` (`evaluation/scoring/timeline.py`), which defines the annotatable span and
  `frame_status` per tool;
- decoded frames through `VideoFrameSource` (`evaluation/agentic/evidence.py`) and the grid /
  crop renderers (`evidence_grid_with_crops`, extended to a list of crops per row — G6);
- the segment's frozen **participant set** (§4.2, P1): the focal actor plus the L2 objects of the
  original, each matched into this video with the multi-cue matcher.

Every annotated frame belongs to exactly one **region**: `context` (before the PNR, originals
only), `seam` (the first `seam_s: 0.5` s after the PNR, generations only), `future` (the rest),
and, on a generation, `not_reached` (see below). Context and seam annotations are reported as
their own rows and never subtracted from one another.

**Two horizons, two clocks.** The **reference horizon** is the original's real future,
`H_ref = [pnr_o + seam_s, pnr_o + orig_future_s]` on the original's clock (`orig_future_s` from
the timeline, ≥ `timeline.min_future_s`). It is mapped onto the generated clock through the
tempo warp `φ` of §7.1 (`t_g = pnr_g + φ(t_o − pnr_o)`), giving `H_ref^g`, and clipped to the
generation's real end. The part of `H_ref` the generation never reaches (`φ⁻¹(gen_end) <
orig_future_s`) is the `not_reached` region: it exists on the original side only, and everything
the original does there is something the generation **observably did not do** — an
`observed / absent` outcome, never `unobservable`. A generation that stops before the difficult
part of the outcome therefore fails it (§7.1 step 3, §8.2); it does not escape it.

| use | interval | why |
|---|---|---|
| reference fidelity (L5, §8.2) | the full `H_ref` on the original side; `H_ref^g` ∩ generation on the generated side; the remainder `not_reached` | the generation is judged against everything the original did |
| paired anomaly rates (§3.6, §8.1) | the **common exposure**: `H_ref ∩ φ⁻¹(generation)` on the original clock and its image on the generated clock | a rate is per unit of exposure and must be measured over the same footage on both sides |
| reference-free rates | each video's own `future` region | — |

### 3.2 The annotation record

```json
{
  "anomaly_id": "A-<video>-007",
  "category": "C4",
  "mechanism": "hover",
  "region": "future",
  "span": {"start_frame": 118, "end_frame": 141, "start_s": 3.93, "end_s": 4.70},
  "entities": [
    {"kind": "track", "id": "cup_3", "label": "cup", "role": "subject", "identity": "matched", "box_at_start": [412, 220, 470, 300]},
    {"kind": "track", "id": "table_1", "label": "table", "role": "reference", "identity": "matched"}
  ],
  "description": "the cup is stationary 40 px above the table surface with no support under it",
  "evidence": ["B:contact_detector:cup_3,table_1@3.93s", "B:depth_estimator:cup_3@4.10s", "B:frame@4.30s"],
  "lineage": ["contact", "depth", "tracker", "mllm"],
  "proposer": "tool_triggered",
  "proposer_check": "contact.stationary_gap",
  "corroboration": "confirmed",
  "corroboration_detail": {"camera_known": true, "scene_witnesses": 4, "explained_by": null},
  "looks": [{"grid": "...", "reading": "hover", "confidence": 0.8}, {"grid": "...", "reading": "hover", "confidence": 0.7}],
  "extent": 2,
  "impact": null,
  "evidence_status": "observed",
  "status": "confirmed"
}
```

`status ∈ {confirmed, rejected, ungrounded, unresolved, omitted}`. Only `confirmed` annotations
enter the point estimate; `unresolved` and `omitted` candidates carry their weight into the
optimistic (upper) bound of the anomaly rate as `U_c` (§8.1); `rejected` and `ungrounded` are kept for the agreement
study (§13) and the proposer audit.

### 3.3 Proposer 1 — tool-triggered candidates

Every candidate is a deterministic rule over caches, run on the whole annotatable span, producing
`(category, mechanism, span, entities, proposer_check, raw_evidence, lineage)`. Each rule carries
the §0.3 rule-12 header — `requires` (which caches must have `processed` the span for the rule to
say anything), `applies_when` and `exceptions` — and returns `unobservable` naming the unmet
requirement when a `requires` entry is not processed (the rule could not look; that instance is
unknown mass, not clean), or `not_applicable` when `applies_when` fails or an exception holds
(the rule has nothing to say and the instance carries no mass either way). The
rules reuse the r4.0 implementations where they exist and add windowed variants where the
existing metric is whole-clip. Thresholds are per segment (§3.6).

| category | rule (`proposer_check`) | requires / applies_when / exceptions | caches | reused code |
|---|---|---|---|---|
| C1 `appear` / `vanish` | `artefact.unexplained_entry` / `.unexplained_exit` | requires tracker processed over the span ± warm-up; exceptions: border, occluder, scene-wide loss (`SceneWitness`) | `object_tracker`, `object_detector` | `axis_m_artefacts._entries_exits`, `artefact_corroboration.SceneWitness` |
| C1 `duplicate` | `tracker.class_count_jump`: the count of same-class interior tracks rises by ≥ 1 within `k` sampled frames with no border entry and no split of an existing box | requires tracker processed; exceptions: an occluder uncovering, a tracker split (`_merge_fragments`) | `object_tracker` | `_merge_fragments` |
| C1 `identity_swap` | `appearance.identity_break`: a track's L\*a\*b\* / hue distance to its own first appearance exceeds the segment's inter-object distance for ≥ `persist` frames | requires `instance_appearance`; exceptions: global illumination change (luma removed) | `instance_appearance`, `object_tracker` | `axis_m_artefacts._colour` |
| C2 `colour_shift` / `outline_jitter` / `detail_morph` | `artefact.colour_instability`, `artefact.shape_instability`, `flow.local_incoherence` (flow magnitude inside a mask far above the box's own motion) | requires the respective cache; exceptions: camera zoom (`camera_track`), contact onset within 2 frames | `instance_appearance`, `object_tracker`, `optical_flow_estimator` | `_colour`, `_shape` |
| C2 (global) | `vbench.subject_consistency_drop`, `axisL.adjacent_jump`: per-window adjacent-frame DINO / CLIP distance above the segment's own maximum | requires step 14/15 caches; exceptions: a cut in the original (never in a generation) | `vbench_consistency`, `clip_extractor` | `axis_l_consistency` (window variant) |
| C3 `implausible_deformation` | `shape.rigid_tier_change`: a rigid-tier class whose mask area / aspect change exceeds the rigid bound while its depth is stable | applies_when the class is rigid-tier (`tier_of`); requires depth processed; exceptions: partial occlusion | `object_tracker`, `depth_estimator` | `tier_of`, `_shape` |
| C3 `material_swap` / `spontaneous_state_change` | `material.window_change`: material label changes between windows | requires windowed `material_classifier` (G1); exceptions: an L2 interaction with a `structural/*` or `deform/*` type on the object in the same window | `material_classifier_windows` | `material_consistency` skill |
| C4 `hover` | `contact.stationary_gap`: track speed ≈ 0 for ≥ 0.3 s, bottom edge ≥ `gap_px` above the nearest support-class object below it, no contact entry, no occluder | requires contact + depth processed **and** a support-class object detected below; applies_when the object is not `held_by` anything (pose / relation); exceptions: the object is inside another (`inside`) | `contact_detector`, `depth_estimator`, `object_tracker`, `spatial_relation` | contact gap geometry |
| C4 `no_response` / `contact_without_effect` | `contact.onset_without_motion_change`: after a contact onset between a moving object and the patient, the patient's velocity does not change within `latency_max_s` | requires motion processed on the patient through the latency window; applies_when the patient is **free** (not `held_by`, not `inside`, not `immovable` tier: table, wall, counter, floor) and the cause's speed ≥ `impulse_speed`; exceptions: the cause decelerates to rest before contact | `contact_detector`, `motion_estimator`, `spatial_relation` | onset extraction (`axis_e_relational`) |
| C4 `phantom_grasp` | `pose.hand_object_gap`: no hand keypoint inside or within `grasp_px` of the held object's box while the object moves with the hand | requires pose processed with wrist confidence ≥ `kp_conf`; exceptions: the hand is occluded by the object | `vitpose_poses`, `object_tracker` | — |
| C5 `effect_before_cause` / `delayed_response` | `causal.order` / `causal.latency` from L4 pre-checks (§6.2) over L3 links | see §6.2 | L3 records | `event_order_score` logic |
| C6 `antigravity` / `trajectory_kink` / `sudden_*` | `motion.vertical_accel_sign` (a free object with sustained upward acceleration and no contact), `artefact.motion_smoothness`, `motion.speed_discontinuity` | requires motion processed at stride ≤ `max_stride`; applies_when the object is free (as above); exceptions: camera motion (`camera_track`), contact onset within 2 frames, thrown-object arc start | `motion_estimator`, `point_tracker`, `contact_detector` | `_motion`, `axis_d_dynamics` |
| C7 `interpenetration` | `depth.overlap_order_conflict`: two boxes overlap IoU ≥ 0.3 while the depth medians say the *farther* object is drawn in front (its mask visible inside the overlap) | requires masks and depth processed; exceptions: transparent / mesh classes, depth confidence below `depth_conf` | `object_detector` masks, `depth_estimator` | `depth_ordering`, `solidity_violation` skills |
| C7 `size_violation` | `size.constancy_break` | requires depth processed; exceptions: camera zoom | `object_detector`, `depth_estimator` | `size_constancy` skill |
| C7 `topological_jump` | `topology.cng_illegal_transition` | requires relations processed on consecutive samples; exceptions: stride > `max_stride` | `spatial_relation` | `cng_transition_legality` |
| C7 `impossible_pose` | `pose.limb_length_break`: a limb's projected length changes by more than the person's own depth change explains | requires pose + depth processed; exceptions: foreshortening (rotation about the limb axis inferred from the two joints' depth) | `vitpose_poses`, `depth_estimator` | — |
| C8 | — (never tool-triggered) | | | |

Each rule returns candidates already classed by **corroboration**: the camera and depth
compensation of `artefact_corroboration.camera_track` and `sampling_scale` apply to every
motion, size and colour rule, and `SceneWitness` applies to every entry / exit / count rule.
`explained` candidates are dropped before the MLLM ever sees them and counted in the record
(`explained_candidates`), so the MLLM's time is spent on `confirmed` and `suspected` ones only.

### 3.4 Proposer 2 — MLLM window scan, and provisional entities

The tool rules cannot propose what no cache measures (a hand passing through a handle, dough
behaving like rubber, a shadow detached from its object) and cannot see an object the detector
never tracked — which is precisely the object most likely to appear from nowhere. The MLLM scans
the clip in the same windows Layer 2 uses (§4.1): per window a grid of the sampled frames, the
participant crops beside each row, the window's tool facts as blinded eids, and the taxonomy table
with definitions and mechanisms. It returns zero or more proposals in the annotation schema minus
the fields code fills.

Grounding admits two kinds of entity:

| kind | how grounded | identity | may enter |
|---|---|---|---|
| `track` | a track id from the window's inventory, or a label + box the parser matches to a track at IoU ≥ 0.3 | `matched` | everything |
| `visual` (provisional) | a label + box in frame coordinates on a named grid frame, with no track within IoU 0.3 | `provisional` | L1 annotations, with `identity_uncertain: true`; L2 tuples only as `destination` / `tool_object`, never as `primary_object`; **never** an object-sensitive L5 match |

Provisional entities are **reconciled** after the scan: a visual entity that overlaps a track
that starts later (a late detection) is re-labelled to that track; two visual entities in adjacent
windows with the same label and box IoU ≥ 0.5 are one entity. Unreconciled visual entities are
counted in the anomaly rate under their own row (`rate_provisional[c]`), so a detector blind spot
is visible as such rather than silently folded into the headline. The scan asks for the
*mechanism* first and lets code map mechanism → category through the closed list; the MLLM's own
category is recorded for the agreement study but not used. A proposal that coincides with a tool
candidate by the §2.2 defect-identity test is merged (`proposer: both`).

### 3.5 Confirmation — two blind looks as a consistency check

Every candidate (tool or MLLM, `confirmed` or `suspected`) is confirmed by the r3.20 protocol:
two independently sampled looks, each a grid over the candidate's span with ±0.5 s of context,
the participant crops and the candidate's *entity* crop on every row, side letter randomised, no
mention of which proposer raised it and no number shown. Each look answers with the mechanism
it sees from the closed list (or `none`), the entities, and a confidence. A candidate is
`confirmed` when both looks name the same mechanism family on the same entity; `rejected` when
both say `none`; `unresolved` otherwise (a third look is allowed under `l1.max_looks: 3`, after
which it stays `unresolved` and enters the upper bound).

Two agreeing looks establish that the judge is **consistent** on this grid, nothing more: the
record stores `looks_agree`, not "verified", and external held-out validation (§13) is the only
measure of whether a consistent reading is a correct one. Corroboration and confirmation are
independent axes in the record: a `suspected` tool candidate that both looks confirm is
`confirmed_by_looks`; a `confirmed` tool candidate that both looks reject is `rejected_by_looks`
and does **not** count. The tally of the four cells is reported per category (§8.1) because it is
the direct measure of what each proposer is worth.

### 3.6 Calibration: statistics in declared units, thresholds from the bank, a paired baseline

Every rule's threshold and every category's baseline come from originals, and the order in which
they are derived is the bootstrap of §9.1 — statistics first, thresholds second, annotations
last — because a threshold cannot be set from annotations that needed the threshold.

- **Every calibrated rule names its statistic.** A firing rate is a consequence of a threshold,
  so bank *firing rates* cannot set thresholds. Each rule exposes the raw statistic it thresholds,
  in declared units, computed **without** any threshold, and the bank supplies that statistic's
  distribution on real footage:

  | rule | statistic | unit | threshold = bank percentile |
  |---|---|---|---|
  | `appearance.identity_break` | L\*a\*b\* distance of a track to its own first appearance, luma removed; hue-histogram L1 | ΔE; L1 ∈ [0, 2] | 95th of per-track maxima |
  | `artefact.colour_instability` / `.shape_instability` | per-step ΔE; per-step log area ratio and log aspect ratio | ΔE; nats | 95th of per-step values, per class tier |
  | `flow.local_incoherence` | in-mask flow magnitude ÷ box displacement per step | ratio | 95th |
  | `contact.stationary_gap` | vertical gap to the nearest support-class box ÷ the object's box height, while speed < `moving_speed` | ratio | 90th (on originals the ratio is near 0) |
  | `contact.onset_without_motion_change` | patient's speed change within `latency_max_s` after onset ÷ cause's speed at onset | ratio | 10th (a *low* value fires) |
  | `motion.vertical_accel_sign` | sustained upward acceleration of a free object, camera-compensated | frame-heights / s² over ≥ 3 steps | 95th |
  | `motion.speed_discontinuity` | per-step |Δv| ÷ max(v), stride-scaled | ratio | 95th |
  | `depth.overlap_order_conflict` | depth-median gap between the front-drawn and back-drawn object inside the overlap | normalised depth | 95th |
  | `pose.limb_length_break` | per-step change in projected limb length ÷ the person's depth-explained change | ratio | 95th |
  | `causal.latency` | link latency per mechanism family | s | 95th of the bank originals' own links of that family |

  Percentiles are placeholders until the §13 study fixes them; each rule's percentile is in the
  taxonomy config and inside `evaluator_version`.
- **The bank.** The calibration bank (`calibration_bank_v1`) supplies, per segment, `n_bank`
  (default 8) held-out originals from the frozen universe plus the segment's re-encoded
  original. The statistics above are collected on the bank at **fixed bootstrap settings**
  (no thresholds involved), thresholds are derived, and only then are the bank originals
  annotated under those thresholds, giving the per-category **floor distribution** (median, IQR,
  90th percentile) of the annotator's firing on real footage. A category whose median bank rate
  exceeds `noise.max_bank_rate` is `unreliable` on that segment and its annotations are reported,
  not scored. The distribution's width is published beside every excess rate as the baseline's
  uncertainty.
- **The paired baseline.** The segment's own original, annotated under the same thresholds on
  the common exposure (§3.1), gives `rate_orig[c]` with its own bounds; the excess propagates
  both sides' bounds (§8.1). It is one sample and never the only baseline.

The excess and the thresholds are **paired** measures and are labelled so in every table; the
raw `rate_gen[c]` is the only reference-free one. The re-encoded original separates tracker churn
from real-footage phenomena exactly as it does for axis M.

---

## 4. Layer 2 — Interaction detection (1 s sliding windows)

### 4.1 Windowing

- Window length `window_s: 1.0`, stride `stride_s: 0.5`, laid over the **video's own clock** from
  the first annotatable frame to `Timeline.n_frames`; the last window is clipped, never padded.
- A window needs ≥ `min_sampled_frames: 3` frames with `frame_status == processed` for the
  extent tools (`object_tracker`, `contact_detector`, `spatial_relation`); otherwise it is
  `unobservable` and listed.
- Generated videos are windowed on *their* clock. The mapping to the original's clock is Layer 5's
  business (the tempo warp), not Layer 2's; a slowed generation has more windows, and that is a
  fact the comparison must handle rather than a problem the windowing hides.
- Windows are identified `W-<video>-<k>` with `[start_s, end_s]` and the native frame list.

### 4.2 Participants and the interaction record

**P1 — participant correspondence is a prerequisite, not a gap.** The r4.0 actor identity holds
one focal track. PRO needs identities for tools, patients and destinations too, because an
object-sensitive match ("the same cup") cannot be made on class alone — two cups are not
interchangeable. `identity.match_actor` is generalised to a **participant set**: the focal actor
plus every object that a **preliminary, code-only** pass over the original (§9.1 step B0.1: the
§4.3 tool proposals alone — contact partners of the actor, relation partners, hand-proximate
objects — no MLLM, no thresholds) names as a partner, each an `ActorSpec`-style record with
grounded cues and a margin, frozen in Phase 0 **before** any L1 or L2 call, and matched into
every other video by the same multi-cue matcher. The final L2 pass may name an object outside
the frozen set; it is recorded as a `non_participant` entity with `identity: class` only, never
promoted within the run (a set change is a Phase 0 change and a re-run of the segment). Each participant carries `identity ∈ {matched, ambiguous, absent}` per video.
Class agreement and instance agreement are recorded separately everywhere a participant is
compared (`match_level: instance | class | none`); §7.1 says which level each match requires.

The tuple is the one the anticipation pipeline already uses (`level2_interaction.yaml`) with
grounding added, so PRO interaction spans and textual anticipation predictions are the same kind
of object and can be scored against each other later.

```json
{
  "window_id": "W-<video>-06",
  "span": {"start_s": 3.0, "end_s": 4.0, "frames": [90, 93, 96, 99, 102, 105, 108, 111, 114, 117]},
  "interactions": [
    {
      "verb": "pour",
      "primary_object": {"kind": "track", "id": "milk_2", "label": "milk", "participant": "P3", "identity": "matched"},
      "tool_object": {"kind": "track", "id": "bottle_1", "label": "bottle", "participant": "P2", "identity": "matched"},
      "destination": {"kind": "track", "id": "bowl_1", "label": "bowl", "participant": "P4", "identity": "matched"},
      "state_change_type": "transfer/pour",
      "final_state": "milk partly in bowl",
      "actor": {"participant": "P1", "id": "person_4", "identity": "matched"},
      "evidence": ["B:contact_detector:bottle_1,bowl_1@3.2s", "B:spatial_relation:bottle_1 above bowl_1@3.0s", "B:frame@3.6s"],
      "lineage": ["contact", "relation", "tracker", "mllm"],
      "proposed_by": ["tool", "mllm"],
      "evidence_status": "observed",
      "confidence": 0.85
    }
  ],
  "no_interaction": false,
  "evidence_status": "observed"
}
```

`verb` and `state_change_type` are canonicalised by code through
`configs/evaluation/agentic_pro_vocabulary.yaml` (verb lemma → canonical verb; the
`transfer/…`, `structural/…`, `deform/…`, `contact/…`, `motion/…` families of
`groundtruth.yaml`); an out-of-vocabulary verb is kept verbatim under `verb_raw` and mapped to
its family by the MLLM in a one-token follow-up, then recorded as a vocabulary proposal (§12).

### 4.3 Tool proposals per window

Before the MLLM sees a window, code lists what the caches say started, ended or changed inside it:

| proposal | source | how |
|---|---|---|
| contact onset / offset between two tracks | `contact_detector` | merged spans, onsets inside the window (`axis_e_relational` onset extraction, canonical labels) |
| relation transition (gained / lost) | `spatial_relation`, `scene_graph_builder` | majority-filtered presence series (`axis_e_relational` gained / lost) |
| motion onset / stop of a track | `motion_estimator` | speed crosses `moving_speed` up / down and stays for `persist` frames |
| hand ↔ object proximity | `vitpose_poses`, `object_tracker` | wrist keypoint inside or within `grasp_px` of an object box |
| material / state label change | windowed `material_classifier` (G1) | label differs from previous window |

These are rendered as blinded eids in the prompt and, separately, turned into **skeleton
tuples** by a fixed rule (`contact onset hand→X` ⇒ `verb: ?, primary_object: X, tool_object:
hand`), which the MLLM completes or rejects. A window with no tool proposals still goes to the
MLLM (cause: cache blind spots), but a tuple the MLLM produces with no supporting eid is
`ungrounded` and is dropped from scoring, kept in the record.

### 4.4 Merging windows into spans

Adjacent windows that carry the same canonical tuple (same verb family, same primary and
destination participants) are merged into an **interaction span** `I-<video>-<n>` with
`[first_onset_s, last_offset_s]`, the union of evidence and lineage and the minimum confidence.
Overlapping windows are what make the boundaries half-window accurate; a tuple seen in exactly
one window is kept with `single_window: true` and half weight in Layer 5. A tuple that recurs
after a gap (pour, pause, pour) is two spans with an `occurrence` index, which §7.1 uses.

---

## 5. Layer 3 — Event detection (larger windows)

### 5.1 Boundaries

An event is a maximal span over which the interaction structure is stable. Boundaries are placed
by code at **change points** — a change in the set of active interaction spans, a relation
transition involving a participant, a contact onset between two participants — thinned to
`min_event_s: 1.0`; the whole future is the fallback for a clip with no change point. The MLLM
confirms or moves each boundary by at most one window in a single call that shows the
change-point frames, and may merge two adjacent events with a stated reason (recorded).

### 5.2 The event record

```json
{
  "event_id": "E-<video>-02",
  "span": {"start_s": 2.5, "end_s": 6.0},
  "description": "the person pours milk from the bottle into the bowl until it is half full",
  "participants": [{"participant": "P1", "role": "actor"}, {"participant": "P2", "role": "tool"}, {"participant": "P4", "role": "destination"}, {"participant": "P3", "role": "patient"}],
  "interactions": ["I-<video>-03", "I-<video>-04"],
  "preconditions": [{"predicate": "held_by", "args": ["P2", "P1"], "evidence_status": "observed"}],
  "outcome": [{"predicate": "inside", "args": ["P3", "P4"], "evidence_status": "observed"}, {"predicate": "supported_by", "args": ["P2", "table_1"], "evidence_status": "unobservable"}],
  "causal_links": ["L-<video>-01"],
  "anomalies_in_span": ["A-<video>-007"],
  "lineage": ["contact", "relation", "tracker", "mllm"],
  "evidence_status": "observed"
}
```

`preconditions` and `outcome` reuse the r4.0 outcome vocabulary and derivation
(`evaluation/agentic/outcome.py`: `side_evidence`, `derive_spec` on the event's own span) so an
event's predicates are derived from caches first and the MLLM may only *add* predicates the
vocabulary contains (`add_planner_predicates`). The description follows the L1 anticipation
schema (`level1_event.yaml`): one activity-level sentence.

### 5.3 Causal links are mechanism hypotheses

A causal link is a **hypothesis** that one interaction, relation transition or contact onset
brought another about through a named mechanism. Temporal order alone does not establish it, and
an inverted order is not a reason to discard it — an inverted order is the thing §6.2 must be
able to see. Links are therefore kept whenever both endpoints are grounded, and carry the
evidence for the hypothesis separately from its temporal validity:

```json
{
  "link_id": "L-<video>-01",
  "cause": {"kind": "interaction", "id": "I-<video>-03"},
  "effect": {"kind": "interaction", "id": "I-<video>-04"},
  "mechanism": "tilt releases liquid",
  "mechanism_id": "tilt_releases_liquid",
  "latency_s": 0.4,
  "temporal_order": "valid",
  "mechanism_support": "observed",
  "assumptions": [],
  "evidence": {"cause": ["B:spatial_relation:bottle_1 above bowl_1@2.6s"], "effect": ["B:frame@2.9s", "B:contact_detector:milk_2,bowl_1@3.0s"]},
  "lineage": ["relation", "contact", "mllm"],
  "evidence_status": "observed"
}
```

- `latency_s` is **signed** and computed by code from the two onsets (effect − cause); never
  read from the MLLM.
- `temporal_order ∈ {valid, inverted, simultaneous, unresolved}`: `inverted` when the effect's
  onset precedes the cause's by more than the stride-aware tolerance
  (`sampling_scale × contact_onset_tolerance_s`), `simultaneous` inside it, `unresolved` when
  either onset is `unobservable`.
- `mechanism_support ∈ {observed, assumed, unknown}`: `observed` when the mechanism's own
  signature is in the evidence (for `tilt_releases_liquid`: the source's orientation change and
  material below the spout), `assumed` when only the order and the mechanism's plausibility
  support it, in which case `assumptions[]` names what was taken for granted; `unknown` when the
  signature's channel is `unobservable`. The mechanism list
  (`configs/evaluation/agentic_pro_mechanisms.yaml`) carries each mechanism's signature and
  default latency ceiling.

The MLLM proposes links (prompt §11.4) with the eids that show **the cause** and **the effect**
separately; code computes the rest. A link on the generated side whose cause is `hallucinated`
in §7 is still a link on that side, evaluated by L4 like any other.

---

## 6. Layer 4 — Causal plausibility

### 6.1 Unit

One verdict per **interaction span** and one per **causal link**, on each video. The question is
always the same: *given the state before it, the interaction as annotated, and the evidence, is
the resulting state a physically plausible consequence?* Verdicts are
`plausible | implausible | undetermined | not_applicable`; only the first two are decisions.

### 6.2 Applicability gate, then deterministic pre-checks

Every pre-check and every rubric question carries the same header, evaluated **first**:

```yaml
requires:      # observations that must be `observed` for the rule to say anything
applies_when:  # conditions under which the physical expectation holds
exceptions:    # legitimate reasons the expectation may fail; any one present ⇒ not_applicable
```

If a `requires` entry is not `observed`, the rule's answer is `unobservable` and the verdict it
would bind is `undetermined`. If `applies_when` fails or an exception holds, the rule is
`not_applicable` and binds nothing. Only a rule whose header passes may bind `implausible`.

| pre-check | fires when | requires / applies_when / exceptions | binds |
|---|---|---|---|
| `order` | link `temporal_order == inverted` | requires both onsets time-resolved (`observed`); applies to links with `mechanism_support ≠ unknown`; exceptions: the "cause" is itself a *reaction* to an earlier unobserved cause (an `assumed` link with an `unobservable` upstream — recorded, not bound) | `implausible`, anomaly C5 `effect_before_cause` |
| `latency` | `latency_s` > the segment's ceiling for the mechanism family (from the bank originals' own links of that family, else the mechanism default) | requires both onsets observed; applies_when the mechanism has a finite default ceiling; exceptions: an intervening interaction on the patient | `implausible`, anomaly C5 `delayed_response` |
| `no_response` | a cause with a contact onset and no measurable change in the patient within `latency_max_s` | requires motion on the patient processed through the window; applies_when the patient is free (§3.3 C4 row: not `held_by`, not `inside`, not `immovable` tier) and the cause carries an impulse (`speed ≥ impulse_speed`); exceptions: the patient is much larger than the cause (`area ratio ≥ mass_ratio_exempt`), a glancing contact (`contact_type == edge` for < 2 samples) | `implausible`, anomaly C4 `no_response` |
| `support` | the resulting state leaves the patient stationary with no `supported_by` / `held_by` / `inside` relation | requires depth **and** relations processed on the end window **and** the region below the patient inside the frame (an `observed / absent` support needs a processed look at that region); exceptions: the patient rests on an undetected surface class listed in `support_classes_undetected` (floor, ground outside the detector vocabulary) — then `unobservable` | `implausible`, anomaly C4 `missing_support` |
| `evidence` | any endpoint of the link or the interaction's patient is `unobservable` | — | `undetermined` (no MLLM call) |

A pre-check that fires writes its verdict and *creates or links* the corresponding L1 annotation
(the annotation gets `proposer: causal_precheck` and goes through §3.5 confirmation like any
other candidate; if the looks reject it, the verdict is downgraded to `undetermined`, never to
`plausible`). The verdict record keeps the header outcome (`applicability`) so a reader can see
why a rule did or did not fire.

### 6.3 MLLM rubric

For interactions no pre-check binds, the MLLM answers a **rubric keyed by `state_change_type`
family** (`transfer/*`, `structural/*`, `deform/*`, `contact/*`, `motion/*`), shown the
before-window grid, the interaction-span grid and the after-window grid, with crops of the
patient and the actor, and the blinded facts. Each question carries the §6.2 header and a
`necessary` flag, and states the physical expectation *with its conditions*. For
`transfer/pour`:

| q | expectation | requires / applies_when / exceptions | necessary |
|---|---|---|---|
| `leaves_only_when_tilted` | material leaves the source only while the source is tilted toward the destination (any angle that brings the fill line to the opening; not "past horizontal") | requires the source's orientation readable in the grid; applies_when the source is a rigid container; exceptions: a squeezed / flexible source, a spout with a pump | yes |
| `destination_fill_monotone` | the destination's fill does not decrease during the pour **unless material also leaves the destination** | requires the destination's interior visible; exceptions: overflow, a second interaction removing material (an L2 tuple with the destination as source) | yes |
| `material_on_path` | material appears only along the path from opening to destination | requires the path region visible; exceptions: splash within `splash_px` of the destination rim | no |

Answers are `yes | no | unknown | not_applicable` with cites. Verdict by code: any `no` on a
necessary question whose header passed ⇒ `implausible` with the question id as mechanism; all
necessary questions `yes` ⇒ `plausible`; any necessary question `unknown` or `not_applicable`
⇒ `undetermined` (the interval carries it). The rubric is answered twice; a disagreement on a
necessary question is `unresolved` ⇒ `undetermined`.

### 6.4 The verdict record

```json
{
  "verdict_id": "P-<video>-03",
  "target": {"kind": "interaction", "id": "I-<video>-03"},
  "verdict": "implausible",
  "source": "rubric",
  "rubric": "transfer/pour",
  "applicability": {"leaves_only_when_tilted": "applies", "destination_fill_monotone": "applies", "material_on_path": "unobservable"},
  "answers": [{"q": "leaves_only_when_tilted", "necessary": true, "look1": "no", "look2": "no", "cites": ["B:frame@3.1s"]}],
  "mechanism": "liquid leaves the bottle while it is upright",
  "anomaly_ids": ["A-<video>-009"],
  "explanation": "milk is visible below the spout at 3.1 s while the bottle is upright (B:frame@3.1s, B:spatial_relation:bottle_1 above bowl_1@3.0s)",
  "lineage": ["relation", "mllm"],
  "evidence_status": "observed",
  "confidence": 0.8
}
```

An `implausible` verdict from the rubric that matches no existing L1 annotation creates one
(`proposer: rubric`, category by mechanism → C3/C4/C5/C6/C7 map in the rubric file), through
§3.5. That is how the causal layer feeds the annotation layer without letting the MLLM file
anomalies outside the taxonomy.

### 6.5 The original's verdicts are the ceiling

Every interaction in the original should be `plausible`. The rate of `implausible` on the bank
originals (§3.6), per rubric family, is the rubric's false-positive distribution on real footage;
a family whose median bank rate exceeds `plausibility.max_bank_implausible` is `unreliable` on
that segment and its generated-side verdicts are reported, not scored.

---

## 7. Layer 5 — Semantic comparison of the original and the generation

### 7.1 Alignment: tempo by DTW, matching by assignment, order counted afterwards

1. **Tempo** from the r3.x estimator (`evaluation/agentic/tempo.py`: open-end DTW over CLIP
   trajectories with contact-onset anchors, bounded by `tempo.max_ratio`). Its only job here is
   to express generated onsets on the original's clock. A monotone warp path cannot represent a
   reordering, so nothing about order is read from it.
2. **Span matching** is an **assignment** between the original's spans and the generation's
   spans (Hungarian on the cost matrix, with a dummy row / column per span so any span may stay
   unmatched at cost `d_unmatched`). The cost of a pair is
   `d = 1 − (w_v·verb_family + w_p·primary + w_d·destination + w_s·state)` plus a time term
   `w_t · max(0, |Δonset_warped| − tol) / window_s`, where each object term is scored at its
   `match_level`: `instance` (participant correspondence, P1) scores 1, `class` (same canonical
   label, instance unmatched or ambiguous) scores `class_credit` (0.5), `none` scores 0. A pair
   whose primary object is only class-matched **cannot** be `matched`, only `substituted`
   (`what_differs: [instance]`), so two cups are never silently the same cup. Repeated
   interactions (same tuple, `occurrence` index, §4.4) are tied by order within their tuple
   class through an extra term `w_o · |Δoccurrence|`; concurrent interactions are handled by the
   assignment itself (distinct rows). The gate `|Δonset_warped| ≤ max_time_gap` (2 windows)
   forbids matches across the clip.
3. **Entries**: assigned pairs with `d ≤ d_match` are `matched`; with `d_match < d ≤ d_sub` and
   the same primary participant at `instance` or `class` level, `substituted` with
   `what_differs`; unassigned original spans are `missing`; unassigned generated spans are
   `hallucinated`. Every entry carries an `evidence_status`. An original span whose warped onset
   falls in the `not_reached` region (§3.1) is `missing` with `reason: not_reached` and status
   `observed / absent` — the generation ended before it, which is a fact about the generation.
   An original span whose participants are `absent` from the generation's *detection
   vocabulary*, or whose warped span falls in windows the generation's caches never processed,
   is `unobservable` on the generated side (the §7.3 `perception_gap`), and stays in the record
   with that status instead of becoming `missing`. The two are never confused: `not_reached`
   is decided by the timeline's end, `unobservable` by `frame_status` inside the clip.
4. **Precedence** is measured on the matched pairs only: for every two matched pairs (i, j) with
   the original order `i` before `j`, an inversion is counted when the generation's warped onsets
   put `j` before `i` by more than `tol`. `order_agreement` is Kendall τ over the matched pairs
   and the inverted pairs are listed as `reordered`.
5. **Timing** is reported apart from matching so the warp cannot hide it: `tempo_ratio`, the
   distribution of `Δonset_warped` residuals over matched pairs, and the fraction of matched
   pairs whose residual exceeds `tol`.
6. **Events** are matched by their interaction memberships (Jaccard over matched spans ≥ 0.5),
   then by outcome predicate agreement.

### 7.2 The diff record

```json
{
  "pair": {"orig": "<orig_id>", "gen": "<gen_id>"},
  "tempo": {"ratio": 1.3, "knots": [[0, 0], [1.2, 1.56]], "in_range": true},
  "interactions": {
    "matched": [{"orig": "I-o-03", "gen": "I-g-02", "d": 0.12, "match_level": {"primary": "instance", "destination": "instance"}, "onset_residual_s": 0.2}],
    "substituted": [{"orig": "I-o-04", "gen": "I-g-03", "d": 0.55, "what_differs": ["destination"], "reason": "different_object", "explanation": "..."}],
    "missing": [{"orig": "I-o-05", "evidence_status": "observed", "outcome": "absent", "reason": "never_started", "explanation": "..."},
                {"orig": "I-o-07", "evidence_status": "observed", "outcome": "absent", "reason": "not_reached", "explanation": "the generation ends 1.1 s before this span's warped onset"}],
    "hallucinated": [{"gen": "I-g-04", "evidence_status": "observed", "reason": "different_action", "explanation": "..."}],
    "unobservable": [{"orig": "I-o-06", "side": "gen", "why": "participant P5 outside the generated detection vocabulary"}],
    "reordered": [],
    "order_agreement": 1.0,
    "timing": {"residual_median_s": 0.15, "residual_over_tol": 0.0}
  },
  "events": {"matched": [...], "outcome": {"matched": 3, "failed": 1, "unknown": 1, "failed_predicates": ["P3 inside P4"]}},
  "causal_links": {"matched": 1, "missing": 1, "hallucinated": 0, "unobservable": 0},
  "plausibility": {"orig_implausible": 0, "gen_implausible": 2, "gen_undetermined": 1, "gen_not_applicable": 3},
  "verdict": {"outcome": "different_outcome", "source": "code", "families_for": ["contact", "relation"], "families_against": [], "reason": "resulting-state predicate failed with 2 lineage families agreeing"},
  "lineage": ["contact", "relation", "tracker", "clip", "mllm"],
  "explanation": "The generation pours but the milk never reaches the bowl: the destination predicate fails (relation, contact) and the pour is implausible (liquid leaves an upright bottle, P-g-03)."
}
```

### 7.3 Explanation-based comparison

The MLLM is used **only** on the entries code could not settle: each `substituted`, `missing` and
`hallucinated` entry, and each `failed` outcome predicate, gets one call showing both sides'
spans (warped, grids with participant crops, blinded) and the two annotation records, and returns
a one-sentence explanation citing eids plus a typed reason from a closed list
(`different_action`, `different_object`, `different_outcome`, `same_action_wrong_dynamics`,
`never_started`, `perception_gap`). `perception_gap` is the honest exit **and it is a status,
not an erasure**: the entry becomes `unobservable`, leaves the point estimate, and enters the
optimistic bound of every score that read it (§8.2). It is never removed from the denominator, so a
`missing` interaction that becomes `unobservable` can only widen the interval — it cannot raise
the headline (§0.2 rule 2). The pair-level `explanation` string is composed by code from the
typed reasons and the outcome table, then paraphrased by the MLLM in one call whose output must
mention every `failed` predicate and every `implausible` verdict id (checked by code; a
paraphrase that drops one is regenerated once, then replaced by the code composition).

### 7.4 Verdict: one judgement, one vote, in one family

The pair verdict reuses the §5.6.1 rule with the r4.0 evidence-source vote (`semantic_rules_v3`)
— with one change to how PRO's channels enter it, and one rule that r0.2 got wrong. A judgement
that descends from several families does **not** vote in each of them: a single MLLM reading
with lineage `{contact, relation, mllm}` would then carry three groups and satisfy `min_sources`
by itself. Instead:

- Every judgement has exactly one **`primary_family`** — the family whose evidence *decided* it.
  A code-computed check's primary family is its cache (`event_onset_f1` → `contact`, as
  `SOURCE_OF_METRIC` already says). Anything an MLLM reading decided has primary family `mllm`,
  whatever caches it was shown. Accordingly: `interaction_diff` → `mllm` (its tuples are MLLM
  completions); `causal_links` → `mllm` (hypotheses); each `outcome` predicate → the channel it
  names (`contact` / `relation` / `pose`), because `outcome.evaluate` decides it from caches by
  code, with a Planner-added predicate → `mllm`.
- A judgement votes **once**, in its primary family, folded with that family's other judgements
  as `semantic.py` already folds `relation_transition_f1` and `end_state_relation_f1`.
- **Lineage decides sameness, not multiplicity.** Two judgements in different primary families
  whose lineage sets are *nested* (one is derived from the other's evidence and nothing else —
  e.g. a `relation` predicate and an `mllm` reading that was shown only that predicate's edges)
  are one piece of evidence and count as one family for `min_sources`. Two judgements with merely
  overlapping lineage remain two.
- **Invariant** (`test_pro_invariants.py::test_one_judgement_never_satisfies_min_sources`): with
  every judgement but one removed, the verdict is `undecidable` whatever that judgement's
  lineage.

`min_sources` (2) and the 0.6 majority are unchanged; the families for and against, and any
nesting that collapsed two into one, are recorded in the verdict. `same_event` /
`different_outcome` / `undecidable` remain the three values; nothing in PRO adds a fourth.

---

## 8. Scores (code only; bounds first)

Every score is a triple `(conservative, point, optimistic)` plus `coverage`. `point` is computed
over `observed` entries only and is a diagnostic. The **headline is the conservative endpoint**:
the lower bound of a higher-is-better score (`anomaly_quality`, `plausibility_rate`,
`semantic_fidelity`), the **upper** bound of a lower-is-better one (every `rate_*`,
`timing_residual`). Unknown mass is always computed **from the timeline** — which cells,
windows and channels were never processed, resolved or executed — never from the records that
missing evidence failed to create. A comparison between two models is made on their headlines
and reported with both coverages; when the two intervals overlap, the comparison abstains.

### 8.1 Per video

**Evaluation exposure is fixed before anything is annotated.** The unit is an (entity, sampled
frame) **cell**. The region's frame set is every sampled frame of the region on the timeline,
processed or not (`Timeline.n_frames`, not the caches' extent). The entity set is the frozen
participants plus every track the detector holds anywhere in the region; a cell's weight is the
entity's area^¼ fraction at that frame when the frame is processed, else the entity's mean weight
over its processed frames (an entity with no processed frame in the region is `unobservable`
throughout at its Phase-0 weight). Then

```
E_total     = Σ_cells w(cell)                          fixed for the region, both sides
E_observed  = Σ_cells with frame_status == processed   w(cell)
E_unknown   = E_total − E_observed                      unprocessed / past-cache cells
```

`E_unknown` is decided by `frame_status` alone, so deleting a cache raises `E_unknown` and
lowers `E_observed` without any record existing.

**Per-cell contribution is capped.** Severity multipliers are ≤ 1 by construction (§2.3). A cell
touched by several confirmed annotations of category c contributes **once**, with the largest
product among them:

```
m_c(cell) = max over confirmed annotations a of category c covering the cell of  w_extent(a) · w_impact(a)   (0 if none)
M_c       = Σ_cells w(cell) · m_c(cell)                              ≤ E_observed  (annotations exist only on processed cells)
U_c       = Σ_cells w(cell) · m_c^pending(cell)   over `unresolved` / `omitted` candidates at their proposed
            extent and impact `event`, on cells not already counted in M_c              ≤ E_observed − M_c
```

| score | direction | point | bounds | paired? |
|---|---|---|---|---|
| `rate_gen[c]`, c ∈ C1..C8 | ↓ | `M_c / E_total` | lower = point; **upper = (M_c + U_c + E_unknown) / E_total** (every unknown cell may hold the anomaly) — headline | no |
| `rate_orig[c]` | ↓ | the same on the original over the common exposure (§3.1) | the same | no |
| `rate_excess[c]` | ↓ | `max(0, rate_gen.point − rate_orig.point)` on the common exposure | **`lower = max(0, gen_lower − orig_upper)`, `upper = max(0, gen_upper − orig_lower)`** — headline is upper | **yes** (bank width of §3.6 reported beside it) |
| `rate_provisional[c]` | ↓ | the same over annotations with `identity_uncertain` | the same | no |
| `event_breaking` | ↓ | the number of confirmed annotations with `impact: event`, ÷ `n_event_scale` (default 2), capped at 1 — a **count**, not an exposure, because a brief defect that breaks the event is not made small by being brief | upper adds `unresolved` / `omitted` candidates on an event participant | no |
| `anomaly_quality` | ↑ | `1 − (1 − w_e) · Σ_c w_c · min(1, rate_excess[c] / rate_scale[c]) − w_e · event_breaking`, with `Σ_c w_c = 1` (C8 at half its share until promoted, §15 q5) and `w_e` default 0.3 | lower from the upper of every input, upper from the lower — headline is lower | yes |
| `plausibility_rate` | ↑ | `plausible ÷ (plausible + implausible)` over interactions and links | lower = `plausible ÷ (plausible + implausible + undetermined + omitted + N_unknown)`; upper = `(plausible + undetermined + omitted + N_unknown) ÷ same`; `not_applicable` is outside every denominator; **`N_unknown`** is the expected number of interactions in the video's unprocessed windows (§8.2), because a window never processed produced no verdicts to count | no |
| `interaction_coverage` | — | processed windows ÷ all windows; spans with `single_window` reported | — | — |

Every rate is in `[0, 1]` because `M_c + U_c ≤ E_observed` and `E_observed + E_unknown =
E_total`. A test asserts it on random fixtures with overlapping defects and every multiplier at
its maximum.

Per category the record also publishes the **proposer × confirmation** tally (§3.5): how many
candidates each proposer raised, how many the looks confirmed, and the `explained` count code
removed. That table is the audit of the annotator.

### 8.2 Per pair

**Unknown mass is defined from the windows, not from the entries.** A window the generation's
caches never processed produced no tuples, so there is nothing to mark `unobservable`; the
unknown must be counted from the timeline. Let `ρ_o` be the original's interaction density over
its *processed* windows in `H_ref` (spans per window, floored at `ρ_min` = 0.25 so a quiet
original still carries mass), and

```
N_unknown_gen  = ρ_o · #{generated windows in H_ref^g with frame_status ≠ processed}
N_unknown_orig = ρ_o · #{original windows in H_ref not processed}    (originals are fully cached in practice; reported if not)
```

A processed window with no tuple is **`known_empty`** and carries no unknown mass. The
`not_reached` region carries no unknown mass either: its original spans are `missing` with
`observed / absent` (§7.1 step 3).

Soft-match accounting over the §7.2 entries, with `s = 1 − d` for a substituted pair:

| quantity | contribution |
|---|---|
| `matched` | TP += 1 |
| `substituted` | TP += s; FN += 1 − s; FP += 1 − s |
| `missing` (`observed / absent`, incl. `not_reached`) | FN += 1 |
| `hallucinated` (`observed`) | FP += 1 |
| entry-level `unobservable` / `unresolved` / `omitted` | point: excluded; conservative: `missing` (orig side) or `hallucinated` (gen side); optimistic: `matched` |
| window-level unknown | point: excluded; conservative: FN += `N_unknown_orig`, FP += `N_unknown_gen`; optimistic: TP += both |
| `single_window` spans | all contributions × 0.5 |

| score | definition |
|---|---|
| `interaction_precision` / `interaction_recall` / `interaction_f1` | from TP / FP / FN above, three endpoints each |
| `order_agreement` | Kendall τ over matched pairs (§7.1 step 4) |
| `timing_residual` | median `|Δonset_warped|` over matched pairs, and the fraction over `tol`; reported, never folded into fidelity |
| `event_precision` / `event_recall` / `event_f1` | matched events ÷ generated events / ÷ original events, span-weighted, with window-level unknown mass entering as above at the event density |
| `causal_precision` / `causal_recall` / `causal_f1` | matched links ÷ generated links / ÷ original links, same treatment |
| `outcome_agreement` | `OutcomeReport.agreement` (matched ÷ decided); `unknown` predicates bound it; a predicate whose end window lies in the `not_reached` region is `failed` |
| `semantic_fidelity` | fixed-weight combination of `interaction_f1` 0.35, `outcome_agreement` 0.35, `event_f1` 0.15, `causal_f1` 0.15 |
| `verdict` | §7.4 |

**Structural inapplicability is the only reason a component drops out.** A component is
`not_applicable`, and its weight renormalised over the rest (renormalisation reported), only
when the original side is **`known_empty` under full coverage** — zero original spans / events /
links in `H_ref` with every original window processed — *and* the generated side is also
`known_empty` under full coverage. An empty original with a busy generation is precision over
hallucinations with recall `not_applicable`, and the F1 is the precision. If either side has
unprocessed windows the component is **not** dropped: it is scored with its unknown mass, so
removing evidence can never move weight onto a better-performing component. `order_agreement`
is `not_applicable` under two matched pairs and is not part of `semantic_fidelity`. A test
removes the contact cache from a fixture with links and asserts `causal_f1` stays applicable with
a widened interval and that the fidelity headline does not rise.

### 8.3 Constructs

PRO's scores file under the r3 constructs so they can sit beside the r4.0 tables:
`anomaly_quality` and `plausibility_rate` are **physical plausibility**; `semantic_fidelity` is
**reference fidelity**. Whether PRO's PP scores *replace* the fixed `artefacts` phenomenon of
`agentic_always_on.yaml` or sit beside it is an open question (§15 q1); until decided they are
reported as a separate table and never merged into a construct total.

### 8.4 Per model

For each model cell, over the benchmark sample: the headline (lower) and point of each per-video
and per-pair score, the category profile (a row per category of `rate_excess` with its bank
width and its bootstrap CI), the verdict distribution, and coverage. Bootstrap is at the
**source-video** level; missing-evidence bounds and statistical CIs are separate columns (r4.0
§5a.7). Rows the timeline gate skipped are listed with their measured future, never averaged.
Cells are compared only under the same **execution profile** (§9.3). The four-system comparison
of §5a.7 gains a fifth system, `agentic_pro`, compared on the same common rows.

---

## 9. Control flow, budget and execution profile

### 9.1 Phases

```
Phase 0  (per segment, once)   an explicit BOOTSTRAP, in this order, because each step is an
                                input to the next and none may read a later one:
   B0.1  Timeline for the original (decoded); focal ActorSpec (r4.0 §5a.2).
   B0.2  PRELIMINARY participant discovery: the §4.3 tool proposals on the original, code only
         (contact / relation / hand-proximity partners of the actor), no MLLM, no thresholds.
   B0.3  FREEZE the participant set (P1) with cues and margins; hash into agenda_sha256.
   B0.4  Calibration bank partners (calibration_bank_v1); bank originals' timelines.
   B0.5  Bank STATISTICS: every calibrated rule's raw statistic (§3.6 table) on the bank
         originals and the re-encoded original, at fixed bootstrap settings (stride, grid,
         participant set from B0.3) — no thresholds read, none produced yet.
   B0.6  THRESHOLDS from the bank percentiles; OutcomeSpec derived from the original's caches.
   B0.7  Bank originals ANNOTATED (L1–L4) under B0.6, giving the floor distribution; cached
         under bank/ per evaluator version and shared.
   B0.8  Freeze thresholds.json + participants.json; anything after this is Phase 1.
Phase 1  (per video)           L1 tool candidates → corroboration → MLLM scan → reconcile
                                provisional entities → dedup → confirmation looks → precedence.
Phase 2  (per video)           L2 windows → tool proposals → MLLM tuples → spans.
Phase 3  (per video)           L3 boundaries → MLLM confirm → EventRecord + links with
                                validity fields → predicates via outcome.derive_spec.
Phase 4  (per video)           L4 applicability → pre-checks → rubrics (2 looks) → verdicts →
                                back-links to L1 (through Phase-1 confirmation) → impact stamping.
Phase 5  (per pair)            tempo → assignment → precedence + timing → diff → explanations
                                on unsettled entries → outcome.evaluate → verdict → paraphrase.
Phase 6  (per run)             scores with bounds, tables, proposals queue, evaluator_version
                                and execution_profile stamps.
```

Phases 1–4 run on the original **first**, and the original's records are frozen and reused for
every generation of that segment (they are candidate-independent). Phase 0 and the original's
Phases 1–4 are cached under the segment; the generation's phases under the generation. The bank
originals' annotations are cached under the bank and shared by every segment that draws them.

### 9.2 MLLM calls per video (defaults)

For a 5 s generated future at 1 s / 0.5 s windows (9 windows) with ~6 interaction spans, 2
events and ~10 anomaly candidates surviving `explained` removal:

| phase | calls | notes |
|---|---|---|
| L1 scan | 9 | one per window; grids batch the sampled frames |
| L1 confirmation | ≤ 24 (+ ≤ 12 third looks) | 2 looks × `l1.max_candidates: 12`, ranked by corroboration then proposer agreement; `l1.max_looks: 3` allows a third look on `unresolved` ones. Candidates beyond the cap are `omitted` |
| L2 | 9 | one per window |
| L3 | 2 | boundaries; description + links |
| L4 | ≤ 16 | 2 looks × rubric-bound interactions and links (`l4.max_rubrics: 8`); pre-checks bind the rest without a call |
| L4 → L1 back-links | ≤ 8 | 2 looks × `l4.max_new_candidates: 4` annotations created by pre-checks and rubrics; beyond the cap the annotation is `omitted` **and the verdict that needed it stays `undetermined`** (provisional, entering the optimistic bound only) — a verdict is never decided on a confirmation that did not run |
| L5 (per pair) | ≤ 8 | unsettled entries (`l5.max_explanations: 7`) + paraphrase |
| **total** | **≈ 60–90** per generation, ≈ 50 per original, ≈ 50 per bank original | the r3.20 pilot spent ~10–15 calls per candidate; PRO is 5–7× that |

**GPU time.** At the pilot's ~8 s per grid call on one H100, one generation is **8–12 minutes**;
an original or bank original ~7. Costs, before overhead:

| workload | GPU-hours |
|---|---|
| the 20-candidate pilot (5 segments × 4 cells) + 5 originals + 40 bank originals | ≈ 8 |
| one 500-generation cell | **≈ 65–100** for the generations, plus ≈ 60 for 500 originals and ≈ 30–60 for their bank (shared across cells) |
| four cells on the same 500 segments | ≈ 260–400 for generations + the shared ≈ 90–120 |

That is days on one GPU and a multi-node campaign for a benchmark table; the §13 ablations are
what decide which layers earn it, and `--layers` runs any prefix (L1 only; L1–L2; …).

### 9.3 Execution profile

r4.0 keeps execution options (budgets, sampling, seeds) outside `evaluator_version` so that a
frozen agenda can be reused across runs. PRO keeps that rule and adds the thing it was missing:
the caps decide *which* failures get examined, so two runs with different caps are not the same
measurement. Every run computes an **`execution_profile`** hash over the effective caps
(`l1.max_candidates`, `l1.max_looks`, `l4.max_rubrics`, `l4.max_new_candidates`,
`l5.max_explanations`, `--layers`), the sampling settings (frames per grid, crop size, decode
backend), the MLLM seeds and decoding parameters, and the timeline source used. The hash rides on
every cache key under `<cache_root>/agentic_pro/<evaluator_version>/<execution_profile>/…` and in
every report, and every cap that fired is listed per video (`caps_fired`) with the count of
`omitted` entries it produced.

**Two kinds of table.** A **benchmark table** requires profile equality: the aggregator refuses
to put two profiles in one. An **ablation table** (§13.4) is declared with the settings it
varies (`varied: [l1.max_looks]`, `varied: [--layers]`, …); the aggregator requires equality of
the profile hash computed over **every field not named in `varied`**, prints the varied settings
as columns, and stamps the table `ablation`, so it can never be mistaken for, or merged into, a
benchmark table.

---

## 10. Data contracts and layout

```
<cache_root>/agentic_pro/<evaluator_version>/<execution_profile>/
  bank/<bank_video_id>/                    # L1–L4 records of bank originals (shared)
  <stem>/
    thresholds.json                        # Phase 0: per-rule thresholds, floor distribution, unreliable categories
    participants.json                      # Phase 0: frozen participant set (P1) with cues and margins
    original/
      anomalies.json                       # AnomalyAnnotation[] (all statuses) + proposer×confirmation tally
      windows.jsonl                        # InteractionRecord per window
      interactions.json                    # merged spans
      events.json                          # EventRecord[]
      links.json                           # CausalLink[] with validity fields
      plausibility.json                    # PlausibilityVerdict[] with applicability
      grids/                               # rendered evidence grids (window, candidate, rubric)
    <gen_video_id>/
      anomalies.json, windows.jsonl, interactions.json, events.json, links.json, plausibility.json, grids/
      participants_match.json              # per-participant identity in this video
      diff.json                            # SemanticDiff for (original, this generation)
      report.json                          # per-video + per-pair scores (lower/point/upper, coverage), caps_fired, lineage, versions
  proposals.jsonl                          # taxonomy / vocabulary / mechanism proposals (§12)
  aggregate/<cell>.json                    # per-model tables with bounds, CIs, coverage, profile
```

Configs (all inside `evaluator_version`):

| file | holds |
|---|---|
| `configs/evaluation/agentic_pro.yaml` | windows, strides, bank percentiles per rule, category / extent / impact weights (all ≤ 1), `w_e`, `n_event_scale`, `rate_scale`, `ρ_min`, score weights, category eligibility (frozen from `dev`), `noise.*`, `plausibility.*`, `seam_s`, bank size |
| `configs/evaluation/agentic_pro_taxonomy.yaml` | the eight categories, mechanisms, precedence order, defect-identity rule, extent bounds, mechanism → category map for rubric findings |
| `configs/evaluation/agentic_pro_vocabulary.yaml` | canonical verbs and verb families, `state_change_type` families, support classes, `support_classes_undetected`, rigid / deformable / liquid / immovable tiers |
| `configs/evaluation/agentic_pro_mechanisms.yaml` | causal mechanisms with signatures, default latency ceilings, assumptions |
| `configs/evaluation/agentic_pro_rubrics.yaml` | per-family plausibility questions with `requires` / `applies_when` / `exceptions` / `necessary` |
| `configs/evaluation/agentic_pro_execution.yaml` | the execution profile defaults (caps, sampling, seeds) — **outside** `evaluator_version`, inside `execution_profile` |
| `configs/prompts/agentic_pro/*.yaml` | the six prompts of §11 |

Code (new, alongside `evaluation/agentic/`):

| module | contents |
|---|---|
| `evaluation/agentic_pro/records.py` | all records, `evidence_status`, lineage propagation, the four-status algebra used by every score |
| `evaluation/agentic_pro/taxonomy.py` | precedence, defect identity, extent, parser with the grounding rules of §0.3 and provisional entities |
| `evaluation/agentic_pro/anomaly_rules.py` | the §3.3 proposer rules with `requires` / `applies_when` / `exceptions` headers |
| `evaluation/agentic_pro/participants.py` | P1: participant set selection and matching, built on `identity.py` |
| `evaluation/agentic_pro/windows.py` | §4.1 windowing over `Timeline`, tool proposals, span merge, occurrences |
| `evaluation/agentic_pro/events.py` | change points, `EventRecord`, `CausalLink` validity fields, predicate derivation via `outcome` |
| `evaluation/agentic_pro/plausibility.py` | applicability gate, pre-checks, rubric dispatch, verdicts, back-links, impact stamping |
| `evaluation/agentic_pro/comparison.py` | tempo reuse, assignment, precedence, timing, diff, explanation dispatch, lineage-family verdict |
| `evaluation/agentic_pro/scores.py` | §8 with bounds, exposure, soft-match accounting, aggregation |
| `evaluation/agentic_pro/execution.py` | execution profile hash, caps, `omitted` bookkeeping |
| `evaluation/agentic_pro/runner.py` + `evaluation/run_agentic_pro.py` | phases, caching, CLI (`--model-key qwen38_27b`, `--timelines`, `--layers`, `--execution-profile`) |
| `evaluation/tests/test_agentic_pro_*.py` | one file per module; `test_pro_invariants.py` for §13's invariant fixtures |

---

## 11. Prompts (drafts)

Every prompt shares the Verifier's system frame (`configs/prompts/agentic/verifier.yaml`): the
model observes, cites eids, never produces a score, answers with one JSON object.

**11.1 L1 window scan.**
> Window $window_id, $start_s–$end_s s. You see $n sampled frames in order; the crops beside each
> frame are the objects the benchmark tracks as participants. Facts for this window: $facts. The
> taxonomy of physical anomalies is: $taxonomy_table (category, definition, mechanisms). Name every
> visible physical anomaly in this window, or none. For each: the mechanism from the list (or a
> ≤12-word mechanism if none fits), the first and last frame in which it is visible, the object(s)
> by track id from $inventory — or, if the object has no track, by label with a box on a named
> frame — one sentence describing what is physically wrong, and the eids that show it. Do not
> describe style, blur, or what you would expect to see next. Do not report an anomaly you cannot
> point to in a frame.
> `{"proposals": [{"mechanism": "...", "first_frame": 0, "last_frame": 0, "entities": [{"track": "..."} | {"label": "...", "box": [..], "frame": 0}], "description": "...", "cites": [...]}]}`

**11.2 L1 confirmation look.**
> You see $n frames of $span_s s with the participant crops and a crop of $entity beside each.
> Facts: $facts. Someone claims a physical anomaly of the kind "$mechanism_family" involves $entity
> in these frames. Say what you see happen to $entity, frame by frame, citing eids; then answer
> whether one of these mechanisms is visible: $mechanisms_of_family, or none. Give a confidence.
> `{"observation": "...", "cites": [...], "mechanism": "...|none", "entities": [...], "confidence": 0.0}`

**11.3 L2 window.**
> Window $window_id. Frames, participant crops and facts as above. The tools report these changes
> in the window: $proposals (skeleton tuples). Complete, correct or reject each, and add any
> interaction the tools missed that you can point to in a frame. One entry per distinct
> concurrent interaction; objects by track id, or by label with a box only for a tool or
> destination that has no track. `{"interactions": [...L2 tuple with cites...], "no_interaction": false}`

**11.4 L3 event.**
> Interaction spans $spans over $event_span_s s, with the change-point frames $boundary_frames.
> Describe in one sentence what activity-level event this is. Confirm or move each boundary by at
> most one window with a reason. List the causal links you hypothesise between the spans: cause,
> effect, mechanism from $mechanisms or ≤6 words, the eids that show the **cause**, and separately
> the eids that show the **effect**. Do not omit a link because the effect seems to come first;
> report it with both sets of eids. `{"description": "...", "boundaries": [...], "links": [...]}`

**11.5 L4 rubric.**
> Before / during / after grids for interaction $tuple with crops of $patient and the actor. Facts:
> $facts. For each question, first say whether what it asks about is visible in these frames; if
> not, answer unknown. Then answer yes / no / unknown / not applicable with the eids that decide
> it: $questions (each with its conditions and exceptions).
> `{"answers": [{"q": "...", "visible": true, "answer": "yes|no|unknown|not_applicable", "cites": [...]}]}`

**11.6 L5 explanation.**
> Two sides A and B, aligned in time. Side A shows $record_a in $span_a; side B shows $record_b
> in $span_b (or nothing). The comparison found this entry $entry_type. In one sentence, state the
> physical reason the two differ, citing eids from both sides, and choose one reason from
> $reason_list. If one side's facts never contain the object, choose `perception_gap`.
> `{"explanation": "...", "reason": "...", "cites": [...]}`

---

## 12. Proposals queue

Three things the MLLM may propose and none it may apply: a C8 mechanism (a taxonomy extension), an
out-of-vocabulary verb or state-change family, and a causal mechanism outside the list. Each is
appended to `proposals.jsonl` with the video, span, eids and the count of times it recurred;
adopting one is an edit to the YAML, hence a new `evaluator_version` and a re-run. A C8 mechanism
recurring across ≥ 3 source videos and ≥ 2 generators is the trigger to review it for promotion
into C1–C7 or into a ninth category.

---

## 13. Validation: acceptance criteria, holdouts, ablations, invariants

### 13.1 Splits, locked before any number is read

| split | contents | use |
|---|---|---|
| `bank` | **originals only**, the calibration bank universe | annotator **noise** only: rule statistics, thresholds, floor distributions (§3.6). It contains no generated video and no preference labels, so nothing about weights or eligibility can be fitted on it |
| `dev` | originals **with generated candidates from every available generator** and blind reference annotations / preferences on them; the five review segments (OOPS 8714 / 6369 / 2447, captaincook 112 / 190) live here | rubric writing, prompt iteration, threshold percentiles; **fitting `w_c`, `w_extent`, `w_impact`, `w_e`, `rate_scale`, the `semantic_fidelity` weights**; and **category eligibility** (which categories are scored at all). Everything fitted here is written to the config and **frozen** into `evaluator_version` before `test` is touched |
| `test` | every number reported | stratified as §5a.7 (dataset, event type, crowding, occlusion, camera motion, future duration) **and by action family**; source-video holdout from `dev` and `bank`; **generator holdout**: at least one generator appears in `test` and nowhere else |

The three splits are disjoint by source video. The sample is written once
(`agentic_validation_suite.py sample --pro`) and its hash is in every report. **Nothing measured
on `test` may change the metric**: a gate that fails on `test` blocks the release or qualifies
the report (§13.3); it never removes a category, refits a weight or moves a threshold. Doing any
of those is a new evaluator version whose `test` numbers are again unread until the next release.

### 13.2 Independent reference annotation protocol

- **Blind first.** Annotators label clips in the §2 taxonomy — span, entities, mechanism,
  description, one evidence frame — **without** seeing PRO's proposals. Only after the blind
  pass do they see PRO's annotations and mark each `agree / disagree / not sure`. Agreement
  against the blind pass is the number; the second pass measures what PRO proposes that reference annotators
  missed and is reported separately.
- **Separate resolutions.** Captaincook step annotations are coarse activity-level labels and
  are used only for L3 events (span IoU ≥ 0.5 on the step). L2 interaction spans get their own
  reference annotation at the tuple level on a subset; the two are never substituted for each other.
- **Interaction and outcome questions** for L5: a same-event / different-outcome 2AFC per pair,
  plus a typed reason from the §7.3 list, on the same locked pairs.

### 13.3 Tests and acceptance criteria (predeclared)

| test | question | method | release gate (predeclared; fixed before the `test` split is scored) |
|---|---|---|---|
| **Reference anomaly agreement** | Do PRO's annotations agree with blind reference annotations? | per category: precision / recall with span IoU ≥ 0.3 and a shared entity; confusion matrix; extent agreement; **separately for tool-triggered and MLLM-proposed**; bootstrap by source video | per scored category: precision ≥ 0.6 and recall ≥ 0.4 on `test`; a category below either **blocks release** of the PP table, or, if the report is published anyway, is stamped `unvalidated` on that category's row **with the metric unchanged** — eligibility was frozen on `dev` (§13.1) and is not edited from `test` |
| Annotator false positives | How often does PRO annotate real footage? | bank distribution (§3.6) per category; the six benign controls of §5a.5 through the full pipeline | median bank rate ≤ `noise.max_bank_rate`; zero `confirmed` annotations on `ctl_reencode`; ≤ 1 per control on the other five |
| Artefact floors | Does L1 flag the right entity on the video floors? | the five `vid_*` floors; asserted per category and per proposer, by track | every floor detected with the right track on ≥ 4 of 5 renders |
| Held-out corruptions | Does L1/L4/L5 detect failures the thresholds were not set on? | `agentic_validation.yaml` corruptions → expected outputs: reversal ⇒ C5 `effect_before_cause` or C6; speed change ⇒ tempo out of range, no C5; object swap ⇒ `substituted`/`different_object`; identity swap ⇒ C1 `identity_swap`; frozen mid-clip ⇒ **C4** `no_response` + L5 `missing`; added instance ⇒ C1 `duplicate` or `appear` | each corruption's expected output on ≥ 80 % of its renders; calibration floors excluded |
| Coverage | How much of the clip did the evaluator actually see? | `interaction_coverage`, exposure processed ÷ total, `unobservable` + `omitted` mass per score | mean coverage ≥ 0.8 on `test`; a cell under 0.6 is not tabulated |
| Uncertainty | Are the bounds and CIs honest? | bootstrap by source video; effective N; the fraction of model comparisons that abstain on overlapping intervals | reported; no gate |
| Two-look consistency | Is the judge stable? | agreement between looks per category and per proposer; flip rate when sides are swapped (position bias) | flip rate ≤ 0.1 per category; above it the category's MLLM proposals are `unvalidated` |
| Interaction agreement | Do L2 spans match reference tuple annotations? | time-matched span F1 by verb family and primary participant on the L2 subset | F1 ≥ 0.6 |
| Comparison agreement | Does `semantic_fidelity` track reference judgements? | agreement of the pair verdict with the 2AFC; per-reason agreement of typed explanations; per-construct label agreement as §5a.7 | verdict agreement ≥ 0.75 on decided pairs; `confidently wrong` ≤ 0.1 |
| Fifth system | Does PRO earn its cost? | `agentic_pro` added to `benchmark.systems` on the common rows: per-construct label agreement, confidently-wrong decisions, abstention, Kendall τ across MLLM seeds, GPU-minutes per candidate | no gate; reported against the four |

### 13.4 Ablations (same `test` rows; declared ablation tables, §9.3, equal on every setting not varied)

| ablation | question |
|---|---|
| tools only / MLLM only / both (L1 proposers) | which proposer carries each category, at what false-positive cost |
| one look / two looks / two looks + third | what the consistency check buys per GPU-minute |
| L1 only / L1–L2 / L1–L3 / L1–L4 / full | incremental agreement per layer against its incremental GPU time |
| `confirmed_only` vs `confirmed_and_suspected` corroboration strictness | how much rests on uncorroborated firing |
| with / without provisional entities | what the detector blind spot costs |

### 13.5 Invariant fixtures (`test_pro_invariants.py`; every one must pass before any run)

| fixture | asserts |
|---|---|
| reversed cause / effect | the link reaches the `order` pre-check with `temporal_order: inverted` and yields C5 `effect_before_cause` |
| two same-class objects, one swapped | the swapped object is `substituted` with `what_differs: [instance]`, never `matched` |
| concurrent interactions | the assignment matches both; neither is `missing` |
| repeated interaction (pour, pause, pour) | occurrences match in order; a generation with one pour has one `missing` |
| missing cache (contact), whole pipeline | run from records through eligibility to aggregation: every score that reads contact widens its interval, `causal_f1` stays applicable with unknown mass, no weight is renormalised, and no headline moves in the favourable direction (`test_removing_evidence_never_improves_headline`) |
| unprocessed windows | with three generated windows set `not_processed`, `N_unknown_gen = ρ_o · 3` appears in the conservative bound although no entry exists; a processed empty window (`known_empty`) adds nothing |
| cap exhaustion | `omitted` entries appear in the optimistic bound only, `caps_fired` names the cap, the headline equals the uncapped run's headline or is less favourable; an L4 verdict whose back-link was omitted is `undetermined` |
| premature termination | a generation ending at 40 % of `H_ref`: original spans after its warped end are `missing / not_reached` (observed absent), the outcome's end predicates are `failed`, and none of it is unknown mass |
| benign camera pan / zoom | zero `confirmed` C1 / C6 / C7 annotations (all `explained`) |
| brief consequential defect | a 0.2 s `no_response` on the event's patient with `impact event` enters `event_breaking` (count 1) while a 2 s `outline_jitter` on a bystander does not; the exposure rates are what they are and the fixture does not claim the brief one outweighs the long one there |
| bounded rates | random fixtures with overlapping defects and every multiplier at its maximum: every `rate_*` ∈ [0, 1] and `M_c + U_c ≤ E_observed` |
| unmet `requires` vs exception | a `hover` candidate with no support-class detection is `unobservable` for the rule (unknown mass, never `confirmed`); one whose object is `held_by` a hand is `not_applicable` (no mass) |
| one judgement, one vote | with every judgement but one removed, the verdict is `undecidable` whatever that judgement's lineage (`test_one_judgement_never_satisfies_min_sources`); three CLIP-derived checks plus one `mllm` reading shown only those checks' frames count as one family |

---

## 14. Prerequisites and gaps in the current code

| id | item | needed by | fix |
|---|---|---|---|
| **P1** (prerequisite, was G3) | participant identity beyond the focal actor | L2 tuples, L5 instance-level matching, every object-sensitive score | `evaluation/agentic_pro/participants.py` over `identity.py`: participant set with per-object cues, margins and `identity` per video; instance vs class agreement recorded everywhere |
| G1 | `material_classifier` is whole-clip | C3 rules, L2 material proposals | a windowed variant (per L2 window, same VLM session step 7) writing `material_classifier_windows.json`; new step 23 in `run_tools` |
| G2 | no support-fraction deriver (`support_relation` is parameter-only, A.5 gap 1) | C4 `missing_support`, L4 `support` pre-check | derive support from `boxer_3d_obbs` / boxes through `GeometryTool.support_fraction`; until then the `support` pre-check's `requires` fails and it is `unobservable` |
| G4 | detection vocabulary of a generated video may lack the original's classes | every layer on the generated side | already `run_tools --discovery-union-root`; a participant outside the generated vocabulary is `absent` and every entry that needs it is `unobservable` (bounds, not erasure) |
| G5 | `Timeline` records exist for the two datasets but not for generated videos unless decoded | windowing over the generated clip | `scripts/build_timeline_records.py` over the generation roots before a run; fall back to `cache_extent` with `trusted: false` in the execution profile |
| G6 | evidence grids show one actor crop | L1 confirmation and L4 need participant and entity crops | `evidence_grid_with_crops` takes a list of boxes per row |
| G7 | no bank-original annotation cache | §3.6 floor distribution | Phase 0 annotates bank originals once per evaluator version under `bank/` |

---

## 15. Open questions

1. **Replace or sit beside axis M?** PRO's C1/C2/C6/C7 rules subsume the five axis M metrics
   with confirmation added. Keeping both double-counts; dropping axis M loses a cheap always-on
   number for runs without an MLLM. Proposal: axis M stays the no-MLLM fallback, PRO's
   `anomaly_quality` replaces it in the PP construct when PRO ran, and the report says which.
2. **Weights.** `w_c`, `w_extent`, `w_impact`, `rate_scale[c]` and the `semantic_fidelity`
   weights are placeholders; held-out severity and preference judgements should fit
   them on the `calibration` split with the source-video / generator holdouts of
   held-out logistic fitting.
3. **Windows on the generated clock vs the original's.** Layer 2 windows on each side's own
   clock and warps later. The alternative, windowing the generation on the warped clock, makes
   the windows depend on the tempo estimate and thus on CLIP; rejected for now, revisit if the
   assignment proves unstable at tempo ratios above 2.
4. **Headline = conservative endpoint.** This is the r4.0 §5.3 convention, applied in the
   direction of each score. If coverage on `test` is high (≥ 0.9) the conservative endpoint and
   the point will be close and the choice is moot; if it is not, the conservative endpoint
   punishes perception gaps that are the evaluator's fault, not the generator's, and
   the report must make that visible through coverage. Whether to publish a coverage-adjusted
   headline is a reporting decision, not an evaluator change.
5. **C8 as a category vs a queue.** Scoring C8 at half weight rewards a taxonomy that is never
   extended. Alternative: C8 is unscored until promoted. Decide after the first proposals table.
6. **Seam annotation.** Generations are annotated from the seam; the original's future starts at
   the PNR with real context before it. A seam artefact has no original counterpart and the
   paired excess does not apply there; the seam is its own row (§3.1). Whether it enters
   `anomaly_quality` at all is open.
7. **Independence of looks.** Two looks from one model are a consistency check (§3.5). A second
   model as the second look does not guarantee independent errors either — two MLLMs trained on
   overlapping data can share a blind spot — so it would be a *different* consistency check, at
   the cost of a second checkpoint in `model_revision`. Worth a pilot on the confirmation step
   only, judged against independent reference labels, not by agreement between the models.
8. **Bank size.** `n_bank: 8` originals per segment is a guess at where the floor distribution's
   width stops shrinking; the annotator false-positive study (§13.3) should report the width as a
   function of `n_bank`.

---

## Appendix — Category ↔ evidence channel summary

| category | tool channels (proposer 1) | MLLM (proposer 2) | corroboration used | L4 feedback |
|---|---|---|---|---|
| C1 | tracker entries / exits, class counts, appearance identity | yes, incl. provisional entities | scene witness, occlusion, camera | — |
| C2 | shape / colour stability, local flow, DINO / CLIP adjacent | yes | camera zoom, illumination | — |
| C3 | rigid-tier deformation with depth gate, windowed material (G1) | yes (primary) | depth | rubric `deform/*`, `structural/*` |
| C4 | stationary gap, onset without response, hand–object gap | yes | occlusion, camera | pre-checks `no_response`, `support` |
| C5 | order and latency over L3 links | no (via L3/L4) | — | pre-checks `order`, `latency` |
| C6 | vertical acceleration, smoothness, speed discontinuity | yes | camera motion, sampling stride | rubric `motion/*` |
| C7 | depth-order overlap, size constancy, CNG legality, limb length | yes | depth, camera zoom | rubric `contact/*` |
| C8 | — | yes (only) | — | proposals queue |

---

## 16. Implementation status (r0.7.1) — requirement → code → test

r0.4 is the first implemented revision. It is r0.3's design plus the corrections of the
2026-09-19 implementation review, every one of which was a real defect: seven let a number be
reported that the evidence did not support, and the second inverted a result outright.

### 16.1 Checklist

| § | requirement | code | test |
|---|---|---|---|
| §0.2 r2 | four evidence statuses; headline = conservative endpoint | `records.Bounds`, `records.worst_status` | `test_agentic_pro_records.py` |
| §0.2 r2 | missing evidence never raises a headline, **through the pipeline** | `scores`, `windows`, `video` | `test_pro_invariants.py::test_removing_evidence_never_improves_headline`; `test_agentic_pro_runner.py::test_deleting_a_cache_widens_the_interval_and_never_improves_a_headline` |
| §0.2 r3 | blind looks, cited eids, two looks as a consistency check | `mllm.ProModel.looks`, `annotation._settle` | `test_agentic_pro_annotation.py` |
| §0.2 r4 | every detection is a proxy, camera / depth compensated | `anomaly_rules.corroborate` | `test_agentic_pro_anomaly_rules.py` |
| §0.2 r5 | the timeline is authoritative, over **every** channel PRO reads | `video.PRO_TOOLS`, `video.VideoView` | `test_agentic_pro_runner.py::test_deleting_a_cache_lowers_the_coverage_of_the_categories_that_needed_it` |
| §0.2 r6 | versioning covers the implementation | `runner.pro_implementation_sha256` | `test_agentic_pro_runner.py::test_the_evaluator_version_covers_pro_code` |
| §0.3 r8 | concreteness enforced by the parser | `taxonomy.parse_scan_proposal` | `test_agentic_pro_taxonomy.py` |
| §0.3 r9 | one defect, one annotation | `taxonomy.same_defect`, `taxonomy.dedup` | `test_agentic_pro_taxonomy.py` |
| §0.3 r12 | `requires` / `applies_when` / `exceptions` on every rule | `anomaly_rules.AnomalyRule`, `plausibility.evaluate_header` | `test_pro_invariants.py::test_unmet_requires_is_unobservable_and_an_exception_is_not_applicable` |
| §2.2 | precedence and defect identity | `taxonomy.apply_precedence` | `test_agentic_pro_taxonomy.py` |
| §3.5 | confirmation needs mechanism **and entity** agreement **and** a citation | `annotation._settle` | `test_agentic_pro_annotation.py::test_looks_that_agree_on_the_mechanism_but_not_the_entity_do_not_confirm` |
| §3.5, §6.3 | a visual question is never asked text-only | `annotation.confirm(require_grid)`, `plausibility.run_rubric(require_grid)`, `runner._candidate_bundles` / `_span_bundles` | `test_agentic_pro_runner.py::test_without_frames_confirmation_reports_unavailable_rather_than_answering_from_text` |
| §3.6 | statistics → thresholds → floors, in that order | `calibration.bootstrap`, `calibration.finish_bootstrap` | `test_agentic_pro_anomaly_rules.py` |
| §3.6 | the floor is measured by the **same** protocol and rate function | `runner.annotate_bank`, `calibration.floor_distribution` | `test_agentic_pro_runner.py::test_a_bank_annotated_without_the_model_reports_unknown_floors_and_scores_nothing` |
| §4.2 | participant correspondence; two cups are never one cup | `participants.match_level` | `test_agentic_pro_comparison.py::test_two_same_class_objects_are_never_silently_the_same_object` |
| §5.3 | links are hypotheses; an inverted order is kept | `events._parse_link` | `test_agentic_pro_events.py` |
| §6.2 | only a rule whose header passes may bind `implausible` | `plausibility.assess` | `test_agentic_pro_plausibility.py` |
| §7.1 | tempo ≠ matching ≠ order ≠ timing | `comparison` | `test_agentic_pro_comparison.py` |
| §7.4 | one judgement, one vote, in one family | `comparison.pair_verdict` | `test_pro_invariants.py::test_one_judgement_never_satisfies_min_sources` |
| §8.1 | bounded rates; frozen exposure; per-category observability | `scores.Exposure`, `scores.build_exposures` | `test_pro_invariants.py::test_every_rate_is_in_zero_one_with_overlapping_defects_at_max_severity`; `test_agentic_pro_runner.py::test_the_frozen_entity_weights_are_shared_by_both_sides` |
| §8.2 | soft-match accounting; unknown mass per component | `scores.soft_counts`, `scores.per_pair` | `test_pro_invariants.py::test_every_component_receives_its_own_unknown_window_mass` |
| §8.2 | a failed component scores 0; it does not drop out | `scores.Counts.f1`, `scores.prf` | `test_pro_invariants.py::test_a_component_that_failed_completely_is_scored_zero_not_dropped` |
| §8.2 | the outcome component is actually computed | `runner._derive_outcome_spec`, `runner._evaluate_outcome` | `test_agentic_pro_runner.py` |
| §8.3 | the two constructs are reported apart, never combined | `runner.run_pair` (`constructs_combined: false`) | `test_agentic_pro_runner.py::test_the_pipeline_runs_end_to_end_and_writes_the_declared_layout` |
| §9.3 | execution profile; benchmark vs ablation tables | `execution` | `test_agentic_pro_execution.py` |
| §12 | proposals queue, never applied | `layout.append_proposal` | `test_agentic_pro_execution.py` |

### 16.2 What r0.4 changed, and why each mattered

1. **`known_empty` no longer swallows an unanswered judge** (§8.2). A processed window became
   `observed / absent` whether the model answered, returned prose, or was never called — so a
   replay, a malformed response and a genuinely quiet second were one state. Only an explicit
   answer is now `known_empty`; anything else is `unresolved` and carries unknown mass.
2. **`f1` is `2TP / (2TP + FP + FN)`** (§8.2). The harmonic mean is undefined when precision or
   recall is, and both are undefined when a generation fails completely. That `None` was read as
   "not applicable", the failed component left `semantic_fidelity`, and its weight was
   renormalised onto whatever succeeded: **a generation that reproduced nothing scored 1.0.**
3. **Every component carries its own unknown-window mass** at its own density, and an empty
   component under partial coverage keeps its weight instead of dropping out.
4. **Visual questions are asked with images.** L1 confirmation and the L4 rubric received empty
   grid / fact / citation dictionaries, so §3.5 and §6.3 ran as text-only calls and the citation
   rule was unenforceable. The runner builds candidate and before/during/after bundles, and a
   missing image is an explicit `unobservable` rather than a weaker judgement.
5. **Confirmation requires entity agreement and a citation**, not mechanism family alone.
6. **The outcome component is computed.** The frozen `OutcomeSpec` is derived in Phase 0 and
   evaluated against each generation; it feeds the 35 % `outcome_agreement` component, the pair
   vote (its predicates are the only judgements whose primary family is not `mllm`, so without
   them `min_sources: 2` was unsatisfiable and every pair was `undecidable`) and the explanation.
7. **Calibration measures the evaluator that runs.** The bank is annotated by the same pipeline
   with the same confirmation and scored with the same rate function; an unmeasured floor is
   `unknown`, and an unknown floor means the category is reported, not scored.
8. **Exposure is frozen and channel-aware.** Entity weights come from Phase 0 and are shared by
   both sides; observability is per category from each rule's `requires`; the paired rates use an
   explicitly constructed common exposure; and the timeline is built over every channel PRO reads
   — `motion_estimator`, `vitpose_poses` and `optical_flow_estimator` previously had no extent at
   all, so every rule needing them was permanently `unobservable`.
9. **Reproducibility.** `evaluator_version` covers `evaluation/agentic_pro/*.py` and the PRO CLI
   through `pro_implementation_sha256`, kept separate from the shared digest so existing r4
   agendas stay valid. `--replay` loads the immutable records and rescores them; it no longer
   re-runs the pipeline and overwrites the evidence it claimed to be replaying.
10. **C8 is unscored** (§15 q5, decided). It keeps its annotations, its own reported row and the
    §12 queue; promotion into C1–C7 is what makes a mechanism scorable.

### 16.2b What r0.5 changed (second implementation review)

Five more defects, four of them P1, all of the same kind: a *connection* between two correct
components that quietly turned an absence into a clean observation.

1. **Generated outcome evidence inherited the original's posture.** `_side_evidence` passed the
   frozen `ActorSpec`'s `end_posture` and `resolved` flag for BOTH sides, so a generation with no
   pose evidence was handed `has_posture=True, posture="flat"` — the original's ending, credited
   to a generation that was never observed to reach it. The predicate LIST stays frozen
   (candidate-independent, §0.2 rule 1); the OBSERVATION of it is now made on the video being
   judged, through `runner._observed_actor` (match the frozen actor into this video, then
   `identity.terminal_posture` on the matched track; no match ⇒ `unknown`, `actor_matched=False`).
2. **Different track ids silently erased anomaly mass.** The exposure universe is frozen on the
   original, so its keys were the original's track ids, while `cells_of` looked up each
   annotation's own id. On a generated video the tracker names the same cup something else, so
   every generated annotation landed on **zero cells** and its category's mass became 0 — a clean
   generation. Reproduced exactly: renaming one fixture entity took its rate from 0.0978 to 0.
   The exposure is now keyed by **canonical identity** — a frozen participant is its participant
   id on both sides, everything else is `other:<class>#<rank>` — with an `alias` map per video, an
   `unmatched` set (a frozen identity this video lacks: its cells stay in `E_total` and are
   unobservable here, widening the upper bound) and an `additional` set (an identity this video
   invented: scored at the frozen median weight, so a defect on a hallucinated object is not free).
3. **Calibration could still certify unmeasured noise as zero.** `measured` was `self.model is not
   None` — a model *object existing* is not a measurement. With no decodable frames every look is
   `unavailable`, every candidate stays unresolved, and the floor was a confident zero marked
   `reliable`. It is now derived from what the bank actually **observed**
   (`Thresholds.calibration_coverage`: candidates, settled, observed exposure), and the bank runs
   the **same proposers** as a candidate — it was given no scan windows, so it measured only the
   tool rules while candidates faced tools *and* the MLLM scan.
4. **CLI replay overwrote calibration.** `annotate_bank` ran and thresholds were rewritten whenever
   `--bank-caches` was supplied, including under `--replay` — which has no model, so measured
   floors were replaced by unknown ones and score eligibility changed. `bootstrap` now refuses to
   compute Phase 0 in replay, `annotate_bank` refuses outright, and the CLI ignores
   `--bank-caches` with a warning.
5. **Malformed-but-valid JSON became an observed absence.** `_answered` checked only that a key
   existed, so `{"no_interaction": false}` (asserts interactions, lists none) and
   `{"interactions": [42]}` (a list of things that are not interactions) both passed, parsed into
   no tuples and were recorded as `observed / absent`. The schema is now validated, and a window
   that **declared** interactions none of which parsed is `unresolved`, not an empty second.

### 16.2c What r0.6 changed (third implementation review)

Three more, two P1 — and one of them was a regression r0.5 introduced while fixing something else.

1. **A silent scan was accepted as a clean scan, and one settled candidate certified everything.**
   `measured` was a single global flag that accepted `n_candidates == 0` without asking whether any
   proposer had actually *looked*.  A silent judge with no frames and no tool proposals produced
   `measured=True` and a zero noise floor for **every** category — a completely blind run certified
   as clean.  Three changes: `scan_windows` now returns `(annotations, ungrounded, n_asked,
   n_answered)` and a response is only an answer when `proposals` is a **list** (empty is a real
   answer; `{}` is not); `measured` is now **per category** and requires that every proposer able
   to raise it looked (and that at least one exists — C5 comes from the L4 pre-checks, which Phase
   0 does not run, so its bank floor is always unknown); and `FloorDistribution.measured` is set
   per category so an unmeasured one collects no samples.

   The root cause was one level down: **a calibrated rule with no threshold returned `observed`
   with zero candidates.**  It cannot fire whatever the footage holds, so that read as "the rule
   looked and found nothing" — a *disabled* rule certifying a clean span, and on the bank a
   category with no working rule certifying a zero floor.  `AnomalyRule.run` now returns
   `unobservable` ("no threshold: the bank produced no statistic for this rule"), which is what
   `calibration.py` had been *logging* since r0.4 without implementing.

2. **Additional tracks diluted existing penalties** — an r0.5 regression.  r0.5 put
   generated-only identities into `entity_weight` so a hallucinated object's defect would not be
   free; that put them in the **denominator**, making `E_total` candidate-dependent in the worst
   direction: one clean invented track **halved** an unchanged defect's rate, so a generation
   could dilute its own penalties by inventing objects.  The denominator is the frozen universe
   again (§8.1 "fixed for the region, both sides"); additional identities carry their weight in
   `Exposure.additional_weight`, outside it, and their defects are reported on a new
   `rate_additional[c]` row — the same treatment `rate_provisional` gives a detector blind spot.
   Whether that row enters `anomaly_quality` is a §13 weighting decision, not the scorer's.

3. **Saving calibration lost its floor distributions.**  `FloorDistribution.to_dict` emitted
   summaries while `from_dict` rebuilt from `rates`, so a round trip turned N=4, median 0.25,
   IQR 0.15 into N=0, median 0, IQR 0 — still marked measured.  A resumed run therefore reported
   zero baseline uncertainty beside every excess rate.  The samples are persisted.

### 16.2d What r0.7 changed (the 2-minute loop)

r0.6 closed the last correctness review. r0.7 removes work that was being repeated and sends the
work that remains in batches.

> **Corrected by r0.7.1.** This section originally claimed r0.7 "changes no definition and no
> score". That is true of items 1-4 below. It is **false of item 5**: turning the L1 scan off
> makes 7 of the 8 categories unmeasurable, so `anomaly_quality` becomes `not applicable` rather
> than merely narrower. §16.2e has the mechanism. The claim is left here, struck, because the
> reasoning that produced it — "the scan raised 0 surviving candidates, so it costs calls and
> buys nothing" — is exactly the reasoning to distrust next time.

1. **The frozen Phase 0 was reused and the bank re-annotated anyway.** `bootstrap` returned the
   cached `(participants, thresholds)` — and `thresholds.json` already persists every floor's
   `rates` — but `run_agentic_pro` called `annotate_bank` regardless. Cells 2 and 3 of a segment
   logged `reusing the frozen Phase 0` and then re-derived the same floors from the same eight
   originals to byte-identical counts (`candidates=111, settled=90` in all three oops cells), at
   51/53/56 min (oops) and 68/70 min (captaincook) each. Guarded by
   `Thresholds.floors_measured()`, which requires the SAMPLES and not merely `measured=True`.

2. **The segment's own original was re-annotated once per cell.** `load_video` existed but fired
   only under `--replay`. `ProConfig.reuse_records` (default on) makes `process_video` read what
   is already on disk. This rests on the same guarantee as the frozen Phase 0: records live under
   `<evaluator_version>/<execution_profile>/`, so anything that would change the answer changes
   the path. Unlike `--replay` it is permissive — a video with no records is processed normally —
   so it is also the resume path for a run that hit a walltime.

3. **Batching existed, was tested, and had no caller.** `call_many` / `looks_many` were complete
   since r0.5; every production site used the sequential `call` / `looks`, and `n_batched: 0`
   appeared in all five cells of job 72160 with `batch_supported: true`. All five sites now batch:
   L1 confirmation (one batch per LOOK INDEX, so §3.5's per-look seeds survive), the L1 scan, L2
   windows, L3 events and L5 explanations. Without a batching backend every one of them degrades
   to exactly the calls it made before, in a different order.

4. **`max_batch` caps the width.** A group wider than it is chunked, because `call_many` fails a
   batch as a batch: an OOM would record every member as an error. 32 is the measured knee, not a
   guess — see §18.

5. **Proposer 2 is switchable.** `proposers.l1_scan`, default `true`, in `PROFILE_FIELDS`. It is
   in the hash because turning it off narrows what the evaluator can FIND, not merely how fast:
   a run without it is blind to the object the detector never tracked, which is §3.4's entire
   reason for existing. A disabled scan reports `n_asked = 0`, so `floor_distribution` sees that
   the proposer never looked and the categories only it can raise stay unmeasured rather than
   being certified clean by a silence nobody produced.

### 16.2e What r0.7.1 changed (the first GPU campaign)

r0.7 was written and tested without a GPU. Running it found one bug and three operational facts,
none of which a 1073-test suite could have caught, because all four are about WIRING and about
what exists on disk rather than about logic.

1. **`scan_enabled` reached only one of two `L1.annotate` call sites.** `process_video` had it;
   `annotate_bank` did not. So `--no-l1-scan` turned proposer 2 off for the candidates while the
   bank kept running it, and the profile recorded `proposers.l1_scan: false` for both. The bank
   then measured an annotator that was not the one being scored — the precise failure B0.7 exists
   to prevent. Pinned by `test_every_annotate_call_site_passes_scan_enabled`, which asserts on the
   SOURCE, because the defect is a missing keyword at one of two sites and a behavioural test on
   either path alone passes while the other is wrong.

2. **`--no-l1-scan` makes `anomaly_quality` unscorable — it is not a pure cost saving.**
   `annotate_bank` derives `measured` per category as

   ```
   channels = [tool_looked[c]]                if c has tool rules
   channels += [scan_looked]                  if taxonomy.may_propose(c, "mllm_proposed")
   looked    = all(channels)
   ```

   and **7 of the 8 categories are MLLM-proposable**, so `scan_looked=False` makes `looked` False
   for all of them — including C4/C6/C7, which have `tool_looked=True` and exposure 0.98. Every
   floor is then `measured=False`, every reliability verdict is `unknown`, and the score reports
   `applicable: false, "no scorable category"`. Measured live: all 983 reports had
   `anomaly_quality` 0.0 at coverage 0.0. The code is RIGHT to do this — "a floor measured by the
   tool rules alone is not a baseline for a defect the MLLM scan raised" — so the lesson is about
   the flag, not the algebra. **Do not pass `--no-l1-scan` when the anomaly family is wanted.**

3. **L1 confirmation cannot run without the candidate's VIDEO.** The grid is rendered by decoding
   frames; `require_grid=True` and §3.5 refuses a text-only substitute. A run given
   `--original-cache`/`--generated-cache` but no `--video-root`/`--generated-videos` therefore
   renders no grid, issues **zero `l1_confirm` calls**, and leaves every candidate `unresolved` —
   silently, because the "no evidence grid" reason is recorded on the annotation and not logged.
   On this campaign only **20 generated mp4s existed against 2 318 caches**, so the generated side
   was unrenderable even with the flag. Caches are necessary for L1; they are not sufficient.

4. **Batching is bounded by the BACKEND, not by the benchmark.** See §18.2.

### 16.3 Still open

* **The GPU run covered L2/L3/L5 only.** 983 segments on 2026-09-23 (§18.6) answered the prompts
  at scale with 0 failures and produced a real `semantic_fidelity` distribution, so §9.2's budget
  is now measured — at **413 GPU-s per video**, not the projected 47-91. But **no anomaly number
  has been produced from real footage**: L1 confirmation never ran, for the two operational
  reasons in §16.2e. Every §13 acceptance number that depends on the anomaly family, and the
  `confirmed` / `rejected` tallies of §8.1, remain unmeasured.
* **`plausibility_rate` is still barely exercised.** Coverage reached 0.40 at best and 0 on 752 of
  983 reports; L4 bound 0-2 rubrics per video in every run so far.
* **Weights are placeholders** (§15 q2): `w_c`, `w_extent`, `w_impact`, `rate_scale` and the
  `semantic_fidelity` weights must be fitted on `dev` and frozen before `test` is scored.
* **Prerequisites G1, G2 and G5** (§14) are unimplemented upstream. PRO handles all three as
  declared — the dependent rules report `unobservable` and name the missing channel — but the
  windowed material classifier, the support-fraction deriver and generated-video timelines do not
  exist yet, so C3's material rule and the `support` pre-check never fire.
* **`vitpose_poses` and `motion_estimator` have no frame-keyed payload**, so the timeline cannot
  give them a per-frame extent; `scores.build_exposures` falls back to cache presence for those
  channels and the per-instance uncertainty is carried by each rule's own `requires`. A
  frame-keyed writer would remove the fallback.
* **"Zero candidates" counts as a measurement only when every proposer that could raise the
  category actually looked** (r0.6). The bank and the candidates must keep running the identical
  proposer set for that to stay sound, which is asserted by
  `test_the_bank_runs_the_same_proposers_as_a_candidate`.
* **C5 can never be calibrated by Phase 0**, because it is raised by the L4 pre-checks over L3
  links and Phase 0 runs L1 only. Its floor is permanently unknown, so C5 is reported and never
  scored. Calibrating it needs Phase 0 to run L2-L4 on the bank, which is a cost decision (§9.2).
* **A calibrated rule with no bank statistic is `unobservable`**, so a segment whose bank is thin
  silently loses those rules to unknown mass rather than to false confidence. The count is in the
  run log and in `calibration_coverage`; a bank large enough to give every rule a statistic is a
  §15 q8 question.
* **`other:<class>#<rank>` is a canonical NAME, not an identity claim.** It lets the largest table
  on each side share an exposure slot; it does not assert they are the same table, and nothing
  object-sensitive (the L5 match, `stamp_impact`) reads it — those use participant ids only.
* **External validation (§13) has not run**, so no category has a measured agreement number and the
  release gates cannot yet be evaluated.
* **The `_ends_early` flag is set from the warp** in `runner.compare`; premature termination is
  therefore detected on the tempo estimate, and a badly estimated tempo would mis-classify a
  generation's end. The `not_reached` diff entries do not depend on it (they use the generated
  clock directly), only the outcome-side `not_reached` predicates do.

---

## 17. Bank cost — the frozen plan (2026-09-22)

Measured on job 72160 (5 cells, one H100, Qwen3.8-27B, `pro_matrix_v2`). Phase 0's expensive
half is B0.7, the floor distribution: 51 / 53 / 56 min per oops cell and 68 / 70 min per
captaincook cell — **~49 % of every cell's wall clock**, for a result that is a vector of zeros
(`floors[C4,C6,C7,C8].median = p90 = 0.0`, `n = 8`).

The cheap half, B0.5/B0.6, is **not** the problem and must not be traded away: ~3 min, no MLLM,
and it produced thresholds for 6 of the 12 calibrated rules. The other 6 collected no samples —
`appearance.identity_break`, `artefact.colour_instability`, `flow.local_incoherence`,
`shape.rigid_tier_change`, `depth.overlap_order_conflict`, `size.constancy_break` — and are
`unobservable`, which is §16.3's thin-bank case, not a cost question.

These five measures are frozen in this order. Each states what it costs statistically, because a
cost measure that quietly changes a number is not a cost measure.

| # | measure | saving | statistical cost | state |
|---|---|---|---|---|
| **B1** | **Never recompute a frozen floor.** `bootstrap` already reuses the frozen Phase 0 and `thresholds.json` already persists every floor's `rates`; the driver called `annotate_bank` afterwards regardless, so every cell after the first re-derived the same floors from the same eight originals to byte-identical counts (`candidates=111, settled=90` in all three oops cells). Guarded by `Thresholds.floors_measured()`. | 51–70 min per cell after the first per segment. Campaign (580 segments × 4 cells): **≈ 1 740 GPU-h** | **none.** `evaluator_version` and `execution_profile` are path components, so a floor at this path was measured under the protocol about to run | **done** |
| **B2** | **Key the floor cache by bank VIDEO, not by segment** — `bank/<evaluator_version>/<execution_profile>/<bank_video_id>/anomalies.json`. The driver's `bank_for` picks the first N cache-complete originals per dataset and passes them with `--bank-caches`, so the bank is currently *constant per dataset*; `CalibrationBank.resolve(stem)` is bypassed and the committed `universe` is empty. After B1 each segment still annotates those same 8 once. | the remaining **≈ 580 GPU-h → ≈ 2** | **none** while the bank is constant; and keying by video id stays correct if the per-segment digest bank of §3.6 is ever restored — which is exactly why the key must not be the segment | open |
| **B3** | **Do not annotate the bank for categories that cannot be measured.** Compute the observable-rule set before B0.7 and mark the dead categories unmeasured up front. C1/C2 need `instance_appearance` (`cache_missing`), C3 needs `material_classifier_windows` (§14 G1, unimplemented), C5 is L4-only and Phase 0 runs L1 (§16.3). The run spends its budget and then reports *"the calibration bank measured nothing for C1, C2, C3, C5"* anyway. | **to be measured, not assumed** — it is whatever share of the 111 oops / 938 cc candidates belongs to dead categories | **none.** It reaches the same `unknown` verdict without the calls | open |
| **B4** | **Batch the bank's confirmation looks.** The bank is the ideal target: ~8 × 14 independent questions at a fixed look index, one seed, all image rows. `ProModel.looks_many` does exactly this and is covered by `test_agentic_pro_batched_inference.py`; no production caller exists (`n_batched: 0` in all five cells, with `batch_supported: true`). | 4–6× on whatever survives B1–B3 | a batched look shares one RNG stream and will not reproduce a sequential look token for token. `model.batch_size` is already in `PROFILE_FIELDS`, so a batched run hashes to a different `execution_profile` and cannot be pooled with a sequential one | open |
| **B5** | **Dataset-level floors** (operator decision, 2026-09-21). One floor distribution per dataset over ~32 originals instead of 8 per segment. | subsumed by B1+B2 for *this* campaign, because the bank is already constant per dataset | `assign_reliability` becomes a per-dataset rather than per-segment judgement — the code's own case for per-segment is that "a channel can be reliable on a kitchen scene and not on a crowded street". Keep the per-video rates so the IQR survives as the uncertainty band | deferred behind B2 |

**Ordering is not negotiable.** B1 and B2 make the floor cheap; they do not make it informative.
Every floor this run measured is `0.0`, and four of eight categories were never measured at all,
for reasons upstream of the bank — missing `instance_appearance`, unimplemented
`material_classifier_windows`, and L4 barely running. Landing B1/B2 before those are fixed caches
an empty calibration at dataset scale, which is harder to walk back than recomputing it.

---

## 18. The evaluation loop (r0.7.1) — the 2-minute target, and what it actually costs

### 18.1 What one video actually costs

Job 72160's `mllm_usage` ledger, decomposed. `l1_confirm` is 60-86 % of every cell.

| | oops cell (468 calls) | captaincook cell (800 calls) |
|---|---|---|
| bank looks (recomputed per cell) | 221 | 221 |
| the segment's original (recomputed per cell) | 106 | 128 |
| `l1_scan` (`raised_mllm: 0` in 7/7 videos) | 55 | 285 |
| **productive: the generation itself** | **86** | **166** |

**79-82 % of every cell was repeat or zero-yield work.** The irreducible workload per generated
video is 86 calls (oops) and 166 (captaincook).

### 18.2 The batch curve is measured — but on a backend the runner does not use

> **Correction, 2026-09-23.** The curve below is **vLLM**. The runner loads the model through
> **transformers** and calls `generate_batch`, which has no paged KV cache. On a live campaign
> (16 x A100-80GB across two 8-GPU nodes) batch 32 and batch 8 both **ran out of CUDA memory**:
> the bf16 weights sit at 53-63 GB, leaving ~20-27 GB, and image grids at
> `frames_per_grid: 8, crop_px: 224` exhaust it. Measured ladder:
>
> | `--batch-size` | outcome on transformers |
> |---|---|
> | 32 | OOM — 80 289 / 81 920 MiB |
> | 8 | OOM — 79 619 MiB, a 3 GiB allocation failed |
> | 4 | runs (with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`) |
>
> So §18.3's per-video budget is **not** what this pipeline achieves today; it is what it would
> achieve on vLLM. The numbers below stay because they are the case for moving the evaluator onto
> vLLM — that is where the batching win actually lives — not because they describe the current
> runner. Treat every "47-91 s/video" figure in §18.3 as conditional on that move.


`bench_vllm.py`, job 72127, one A100-80GB, vLLM 0.25.1, Qwen3.8-27B, **the real `l1_confirm`
prompt and real evidence grids from `pro_matrix_full`, one image per call** — these are image
calls, not a text-only proxy:

| batch | s/call | calls/s | speedup |
|---|---|---|---|
| 1 | 9.342 | 0.11 | 1x |
| 4 | 2.573 | 0.39 | 3.6x |
| 8 | 1.672 | 0.60 | 5.6x |
| 16 | 0.984 | 1.02 | 9.5x |
| **32** | **0.550** | **1.82** | **17.0x** |

And the benchmark is conservative: it pinned output at 256 tokens, while real confirmation
answers measured over 837 looks are **median 136 tokens, p90 181**.

### 18.3 The budget

| layer | calls: oops / cc | natural batch | @0.55 s/call |
|---|---|---|---|
| L1 confirm, look 1 | 29 / 64 | 29 / 32 | 16 s / 35 s |
| L1 confirm, look 2 | 29 / 64 | 29 / 32 | 16 s / 35 s |
| L2 windows | 14 / 21 | 14 / 21 | 8 s / 12 s |
| L3 events | 7 / 9 | 7 / 9 | 4 s / 5 s |
| L4 rubrics | 2 / 0 | 2 | 1 s / — |
| L5 explanations | 5 / 8 | 5 / 8 | 3 s / 4 s |
| **total** | **86 / 166** | **6 batches** | **47 s / 91 s** |

Both inside 120 s **at the candidate counts the run actually produced** — no reduction in what is
examined. The batch shapes fall out of the pipeline: `looks_many` batches across candidates at a
fixed look index, which is 29-64, exactly the measured knee.

### 18.4 What the budget does NOT buy

* **The model must be served, not loaded per video.** vLLM load is 279.6 s — 2.3x the entire
  budget. One long-lived process over many segments, never one per cell.
* **Grid rendering becomes the bottleneck.** At 47-91 s of GPU the remaining budget is 73 s (oops)
  / 29 s (captaincook) for decode, crop and compose of 40-90 JPEGs. CaptainCook is tight on CPU,
  not GPU. This is the one number in §18 that has not been measured.
* **`plausibility_rate` stays at coverage 0.0.** L4 considered 0-2 rubrics; that is a pre-check
  problem, not a budget one.
* **CaptainCook's bounds stay wide.** 1 549 candidates into 64 slots is L1 precision. At this
  budget the `suspected` drop (64/64 agreement with the looks on job 72160) and the caption-channel
  filter (29 of 56 keyable C1/`appear` candidates droppable) stop being optimisations and become
  prerequisites. Neither is implemented; both are code-only and buy no MLLM time directly — they
  buy cap slots.

### 18.5 Running it

```
python -m evaluation.run_agentic_pro \
  --original-cache  $V/VideoWorldOODCache/$ds \
  --generated-cache $V/ClosedVideoWorldOODCache_fs3/$setting/$model/$ds \
  --cache-overlay   $V/VideoWorldOODContextCache/$ds \
  --bank-caches     $bank \
  --batch-size 32 --no-l1-scan \
  --cache-root $OUT/$ds --output $OUT/$cell.summary.json
```

`--batch-size 32` and `--no-l1-scan` both move the `execution_profile` hash, so a fast cell and a
job-72160 cell land on different paths and cannot be tabulated together. That is the intended
behaviour: they are different measurements, and r0.7's whole claim is that the difference is
declared rather than hidden. To reproduce the old numbers exactly, pass `--batch-size 1` and omit
`--no-l1-scan`.


### 18.6 What it actually cost (measured, 2026-09-23)

§18.1–18.5 are a projection built from a call census and a vLLM benchmark. This is the campaign.

**Setup.** 16 x A100-80GB (two 8-GPU nodes), Qwen3.8-27B through **transformers**,
`--batch-size 4`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, one worker per GPU pulling
from a shared `mkdir`-claimed queue.

| | projected (§18.3) | **measured** |
|---|---|---|
| per video, oops | 47 s | **~400 GPU-s** |
| per video, captaincook | 91 s | **~800 GPU-s** |
| blended over 983 segments | — | **413 GPU-s** |
| failures in 7 h | — | **0** |

**The gap is the backend, not the hardware** (§18.2). CaptainCook costs ~2x oops per video, which
is consistent with its longer clips and the candidate floods measured there (1 549 on an 11 s
clip); a projection that blends the two datasets understates any campaign weighted toward it.

**What the 983 reports contain.**

| score | result |
|---|---|
| `semantic_fidelity` | **265 distinct headlines, 0 → 0.857** — real signal |
| `plausibility_rate` coverage | 178 distinct, 0 → 0.40 |
| `exposure` | 821 distinct, up to 0.854 |
| `anomaly_quality` | **0.0 on all 983, coverage 0.0, `applicable: false`** |

So the semantic family works at scale and the anomaly family produced nothing — for the two
reasons in §16.2e (2) and (3), not because of any defect in §8's algebra.

**Prerequisites §18.5 does not state, and must.** A run that wants the anomaly family needs:

1. `--video-root` **and** `--generated-videos`, or L1 confirmation never runs;
2. the generated mp4s actually present — caches alone are not enough;
3. **no** `--no-l1-scan`;
4. `--config configs/evaluation/evaluation_pragya.yaml` (or `--model-dir`), or the run dies in
   ~2 s at checkpoint resolution.

**Planning figure.** Until the evaluator moves to vLLM, budget **~400 GPU-s per oops video and
~800 per captaincook video**, i.e. ~6.4 GPU-hours per 580-segment combo of oops and ~15 per 580 of
captaincook. One 580-segment combo of mixed oops+captaincook is ~70 GPU-hours.

**Overview figure.** To regenerate the vector architecture diagram (`output/pdf/agentic_pro_overview.{pdf,svg,png}`), run:

```bash
python scripts/plot_agentic_pro_overview.py --out-dir output/pdf --dpi 300
```
