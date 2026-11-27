# MLLM_FT_PHYSICS — Fine-tuning Vision-Language Models to detect, localise and explain physical inconsistencies in generated video

Status: **design r0.5 (2026-09-19), implemented across 3 model families (`training/physics/`, `scripts/physion/`, `configs/training/`).** Self-contained; review
history in §A–§D. r0.4 → r0.5: re-centred on the objective below after review 4. Provenance and
seam prediction are moved to an **optional extension** (§E); the first experiment is base model
→ anomaly-focused SFT; explanations become a structured, evaluated output; a physics-sensitive
challenge set is added.

Companion documents: `setup/AGENTIC_EVALUATION.md` (r4.1), `setup/AGENTIC_EVALUATION_PRO.md`
(r0.7.1; C1–C8 taxonomy in `configs/evaluation/agentic_pro_taxonomy.yaml`).

Supported model families (`configs/training/`):
- **Qwen3-VL-8B** (`qwen3vl_8b`, `configs/training/physics_{sft,grpo}_qwen3vl8b*.yaml`)
- **Qwen3.8-27B** (`qwen38_27b`, `configs/training/physics_{sft,grpo}_qwen38_27b*.yaml`; `model_type qwen3_5`, 64 decoder layers, hidden 5120, GQA 24/4; ViT patch 16, spatial merge 2, temporal patch 2)
- **Muse-Glimmer-30B** (`Muse-Glimmer-30B`, `configs/training/physics_{sft,grpo}_muse30b*.yaml`)

### Implemented codebase map (`FT-1` – `FT-7`)

| Area | Modules / configs | Role |
|---|---|---|
| Contracts, prompts & rewards | `training/physics/{contracts,prompts,rows,matching,rewards}.py`, `configs/training/physics_contract.yaml` | Schema validation, prompt rendering, JSONL row loading, Hungarian event matching, and multi-term verification/explanation rewards |
| Supervised fine-tuning & export | `training/physics/{sft,sft_qwen3vl,export_qwen3vl}.py`, `configs/training/physics_sft*.yaml` | Multi-node DDP SFT (full or LoRA + projector) with PyAV frame decoding, resumable sampler, assistant-only loss masking, and `merged_model` export |
| On-policy RL (GRPO) | `training/physics/{grpo,grpo_qwen3vl}.py`, `configs/training/physics_grpo*.yaml` | Group-relative policy optimisation with manual LoRA gradient all-reduce and k3 KL regularisation |
| Distributed inference & wrapper | `training/physics/infer_qwen3vl.py`, `models/vlms/qwen38_physics.py` | Sharded checkpoint/base inference and strict event-F1 / challenge evaluation (`results/physion_ft_evals/`) |
| Physion data & schemas | `scripts/physion/*.py`, `scripts/physion/schemas/*.json` (incl. `caption.json`) | Corpus splits, captioning + anomaly SFT dataset builders, JSON schemas, and comparison reports |

---

## 0. Objective and claims

> **Objective.** Develop an MLLM that detects, localises and explains *visually supported*
> physical inconsistencies in generated videos, distinguishes them from plausible or ambiguous
> events, and generalises across scenes and video generators.

The input is assumed to come from a video generator. Its synthetic provenance is therefore
given, and identifying the generator or the seam is a different task (§E).

| # | capability | output | evidence that would support the claim |
|---|---|---|---|
| 1 | **detect and localise** generation-induced physical anomalies | `anomalies[]` with witness, span, entity | strict event F1 on untouched scenes × untouched generator (§6.1) |
| 2 | **categorise** the failure | `category`, `mechanism` | category F1 given a match (§6.1) |
| 3 | **explain** the inconsistency from visible evidence | structured `explanation` (§1.1) | explanation grounding score, blinded rubric (§6.2) |
| 4 | **distinguish** anomalies from plausible or ambiguous events | `anomalies: []`, `alternatives`, `confidence` | challenge set: matched pairs, hard plausible negatives, context probes (§6.3) |
| 5 | **generalise** | — | untouched generator, unseen scenes, held-out mechanism × object cells (§2.5, §6.3) |

Claims 1–2 are supported by event F1 alone. Claims 3–4 are the ones that separate "recognises
annotated failure signatures" from "responds to the physical evidence"; they need §6.2 and §6.3
and are reported as **co-primary** endpoints. Better event F1 without gains on §6.2–§6.3 supports
only the narrower claim, and the write-up must say which claim the numbers support.

**First experiment (§10).** Zero-shot base model (same prompt) → **anomaly-focused SFT**. Three
endpoints on untouched `test-both`: strict event F1, explanation grounding score, challenge-set
accuracy. Nothing else is trained until this is read.

---

## 1. Contracts

### 1.1 Event record and default inference schema

```json
{
  "anomalies": [
    {"t": 1.5, "span": [1.4, 1.7], "category": "C6", "mechanism": "sudden_start",
     "entity": {"class": "item", "instance": "purple item on the left"},
     "explanation": {
       "observed":  "the purple item flips twice between 1.4 s and 1.7 s while fully visible",
       "expected":  "a resting object keeps its orientation unless something visible touches or pushes it",
       "violation": "it rotates with no contact, no hand nearby and no surface motion",
       "alternatives": [{"cause": "offscreen_interaction", "plausible": false,
                         "why": "the item is centred and nothing enters the frame"}],
       "confidence": 0.8
     },
     "severity": 3}
  ],
  "severity": 3,
  "dominant_category": "C6",
  "rationale": "…≤ 80 words…"
}
```

`explanation` replaces r0.4's free-text `evidence`. Its four parts follow the annotation rubric
(§2.3): **observed** (what visibly happened, with entity and time; every claim must be checkable
in the frames), **expected** (the relationship that should hold under the visible conditions),
**violation** (how the observation conflicts with it), **alternatives** (each from the closed
list `occlusion | edit_or_cut | camera_motion | offscreen_interaction | reflection_or_shadow |
low_visibility | none`, with `plausible` and a one-line `why`), and **confidence** ∈ [0, 1].
"No force acted on the cup" is not an admissible `observed` claim; "the cup changes position
while continuously visible and nothing visible touches it" is.

Parser rules (violation = *invalid output*, §5.2): `0 ≤ t ≤ duration`; `s ≤ t ≤ e` when `span`
present; `category ∈ C1..C8`, `mechanism` from the closed list (C8 free text ≤ 12 words);
`entity.class` required; `explanation` with all five keys, `alternatives` non-empty
(`none` allowed), each `cause` from the closed list; event `severity ∈ 1..5`; clip `severity =
max`, `0` iff empty; `dominant_category` = category of the max-severity event; duplicate rule
§1.4; windowed clips report window-clock times.

Provenance and seam fields exist only in the extension schema `full_audit_ext` (§E).

### 1.2 Task schemas and supervision (one JSON-schema file each)

Each row has `schema_id`, `supervised_fields`; the target contains only those fields. The last
column is the complete mapping from supervised fields to reward terms (§5.2).

| `schema_id` | phrasing | target | reward terms |
|---|---|---|---|
| `full_audit` | "Audit this video for physically implausible events and explain each." | all of §1.1 | `loc`, `span`, `prec`, `cat`, `sev`, `count`, `expl_struct` |
| `anomaly_list` | "List every physically implausible event." | `anomalies` (without `explanation`), `severity`, `dominant_category` | `loc`, `span`, `prec`, `cat`, `sev`, `count` |
| `salient_one` | "Describe, localise and explain **one** physically implausible event." | one event with `explanation` | `loc`, `span`, `cat`, `sev`, `expl_struct`; scored against **all** compatible gold events, best match |
| `region_one` | "…one event **between {a} s and {b} s** / **involving the {entity}**" | the designated event | same, against that event |
| `verify_window` | "Is there a physically implausible event between {a} s and {b} s? If so, describe and explain it." | `{"present": true, event}` or `{"present": false, "why_plausible"}` | `verify` (+ `loc`, `cat`, `expl_struct` when present) |
| `verdict` | "Is this video physically plausible? Severity 0–5 and dominant category." | `severity`, `dominant_category` | `sev`, `cat` |
| `contrast` | two clips (A, B): "One of these is physically plausible and one is not. Which is implausible, where, and why?" | `{"implausible": "A"|"B"|"both"|"neither", event}` | `contrast` (+ `loc`, `cat`, `expl_struct`) |
| `context_probe` | a window with or without its causal context: "Is the motion of the {entity} at {t} s physically explained by what is visible?" | `{"explained": true|false|"uncertain", "cause": …, "alternatives": …}` | `probe` |
| `pairwise` | "Which clip is more physically plausible and why?" | `{"prefer": "A"|"B"|"tie", "reason"}` | `rank` |

Rows by source:

| source | tier | schemas |
|---|---|---|
| Physion A/B (timed, partial) | `A` | `salient_one`, `region_one`, `verify_window` (positive windows only); `explanation` target only where the normaliser can fill `observed` **verbatim from the annotation** (§2.2), otherwise `explanation` omitted |
| Physion C | `C` | `verdict` |
| Physion N (unaudited clean) | `N` | `anomaly_list` (empty) at weight 0.5 |
| Physion clean × glitched siblings | `K` | `contrast` (2,293 same-scene pairs: 606 scenes hold a clean and a glitched rendering, §2.1), `pairwise` |
| audited-train (exhaustive, rubric explanations) | `X` | `full_audit`, `anomaly_list`, `salient_one`, `region_one`, `verify_window` (positive / **negative** / **ambiguous**), `context_probe` |
| human_verified_clean (real and generated) | `X0` | `full_audit` (empty), `anomaly_list`, `verify_window` (negative), `context_probe` (explained) |
| real plausible-behaviour clips (§2.4) | `R+` | `verify_window` (negative, on audited windows), `context_probe`, `contrast` (against injected edits, flagged) |
| provenance / seam rows | — | **extension only** (§E), 0 % in the anomaly-focused mixture |

### 1.3 Label-source flags

`time_source: parsed | human_event`; `category_source: video_level_inherited | precedence |
human_event`; `mechanism_source: inferred | human_event`; `entity_source: normaliser |
adjudicated`; `explanation_source: annotation_verbatim | rubric_human | none`;
`negative_source: human_verified | weak | none`.

### 1.4 Duplicate rule and entity identity

Duplicates: same `mechanism`, same **instance** (adjudicated `entity_id` on audited rows; equal
`entity.class` and equal-or-entailing `entity.instance` elsewhere), and overlapping spans or
witnesses within 0.5 s. Two people or two cups are different instances.
`scoring.common.canonical_label` (person words → `person`, instance suffixes stripped) is used
**only** for class-level compatibility, never for identity.

---

## 2. Data

### 2.1 Physion-Eval as inspected (2026-09-19; §A)

9,569 records; 8,745 positive / 824 negative; C1–C8 + "No Issue" at video level; severity 0–5;
Sora 2 2,206 · Wan 2.2 1,912 · Kling 2.5 1,865 · Veo 3.1 Fast 1,827 · Hailuo 2.3 1,759; 2,714
scenes, 2,146 multi-generator; 2,346 ego / 7,223 exo. Annotations **partial** (77 % of positives
list one item; per-scene detail 1.87 vs 0.71 items). Times rounded (≤ 0.27 s past clip end);
instants 3,855, ranges ≈ 2,100, whole-clip words 2,484, duration mentions 24, on-screen numbers
present. **Clip length is a per-generator constant** (Kling / Wan 4.83 s, Hailuo 5.67 s, Veo
7.79 s, Sora 7.83 s; one 1.25 s outlier excluded). **Matched pairs:** 606 scenes have both a
clean and a glitched rendering → 2,293 clean × glitched same-scene pairs; 740 of the 824 clean
clips have a glitched sibling (130 of the 606 scenes are egocentric). C5 (causal) rows: 569,
295 with timestamps. 30 inconsistent rows dropped.

### 2.2 Label compilation (`scripts/physion/compile_labels.py`)

As r0.4 (time forms, on-screen exclusion, rounding clamp, item splitting, Qwen3.8 text-only
normalisation with the time-multiset invariant, inherited category unless a PRO precedence rule
fires, `n_items` never a count). New: the normaliser fills **only `observed`** of the
explanation, and only by restating the annotation's own observation clause (verbatim entity and
time; a post-check requires every noun in `observed` to occur in the annotation). `expected`,
`violation` and `alternatives` are **never** produced by the normaliser from a partial
annotation — an LLM cannot supply the physical relationship the annotator did not state. Rows
where `observed` cannot be filled this way get `explanation_source: none`.

### 2.3 Audited sets with the explanation rubric

| set | size | drawn from | used for |
|---|---|---|---|
| **audited-train** | 150: 110 positives, 20 Physion N, 10 real, 10 hard-plausible (§2.4) | `train` scenes, seen generators | closed-list targets, rubric explanations, negative / ambiguous windows, context probes |
| **annotation-dev** | 150 (same mix) | `dev` scenes, seen generators, never Hailuo | parser, τ, `f_s`, output budget, reward weights, **selection**, LLM-judge agreement |
| **audited-test** | 240: **120 `test-both`** (Hailuo, test scenes, ≥ 100 scenes), 80 `test-scene`, 40 clean / real / hard-plausible | `test` scenes | final evaluation, read once |
| **challenge set** (§2.6) | ≈ 400 | test scenes and real footage | §6.3 only |

Protocol (two annotators, blinded to model, generator and existing label; full frame rate with
scrubbing; third-pass adjudication): every perceptible anomaly with witness, span or "instant",
category, mechanism, entity with instance description, event severity 1–5, **and the four-part
explanation** — *observed* (checkable in frames), *expected*, *violation*, *alternatives* with a
plausibility judgement each. Then review of the existing Physion annotation (*confirmed /
imprecise time / wrong category / missed*). Adjudication assigns `entity_id`s with alias lists,
`human_verified_clean`, **ambiguous windows** (annotators disagree on presence), and for
plausible clips **cause–effect pairs** (`cause_t`, `effect_t`, entities) used by the context
probes. Cost: ≈ 540 clips × 2 × ≈ 8 min (rubric included) ≈ 145 annotator-hours plus
adjudication; the challenge set adds ≈ 40 h.

### 2.4 Negatives and real footage: teaching plausible behaviour, not provenance

| class | established by | supports |
|---|---|---|
| `human_verified` | audited annotation; the six benign axis-M controls | empty-list targets, `count`, FP/min, negative windows, context probes |
| `weak` | Physion N unaudited; real clips with no axis-M `confirmed` violation | sampling; weak-negative target at weight 0.5 (a stated exception) |
| `none` | everything else | nothing about anomalies |

Real footage is used for **what plausible physics looks like**, not for its origin:

- **Hard plausible negatives** (audited): real clips with occlusion, reflections, strong camera
  motion, cuts, and unusual-but-valid motion. Sources: OOPS originals (unintentional actions —
  falls, slips, collisions that *are* physically caused), CaptainCook4D originals, benchmark
  originals selected by tool caches (high `optical_flow_estimator.global_flow` for camera motion,
  track gaps for occlusion) and then **human-verified**.
- **Cause–effect windows** for `context_probe`: an annotated (cause, effect) pair in a plausible
  clip yields two windows — with the cause visible (`explained: true`) and cropped to exclude it
  (`explained: "uncertain"`, `alternatives: offscreen_interaction plausible`). The correct answer
  changes with the evidence; that is the point.
- **Injected-edit contrasts** (small, flagged): a benchmark original and the same clip with a
  cut, freeze, reversal or speed ramp inserted (extending `scripts/build_artefact_video_floors.py`).
  These are `edit_or_cut` anomalies, not generator glitches; they train and test the
  *edit-vs-motion* distinction and are reported separately, never pooled with Physion numbers.
- `verify_window` negatives: 1.5 s windows of verified-clean clips ≥ 1.0 s from any event.

Composites and provenance rows are not part of the anomaly-focused corpus (§E).

### 2.5 Splits

Scene × generator matrix as before: seen Physion generators Sora 2, Kling 2.5, Veo 3.1 Fast,
Wan 2.2; **untouched** Hailuo 2.3. Scenes 70 / 10 / 20. Cells: `train`, `dev` (selection),
`test-scene`, **`test-both`** (primary), `test-gen` (secondary, once). "Untouched" = no
selection, calibration, parser example, curriculum or tuning; each `test-*` cell is evaluated
once per reported checkpoint and the count is logged. Leave-one-generator-out (Kling) gives the
"unseen during gradient training" number. Curriculum from 2-fold out-of-fold error on `train`.

**Held-out mechanism × object cells** (claim 5): after normalisation, 10 `(mechanism,
entity.class)` cells with ≥ 8 clips in test scenes (e.g. `hover × cup`, `vanish × knife`) are
removed from `train` and `dev` entirely and reported as `test-combo` — familiar mechanisms on
objects never seen with them.

### 2.6 Challenge set (physics-sensitive; evaluation only)

| block | n (target) | source | what it tests |
|---|---|---|---|
| **matched pairs** | 150 pairs | Physion clean × glitched siblings of the same scene (2,293 available; test scenes; both generators seen or both untouched) | same intended content, similar appearance: does the model pick the implausible one *and* place the event |
| **hard plausible negatives** | 100 | §2.4 real clips, human-verified | FP rate under occlusion, reflection, camera motion, cuts, unusual valid motion |
| **unseen combinations** | 80 | `test-combo` cells | mechanism generalises across objects |
| **context probes** | 70 pairs | cause–effect windows with / without cause | the answer shifts with evidence |
| **edit vs motion** | 40 pairs | injected-edit contrasts | discontinuity from an edit is named as such, not as C6 |

Every clip is annotated under §2.3; matched pairs use the audited explanation of the glitched
side. Blocks are reported separately; none is pooled into event F1.

### 2.7 Sampling and cropping

`f_s = min(8, ⌊64 / duration⌋)` fps (8 fps on Physion clips), random phase per epoch, phase 0 at
evaluation. Input tokens: `(H/32)(W/32)` per **frame pair** (processor: patch 16, merge 2,
temporal 2) → 112 per pair at 448×256, 3,360 for 60 frames; measured on 50 clips and 20
two-clip prompts at step 0. Crop contract `crop_labels()` as r0.4: `L ~ U(2.5, 4.5) s` shared
across generators; 50/50 event-centred / label-independent starts with a logged position
histogram; clipped events lose severity; clip-level labels omitted on any cropped partial row;
exhaustive rows recomputed; evaluation on full clips with a secondary seeded-crop evaluation.
Context probes are the one deliberate exception: their crops are defined by the cause–effect
annotation, not by the crop policy.

---

## 3. Model, prompt and budgets

ViT frozen; patch merger trained in SFT, then frozen and baked into the base checkpoint before
any RL (vLLM LoRA on multimodal connectors is experimental); decoder LoRA r 64 / α 128 on all
projections; no auxiliary heads. Output budget measured at step 0 (99th percentile of tokenised
audited targets + 25 %; placeholder 1,536 now that explanations are structured); no `<think>`
on list-producing schemas; optional `<think>` ≤ 128 tokens on single-event schemas.
Truncation rate vs gold event count tracked in every evaluation.

System prompt (versioned, hashed): role, `duration_s`, `f_s`, the C1–C8 taxonomy verbatim, the
witness / span definitions, the explanation rubric with the admissibility rule ("state only
what the frames show; name what would explain it otherwise"), the closed `alternatives` list.
Never: generator, caption, scene id, split. Serving as `qwen38_27b_physics` in
`configs/all_models/perception.yaml`; `models/vlms/qwen38_physics.py`; `model_revision` =
weight-manifest digest.

---

## 4. Stage 1 — anomaly-focused SFT

### 4.1 Targets

JSON in the row's schema (canonical key order, one decimal for seconds), optional short
`<think>` on single-event schemas only; CE on assistant tokens; no placeholders.

### 4.2 Mixture (share of tokens)

| slice | share | schemas |
|---|---|---|
| Physion A/B | 34 % | `salient_one` 16, `region_one` 10, `verify_window` (positive) 8 |
| Physion C | 6 % (ablated) | `verdict` |
| Physion N (×3) | 6 % | `anomaly_list` (empty, weight 0.5) |
| Physion clean × glitched siblings | 12 % | `contrast` 8, `pairwise` 4 |
| audited-train (×6) | 16 % | `full_audit` 7, `anomaly_list` 2, `verify_window` (pos / neg / ambiguous) 3, `salient_one` 2, `context_probe` 2 |
| human_verified_clean (real and generated) | 8 % | `full_audit` (empty), `anomaly_list`, `verify_window` (neg) |
| real plausible-behaviour | 10 % | `context_probe` 6, `verify_window` (neg) 2, `contrast` vs injected edits 2 (flagged) |
| injected-edit positives | 2 % | `salient_one` with `alternatives: edit_or_cut plausible` |
| provenance / seam | **0 %** | §E only |
| dev-scene rows | 0 % | development augmentation for §E only |

Explanations are supervised where `explanation_source ∈ {annotation_verbatim (observed only),
rubric_human}`; a partial row never gets `expected` / `violation` / `alternatives` targets.

### 4.3 Recipe

2 epochs, lr 1e-4 cosine, 3 % warm-up, 64 sequences per optimiser step, bf16, gradient
checkpointing, FlashAttention-2, `<think>` weighted 0.5 where present; epoch-2 re-weighting
from 2-fold out-of-fold error on `train`; selection on annotation-dev by §6.4.

### 4.4 Experiments

| # | arms | endpoint(s) | question |
|---|---|---|---|
| **E1 (first)** | zero-shot base (same prompt, same parser) vs anomaly-focused SFT | strict event F1; explanation grounding; challenge set | does fine-tuning on these failure scenarios improve grounded detection and explanation beyond the base MLLM |
| E2 | SFT − explanations (free-text `rationale` only) vs SFT | same | does structured explanation supervision change detection, or only explanations |
| E3 | SFT − contrast / probes vs SFT | challenge set | do the discrimination tasks buy discrimination |
| E4 (extension) | anomaly-focused vs joint with provenance / seam, conventions A and B | same | §E |

All arms selected by §6.4, evaluated once on `test-both`, paired scene bootstrap.

---

## 5. Stage 2 — RL (conditional on a documented SFT failure)

### 5.1 Groups

Per-video groups only, G = 8, temperature 1.0, top-p 0.95, per-schema `max_new_tokens`;
group-relative advantage (TRL GRPO), dynamic sampling. Per-scene normalisation: follow-up (§9).

### 5.2 Reward

```
every R_k ∈ [−1, 1];  P_len = min(0.25, 1e-3 · max(0, think_tokens − 128))
valid:   R = Σ_{k∈V} w_k R_k / Σ_{k∈V} w_k − P_len   ∈ [−1.25, 1]
invalid: R = −2
```

Weights: `loc 1.5 · span 0.75 · prec 1.0 · cat 0.5 · sev 0.5 · count 1.0 · verify 1.0 ·
contrast 1.0 · probe 1.0 · rank 1.0 · expl_struct 0.5`. `resc(x) = 2x − 1`.

| term | rows | definition |
|---|---|---|
| `loc` | events supervised | `resc(mean_gold W)` (§5.3); `salient_one`: `resc(max_gold W)`; `region_one`: the designated event |
| `span` | ranged gold present | `resc(mean IoU over span-span matched pairs)` |
| `prec` | exhaustive only | `−(unmatched predictions / max(1, predictions))`, matched = assigned with `W ≥ W_τ` |
| `cat` | matched events; `verdict` | `resc(1 exact, 0.5 adjacent, 0)` |
| `sev` | severity supervised | `resc(1 − |Δ| / 5)`; clean: `resc(1[0])` |
| `count` | exhaustive, verified-clean, N (×0.5) | `max(−1, −0.2·max(0, n_pred − n_gold − 1))`; clean `max(−1, −0.5·n_pred)` |
| `verify` | `verify_window` | +1 / −1; ambiguous windows 0 |
| `contrast` | `contrast` | +1 correct clip (or `both` / `neither` when gold), −1 wrong; the event terms apply to the named event |
| `probe` | `context_probe` | +1 if `explained` matches gold (`true` with cause visible; `"uncertain"` with cause cropped and `offscreen_interaction` marked plausible); −1 if it asserts a violation on a plausible window or asserts `true` without the cause; 0 otherwise |
| `rank` | `pairwise` | +1 / −1, `tie` 0, normalised per scene |
| `expl_struct` | explanation supervised | **verifiable structure only**: `resc` of the fraction of checks passed — `observed` names the matched entity and a time inside the matched span ± τ; `violation` mentions the predicted mechanism's defining quantity (a lookup table per mechanism: contact, support, orientation, count, …); `alternatives` non-empty and, on probe-style rows, marks the gold alternative; no claim in `observed` about causes ("no force", "nothing pushed") — regex list. Physical correctness of the explanation is **not** a reward (a learned judge would be gamed); it is evaluated in §6.2 |

Monitoring: total reward of valid constant policies logged each step.

### 5.3 Temporal matching (one module for reward and metrics)

As r0.4: witness score `W = exp(−d²/2τ²)` with `d` = distance from `t_p` to the gold instant or
range, 0 beyond `2τ`; a predicted span earns no witness credit by containment. Boundary score =
IoU when both sides have spans, 0 below 0.1, no credit against an instant gold. Compatibility:
category exact or precedence-adjacent **and** entity compatible (adjudicated `entity_id` on
audited rows = *grounded*; `canonical_label(class)` equal elsewhere = *class-level*, flagged;
null `instance` with ≥ 2 gold instances → cost + 0.5). Hungarian on `1 − W` over pairs with
`W > 0`. True positive: assigned, `d ≤ τ`, exact category for *strict*; adjacency-tolerant and
category-agnostic reported separately; `recall@τ` uses the TP rule.

### 5.4 Adversarial reward suite (`evaluation/tests/test_physics_rewards.py`)

Cases 1–16 of r0.4 (kept: invalid −2 below the −1.25 valid floor; one-to-one; dense vs sparse;
extra correct events unpenalised on partial rows; constant policies; empty-set cases; `count`
cap; span/witness separation; `2τ + ε`; distinct instances; best-match on `salient_one`;
verification negatives / ambiguous; cropped partial rows; null instance), plus:

17. `expl_struct`: an `observed` claim of "no force acted" → check failed; the same event with
    "rotates while nothing visible touches it" → passed;
18. `context_probe`: asserting a C6 violation on the cause-cropped plausible window → −1;
    `"uncertain"` with `offscreen_interaction` plausible → +1; `true` without the cause → −1;
19. `contrast`: naming the clean sibling → −1; naming the glitched sibling but placing the event
    outside `2τ` → `contrast` +1 with `loc` = −1 (the terms are separate);
20. injected-edit positive explained as `sudden_start` with `alternatives: none` → `expl_struct`
    fails the alternative check; with `edit_or_cut plausible` → passes.

### 5.5 Controls (measured, not gates)

Random phase; codec / resolution interventions; static-frame baseline; shuffled-video control on
the `loc` component; text-only prompt; crop ablation; truncation vs event count; **explanation
without video**: the explanation score a text-only model reaches from the event fields alone
(the floor that §6.2 must beat).

### 5.6 Stage 2b (optional, separate report) — tool-corroborated rewards

Reward a predicted C1 / C2 / C6 / C7 event on unlabelled repo generations only when an axis-M
event at that time is `confirmed` by `evaluation/scoring/artefact_corroboration.py`. Reported
separately; never pooled.

### 5.7 Recipe and parity

600 steps, lr 1e-6, KL β 0.02 to SFT (0 on tier C), clip 0.2 / 0.28, 32 groups per step, vLLM
rollouts on 2 GPUs, decoder LoRA refreshed every 10 steps; trainer / rollout log-prob parity ≤
1e-2 nats/token on 64 fixed prompts after every refresh; behaviour-policy log-probs are the
rollout engine's; the export reproduces the parity set and carries the SFT merger.

---

## 6. Evaluation

### 6.1 Detection and localisation (claims 1–2)

| metric | on |
|---|---|
| **strict event F1** (endpoint) | audited-test; grounded and class-level columns |
| adjacency-tolerant F1; category-agnostic F1 | audited-test |
| boundary IoU; boundary hit@0.5 s | ranged events |
| recall@τ | all tier A/B test rows (no precision on partial rows) |
| FP per minute → `fp_score = max(0, 1 − FP/min / 2)` | `human_verified` clean |
| category macro-F1 + confusion | agnostic-matched events |
| severity Spearman (event, clip) | audited-test positives |
| truncation rate; recall vs gold event count | audited-test |

### 6.2 Explanation grounding (claim 3; co-primary)

Structured rubric on **audited-test matched events**, blinded, four dimensions scored
0 / 1 / 2 with written criteria:

| dimension | 2 | 1 | 0 |
|---|---|---|---|
| **observed** | every claim verifiable in the frames, entity and time correct | minor imprecision | contains an unverifiable or false claim (including cause claims) |
| **expected** | states the relationship that should hold under the visible conditions | vague but not wrong | wrong or absent physics |
| **violation** | the conflict follows from observed + expected | partially | does not follow |
| **alternatives** | the relevant alternatives are named with the right plausibility | some | ignores an obvious one or invents one |

Grounding score = mean over dimensions, reported per category and against three floors:
zero-shot base; the text-only floor (§5.5); "annotation copy" (the Physion rationale rewritten,
which a normaliser-trained model could reproduce). **Independent of category correctness**: a
correct explanation under the wrong label scores on its merits, and the cross-tab is reported.
An LLM judge with the same rubric is calibrated on annotation-dev (Cohen's κ vs the raters ≥
0.6 required) and used only for dev-time tracking, never for test numbers.

### 6.3 Discrimination and generalisation (claims 4–5; challenge set)

| block | metric |
|---|---|
| matched pairs | pair accuracy (implausible side) **and** event placement within τ; both required for a "solved" pair |
| hard plausible negatives | FP rate; distribution of the false alarms' categories |
| unseen combinations (`test-combo`) | recall@τ and strict F1 vs the same mechanisms on seen objects |
| context probes | **shift rate**: fraction of pairs answered `true` with the cause and `"uncertain"` without; also the *violation-assertion* rate on cause-cropped windows (the failure mode) |
| edit vs motion | fraction of injected edits labelled `edit_or_cut plausible` vs assigned a physical mechanism |

Generator-style vs physics: every block is reported per generator; a model that is right only
on seen generators, or whose false alarms cluster on one generator's style, has learned style.

### 6.4 Selection criterion (identical for every arm; annotation-dev, full clips, phase 0)

`S_dev = 0.45 · F1_strict + 0.2 · recall@τ + 0.15 · fp_score + 0.2 · probe_shift_dev`, where
`probe_shift_dev` is the context-probe shift rate on annotation-dev probes. No explanation term
(human-rated, too expensive per checkpoint; the LLM judge tracks it but does not select).

### 6.5 Statistics

Primary cell: audited-test `test-both`, 120 clips from ≥ 100 scenes; subgroup claims only with
≥ 30 clips from ≥ 25 scenes; paired scene bootstrap of differences (2,000 resamples), claim iff
the 95 % CI excludes 0; minimum detectable F1 difference at n = 100 scenes estimated on
annotation-dev and recorded before the test is read. Challenge blocks: paired by pair id.

### 6.6 Baselines and ablations

Baselines: zero-shot Qwen3.8-27B (same prompt; **the E1 comparator**); axis M thresholded; an
API judge on `test-scene` only. Ablations (each selected by §6.4): E2, E3; − tier C; LoRA r ∈
{16, 64, full}; ViT frozen vs last-4; `f_s` ∈ {2, 4, 8}; crop on / off; SFT vs SFT+RL if RL ran.

---

## 7. Compute and Memory Profile

| configuration | weights | activations (≈ 5 k tok, ckpt) | fits |
|---|---|---|---|
| bf16 + LoRA r64, ViT frozen | 54 GB | ~10 GB | one 80 GB GPU; not one 40 GB |
| same, FSDP-2 over 4 GPUs | 13.5 GB/GPU | ~10 GB | four 40 GB GPUs per replica |
| QLoRA 4-bit | ~15 GB | ~10 GB | one 40 GB GPU; slower |
| vLLM rollouts bf16 TP=2 | 27 GB/GPU + KV | | two GPUs |

Throughput estimate (profile first): ≈ 1.1e15 FLOPs per 5 k-token sequence ≈ 7 GPU-s; ≈ 65 s
per 64-sequence step with two 4-GPU replicas; ≈ 55 k rows × 2 epochs ≈ 1,700 steps ≈ **31 h**
per SFT arm on one 8-GPU node. Two-clip prompts (`contrast`, `pairwise`) double the visual
tokens; their share is 16 % of tokens, already counted. Step 0 profiles 20 steps on real rows.

| stage | GPUs | wall (est.) |
|---|---|---|
| preprocessing (re-encode, frame cache, timelines) | CPU node | 6–10 h; `$SCRATCH` |
| SFT per arm | 8 | ~31 h |
| RL | 8 (6 + 2) | ~20 h / 600 steps |
| eval | 2 | ~2 h per checkpoint (+ challenge set ≈ 0.5 h) |

Software: `vewom_ft` on a compute node (torch ≥ 2.6, transformers with `qwen3_5`, `peft`, `trl`,
`flash-attn`, `bitsandbytes` for QLoRA only, `qwen-vl-utils`).

**Data staging blocker.** `videos.zip` (25.6 GB, verified) extracted only **1,598 of 9,574** mp4s
(`unzip` zip-bomb false positive on `__MACOSX/._*`; the script logged `ALL DONE`). Compute node:

```bash
UNZIP_DISABLE_ZIPBOMB_DETECTION=TRUE unzip -q -x '__MACOSX/*' videos.zip -d /path/to/Physion-Eval
```

All 9,569 metadata filenames match zip entries. `ffprobe` is absent on login nodes.

**Licence.** Research-only; the checkpoint is not redistributed with the videos or captions;
confirmation with the dataset authors is step 0.

---

## 8. Integration with the agentic evaluator

The model's `anomalies[]` is PRO Layer 1 **Proposer 2** (C1–C8, mechanism, witness, span,
entity); two samples at temperature 0.7 are the two blind looks; confirmation, precedence,
`extent` / `impact` and scoring stay in code. New: the structured `explanation` maps onto PRO's
Layer 4 causal-plausibility rubric inputs (`observed` → evidence, `alternatives` → the
"explained by camera / occlusion" branch of `artefact_corroboration.py`), so a proposal arrives
with its own candidate alternative explanations for the corroboration step to test. Axis M stays
the no-MLLM fallback. `evaluator_version` changes with the checkpoint digest.

---

## 9. Open questions and follow-ups

1. How often "No Issue" is wrong (audited N clips) → weak-negative weight.
2. Whether a gold severity gap of 1 is a preference.
3. Per-scene advantage normalisation as a follow-up RL experiment.
4. Exocentric real footage for hard plausible negatives (WISA sources unavailable; OOPS is
   mostly exocentric and covers part of the gap).
5. C8 promotion → PRO proposals queue.
6. v2 frame-level logit (changes the serving path).
7. Does RL beat balanced SFT.
8. Whether an explanation-correctness judge can ever be a reward (only after §6.2 shows the
   dev-time judge tracks humans across checkpoints, and then only with held-out judge prompts).
9. Whether class-level entity matching on partial rows is too permissive.
10. How large the injected-edit set can grow before it teaches "cut = anomaly" on real footage
    (monitor the hard-plausible-negative FP rate on clips with real cuts).

---

## 10. Plan (E1, frozen)

0. Licence confirmation; re-extract videos; timeline pass; processor token counts on 50 clips +
   20 two-clip prompts; tokenise audited targets → budgets.
1. `compile_labels.py` (+ verbatim-`observed` post-check) and `crop_labels()` with tests.
2. Splits with scene hashes, `test-combo` cells, matched-pair index (2,293 pairs), hard-plausible
   candidate list from tool caches.
3. Audited sets (540 clips, rubric explanations, entity ids, windows, cause–effect pairs) and
   the challenge set (≈ 400); freeze τ, `f_s`, budgets, gap threshold, MDD on annotation-dev;
   LLM-judge κ on annotation-dev.
4. Matcher + reward suite (cases 1–20); `eval.py` (§6.1–6.3); run the zero-shot base and the
   tool baseline; record.
5. **E1**: anomaly-focused SFT vs zero-shot base, selected by §6.4, evaluated once on
   `test-scene`, `test-both`, `test-combo` and the challenge set; human explanation rating on
   audited-test matched events for both arms.
6. E2, E3; leave-one-generator-out run.
7. RL only against a documented SFT failure. §E only after E1–E3 are read.

Files: `scripts/physion/{compile_labels,make_splits,build_contrast_index,build_probes,
build_mixture,eval}.py`, `scripts/physion/schemas/*.json`, `training/physics/{sft,rewards,
matching,grpo}.py`, `models/vlms/qwen38_physics.py`, `configs/training/physics_{sft,grpo}.yaml`;
integration tests against the shapes the producers write.

---

## E. Optional extension — provenance and seam prediction

Kept as a specified, separately reported extension because the closed/open benchmark setting
in this repo does produce real-context + generated-future clips where "where did generation
start" is a real question for footage from outside the benchmark. It is **not** needed for the
objective of §0 and is trained at 0 % in the anomaly-focused mixture.

- **Schemas**: `full_audit_ext` (= `full_audit` + `provenance ∈ {real, generated, mixed}` +
  `generated_span`), `provenance`, `seam`; reward terms `prov` (class-balanced ± 1, constant
  policy balanced to 0 on this term) and `seam` (`resc(exp(−|Δstart| / 1 s) · 1[|Δend| ≤ 1 s])`;
  controls: 1[null] / 1[whole]).
- **Data known by construction only**: `future_only` local continuations (`wan22`, `ltx25`,
  `cosmos3`) with `exact: true`, boundary = start of the first generated frame on the final
  timeline from a per-frame origin manifest written by `build_seam_corpus.py`; variants (a)
  mixed, (b) real + other real future (cut control), (c) generated alone, (d) real alone; one
  shared re-encode. API `full_video` clips (`wan2.7`, `pixverse`) have unknown frame origin:
  no target, excluded from seam evaluation; PSNR prefix test stored as a diagnostic only.
  Untouched composite generators: `cosmos3`, `pixverse`.
- **Metrics**: three-class provenance accuracy / macro-F1, AUROC on temperature-scaled
  fixed-prefix scores with ECE (10 bins, scene-bootstrap CI); seam start MAE, hit@1 s, interval
  IoU; cut-vs-seam accuracy.
- **E4**: anomaly-focused vs joint under convention A (fixed total budget; the auxiliary share
  is spent on more primary rows in the anomaly-only arm) and convention B (fixed primary
  exposure; auxiliary added at extra cost); both selected by §6.4; endpoint strict event F1 on
  `test-both`; provenance and seam numbers reported for the joint arm only.

---

## A. Review 1 (2026-09-19) — checked against the data

| # | finding | verdict | where |
|---|---|---|---|
| 1 | provenance ≠ plausibility | accepted | §0 |
| 2 | Wan hold-out contaminated (`wan22`, `wan2.7`); seen scenes; curriculum read dev | confirmed | §2.5 |
| 3 | timestamps partial, rounded, on-screen numbers | confirmed by data | §2.1–2.2 |
| 4 | contract conflicts; placeholder leakage | confirmed | §1 |
| 5 | reward loopholes | confirmed | §5 |
| 6 | per-scene groups; ranking separate; RL a hypothesis | accepted | §5.1 |
| 7 | gates reject learning; 0.1 s events exist | confirmed by data | §2.7, §5.5 |
| 8 | selective reporting; AUROC; human check; τ on test | confirmed | §6 |
| 9 | merger/rollout desync; SFT arithmetic | confirmed | §3, §7 |
| + | clip length = generator constant | new leak | §2.7 |

## B. Review 2 (2026-09-19)

| # | finding | verdict | where |
|---|---|---|---|
| 1 | audited-dev fed SFT and selection | confirmed | §2.3 |
| 2 | `dev-gen` used the held-out generator | confirmed | §2.5 |
| 3 | crop under-specified; length leak | confirmed | §2.7 |
| 4 | invalid not below valid; count uncapped | confirmed | §5.2 |
| 5 | instants/intervals mixed; no entity gate | confirmed | §5.3 |
| 6 | tool silence ≠ verified clean | confirmed | §2.4 |
| 7 | partial lists teach closure | confirmed | §1.2 |
| 8 | dense refinement gap | confirmed | §2.7 |
| 9 | seam from mode alone; `full_video` ≠ mixed | confirmed in code | §E |
| 10 | cell size; calibration; budgets; paired bootstrap | confirmed | §2.3, §6.5, §E |

## C. Review 3 (2026-09-19)

| # | finding | checked how | verdict | where |
|---|---|---|---|---|
| 1 | budget-matching contradictory; selection used seam | design | confirmed | §E (E4), §6.4 |
| 2 | random single-event target; positive-only verification | design | confirmed | §1.2 |
| 3 | containment credit; TP undefined | design | confirmed | §1.1, §5.3 |
| 4 | `canonical_label` is class-level | `evaluation/scoring/common.py` read | confirmed | §1.4 |
| 5 | PSNR ≠ frame origin | design + alignment docstrings | confirmed | §E |
| 6 | cropping gaps | design | confirmed | §2.7 |
| 7 | output budget; per-frame tokens doubled | processor config read | confirmed | §2.7, §3 |
| 8 | not self-contained | design | confirmed | whole file |

## D. Review 4 (2026-09-19) — objective re-centred

| # | finding | checked how | verdict | change |
|---|---|---|---|---|
| 1 | first experiment off-centre (aux transfer before base → SFT) | design | accepted | §0, §4.4 E1; joint training → §E E4 |
| 2 | provenance / seam unnecessary for the goal; 31 % of tokens | design | accepted | §E optional extension, 0 % in §4.2; real footage repurposed to plausible behaviour (§2.4); pairwise retained |
| 3 | signature recognition ≠ physical understanding | design | accepted | §2.6 challenge set (matched pairs, hard plausible negatives, unseen combinations, context probes, edit vs motion); §6.3 |
| 4 | explanations ungrounded and unevaluated; normaliser cannot supply physics | design | accepted | §1.1 four-part explanation with admissibility rule; §2.2 normaliser fills `observed` verbatim only; §2.3 rubric annotation; §6.2 structured rubric with floors; `expl_struct` structural-only reward (§5.2) |
| 5 | tests to separate physics from generator style | data: 606 scenes hold clean + glitched renderings (2,293 pairs), 740 / 824 clean clips have a glitched sibling; C5 295 timed rows | confirmed feasible from the dataset itself | §2.6 matched pairs from same-scene siblings; per-generator reporting of every block; `test-combo` cells (§2.5) |
