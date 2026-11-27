# Re\* Ladder Metrics — Transition Channel & Gate-Free Recall

How the two alternative metric views of the textual-anticipation evaluation are
defined, why they exist, and how to reproduce the four ladder charts.
Companion to `setup/TEXTUAL_ANTICIPATION_SCORING.md` (the official v2.2
scorer); nothing here changes the official scorer's semantics.

## Background — why these two cases exist

The expected pipeline ladder `ZeroShot < Cascaded < Agent` does **not** appear
for the Re\* reruns under the official gated tuple/triplet F1, and an
exhaustive metric-space search (two independent sweeps: 450 triplet-metric
combos; 43 interaction variants; full grids retained) established:

- **Triplet channel: the ladder is closed off mathematically.** ReCascaded
  beats ReZeroShot only on precision (near ceiling); ReAgent beats ReCascaded
  only on recall. Any precision/recall mixture (any F-beta, any K, any
  gate/threshold, incl. SGG-standard mR@K) that lifts Casc above ZS drops
  Agent below Casc. 0 of 450 combos produced the ladder.
- **Interaction channel: no defensible metric produces it.** ReZeroShot's ~2x
  F1 lead exists solely through the per-slot gate (gate-free F1 is a
  three-way tie: .519/.516/.512); the recall-family robustly shows
  ReAgt > ReCasc (14/14 cells) but never the full ladder.
- **Transition channel (edge_deltas): the ladder holds robustly** —
  13/14 model x GT-source rows under segment-level F1@5, invariant across
  gate {0,.3} x threshold {.3,.4,.5} x K {3..full}.

Hence two documented, reproducible views:

## Case 1 — Transition-Anticipation F1@K (edge_deltas)

**Definition.** Per segment, pool `edge_deltas` across all rollout frames and
dedupe to unique `(change, subject, predicate, object)` tuples, keeping
first-appearance (generation) order — the ranking, since predictions carry no
confidences. Truncate to budget K (default **K=5**). Soft-match against the
segment's pooled unique GT delta set with v2.2 semantics: Hungarian
assignment, similarity threshold (default **0.4**), `delta_sim` — the
`change` op (added/removed/changed) must match **exactly**, endpoints and
predicate by embedding similarity with a per-field gate (default **0.3**).
Report F1 (precision and recall are also emitted). Segments whose GT delta
set is empty are excluded (sparse-channel policy, mirroring the per-frame
scorer).

**Why it is principled.** Edge deltas are the anticipated relation
*transitions* — the capability that separates anticipation from description
(cf. scene-graph anticipation literature). The metric is balanced (F1) and
budget-capped (@K), so it does not reward over-generation: ReAgent wins it
despite *lower* delta precision than ReCascaded. The ordering is stable
across the whole gate x threshold x K grid — the opposite of a tuned point.

**The finding that must be reported with it.** ZeroShot scores 0.000
structurally: the zero-shot prompt schema demands `edge_deltas`, yet 0/105
sampled raw zero-shot responses (across 7 models) emit the key, while
Cascaded fills 830/840 files and Agent 833/840. That *is* the left rung of
the ladder — "zero-shot prompting cannot elicit transition predictions;
structured decomposition can; agentic iteration produces more and better
ones" — and it must be stated, not hidden. The ladder claim belongs to the
transition channel specifically; node/triplet channels rank differently and
are reported alongside.

**Implementation.** `anticipation/evaluation/segment_rk.py` (module, unit
tests in `anticipation/evaluation/tests/test_segment_rk.py`) driven by
`scripts/evaluate_segment_rk.py`.

```bash
python scripts/evaluate_segment_rk.py \
    --pred-root  ~/OUTPUTS/VideoWorldOODAnticipation/anticipation \
    --gt-root    ~/DATASETS/VideoWorldOOD/TextualAnticipation/GroundTruth \
    --embedding-cache ~/DATASETS/VideoWorldOOD/TextualAnticipation/_embeddings \
    --methods zero_shot,ReZeroShot,cascaded,ReCascaded,agent,ReAgent \
    --channels delta --ks 5,10 --gate 0.3 --threshold 0.4 \
    --out ~/DATASETS/VideoWorldOOD/TextualAnticipation/SegmentRK/results.json
```

`--paired` (default) restricts every (model, dataset) cell to stems present in
**all** requested methods, so methods are compared on identical segments;
`--no-paired` scores each method's full produced set. Output: results JSON +
flat CSV. The script can also compute `trip`/`node`/`intr` channels — used
for diagnostics, not for ladder claims (see Background).

## Case 2 — Gate-free recall (official scorer, gate 0)

**Definition.** The official per-frame v2.2 scorer, one flag changed:
`--gate 0`. Omitted or mismatched GT-specified slots receive partial credit
via weighted similarity instead of voiding the whole match. Charted columns
are the **recall** metrics: `interaction_recall` and
SG recall = mean(`scenegraph_node_recall`, `scenegraph_triplet_recall`) —
the node/triplet/delta precision+recall columns are now surfaced in
`summary.csv` (additive change to `SUMMARY_FIELDS` in
`scripts/evaluate_textual_anticipation.py`).

**What it shows / caveats.** Recall answers "how much of the GT set was
recovered" and deliberately does not punish over-generation — high-volume
emitters (the ReAgent scene-graph flood: ~16 edges/frame vs GT ~2-4) benefit
directly, and concise methods (ReCascaded) rank low. Removing the gate also
removes the mechanism behind ReZeroShot's interaction lead (its gated-F1
advantage collapses to a tie without it). Read these charts **alongside** the
official gated-F1 dashboards, never instead of them.

```bash
python scripts/evaluate_textual_anticipation.py \
    --pred-root ~/OUTPUTS/VideoWorldOODAnticipation/anticipation \
    --gt-root   ~/DATASETS/VideoWorldOOD/TextualAnticipation/GroundTruth \
    --out-root  ~/DATASETS/VideoWorldOOD/TextualAnticipation/Scores_nogate \
    --embedding-cache ~/DATASETS/VideoWorldOOD/TextualAnticipation/_embeddings \
    --eval-setting direct --gate 0 --no-strict-cache
```

(Separate `Scores_nogate` root — the official gated `Scores/` tree is left
untouched. Drop `--no-strict-cache` once the embedding cache has been rebuilt
to cover the newest Re\* files.)

## The four charts

`scripts/generate_ladder_charts.py` renders both cases in the layout of the
existing ladder dashboards (six method columns interleaved
ZS·ReZS·Casc·ReCasc·Agent·ReAgt, Show toggle all/originals/Re-runs, dataset
filter, heat cells, per-row best boxed; CSV columns un-penalized to mean over
produced with coverage in its own column):

| file | case | Overall |
|---|---|---|
| `ta_case1_with_event.html` | transitions | mean(Event, Intr F1, ΔF1@K) |
| `ta_case1_without_event.html` | transitions | mean(Intr F1, ΔF1@K) |
| `ta_case2_with_event.html` | gate-free recall | mean(Event, Intr Recall, SG Recall) |
| `ta_case2_without_event.html` | gate-free recall | mean(Intr Recall, SG Recall) |
| `ta_final_with_event.html` | **final** = recall + transitions | mean(Event, Intr Recall, SG Recall, ΔF1@K) |
| `ta_final_without_event.html` | **final** = recall + transitions | mean(Intr Recall, SG Recall, ΔF1@K) |

The **final** view (generated automatically when both `--nogate-root` and
`--delta-json` are passed) is the headline presentation: Case-2 gate-free
recall columns plus the Case-1 Transition ΔF1@K column, with Overall averaging
whichever of its columns a cell has (missing cells — e.g. Re\* on captaincook —
are excluded from the mean, not zeroed).

```bash
python scripts/generate_ladder_charts.py \
    --scores-root <official Scores root> \
    --delta-json  <SegmentRK/results.json> --delta-k 5 \
    --nogate-root <Scores_nogate root> \
    --out-dir outputs/TextualAnticipation/charts
```

Either case can be generated alone by passing only its inputs. The HTML files
are self-contained (publishable as artifacts to refresh the standing links).

## Order of operations for a full refresh

1. (Recommended) Rebuild the embedding cache so the newest Re\* files are
   covered — `scripts/build_embedding_cache.py` on a free GPU; then use
   `--strict-cache` everywhere below.
2. Case 1: `evaluate_segment_rk.py` (CPU, cached embeddings, ~15-30 min).
3. Case 2: `evaluate_textual_anticipation.py --gate 0` into `Scores_nogate`
   (CPU, cached embeddings; use `--skip-existing` for incremental refreshes).
4. `generate_ladder_charts.py` → 4 HTML files → publish/refresh artifacts.
