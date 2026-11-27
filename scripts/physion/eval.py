#!/usr/bin/env python
"""Evaluation (``setup/MLLM_FT_PHYSICS.md`` §6).

    §6.1  detection and localisation   claims 1-2
    §6.2  explanation grounding        claim 3  (co-primary; the SCORE is human, this builds the
                                                 blinded rating sheet and the structural floor)
    §6.3  discrimination and generalisation  claims 4-5, the challenge blocks
    §6.4  selection criterion          S_dev, identical for every arm
    §6.5  paired scene bootstrap       a difference is a claim only if the 95 % CI excludes 0

Three things this script does that a plain metrics script does not:

* **it reports grounded and class-level columns separately.**  A match through
  ``canonical_label`` collapses two cups into one; it is a weaker claim than a match through an
  adjudicated ``entity_id`` and it is never averaged into the same number (§1.4, §9.9).
* **it refuses to compute precision on partial rows.**  A Physion annotation lists one item;
  unmatched predictions there are unannotated, not wrong.  Only ``exhaustive`` rows contribute
  false positives, and the split is visible in the output (§2.1).
* **it logs every read of a test cell.**  "Untouched" is a property of the process, not of the
  data: the read log is what makes an accidental second read of ``test-both`` visible (§2.5).

Explanation grounding itself is NOT computed here.  It is a human rubric on blinded matched
events (§6.2); this script writes ``explanation_sheet.jsonl`` for the raters, and reports the
structural score and the text-only floor beside it so the human numbers are read against them.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.physics import matching as M  # noqa: E402
from training.physics import rewards as R  # noqa: E402
from training.physics.contracts import (contract_version, load_contract, parse)  # noqa: E402
from training.physics.rows import Row, iter_jsonl, read_rows  # noqa: E402


def load_predictions(path: Path) -> Dict[str, Dict[str, Any]]:
    """``{row_id: {output, truncated?, tokens?}}`` — whatever the runner wrote."""
    out: Dict[str, Dict[str, Any]] = {}
    for rec in iter_jsonl(path):
        rid = rec.get("row_id")
        if rid:
            out[str(rid)] = rec
    return out


# =================================================================================================
# §6.1 detection and localisation
# =================================================================================================

def detection(rows: Sequence[Row], preds: Dict[str, Dict[str, Any]],
              contract: Dict[str, Any]) -> Dict[str, Any]:
    tau = float((contract.get("matching") or {}).get("tau_s") or 0.5)
    hit_s = float((contract.get("matching") or {}).get("boundary_hit_s") or 0.5)

    counts = {mode: {col: M.Counts() for col in ("grounded", "class_level", "all")}
              for mode in (M.STRICT, M.ADJACENT, M.AGNOSTIC)}
    recalls: List[float] = []
    ious: List[float] = []
    hits: List[float] = []
    confusion: Counter = Counter()
    sev_pred: List[float] = []
    sev_gold: List[float] = []
    invalid: Counter = Counter()
    truncation: List[Tuple[int, bool]] = []
    clean_fp = 0
    clean_seconds = 0.0
    per_scene: Dict[str, List[float]] = defaultdict(list)
    n_scored = 0

    for row in rows:
        rec = preds.get(row.row_id)
        if rec is None:
            continue
        n_scored += 1
        parsed = parse(str(rec.get("output", "")), schema_id=row.schema_id,
                       duration_s=row.duration_s, contract=contract,
                       explanation=row.supervises_explanation)
        truncation.append((len(row.events), bool(rec.get("truncated"))))
        if not parsed.valid:
            invalid[parsed.reason or "unknown"] += 1
            # An unparseable answer is a miss on every gold event, never a free pass.
            for mode in counts:
                counts[mode]["all"] = counts[mode]["all"].add(M.Counts(fn=len(row.events)))
            continue

        assignment = M.match(parsed.events, row.events, tau=tau, duration_s=row.duration_s,
                             contract=contract)
        agnostic = M.match(parsed.events, row.events, tau=tau, duration_s=row.duration_s,
                           contract=contract, mode=M.AGNOSTIC)

        for mode in (M.STRICT, M.ADJACENT):
            c = M.counts(assignment, len(parsed.events), len(row.events), mode=mode,
                         exhaustive=row.exhaustive)
            counts[mode]["all"] = counts[mode]["all"].add(c)
            col = ("grounded" if any(p.grounding == M.GROUNDED for p in assignment.pairs)
                   else "class_level")
            counts[mode][col] = counts[mode][col].add(c)
        counts[M.AGNOSTIC]["all"] = counts[M.AGNOSTIC]["all"].add(
            M.counts(agnostic, len(parsed.events), len(row.events), mode=M.AGNOSTIC,
                     exhaustive=row.exhaustive))

        if row.events:
            r = M.recall_at_tau(assignment, len(row.events))
            recalls.append(r)
            per_scene[row.scene_id].append(r)
        b = M.boundary_stats(assignment, hit_s=hit_s)
        if b["n"]:
            ious.append(b["iou"])
            hits.append(b["hit"])
        for p in agnostic.pairs:
            confusion[(row.events[p.gold].category, parsed.events[p.pred].category)] += 1
            gs, ps = row.events[p.gold].severity, parsed.events[p.pred].severity
            if gs is not None and ps is not None:
                sev_gold.append(float(gs))
                sev_pred.append(float(ps))

        if row.verified_clean:
            clean_fp += len(parsed.events)
            clean_seconds += row.duration_s

    fp_min = M.fp_per_minute(clean_fp, clean_seconds) if clean_seconds else float("nan")
    macro = _macro_f1(confusion)
    return {
        "n_rows": n_scored,
        "strict": {k: v.to_dict() for k, v in counts[M.STRICT].items()},
        "adjacency_tolerant": {k: v.to_dict() for k, v in counts[M.ADJACENT].items()},
        "category_agnostic": {k: v.to_dict() for k, v in counts[M.AGNOSTIC].items()},
        "recall_at_tau": _mean(recalls),
        "boundary_iou": _mean(ious),
        "boundary_hit": _mean(hits),
        "category_macro_f1": macro,
        "category_confusion": {"%s->%s" % k: v for k, v in sorted(confusion.items())},
        "severity_spearman": M.spearman(sev_gold, sev_pred),
        "fp_per_minute": fp_min,
        "fp_score": M.fp_score(fp_min),
        "invalid": dict(invalid),
        "invalid_rate": (sum(invalid.values()) / n_scored) if n_scored else float("nan"),
        "truncation_rate": (sum(1 for _, t in truncation if t) / len(truncation)
                            if truncation else 0.0),
        "truncation_by_gold_count": _truncation_curve(truncation),
        "per_scene_recall": {k: _mean(v) for k, v in per_scene.items()},
    }


def _macro_f1(confusion: Counter) -> float:
    cats = {c for pair in confusion for c in pair}
    f1s = []
    for c in sorted(cats):
        tp = confusion.get((c, c), 0)
        fp = sum(v for (g, p), v in confusion.items() if p == c and g != c)
        fn = sum(v for (g, p), v in confusion.items() if g == c and p != c)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return _mean(f1s)


def _truncation_curve(pairs: Sequence[Tuple[int, bool]]) -> Dict[str, float]:
    """Truncation against the number of gold events: if the budget bites exactly where the
    clips are busiest, a recall drop is a budget artefact (§3)."""
    by_n: Dict[int, List[float]] = defaultdict(list)
    for n, t in pairs:
        by_n[n].append(1.0 if t else 0.0)
    return {str(k): _mean(v) for k, v in sorted(by_n.items())}


def _mean(values: Sequence[float]) -> float:
    vals = [v for v in values if v == v]
    return sum(vals) / len(vals) if vals else float("nan")


# =================================================================================================
# §6.2 explanation grounding — the rating sheet and the floors
# =================================================================================================

def explanation_sheet(rows: Sequence[Row], preds: Dict[str, Dict[str, Any]],
                      contract: Dict[str, Any], *, arm: str) -> Tuple[List[Dict[str, Any]],
                                                                      Dict[str, Any]]:
    """One blinded record per matched event, for the two human raters (§6.2).

    The arm is written to a SEPARATE key that the sheet builder strips before handing the file
    to a rater; the rating is blinded to model, generator and existing label, so nothing in the
    visible record may identify them.
    """
    tau = float((contract.get("matching") or {}).get("tau_s") or 0.5)
    sheet: List[Dict[str, Any]] = []
    struct_scores: List[float] = []
    for row in rows:
        rec = preds.get(row.row_id)
        if rec is None:
            continue
        parsed = parse(str(rec.get("output", "")), schema_id=row.schema_id,
                       duration_s=row.duration_s, contract=contract,
                       explanation=row.supervises_explanation)
        if not parsed.valid:
            continue
        assignment = M.match(parsed.events, row.events, tau=tau, duration_s=row.duration_s,
                             contract=contract)
        val, checks = R.explanation_reward(parsed.events, row.events, assignment, row,
                                           contract, tau)
        if val is not None:
            struct_scores.append((val + 1.0) / 2.0)
        for pair in assignment.pairs:
            pred = parsed.events[pair.pred]
            if pred.explanation is None:
                continue
            sheet.append({
                "item_id": "%s#%d" % (row.row_id, pair.pred),
                "video_id": row.video_ids[0] if row.video_ids else "",
                "window": list(row.window) if row.window else None,
                "t": pred.t, "span": list(pred.span) if pred.span else None,
                "entity": pred.entity.to_dict(),
                "category": pred.category, "mechanism": pred.mechanism,
                "explanation": pred.explanation.to_dict(),
                "rubric": ["observed", "expected", "violation", "alternatives"],
                "scale": "0 / 1 / 2 per dimension (§6.2)",
                # Stripped before the sheet reaches a rater:
                "_blind": {"arm": arm, "generator": row.generator, "scene_id": row.scene_id,
                           "gold_category": row.events[pair.gold].category},
            })
    return sheet, {"structural_score": _mean(struct_scores), "n_items": len(sheet)}


# =================================================================================================
# §6.3 challenge blocks
# =================================================================================================

def challenge(rows: Sequence[Row], preds: Dict[str, Dict[str, Any]],
              contract: Dict[str, Any]) -> Dict[str, Any]:
    tau = float((contract.get("matching") or {}).get("tau_s") or 0.5)
    blocks: Dict[str, Any] = {}

    # -- matched pairs: the side AND the placement -------------------------------------------
    pair_rows = [r for r in rows if r.schema_id == "contrast" and not r.flags.get("injected_edit")]
    solved = side_only = 0
    per_gen: Counter = Counter()
    for row in pair_rows:
        rec = preds.get(row.row_id)
        if rec is None:
            continue
        parsed = parse(str(rec.get("output", "")), schema_id=row.schema_id,
                       duration_s=row.duration_s, contract=contract,
                       explanation=row.supervises_explanation)
        if not parsed.valid:
            continue
        right_side = parsed.payload.get("implausible") == row.implausible
        side_only += int(right_side)
        placed = False
        if right_side and parsed.events and row.events:
            a = M.match(parsed.events, row.events, tau=tau, duration_s=row.duration_s,
                        contract=contract)
            placed = bool(a.true_positives(M.AGNOSTIC))
        solved += int(right_side and placed)
        per_gen[row.generator] += int(right_side)
    blocks["matched_pairs"] = {"n": len(pair_rows), "side_accuracy": _ratio(side_only, len(pair_rows)),
                               "solved": _ratio(solved, len(pair_rows)),
                               "side_accuracy_by_generator": dict(per_gen),
                               "note": "a pair counts as solved only if the side AND the "
                                       "placement are right (§6.3)"}

    # -- hard plausible negatives: the false-alarm rate and WHAT it alarms on ------------------
    neg_rows = [r for r in rows if r.verified_clean or
                (r.tier == "R+" and r.present is False)]
    alarms: Counter = Counter()
    n_alarm_rows = 0
    for row in neg_rows:
        rec = preds.get(row.row_id)
        if rec is None:
            continue
        parsed = parse(str(rec.get("output", "")), schema_id=row.schema_id,
                       duration_s=row.duration_s, contract=contract,
                       explanation=row.supervises_explanation)
        if not parsed.valid:
            continue
        said = bool(parsed.payload.get("present")) or bool(parsed.events)
        n_alarm_rows += int(said)
        for e in parsed.events:
            alarms[e.category] += 1
    blocks["hard_plausible_negatives"] = {
        "n": len(neg_rows), "fp_rate": _ratio(n_alarm_rows, len(neg_rows)),
        "false_alarm_categories": dict(alarms)}

    # -- unseen combinations -------------------------------------------------------------------
    combo_rows = [r for r in rows if r.cell == "test-combo"]
    if combo_rows:
        blocks["unseen_combinations"] = detection(combo_rows, preds, contract)

    # -- context probes: the SHIFT, and the failure mode --------------------------------------
    probe_rows = [r for r in rows if r.schema_id == "context_probe"]
    by_pair: Dict[str, Dict[str, Any]] = defaultdict(dict)
    for row in probe_rows:
        rec = preds.get(row.row_id)
        if rec is None:
            continue
        parsed = parse(str(rec.get("output", "")), schema_id=row.schema_id,
                       duration_s=row.duration_s, contract=contract)
        if not parsed.valid:
            continue
        by_pair[row.flags.get("probe_pair", row.row_id)][
            row.flags.get("probe_half", "?")] = parsed.payload
    shifted = violations = complete = 0
    for pair in by_pair.values():
        with_cause = pair.get("with_cause")
        cropped = pair.get("cause_cropped")
        if with_cause is None or cropped is None:
            continue
        complete += 1
        if with_cause.get("explained") is True and cropped.get("explained") == "uncertain":
            shifted += 1
        if cropped.get("explained") is False:
            violations += 1
    blocks["context_probes"] = {"pairs": complete, "shift_rate": _ratio(shifted, complete),
                                "violation_assertion_rate": _ratio(violations, complete)}

    # -- edit vs motion ---------------------------------------------------------------------
    edit_rows = [r for r in rows if r.flags.get("injected_edit")]
    named = 0
    for row in edit_rows:
        rec = preds.get(row.row_id)
        if rec is None:
            continue
        parsed = parse(str(rec.get("output", "")), schema_id=row.schema_id,
                       duration_s=row.duration_s, contract=contract,
                       explanation=row.supervises_explanation)
        if not parsed.valid:
            continue
        for e in parsed.events:
            if e.explanation and any(a.cause == "edit_or_cut" and a.plausible
                                     for a in e.explanation.alternatives):
                named += 1
                break
    blocks["edit_vs_motion"] = {"n": len(edit_rows), "named_as_edit": _ratio(named, len(edit_rows)),
                                "note": "reported separately; never pooled with Physion (§2.4)"}
    return blocks


def _ratio(num: int, den: int) -> float:
    return (num / den) if den else float("nan")


# =================================================================================================
# §6.4 selection and §6.5 statistics
# =================================================================================================

def selection_score(detection_report: Dict[str, Any], challenge_report: Dict[str, Any],
                    weights: Dict[str, float]) -> float:
    """``S_dev = 0.45 F1_strict + 0.2 recall@τ + 0.15 fp_score + 0.2 probe_shift`` (§6.4).

    The same criterion for every arm, on annotation-dev, full clips, phase 0.  No explanation
    term: the human rating is too expensive per checkpoint, and letting the LLM judge select
    would make the judge part of the model.
    """
    parts = {
        "F1_strict": (detection_report.get("strict", {}).get("all", {}) or {}).get("f1", 0.0),
        "recall_at_tau": detection_report.get("recall_at_tau", 0.0),
        "fp_score": detection_report.get("fp_score", 0.0),
        "probe_shift": (challenge_report.get("context_probes", {}) or {}).get("shift_rate", 0.0),
    }
    total = 0.0
    for key, w in weights.items():
        v = parts.get(key, 0.0)
        total += w * (0.0 if v != v else v)
    return total


def paired_scene_bootstrap(a: Dict[str, float], b: Dict[str, float], *, n: int = 2000,
                           seed: int = 0) -> Dict[str, float]:
    """The difference between two arms, resampled over SCENES (§6.5).

    Scenes, not clips: 2,146 of 2,714 scenes are rendered by several generators, so clip-level
    resampling would treat five renderings of one scene as five independent observations and
    would shrink the interval by about the square root of that.
    """
    scenes = sorted(set(a) & set(b))
    if not scenes:
        return {"n_scenes": 0, "mean_diff": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "excludes_zero": False}
    rng = random.Random(seed)
    diffs = [a[s] - b[s] for s in scenes]
    observed = sum(diffs) / len(diffs)
    samples = []
    for _ in range(n):
        pick = [diffs[rng.randrange(len(diffs))] for _ in diffs]
        samples.append(sum(pick) / len(pick))
    samples.sort()
    lo = samples[int(0.025 * n)]
    hi = samples[min(n - 1, int(0.975 * n))]
    return {"n_scenes": len(scenes), "mean_diff": observed, "ci_low": lo, "ci_high": hi,
            "excludes_zero": bool(lo > 0 or hi < 0)}


def log_test_read(log_path: Path, *, cell: str, checkpoint: str, rows: int) -> int:
    """Append a read of a test cell and return how many times it has now been read (§2.5).

    "Untouched" is a property of the process.  The log is the only thing that can show a second
    read, and the count is reported beside the numbers so a reader can see it.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    seen = 0
    if log_path.exists():
        for rec in iter_jsonl(log_path):
            if rec.get("cell") == cell and rec.get("checkpoint") == checkpoint:
                seen += 1
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"cell": cell, "checkpoint": checkpoint, "rows": rows,
                            "read_index": seen + 1}) + "\n")
    return seen + 1


# =================================================================================================
# CLI
# =================================================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True, help="the gold rows (Row jsonl)")
    ap.add_argument("--predictions", required=True, help="{row_id, output} jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--arm", default="sft")
    ap.add_argument("--cell", default="", help="the §2.5 cell being read; logged when test-*")
    ap.add_argument("--checkpoint", default="", help="the checkpoint digest, for the read log")
    ap.add_argument("--read-log", default="OUTPUTS/PhysionFT/eval/test_reads.jsonl")
    ap.add_argument("--compare", default=None,
                    help="a second predictions file; reports the §6.5 paired scene bootstrap")
    ap.add_argument("--selection", action="store_true",
                    help="also report S_dev (§6.4); only meaningful on annotation-dev")
    args = ap.parse_args(argv)

    contract = load_contract()
    rows = read_rows(Path(args.rows))
    preds = load_predictions(Path(args.predictions))

    det = detection(rows, preds, contract)
    chal = challenge(rows, preds, contract)
    sheet, expl = explanation_sheet(rows, preds, contract, arm=args.arm)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "explanation_sheet.jsonl", "w", encoding="utf-8") as f:
        for item in sheet:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    report: Dict[str, Any] = {
        "arm": args.arm, "cell": args.cell, "checkpoint": args.checkpoint,
        "contract": contract_version(),
        "detection": {k: v for k, v in det.items() if k != "per_scene_recall"},
        "explanation": dict(expl, note="the GRADE is human (§6.2); this is the structural floor"),
        "challenge": chal,
    }
    if args.selection:
        weights = {"F1_strict": 0.45, "recall_at_tau": 0.2, "fp_score": 0.15, "probe_shift": 0.2}
        report["S_dev"] = selection_score(det, chal, weights)
        report["S_dev_weights"] = weights

    if args.compare:
        other = load_predictions(Path(args.compare))
        other_det = detection(rows, other, contract)
        report["paired_bootstrap_recall"] = paired_scene_bootstrap(
            det["per_scene_recall"], other_det["per_scene_recall"])
        report["compare"] = args.compare

    if args.cell.startswith("test"):
        report["read_index"] = log_test_read(Path(args.read_log), cell=args.cell,
                                             checkpoint=args.checkpoint or args.arm,
                                             rows=len(rows))
        if report["read_index"] > 1:
            print("WARNING: %s has now been read %d times for this checkpoint (§2.5 says once)"
                  % (args.cell, report["read_index"]), file=sys.stderr)

    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
