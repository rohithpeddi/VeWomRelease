#!/usr/bin/env python3
"""
Weight-sensitivity analysis — do the ablation rankings survive plausible
weight changes?

The v3 metric/axis weights are heuristic. Before reading anything into a
composite ordering of cells, this script re-aggregates the STORED
per-metric scores in each cell's scores JSON under N randomly perturbed
weight configurations (multiplicative jitter on every nonzero metric,
axis and composite weight, renormalised) and reports, per cell pair, the
fraction of perturbations that preserve the base-weights ordering.

No caches or GPUs needed — per-metric scores are already embedded in the
score reports, only the aggregation is redone. Per-video gated axes
(strict pair checks / coverage gates) recorded in the reports are
respected: a gated axis stays excluded under every perturbation.

A pairwise stability near 1.0 means the ordering is weight-robust; near
0.5 means the ordering is an artifact of the specific weight choice and
must not be claimed. This complements (does not replace) validation
against blinded human pairwise judgments.

Usage (where the v3 score files live):
  python scripts/run_weight_sensitivity.py \
      --results-dir results/v3 --dataset oops \
      --weights configs/evaluation/scoring_weights_v3_ablation.yaml \
      --output results/v3/weight_sensitivity_oops.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.setting_aliases import normalize_setting  # noqa: E402
from evaluation.run_setting_comparison import check_report_compat  # noqa: E402
from evaluation.scoring.aggregate import (  # noqa: E402
    _axis_score,
    _headline,
    load_weights,
)


def perturb_weights(
    base: Dict[str, Any], jitter: float, rng: random.Random
) -> Dict[str, Any]:
    """Multiplicative jitter w *= exp(U(-j, +j)) on every NONZERO weight,
    renormalised within each group (zero weights stay zero — a metric
    deliberately excluded stays excluded)."""

    def _jitter_map(weights: Dict[str, float]) -> Dict[str, float]:
        out = {}
        for k, w in weights.items():
            w = float(w)
            if w > 0:
                w *= pow(2.718281828, rng.uniform(-jitter, jitter))
            out[k] = w
        total = sum(v for v in out.values() if v > 0)
        if total > 0:
            out = {k: (v / total if v > 0 else v) for k, v in out.items()}
        return out

    return {
        **base,
        "axis_metric_weights": {
            axis: _jitter_map(mw)
            for axis, mw in base.get("axis_metric_weights", {}).items()
        },
        "headline_axis_weights": {
            name: _jitter_map(aw)
            for name, aw in base.get("headline_axis_weights", {}).items()
        },
        "composite": _jitter_map(
            base.get("composite", {"fidelity": 0.5, "plausibility": 0.5})
        ),
    }


def video_composite(
    video: Dict[str, Any], weights: Dict[str, Any]
) -> Optional[float]:
    """Re-aggregate one video's composite from its stored per-metric
    scores under the given weights (same renormalisation semantics as
    aggregate.score_video_pair; per-video gated axes stay excluded)."""
    gated = set((video.get("gated_axes") or {}))
    axis_scores: Dict[str, Optional[float]] = {}
    for axis, metrics in (video.get("axes") or {}).items():
        if axis in gated:
            axis_scores[axis] = None
            continue
        score, _cov = _axis_score(
            metrics, weights.get("axis_metric_weights", {}).get(axis, {})
        )
        axis_scores[axis] = score
    hw = weights.get("headline_axis_weights", {})
    fid, _ = _headline(axis_scores, hw.get("fidelity", {}))
    plaus, _ = _headline(axis_scores, hw.get("plausibility", {}))
    if fid is None or plaus is None:
        return None  # publication semantics: no composite on one headline
    cw = weights.get("composite", {"fidelity": 0.5, "plausibility": 0.5})
    return cw.get("fidelity", 0.5) * fid + cw.get("plausibility", 0.5) * plaus


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("results/v3"))
    ap.add_argument("--dataset", required=True,
                    choices=["oops", "captaincook"])
    ap.add_argument("--weights", type=Path,
                    default=Path("configs/evaluation/"
                                 "scoring_weights_v3_ablation.yaml"))
    ap.add_argument("--perturbations", type=int, default=200)
    ap.add_argument("--jitter", type=float, default=0.25,
                    help="Half-width of the uniform log-jitter on each "
                         "nonzero weight (0.25 → each weight scaled by "
                         "x0.78..x1.28 before renormalisation).")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    reports: Dict[str, Dict[str, Any]] = {}
    names: List[str] = []
    for p in sorted(args.results_dir.glob(f"scores_{args.dataset}_*.json")):
        with open(p, "r", encoding="utf-8") as f:
            rep = json.load(f)
        reports[normalize_setting(rep.get("setting") or p.stem)] = rep
        names.append(p.name)
    if len(reports) < 2:
        print(f"Need >= 2 scores_{args.dataset}_*.json in "
              f"{args.results_dir}.", file=sys.stderr)
        return 1
    check_report_compat(list(reports.values()), names=names)

    # Common stems across ALL cells — one shared population.
    common: Optional[set] = None
    videos_by_cell: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for setting, rep in reports.items():
        vids = {v["stem"]: v for v in rep.get("videos", []) if v.get("stem")}
        videos_by_cell[setting] = vids
        common = set(vids) if common is None else (common & set(vids))
    common = common or set()
    if not common:
        print("No common stems across cells.", file=sys.stderr)
        return 1
    print(f"{len(reports)} cells, {len(common)} common stems.",
          file=sys.stderr)

    base_weights = load_weights(args.weights)
    rng = random.Random(args.seed)
    configs = [base_weights] + [
        perturb_weights(base_weights, args.jitter, rng)
        for _ in range(args.perturbations)
    ]

    # cell -> list of mean composites, one per weight config.
    cell_means: Dict[str, List[Optional[float]]] = {c: [] for c in reports}
    for wi, w in enumerate(configs):
        for cell, vids in videos_by_cell.items():
            vals = [video_composite(vids[s], w) for s in common]
            vals = [v for v in vals if v is not None]
            cell_means[cell].append(
                sum(vals) / len(vals) if vals else None
            )

    base_rank = sorted(
        reports, key=lambda c: -(cell_means[c][0] or float("-inf"))
    )
    pair_stability: Dict[str, Any] = {}
    for a, b in combinations(reports, 2):
        base_sign = (cell_means[a][0] or 0) - (cell_means[b][0] or 0)
        same = 0
        valid = 0
        for i in range(1, len(configs)):
            ma, mb = cell_means[a][i], cell_means[b][i]
            if ma is None or mb is None:
                continue
            valid += 1
            if ((ma - mb) > 0) == (base_sign > 0):
                same += 1
        pair_stability[f"{a} vs {b}"] = {
            "base_delta": round(base_sign, 4),
            "ordering_stability": round(same / valid, 4) if valid else None,
            "n_valid_perturbations": valid,
        }

    payload = {
        "dataset": args.dataset,
        "weights_file": str(args.weights),
        "perturbations": args.perturbations,
        "jitter": args.jitter,
        "seed": args.seed,
        "num_common_stems": len(common),
        "base_ranking": base_rank,
        "base_composites": {c: cell_means[c][0] for c in reports},
        "pairwise_ordering_stability": pair_stability,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"WROTE {args.output}", file=sys.stderr)

    print(f"\nBase ranking ({args.dataset}, n={len(common)} common stems):")
    for i, c in enumerate(base_rank, 1):
        print(f"  {i}. {c:55s} {cell_means[c][0]:.4f}"
              if cell_means[c][0] is not None else f"  {i}. {c} —")
    print("\nPairwise ordering stability under weight jitter "
          f"(1.0 = robust, ~0.5 = weight artifact):")
    for pair, row in sorted(pair_stability.items(),
                            key=lambda kv: kv[1]["ordering_stability"] or 0):
        st = row["ordering_stability"]
        print(f"  {pair:80s} {st if st is not None else 'n/a'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
