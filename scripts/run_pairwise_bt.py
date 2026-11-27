#!/usr/bin/env python3
"""
Per-axis pairwise judgments → Bradley–Terry strengths across cells.

The cell mean of a composite is a low-pass filter: three levels of
weighted averaging over ~50 bounded metrics squeeze every cell toward the
same value, and the mean over videos is dominated by segment difficulty
rather than by method. This driver replaces "mean score per cell" with
the unit of evidence TPIPS uses — a judgment on an instance:

    for each common segment and each pair of cells (a, b), and for each
    axis k:  b beats a if  s_k(b) − s_k(a) > JND_k,  a beats b if the
    reverse, otherwise a tie.

JND_k is the per-segment tie threshold written by anchored scoring
(``anchoring.axis_jnd`` / ``anchoring.headline_jnd``), with ``--jnd`` as a
floor / fallback and ``--jnd-cap`` as a ceiling.

**The anchoring JND is an upper bound, not a noise estimate.** It is the
ceiling cell's shortfall from 1.0 in anchored units, and that shortfall is
mostly a SYSTEMATIC offset of the metric on identical content (scene-graph
F1 never reaches 1.0 because of label matching; ADE never reaches 0 because
of re-encode jitter), not random variation. A systematic offset is shared by
both cells of a comparison and cancels in the paired difference, so using
the raw value as a tie threshold declares almost everything a tie: measured
on cosmos3 it reaches 0.96 for axis D and 0.61 for axis E on a 0-1 scale.
Pass ``--jnd-cap`` (0.05 is a reasonable default) to keep the per-segment
variation while discarding the systematic part; each series reports the
median threshold actually applied as ``jnd_used_median``. A Bradley–Terry model is then fitted per series over
all pairwise judgments (ties split half/half), giving one strength per
cell per axis with a source-video cluster-bootstrap CI, plus the
implied head-to-head win probabilities. Different axes are expected to
rank the cells differently — that is the aspect-conditioned table.

Usage::

    python scripts/run_pairwise_bt.py \\
        --scores results/v4/scores_oops_*.json \\
        --output results/v4/pairwise_bt_oops.json \\
        [--jnd 0.02] [--include-metrics] [--bootstrap 500]

Cells are labelled by each report's ``setting`` (override with
``--labels``). All reports must be mutually compatible
(``run_setting_comparison.check_report_compat``): same weights, same
anchors, same compared window.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.setting_aliases import normalize_settings  # noqa: E402
from evaluation.run_setting_comparison import (  # noqa: E402
    check_report_compat,
    cluster_of,
)

Judgment = Tuple[int, int, float]  # (i, j, outcome for i: 1 win, 0.5 tie, 0 loss)


# ---------------------------------------------------------------------------
# Bradley–Terry
# ---------------------------------------------------------------------------


def bradley_terry(
    n: int, judgments: Sequence[Judgment], iters: int = 500,
    tol: float = 1e-9, prior: float = 0.5,
) -> np.ndarray:
    """Bradley–Terry strengths (log-scale, mean 0) by the MM algorithm
    (Hunter 2004), ties counted as half a win for each side.

    ``prior`` adds that many pseudo-judgments of each cell against a
    virtual average opponent, which keeps strengths finite when a cell
    wins or loses everything.
    """
    wins = np.full(n, prior, dtype=np.float64)
    games = np.zeros((n, n), dtype=np.float64)
    for i, j, out in judgments:
        wins[i] += out
        wins[j] += 1.0 - out
        games[i, j] += 1.0
        games[j, i] += 1.0
    p = np.ones(n, dtype=np.float64)
    for _ in range(iters):
        denom = np.zeros(n)
        for i in range(n):
            for j in range(n):
                if i != j and games[i, j] > 0:
                    denom[i] += games[i, j] / (p[i] + p[j])
            # virtual average opponent (strength 1) for the prior games
            denom[i] += 2.0 * prior / (p[i] + 1.0)
        new = wins / np.maximum(denom, 1e-12)
        new = new / np.exp(np.mean(np.log(np.maximum(new, 1e-300))))
        if np.max(np.abs(np.log(new) - np.log(p))) < tol:
            p = new
            break
        p = new
    return np.log(p)


def win_matrix(theta: np.ndarray) -> List[List[float]]:
    n = theta.size
    return [
        [round(float(1.0 / (1.0 + math.exp(theta[j] - theta[i]))), 4)
         if i != j else None for j in range(n)]
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Report handling
# ---------------------------------------------------------------------------


def _per_video(report: Dict[str, Any], include_metrics: bool) -> Dict[str, Dict[str, Any]]:
    """{stem: {"values": {series: v}, "jnd": {series: j}}}"""
    out: Dict[str, Dict[str, Any]] = {}
    for video in report.get("videos", []) or []:
        stem = video.get("stem")
        if not stem:
            continue
        vals: Dict[str, float] = {}
        for name, v in (video.get("headlines") or {}).items():
            if isinstance(v, (int, float)):
                vals[f"headline/{name}"] = float(v)
        for axis, v in (video.get("axis_scores") or {}).items():
            if isinstance(v, (int, float)):
                vals[f"axis/{axis}"] = float(v)
        if include_metrics:
            for axis, metrics in (video.get("axes") or {}).items():
                for m, entry in (metrics or {}).items():
                    if isinstance(entry, dict) and isinstance(entry.get("score"), (int, float)):
                        vals[f"metric/{axis}/{m}"] = float(entry["score"])
        anch = video.get("anchoring") or {}
        jnd: Dict[str, float] = {}
        for axis, j in (anch.get("axis_jnd") or {}).items():
            if isinstance(j, (int, float)):
                jnd[f"axis/{axis}"] = float(j)
        for name, j in (anch.get("headline_jnd") or {}).items():
            if isinstance(j, (int, float)):
                jnd[f"headline/{name}"] = float(j)
        out[stem] = {"values": vals, "jnd": jnd}
    return out


def collect_judgments(
    cells: List[Dict[str, Dict[str, Any]]],
    series: str,
    stems: Sequence[str],
    jnd_floor: float,
    jnd_cap: Optional[float] = None,
) -> Tuple[List[Judgment], List[str], Dict[str, Any]]:
    """All pairwise judgments for one series on the common stems.

    Returns (judgments, cluster id per judgment, tally)."""
    judgments: List[Judgment] = []
    clusters: List[str] = []
    tally: Dict[str, Any] = {"wins": 0, "ties": 0, "segments": 0}
    used: List[float] = []
    n = len(cells)
    for stem in stems:
        vals = [c.get(stem, {}).get("values", {}).get(series) for c in cells]
        if any(v is None for v in vals):
            continue
        # Tie threshold: the largest per-segment JND among the cells
        # (each cell's anchoring may differ slightly), floored by --jnd.
        jnds = [c.get(stem, {}).get("jnd", {}).get(series) for c in cells]
        jnd = max([jnd_floor] + [j for j in jnds if j is not None])
        if jnd_cap is not None:
            jnd = max(jnd_floor, min(jnd, jnd_cap))
        used.append(jnd)
        tally["segments"] += 1
        cl = cluster_of(stem)
        for i in range(n):
            for j in range(i + 1, n):
                d = vals[i] - vals[j]
                if abs(d) <= jnd:
                    out = 0.5
                    tally["ties"] += 1
                else:
                    out = 1.0 if d > 0 else 0.0
                    tally["wins"] += 1
                judgments.append((i, j, out))
                clusters.append(cl)
    tally["jnd_used_median"] = (
        round(float(np.median(used)), 5) if used else None
    )
    return judgments, clusters, tally


def cluster_bootstrap_theta(
    n: int, judgments: List[Judgment], clusters: List[str],
    iters: int, seed: int,
) -> Optional[np.ndarray]:
    if not judgments or iters <= 0:
        return None
    by_cluster: Dict[str, List[Judgment]] = defaultdict(list)
    for jd, cl in zip(judgments, clusters):
        by_cluster[cl].append(jd)
    keys = sorted(by_cluster)
    if len(keys) < 2:
        return None
    rng = random.Random(seed)
    thetas = []
    for _ in range(iters):
        sample: List[Judgment] = []
        for _ in keys:
            sample.extend(by_cluster[keys[rng.randrange(len(keys))]])
        thetas.append(bradley_terry(n, sample, iters=200))
    return np.asarray(thetas)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="+", type=Path, required=True)
    ap.add_argument("--labels", nargs="*", default=None,
                    help="Cell labels (default: each report's `setting`).")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--jnd", type=float, default=0.0,
                    help="Floor on the tie threshold (anchored units). "
                         "Used alone when reports carry no anchoring JND.")
    ap.add_argument("--jnd-cap", type=float, default=None,
                    help="Ceiling on the per-segment anchoring JND "
                         "(anchored units). The anchoring JND is an upper "
                         "bound dominated by each metric's systematic "
                         "offset on identical content, which cancels in a "
                         "paired difference; without a cap nearly every "
                         "comparison is a tie. Try 0.05.")
    ap.add_argument("--include-metrics", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=300,
                    help="Source-video cluster bootstrap iterations for CIs.")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--strict-provenance", action="store_true")
    args = ap.parse_args(argv)

    reports = []
    for p in args.scores:
        with open(p, "r", encoding="utf-8") as f:
            reports.append(json.load(f))
    labels = args.labels or [
        str(r.get("setting") or p.stem) for r, p in zip(reports, args.scores)
    ]
    labels = normalize_settings(labels)  # pre-rename "cinematic" -> "baseline"
    if len(labels) != len(reports):
        ap.error("--labels must match --scores")
    if len(set(labels)) != len(labels):
        ap.error(f"duplicate labels: {labels}")
    check_report_compat(reports, names=[str(p) for p in args.scores],
                        strict_git=args.strict_provenance)
    anchored = all(r.get("anchors_file") for r in reports)
    if not anchored:
        print("WARNING: reports are not anchored - ties come only from "
              "--jnd and scales are the raw hand-picked ones.",
              file=sys.stderr)

    cells = [_per_video(r, args.include_metrics) for r in reports]
    common = sorted(set.intersection(*(set(c) for c in cells)))
    if len(common) < 2:
        print(f"only {len(common)} common stems - nothing to compare",
              file=sys.stderr)
        return 1
    series_names = sorted(
        set.intersection(*({k for s in common for k in c[s]["values"]}
                           for c in cells))
    )
    n = len(labels)
    out_series: Dict[str, Any] = {}
    for series in series_names:
        judgments, clusters, tally = collect_judgments(
            cells, series, common, args.jnd, args.jnd_cap
        )
        if not judgments:
            continue
        theta = bradley_terry(n, judgments)
        boot = cluster_bootstrap_theta(n, judgments, clusters,
                                       args.bootstrap, args.seed)
        ci = None
        if boot is not None:
            lo = np.percentile(boot, 2.5, axis=0)
            hi = np.percentile(boot, 97.5, axis=0)
            ci = [[round(float(a), 4), round(float(b), 4)] for a, b in zip(lo, hi)]
        order = sorted(range(n), key=lambda i: -theta[i])
        total = tally["wins"] + tally["ties"]
        out_series[series] = {
            "strength": {labels[i]: round(float(theta[i]), 4) for i in range(n)},
            "strength_ci95": (
                {labels[i]: ci[i] for i in range(n)} if ci else None
            ),
            "ranking": [labels[i] for i in order],
            "win_prob": {
                labels[i]: {labels[j]: v for j, v in enumerate(win_matrix(theta)[i])}
                for i in range(n)
            },
            "num_segments": tally["segments"],
            "num_judgments": total,
            "tie_fraction": round(tally["ties"] / total, 4) if total else None,
            "jnd_used_median": tally.get("jnd_used_median"),
        }

    payload = {
        "labels": labels,
        "scores": [str(p) for p in args.scores],
        "num_common_stems": len(common),
        "num_common_clusters": len({cluster_of(s) for s in common}),
        "anchored": anchored,
        "jnd_floor": args.jnd,
        "jnd_cap": args.jnd_cap,
        "bootstrap_iters": args.bootstrap,
        "series": out_series,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)

    # Aspect table to stdout: rank of each cell per axis.
    axes = [s for s in out_series if s.startswith("axis/")] + \
           [s for s in out_series if s.startswith("headline/")]
    width = max(len(l) for l in labels) + 2
    print(f"\nPairwise Bradley-Terry ranks on {len(common)} common stems "
          f"({'anchored' if anchored else 'UNANCHORED'}); "
          f"tie fraction in header")
    print(" " * width + "".join(f"{s.split('/', 1)[1][:10]:>11s}" for s in axes))
    print(" " * width + "".join(
        f"{'(' + str(out_series[s]['tie_fraction']) + ')':>11s}" for s in axes
    ))
    for lab in labels:
        row = "".join(
            f"{out_series[s]['ranking'].index(lab) + 1:>11d}" for s in axes
        )
        print(f"{lab:<{width}s}{row}")
    print(f"\nwritten {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
