"""
run_setting_comparison — paired statistics across generation settings.

Takes two (or more) scores JSONs produced by ``evaluation.run_scoring``
(e.g. zero_shot vs textual_anticipation on the SAME segments) and reports,
per axis and headline:

- per-setting means over the common video set,
- mean paired delta (second minus first),
- win rate (fraction of common videos where the second setting scores
  strictly higher),
- Wilcoxon signed-rank p-value when scipy is available, otherwise an
  exact two-sided sign-test p-value (stdlib only),
- a SOURCE-VIDEO cluster bootstrap p-value and CI (segments cut from the
  same source video are correlated, not independent — the Wilcoxon
  treats them as independent and is anti-conservative), and
- Benjamini-Hochberg adjusted q-values across all series of one
  comparison (many axes/metrics are tested at once).

Prefer ``cluster_p`` / ``q_value_bh`` over the raw Wilcoxon p when
reporting significance.

Usage::

    python -m evaluation.run_setting_comparison \\
        --scores scores_oops_zero_shot.json scores_oops_textual.json \\
        --labels zero_shot textual_anticipation \\
        --output comparison_oops.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def sign_test_p(deltas: List[float]) -> Optional[float]:
    """Exact two-sided sign-test p-value on nonzero paired deltas."""
    nonzero = [d for d in deltas if abs(d) > 1e-12]
    n = len(nonzero)
    if n == 0:
        return None
    k = sum(1 for d in nonzero if d > 0)
    k = min(k, n - k)
    # P(X <= k) for X ~ Binomial(n, 0.5), two-sided.
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def wilcoxon_p(deltas: List[float]) -> Tuple[Optional[float], str]:
    """Wilcoxon signed-rank p (scipy) with sign-test fallback."""
    nonzero = [d for d in deltas if abs(d) > 1e-12]
    if len(nonzero) < 6:
        return sign_test_p(deltas), "sign_test"
    try:
        from scipy.stats import wilcoxon

        stat = wilcoxon(nonzero)
        return float(stat.pvalue), "wilcoxon"
    except Exception:
        return sign_test_p(deltas), "sign_test"


def bootstrap_ci(
    deltas: List[float], iters: int = 2000, alpha: float = 0.05, seed: int = 13
) -> Optional[Tuple[float, float]]:
    """Percentile bootstrap CI of the mean paired delta."""
    if len(deltas) < 3:
        return None
    import random

    rng = random.Random(seed)
    n = len(deltas)
    means = sorted(
        sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters)
    )
    lo = means[int(alpha / 2 * iters)]
    hi = means[min(iters - 1, int((1 - alpha / 2) * iters))]
    return (lo, hi)


_SEG_STEM_RE = re.compile(r"^(?P<vid>.+?)_seg\d+")


def cluster_of(stem: str) -> str:
    """Source-video cluster id for a segment stem (vid_123_seg2 → vid_123)."""
    m = _SEG_STEM_RE.match(stem)
    return m.group("vid") if m else stem


def cluster_bootstrap(
    deltas_by_cluster: Dict[str, List[float]],
    iters: int = 2000,
    alpha: float = 0.05,
    seed: int = 13,
) -> Optional[Dict[str, Any]]:
    """Cluster (source-video) bootstrap of the mean paired delta.

    Resamples CLUSTERS with replacement, so segments cut from the same
    source video move together — the segment-level Wilcoxon treats them
    as independent, which is anti-conservative for oops/captaincook
    where one video yields several segments.
    """
    clusters = [c for c, ds in deltas_by_cluster.items() if ds]
    if len(clusters) < 3:
        return None
    import random

    rng = random.Random(seed)
    k = len(clusters)
    means: List[float] = []
    for _ in range(iters):
        vals: List[float] = []
        for _ in range(k):
            vals.extend(deltas_by_cluster[clusters[rng.randrange(k)]])
        means.append(sum(vals) / len(vals))
    means.sort()
    lo = means[int(alpha / 2 * iters)]
    hi = means[min(iters - 1, int((1 - alpha / 2) * iters))]
    n_le = sum(1 for m in means if m <= 0)
    n_ge = sum(1 for m in means if m >= 0)
    # Add-one smoothing keeps p off exact 0.
    p = min(1.0, 2.0 * (min(n_le, n_ge) + 1) / (iters + 1))
    return {
        "num_clusters": k,
        "cluster_p": round(p, 5),
        "cluster_delta_ci95": [round(lo, 4), round(hi, 4)],
    }


def bh_adjust(pvalues: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    """Benjamini-Hochberg q-values over the non-None entries."""
    items = [(k, p) for k, p in pvalues.items() if p is not None]
    if not items:
        return {k: None for k in pvalues}
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    q: Dict[str, float] = {}
    prev = 1.0
    for rank in range(m, 0, -1):
        name, p = items[rank - 1]
        val = min(prev, p * m / rank)
        q[name] = round(val, 5)
        prev = val
    return {k: q.get(k) for k in pvalues}


# ---------------------------------------------------------------------------
# Report compatibility
# ---------------------------------------------------------------------------


def report_compat_key(report: Dict[str, Any]) -> Dict[str, Any]:
    """The fields two score reports must share to be comparable.

    Weights are compared by CONTENT hash (provenance.weights_sha256)
    when available, falling back to the path; composites computed under
    different weights, schema versions, comparison modes or generation
    protocols are on different scales and must never be tabled together.
    """
    prov = report.get("provenance") or {}
    proto = report.get("generation_protocol") or {}
    window = report.get("window") or {}
    return {
        "scorer_schema_version": report.get("scorer_schema_version"),
        "weights": prov.get("weights_sha256") or report.get("weights_file"),
        "comparison_mode": report.get("comparison_mode"),
        "samples_per_stem": proto.get("samples_per_stem"),
        # Anchored and unanchored reports are on different scales, and so
        # are reports scored on different compared windows.
        "anchors": prov.get("anchors_sha256"),
        "window_skip": (
            int(window.get("skip_gen_frames") or 0),
            float(window.get("skip_s") or 0.0),
        ),
    }


def check_report_compat(
    reports: List[Dict[str, Any]],
    names: Optional[List[str]] = None,
    strict_git: bool = False,
) -> None:
    """Raise SystemExit when reports are incompatible for comparison.

    Hard mismatches: schema version, weights content, comparison mode,
    samples_per_stem. Git revision differences are a warning by default
    (cells are often scored across several commits of unrelated code)
    and a hard error with ``strict_git``.
    """
    if len(reports) < 2:
        return
    names = names or [f"report[{i}]" for i in range(len(reports))]
    ref_key = report_compat_key(reports[0])
    for name, rep in zip(names[1:], reports[1:]):
        key = report_compat_key(rep)
        diffs = {f: (ref_key[f], key[f]) for f in ref_key
                 if ref_key[f] != key[f]}
        if diffs:
            raise SystemExit(
                f"Refusing to compare incompatible score reports "
                f"({names[0]} vs {name}): "
                + "; ".join(f"{f}: {a!r} != {b!r}"
                            for f, (a, b) in diffs.items())
            )
    shas = {
        (r.get("provenance") or {}).get("git_sha") for r in reports
    }
    shas.discard(None)
    if len(shas) > 1:
        msg = (f"score reports come from different git revisions: "
               f"{sorted(shas)}")
        if strict_git:
            raise SystemExit(f"--strict-provenance: {msg}")
        logger.warning("%s — comparable only if scoring code is "
                       "unchanged between them.", msg)


# ---------------------------------------------------------------------------
# Report handling
# ---------------------------------------------------------------------------


def _per_video_values(report: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """{stem: {series_name: value}} for headlines and axis scores."""
    out: Dict[str, Dict[str, float]] = {}
    for video in report.get("videos", []):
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
        for axis, metrics in (video.get("axes") or {}).items():
            for mname, entry in metrics.items():
                if isinstance(entry, dict) and isinstance(entry.get("score"), (int, float)):
                    vals[f"metric/{axis}/{mname}"] = float(entry["score"])
        out[stem] = vals
    return out


def compare(
    report_a: Dict[str, Any],
    report_b: Dict[str, Any],
    label_a: str,
    label_b: str,
    include_metrics: bool = False,
) -> Dict[str, Any]:
    vals_a = _per_video_values(report_a)
    vals_b = _per_video_values(report_b)
    common = sorted(set(vals_a) & set(vals_b))
    logger.info(
        "%s: %d videos, %s: %d videos, common: %d",
        label_a, len(vals_a), label_b, len(vals_b), len(common),
    )

    series_names = sorted(
        {k for stem in common for k in vals_a[stem]} &
        {k for stem in common for k in vals_b[stem]}
    )
    results: Dict[str, Any] = {}
    for name in series_names:
        if not include_metrics and name.startswith("metric/"):
            continue
        stems = [
            stem for stem in common
            if name in vals_a[stem] and name in vals_b[stem]
        ]
        if not stems:
            continue
        a_vals = [vals_a[stem][name] for stem in stems]
        b_vals = [vals_b[stem][name] for stem in stems]
        deltas = [b - a for a, b in zip(a_vals, b_vals)]
        p_value, method = wilcoxon_p(deltas)
        ci = bootstrap_ci(deltas)
        by_cluster: Dict[str, List[float]] = defaultdict(list)
        for stem, d in zip(stems, deltas):
            by_cluster[cluster_of(stem)].append(d)
        clustered = cluster_bootstrap(by_cluster)
        wins = sum(1 for d in deltas if d > 1e-12)
        losses = sum(1 for d in deltas if d < -1e-12)
        results[name] = {
            f"mean_{label_a}": round(sum(a_vals) / len(a_vals), 4),
            f"mean_{label_b}": round(sum(b_vals) / len(b_vals), 4),
            "mean_delta": round(sum(deltas) / len(deltas), 4),
            "win_rate": round(wins / len(deltas), 4),
            "wins": wins,
            "losses": losses,
            "ties": len(deltas) - wins - losses,
            "p_value": round(p_value, 5) if p_value is not None else None,
            "test": method,
            "delta_ci95": [round(ci[0], 4), round(ci[1], 4)] if ci else None,
            "n": len(deltas),
            **(clustered or {"num_clusters": len(by_cluster),
                             "cluster_p": None,
                             "cluster_delta_ci95": None}),
        }

    # Multiplicity: one comparison tests many series at once — attach
    # BH-adjusted q-values (over the cluster p where available, else the
    # segment-level p). Read q_value_bh, not p_value, for significance.
    basis = {
        name: (row["cluster_p"] if row.get("cluster_p") is not None
               else row.get("p_value"))
        for name, row in results.items()
    }
    for name, q in bh_adjust(basis).items():
        results[name]["q_value_bh"] = q

    return {
        "label_a": label_a,
        "label_b": label_b,
        "num_common_videos": len(common),
        "num_common_clusters": len({cluster_of(s) for s in common}),
        "common_videos": common,
        "series": results,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Paired comparison of run_scoring reports across settings.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--scores", nargs=2, required=True, metavar="JSON",
                        help="Two scores JSONs from evaluation.run_scoring.")
    parser.add_argument("--labels", nargs=2, default=None, metavar="LABEL",
                        help="Setting labels (default: the 'setting' field of each file).")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON path for the comparison report.")
    parser.add_argument("--include-metrics", action="store_true",
                        help="Also compare every individual metric (verbose).")
    parser.add_argument("--strict-provenance", action="store_true",
                        help="Also fail when the reports were scored at "
                             "different git revisions (default: warn).")
    args = parser.parse_args(argv)

    reports = []
    for path in args.scores:
        p = Path(path)
        if not p.exists():
            logger.error("Scores file not found: %s", p)
            return 1
        with open(p, "r", encoding="utf-8") as f:
            reports.append(json.load(f))

    check_report_compat(reports, names=list(args.scores),
                        strict_git=args.strict_provenance)

    labels = args.labels or [
        reports[0].get("setting") or "setting_a",
        reports[1].get("setting") or "setting_b",
    ]
    from configs.setting_aliases import normalize_settings
    labels = normalize_settings(labels)  # pre-rename "cinematic" -> "baseline"
    result = compare(
        reports[0], reports[1], labels[0], labels[1],
        include_metrics=args.include_metrics,
    )

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, default=str)
        logger.info("Comparison written to %s", out)

    logger.info("=" * 96)
    logger.info(
        "PAIRED COMPARISON  %s -> %s  (n=%d common videos)",
        labels[0], labels[1], result["num_common_videos"],
    )
    logger.info(
        "%-40s %10s %10s %8s %8s %8s",
        "series", labels[0][:10], labels[1][:10], "delta", "win%", "p",
    )
    for name, row in result["series"].items():
        logger.info(
            "%-40s %10.4f %10.4f %+8.4f %7.1f%% %8s",
            name,
            row[f"mean_{labels[0]}"],
            row[f"mean_{labels[1]}"],
            row["mean_delta"],
            100 * row["win_rate"],
            row["p_value"] if row["p_value"] is not None else "n/a",
        )
    logger.info("=" * 96)
    return 0


if __name__ == "__main__":
    sys.exit(main())
