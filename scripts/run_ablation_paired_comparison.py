#!/usr/bin/env python3
"""
Paired ablation comparison — the honest version of the ablation table.

The per-cell ``aggregate.mean_headlines`` in results/*.json are plain
means over whatever segments each cell happened to generate (n ranges
from ~18 to ~1436 across cells), so reading them side by side compares
different segment populations. This driver rebuilds both ablation tables
on the COMMON segment intersection with per-segment paired statistics
(mean paired delta, win rate, Wilcoxon/sign-test p, bootstrap CI) via
``evaluation.run_setting_comparison.compare``:

- **Variant table**  — conditioning fixed = anticipation_text, every
  plugin stack vs ``baseline`` on the stems ALL variant cells share.
- **Conditioning table** — variant fixed = tedio+bachvid+memalign
  (FULL), every conditioning vs ``baseline`` (the plugins-only control,
  no prediction text) on the stems ALL conditioning cells share.
- **Add-on pairs** — cells that differ from another cell by exactly one
  trailing ``+plugin`` (e.g. FULL vs FULL+ug_future, sg_chunked FULL vs
  +intent_align), each compared on their own two-way intersection.

Reads every ``scores_{dataset}_*.json`` in --results-dir (files written
by evaluation.run_scoring; the ``setting`` field must follow the
``{conditioning}__{variant}`` convention of
scripts/commands/paper_ablation_scoring_commands.txt). All input files
must be scored with the SAME weights file — the driver refuses to mix.

Usage (where the score files live, e.g. Cluster):
  python scripts/run_ablation_paired_comparison.py \
      --results-dir results/v3 --dataset oops \
      --output-dir results/v3/paired
  # add --include-metrics for per-metric series in the JSONs (verbose)
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.setting_aliases import normalize_setting  # noqa: E402
from evaluation.run_setting_comparison import (  # noqa: E402
    check_report_compat,
    compare,
)

VAR_ALIASES = {
    "tbm": "tedio+bachvid+memalign",
    "tbm+ug_future": "tedio+bachvid+memalign+ug_future",
    "tbm+intent_align": "tedio+bachvid+memalign+intent_align",
}
FULL_VARIANT = "tedio+bachvid+memalign"
# The plugin-stack ("variant") axis sweeps plugins under this fixed
# conditioning family, referenced against the no-plugin baseline.
VARIANT_AXIS_COND = "anticipation_text"
VARIANT_REF = "baseline"
# The conditioning-text axis references every family against the
# plugins-only control (baseline carries NO prediction text, so its
# delta isolates what each family's anticipation text buys over "plugins
# but no text"). This is deliberately NOT anticipation_text.
COND_AXIS_REF = "baseline"

# Series shown in the markdown summary (JSON keeps everything).
_SUMMARY_SERIES = [
    "headline/composite", "headline/fidelity", "headline/plausibility",
    "axis/B", "axis/C", "axis/D", "axis/E", "axis/G",
    "axis/H_internal", "axis/I", "axis/J", "axis/K", "axis/L",
]


def classify(setting: str) -> Tuple[str, str]:
    cond, sep, var = setting.partition("__")
    if not sep:
        return setting, ""
    return cond, VAR_ALIASES.get(var, var)


def load_reports(
    results_dir: Path, dataset: str, strict_git: bool = False,
) -> Dict[Tuple[str, str], Dict]:
    """{(conditioning, variant): report} for one dataset.

    Refuses to mix incompatible reports: weights are compared by CONTENT
    hash (provenance.weights_sha256), plus scorer schema version,
    comparison mode and generation protocol; git-revision differences
    warn (fail with strict_git). See check_report_compat.
    """
    out: Dict[Tuple[str, str], Dict] = {}
    names: List[str] = []
    for p in sorted(results_dir.glob(f"scores_{dataset}_*.json")):
        with open(p, "r", encoding="utf-8") as f:
            rep = json.load(f)
        setting = normalize_setting(rep.get("setting") or p.stem)
        key = classify(setting)
        if key in out:
            print(f"WARNING: duplicate cell {key} ({p.name}) — keeping the "
                  f"first, skipping this file.", file=sys.stderr)
            continue
        out[key] = rep
        names.append(p.name)
        print(f"  {p.name:70s} -> {key[0]} / {key[1]} "
              f"(n={len(rep.get('videos', []))})", file=sys.stderr)
    check_report_compat(list(out.values()), names=names,
                        strict_git=strict_git)
    return out


def restrict(report: Dict, stems: set) -> Dict:
    out = copy.copy(report)
    out["videos"] = [v for v in report.get("videos", [])
                     if v.get("stem") in stems]
    return out


def stems_of(report: Dict) -> set:
    return {v.get("stem") for v in report.get("videos", []) if v.get("stem")}


def paired_table(
    cells: Dict[str, Dict], ref_label: str, include_metrics: bool,
) -> Optional[Dict[str, Any]]:
    """Compare every cell against cells[ref_label] on the table-wide
    common stem set (so every row of the table shares one population)."""
    if ref_label not in cells or len(cells) < 2:
        return None
    common: Optional[set] = None
    for rep in cells.values():
        s = stems_of(rep)
        common = s if common is None else (common & s)
    if not common:
        return {"error": "no common stems across cells",
                "cells": sorted(cells)}
    ref = restrict(cells[ref_label], common)
    rows = {}
    for label, rep in cells.items():
        if label == ref_label:
            continue
        rows[label] = compare(ref, restrict(rep, common),
                              ref_label, label,
                              include_metrics=include_metrics)
    return {
        "reference": ref_label,
        "num_common_videos": len(common),
        "cells": sorted(cells),
        "comparisons": rows,
    }


def addon_pairs(reports: Dict[Tuple[str, str], Dict]) -> List[Tuple]:
    """(base_key, addon_key) where addon = base variant + one '+plugin'."""
    pairs = []
    for (cond, var) in reports:
        m = re.match(r"^(?P<base>.+)\+(?:ug_future|intent_align)$", var)
        if m and (cond, m.group("base")) in reports:
            pairs.append(((cond, m.group("base")), (cond, var)))
    return pairs


def _stars(row: Dict[str, Any]) -> str:
    """Significance from the BH-adjusted source-video-clustered q-value
    (fallback: cluster p, then the segment-level Wilcoxon p)."""
    p = row.get("q_value_bh")
    if p is None:
        p = row.get("cluster_p")
    if p is None:
        p = row.get("p_value")
    if p is None:
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def markdown_summary(dataset: str, tables: Dict[str, Any]) -> str:
    lines = [f"# Paired ablation comparison — {dataset}", ""]
    for title, tab in tables.items():
        lines.append(f"## {title}")
        if not tab:
            lines.append("_missing cells — table skipped_\n")
            continue
        if "error" in tab:
            lines.append(f"_{tab['error']}_\n")
            continue
        n_common = tab.get("num_common_videos")
        n_txt = (f"**{n_common}** segments (shared by all rows)"
                 if n_common is not None else "per-pair intersections")
        lines.append(
            f"Reference **{tab['reference']}**, common n = {n_txt}. "
            f"Δ = row − reference, per-segment paired; stars use the "
            f"BH-adjusted source-video-clustered q-value: "
            f"`*` q<0.05, `**` q<0.01, `***` q<0.001."
        )
        lines.append("")
        header = "| cell | " + " | ".join(
            s.split("/")[-1] for s in _SUMMARY_SERIES) + " | comp win% |"
        lines.append(header)
        lines.append("|" + "---|" * (len(_SUMMARY_SERIES) + 2))
        for label, cmp_res in tab["comparisons"].items():
            series = cmp_res.get("series", {})
            cols = []
            for s in _SUMMARY_SERIES:
                row = series.get(s)
                if not row:
                    cols.append("—")
                else:
                    cols.append(
                        f"{row['mean_delta']:+.4f}{_stars(row)}"
                    )
            comp = series.get("headline/composite", {})
            win = f"{100 * comp['win_rate']:.0f}%" if comp else "—"
            lines.append(f"| {label} | " + " | ".join(cols) + f" | {win} |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("results/v3"))
    ap.add_argument("--dataset", choices=["oops", "captaincook", "both"],
                    default="both")
    ap.add_argument("--output-dir", type=Path, default=None,
                    help="Default: <results-dir>/paired")
    ap.add_argument("--include-metrics", action="store_true",
                    help="Keep per-metric series in the JSON outputs.")
    ap.add_argument("--strict-provenance", action="store_true",
                    help="Also fail when cells were scored at different "
                         "git revisions (default: warn).")
    args = ap.parse_args()

    out_dir = args.output_dir or (args.results_dir / "paired")
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = (["oops", "captaincook"] if args.dataset == "both"
                else [args.dataset])

    for ds in datasets:
        print(f"=== {ds} ===", file=sys.stderr)
        reports = load_reports(args.results_dir, ds,
                               strict_git=args.strict_provenance)
        if not reports:
            print(f"  no scores_{ds}_*.json in {args.results_dir} — skipped",
                  file=sys.stderr)
            continue

        variant_cells = {var: rep for (cond, var), rep in reports.items()
                         if cond == VARIANT_AXIS_COND and var}
        cond_cells = {cond: rep for (cond, var), rep in reports.items()
                      if var == FULL_VARIANT}

        tables = {
            f"Variant axis (conditioning = {VARIANT_AXIS_COND}, ref = {VARIANT_REF})":
                paired_table(variant_cells, VARIANT_REF,
                             args.include_metrics),
            f"Conditioning axis (variant = FULL, ref = {COND_AXIS_REF})":
                paired_table(cond_cells, COND_AXIS_REF, args.include_metrics),
        }

        addons = {}
        for base_key, addon_key in addon_pairs(reports):
            base_rep, addon_rep = reports[base_key], reports[addon_key]
            common = stems_of(base_rep) & stems_of(addon_rep)
            label_b = "__".join(base_key)
            label_a = "__".join(addon_key)
            addons[f"{label_b} -> {label_a}"] = compare(
                restrict(base_rep, common), restrict(addon_rep, common),
                label_b, label_a, include_metrics=args.include_metrics,
            )
        if addons:
            tables["Add-on pairs (two-way intersections)"] = {
                "reference": "per-pair base cell",
                "num_common_videos": None,
                "cells": sorted(addons),
                "comparisons": addons,
            }

        payload = {"dataset": ds,
                   "results_dir": str(args.results_dir),
                   "tables": tables}
        json_path = out_dir / f"paired_ablation_{ds}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        md_path = out_dir / f"paired_ablation_{ds}.md"
        md = markdown_summary(ds, tables)
        md_path.write_text(md, encoding="utf-8")
        # Console-safe echo (Windows cp1252 consoles can't print Δ).
        enc = sys.stdout.encoding or "utf-8"
        print(md.encode(enc, errors="replace").decode(enc))
        print(f"WROTE {json_path}\nWROTE {md_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
