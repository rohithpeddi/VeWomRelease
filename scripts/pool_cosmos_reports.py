#!/usr/bin/env python3
"""
Pool cosmos3 fleet logs + output trees into one report.

Aggregates a multi-node cosmos3_super campaign into a single view:

1. **Coverage** (ground truth) — walks the output trees and counts the
   .mp4 files that actually exist, per dataset x variant (plugin tree)
   and per conditioning x variant (guided tree).
2. **Timings** — parses ``TIMING |`` / ``[variant] 1234.5s ->`` lines from
   the shard logs, reusing summarize_generation_testing.py's parsers.
3. **Errors** — groups failed runs by their status message.

WHY BOTH: the launchers redirect with ``> $log``, so **every relaunch
truncates that shard's log**. Logs therefore describe only the CURRENT
run of each shard, while the tree accumulates across all runs. Coverage
must come from the tree; timings are best-effort from whatever logs
survive.

RUN THIS ON A COMPUTE NODE, NOT THE LOGIN NODE. $HOME is NFS-shared, so
ONE invocation on ONE compute node sees every node's logs — there is no
reason to fan out SSH across nodes (and good reason not to: sustained
login-node activity is what gets accounts suspended).

Pure stdlib — no torch, no config loading required.

Usage::

    # On a compute node, from the repo root:
    python scripts/pool_cosmos_reports.py

    # Explicit output dir + machine-readable exports:
    python scripts/pool_cosmos_reports.py \
        --output-dir ~/OUTPUTS/VideoGeneration \
        --csv ~/cosmos_runs.csv --json ~/cosmos_runs.json

    # Narrow to one tree / extra log globs:
    python scripts/pool_cosmos_reports.py --tree plugin \
        --logs '~/extra_run*.log'
"""

import argparse
import glob
import os
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR.parent))

# Default shard-log globs for the 2026-08 oops/captaincook campaign.
# All live in the NFS-shared $HOME, so one node sees all of them.
DEFAULT_LOG_GLOBS = [
    "~/oops_shard*.log",            # W1 original 4-way (truncated by reshard)
    "~/p3_034_shard*.log",          # W1 8-way, gpu-node
    "~/p3_014_shard*.log",          # W1 8-way, gpu-node
    "~/pall_gpu-node_shard*.log",  # W2 plugin "all"
    "~/cond_gpu-node_shard*.log",  # W3 conditioning 0-3/8
    "~/cond_gpu-node_shard*.log",  # W3 conditioning 4-7/8
    "~/cc_gpu-node_shard*.log",    # W4 captaincook plugin
]

PLUGIN_TREE = "plugin_ablation_cosmos3"
GUIDED_TREE = "anticipation_guided_cosmos3"

# Known dataset sizes (segments passing the completed-cache filter), used
# only to render a coverage %. Override with --expect ds=N.
DEFAULT_EXPECTED = {"oops": 1439, "captaincook": 120}


def _iter_final_mp4s(root: Path):
    """Yield final-output .mp4 paths under *root*.

    Skips intermediate per-chunk files: the chunked V2V driver stages
    them in ``.chunks_<segment>.<hash>/chunk_NNN.mp4`` sibling dirs,
    which are NOT deliverables and would inflate every count.
    """
    if not root.is_dir():
        return
    for p in root.rglob("*.mp4"):
        if any(part.startswith(".chunks") for part in p.parts):
            continue
        yield p


def coverage_plugin(root: Path):
    """Plugin tree layout: <root>/<dataset>/<segment>/<variant>.mp4"""
    counts = defaultdict(Counter)      # dataset -> variant -> n
    segments = defaultdict(set)        # dataset -> {segment}
    for p in _iter_final_mp4s(root):
        rel = p.relative_to(root).parts
        if len(rel) < 3:
            continue
        dataset, segment, variant = rel[0], rel[1], p.stem
        counts[dataset][variant] += 1
        segments[dataset].add(segment)
    return counts, segments


def coverage_guided(root: Path):
    """Guided tree layout:
    <root>/<conditioning>/<variant>/<iteration>/<dataset>/<segment>.mp4"""
    from configs.setting_aliases import normalize_setting
    counts = defaultdict(Counter)      # dataset -> "cond/variant" -> n
    segments = defaultdict(set)
    for p in _iter_final_mp4s(root):
        rel = p.relative_to(root).parts
        if len(rel) < 5:
            continue
        cond, variant, _iteration, dataset = rel[0], rel[1], rel[2], rel[3]
        cond = normalize_setting(cond)   # pre-rename trees: "cinematic" -> "baseline"
        counts[dataset][f"{cond}/{variant}"] += 1
        segments[dataset].add(p.stem)
    return counts, segments


def print_coverage(title, counts, segments, expected):
    print(f"\n  {title}")
    if not counts:
        print("    (nothing found)")
        return
    for dataset in sorted(counts):
        exp = expected.get(dataset)
        n_seg = len(segments[dataset])
        head = f"    {dataset}: {n_seg} segments touched"
        if exp:
            head += f" of {exp} ({n_seg / exp * 100:.1f}%)"
        print(head)
        for arm, n in sorted(counts[dataset].items()):
            bar = ""
            if exp:
                bar = f"  {n / exp * 100:5.1f}%"
            print(f"      {arm:<34} {n:>6}{bar}")


def print_timings(records):
    """Per-arm wall-clock stats from whatever logs survived."""
    ok = [r for r in records if r.get("status") == "ok"
          and r.get("elapsed_s", 0) > 0]
    print("\n  TIMINGS (from surviving logs; relaunches truncate logs, so "
          "these are\n  a sample of the current run, not the full campaign)")
    if not ok:
        print("    (no successful timed runs parsed)")
        return
    by_arm = defaultdict(list)
    for r in ok:
        by_arm[(r.get("dataset"), r.get("variant"))].append(r["elapsed_s"])
    print(f"    {'dataset/variant':<40} {'n':>5} {'median':>9} "
          f"{'mean':>9} {'min':>9} {'max':>9}")
    for (ds, variant), vals in sorted(by_arm.items(),
                                      key=lambda kv: (str(kv[0][0]),
                                                      str(kv[0][1]))):
        print(f"    {f'{ds}/{variant}':<40} {len(vals):>5} "
              f"{statistics.median(vals):>9.1f} "
              f"{statistics.fmean(vals):>9.1f} "
              f"{min(vals):>9.1f} {max(vals):>9.1f}")


def print_errors(records):
    bad = [r for r in records if r.get("status") not in ("ok", None)]
    print(f"\n  ERRORS / NON-OK STATUSES: {len(bad)}")
    if not bad:
        print("    (none)")
        return
    # Group by the leading clause of the message; full text is long.
    groups = Counter()
    for r in bad:
        msg = str(r.get("status", ""))
        groups[msg.split(" — ")[0][:110]] += 1
    for msg, n in groups.most_common():
        print(f"    {n:>5}  {msg}")


def main():
    ap = argparse.ArgumentParser(
        description="Pool cosmos3 fleet logs + output trees into one "
                    "report. Run on a COMPUTE node.")
    ap.add_argument("--output-dir", default="~/OUTPUTS/VideoGeneration",
                    help="Root holding the *_cosmos3 output trees "
                         "(default: %(default)s)")
    ap.add_argument("--logs", action="append", default=[],
                    help="Extra log glob (repeatable). Added to the "
                         "campaign defaults unless --only-logs is given.")
    ap.add_argument("--only-logs", action="store_true",
                    help="Use only --logs globs, ignoring the defaults.")
    ap.add_argument("--tree", choices=["both", "plugin", "guided"],
                    default="both", help="Which output tree(s) to inventory")
    ap.add_argument("--expect", action="append", default=[],
                    metavar="DS=N",
                    help="Override expected segment count, e.g. oops=1439")
    ap.add_argument("--csv", default=None, help="Write parsed runs to CSV")
    ap.add_argument("--json", default=None, help="Write parsed runs to JSON")
    args = ap.parse_args()

    out_root = Path(os.path.expanduser(args.output_dir))
    expected = dict(DEFAULT_EXPECTED)
    for item in args.expect:
        if "=" in item:
            k, v = item.split("=", 1)
            try:
                expected[k.strip()] = int(v)
            except ValueError:
                print(f"  [warn] bad --expect {item!r}", file=sys.stderr)

    print("=" * 78)
    print("  COSMOS3 CAMPAIGN — POOLED REPORT")
    print("=" * 78)
    print(f"  Output root : {out_root}")

    # ---- 1. Coverage from the trees (ground truth) -------------------
    if args.tree in ("both", "plugin"):
        c, s = coverage_plugin(out_root / PLUGIN_TREE)
        print_coverage(f"COVERAGE — {PLUGIN_TREE} (dataset/segment/"
                       f"<variant>.mp4)", c, s, expected)
    if args.tree in ("both", "guided"):
        c, s = coverage_guided(out_root / GUIDED_TREE)
        print_coverage(f"COVERAGE — {GUIDED_TREE} (cond/variant/iter/"
                       f"dataset/<segment>.mp4)", c, s, expected)

    # ---- 2. Timings + errors from the logs ---------------------------
    globs = list(args.logs) if args.only_logs \
        else DEFAULT_LOG_GLOBS + list(args.logs)
    patterns = [os.path.expanduser(g) for g in globs]
    found = sorted({p for g in patterns for p in glob.glob(g)})
    print(f"\n  Logs matched: {len(found)}")
    for p in found:
        print(f"    {p}  ({os.path.getsize(p) / 1e6:.1f} MB)")

    try:
        from scripts.summarize_generation_testing import (
            collect_from_logs, dedupe,
        )
    except ImportError:
        from summarize_generation_testing import (  # type: ignore
            collect_from_logs, dedupe,
        )
    records = dedupe(collect_from_logs(patterns))
    print(f"  Run records parsed: {len(records)}")

    print_timings(records)
    print_errors(records)
    print("\n" + "=" * 78)

    if args.json:
        import json
        Path(os.path.expanduser(args.json)).write_text(
            json.dumps(records, indent=2), encoding="utf-8")
        print(f"  Wrote {args.json}")
    if args.csv:
        import csv
        fields = ["dataset", "segment", "resolution", "variant", "iteration",
                  "elapsed_s", "status", "output", "source"]
        with open(os.path.expanduser(args.csv), "w", newline="",
                  encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(records)
        print(f"  Wrote {args.csv}")


if __name__ == "__main__":
    main()
