#!/usr/bin/env python3
"""
Summarize Generation-Testing Runs.

Consumes run records from any mix of:

1. ``TIMING | variant=... | ... | elapsed_s=... | status=...`` lines
   emitted by ``run_plugin_ablation.py`` (pass logs via ``--logs``);
2. legacy ``[variant ] 1234.5s → /path.mp4`` progress lines in the same
   logs (older runs that predate the TIMING line);
3. ``summary.json`` files under the generation-testing output tree
   (``<root>/<variant>/<iteration>/summary.json``).

and prints, per (dataset, segment), a table of every variant/iteration
with wall-clock time and overhead relative to the fastest baseline run
of that segment.

Pure stdlib — runs anywhere (no torch needed).

Usage::

    # On the cluster: tree + all nohup logs in the repo root
    python scripts/summarize_generation_testing.py \
        configs/generation/generation_pragya_wan.yaml \
        --logs "gen_*.log" --logs "gen_testing.o*"

    # Explicit tree root, no config needed
    python scripts/summarize_generation_testing.py \
        --root /path/to/OUTPUTS/VideoWorldOODCache/generation_testing

    # Machine-readable export
    python scripts/summarize_generation_testing.py --root ... --json runs.json
"""

import argparse
import glob
import json
import re
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

# TIMING | variant=x | dataset=y | segment=z | iteration=1 | res=832x480 |
#   elapsed_s=12.34 | output=/p.mp4 | status=ok...
# (res is optional for logs from before it was added)
_TIMING_RE = re.compile(
    r"^TIMING \| variant=(?P<variant>\S+) \| dataset=(?P<dataset>\S+) \| "
    r"segment=(?P<segment>\S+) \| iteration=(?P<iteration>\S+) \| "
    r"(?:res=(?P<res>\S+) \| )?"
    r"elapsed_s=(?P<elapsed>[\d.]+) \| output=(?P<output>\S+) \| "
    r"status=(?P<status>.*)$")

#      [tedio    ] 4528.4s → /.../generation_testing/tedio/1/captaincook/seg.mp4
_BRACKET_RE = re.compile(
    r"^\s*\[(?P<variant>[\w+]+)\s*\]\s+(?P<elapsed>[\d.]+)s\s+→\s+"
    r"(?P<output>\S+\.mp4)\s*$")


def _record(variant, dataset, segment, iteration, elapsed, status,
            output, source, resolution=None):
    try:
        iteration = int(iteration)
    except (TypeError, ValueError):
        iteration = None
    return {
        "variant": variant, "dataset": dataset, "segment": segment,
        "iteration": iteration, "elapsed_s": round(float(elapsed), 2),
        "status": status, "output": output, "source": source,
        "resolution": resolution,
    }


def _from_bracket_path(m):
    """Recover (variant, iteration, dataset, segment) from a method-layout
    output path: .../<variant>/<iteration>/<dataset>/<segment>.mp4"""
    parts = Path(m.group("output")).parts
    if len(parts) >= 4 and parts[-3].isdigit():
        return _record(m.group("variant"), parts[-2], Path(parts[-1]).stem,
                       parts[-3], m.group("elapsed"), "ok",
                       m.group("output"), "log-bracket")
    # segment layout: .../<dataset>/<segment>/<variant>.mp4
    if len(parts) >= 3:
        return _record(m.group("variant"), parts[-3], parts[-2], None,
                       m.group("elapsed"), "ok", m.group("output"),
                       "log-bracket")
    return None


def collect_from_logs(patterns):
    records = []
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            try:
                text = Path(path).read_text(encoding="utf-8",
                                            errors="replace")
            except OSError as e:
                print(f"  [warn] cannot read {path}: {e}", file=sys.stderr)
                continue
            for line in text.splitlines():
                m = _TIMING_RE.match(line.strip("\r"))
                if m:
                    records.append(_record(
                        m.group("variant"), m.group("dataset"),
                        m.group("segment"), m.group("iteration"),
                        m.group("elapsed"), m.group("status").strip(),
                        m.group("output"), "log-timing", m.group("res")))
                    continue
                m = _BRACKET_RE.match(line.strip("\r"))
                if m:
                    rec = _from_bracket_path(m)
                    if rec:
                        records.append(rec)
    return records


def collect_from_tree(root):
    records = []
    root = Path(root)
    if not root.is_dir():
        return records
    # rglob: per-iteration summaries live at <variant>/<iter>/summary.json,
    # possibly under a nested group dir (e.g. lowres_480x272/...); the
    # root-level summary.json (all variants of the last run) also matches
    # and is merged — dedupe keeps one record per run.
    # summary.json, summary_shard0of2.json, root summary_<timestamp>.json …
    for summary in sorted(root.rglob("summary*.json")):
        try:
            rows = json.loads(summary.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            print(f"  [warn] bad {summary}: {e}", file=sys.stderr)
            continue
        if not isinstance(rows, list):
            continue
        for r in rows:
            if not isinstance(r, dict) or "variant" not in r:
                continue
            records.append(_record(
                r.get("variant"), r.get("dataset"), r.get("segment"),
                r.get("iteration"), r.get("elapsed_s", 0),
                r.get("status", "?"), r.get("output", ""),
                "summary-json", r.get("resolution")))
    return records


# summary.json is authoritative; TIMING lines next; bracket lines last.
_SOURCE_RANK = {"summary-json": 0, "log-timing": 1, "log-bracket": 2}


def dedupe(records):
    best = {}
    for r in records:
        key = (r["variant"], r["iteration"], r["dataset"], r["segment"],
               r["resolution"])
        cur = best.get(key)
        if cur is None or (_SOURCE_RANK[r["source"]]
                           < _SOURCE_RANK[cur["source"]]):
            best[key] = r
    return list(best.values())


def print_report(records):
    if not records:
        print("No run records found. Pass --logs and/or --root.")
        return
    by_seg = {}
    for r in records:
        key = (r["dataset"], r["segment"], r["resolution"] or "?")
        by_seg.setdefault(key, []).append(r)

    print("=" * 76)
    print("  GENERATION TESTING — RUN SUMMARY")
    print("=" * 76)
    for (ds, seg, res), rows in sorted(by_seg.items()):
        baselines = [r["elapsed_s"] for r in rows
                     if r["variant"] == "baseline" and r["elapsed_s"] > 0
                     and r["status"] == "ok"]
        # Fastest baseline = warm-model reference (the first-ever run pays
        # model warm-up, inflating it).
        base = min(baselines) if baselines else None
        print(f"\n  {ds}/{seg} @ {res}"
              + (f"   (baseline ref: {base:.0f}s)" if base else ""))
        print(f"    {'variant':<28} {'iter':>4} {'time(s)':>9} "
              f"{'overhead':>9}  status")
        for r in sorted(rows, key=lambda x: (x["variant"], x["iteration"]
                                             or 0)):
            oh = ""
            if base and r["variant"] != "baseline" and r["elapsed_s"] > 0 \
                    and r["status"] == "ok":
                oh = f"{(r['elapsed_s'] - base) / base * 100:+.0f}%"
            it = r["iteration"] if r["iteration"] is not None else "?"
            print(f"    {r['variant']:<28} {it:>4} {r['elapsed_s']:>9.1f} "
                  f"{oh:>9}  {r['status']}")
    n_err = sum(1 for r in records if r["status"] != "ok")
    print(f"\n  {len(records)} runs total, {n_err} failed.")
    print("=" * 76)


def main():
    parser = argparse.ArgumentParser(
        description="Summarize generation-testing runs from logs and the "
                    "output tree.")
    parser.add_argument("config", nargs="?", default=None,
                        help="Generation config YAML (used to locate "
                             "<output_dir>/generation_testing)")
    parser.add_argument("--logs", action="append", default=[],
                        help="Glob of log files to parse (repeatable), "
                             "e.g. --logs 'gen_*.log'")
    parser.add_argument("--root", default=None,
                        help="generation_testing tree root (overrides "
                             "config lookup)")
    parser.add_argument("--subdir", default="generation_testing",
                        help="Subdir of output_dir holding the tree")
    parser.add_argument("--json", default=None, metavar="PATH",
                        help="Also write all records as JSON")
    parser.add_argument("--csv", default=None, metavar="PATH",
                        help="Also write all records as CSV")
    args = parser.parse_args()

    root = args.root
    if root is None and (args.config or not args.logs):
        try:
            from configs import load_base_config, set_config_path
            if args.config:
                set_config_path(args.config)
            cfg = load_base_config()
            if cfg.get("output_dir"):
                root = str(Path(cfg["output_dir"]) / args.subdir)
        except Exception as e:
            print(f"  [warn] could not resolve output_dir from config: {e}",
                  file=sys.stderr)

    records = collect_from_logs(args.logs)
    if root:
        records += collect_from_tree(root)
    records = dedupe(records)
    records.sort(key=lambda r: (r["dataset"], r["segment"], r["variant"],
                                r["iteration"] or 0))

    print_report(records)

    if args.json:
        Path(args.json).write_text(json.dumps(records, indent=2),
                                   encoding="utf-8")
        print(f"  Wrote {args.json}")
    if args.csv:
        import csv
        fields = ["dataset", "segment", "resolution", "variant",
                  "iteration", "elapsed_s", "status", "output", "source"]
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(records)
        print(f"  Wrote {args.csv}")


if __name__ == "__main__":
    main()
