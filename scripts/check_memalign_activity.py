#!/usr/bin/env python3
"""
Verify MemAlign was actually ACTIVE in a generation run.

MemAlign fails soft by design: it logs a warning and generates anyway
when it cannot run (token geometry missing, OOM during the guided
update, diagnose-mode no-op, single-chunk segment with nothing to
retrieve, gate passing zero tokens). A "FULL stack" cell can therefore
be silently indistinguishable from tedio+bachvid — this happened on
captaincook (config note 2026-07-23: the guide-mode probe OOMs and
self-disables). Run this BEFORE attributing any score delta to MemAlign.

Three evidence sources, all optional — pass what you have:

1. --logs GLOB(s): generation log files. Counts, per log:
     - "MemAlign: setup ok (mode=guide, chunk=N, ...)" lines with N >= 1
       (the only setups that can retrieve/guide; chunk 0 only fills
       the bank),
     - OOM self-disables ("OOM during guided update"),
     - inactive/skip warnings (geometry, probe blocks, batched CFG...).
2. --diagnostics DIR: memalign diagnose-mode dumps
   (memalign_chunk*.json). Prints gate_pass_fraction_by_s0 so you can
   see whether the shipped gate_s0 (default 0.55) passes any tokens at
   all — an uncalibrated gate that passes ~0% makes guide mode a no-op.
4. --summary FILE(s): the driver's run-summary JSON, which carries a
   per-segment ``plugin_stats`` record written straight from the
   plugin (attempts / applied / oom per chunk).  This is the only
   source that does not have to infer activity, so prefer it.
   ``--require-active THRESH`` exits 1 when the fraction of
   guide-capable chunks that received an update falls below THRESH.
3. --cell-dir DIR (an ablation cell's dataset dir with the generated
   mp4s): counts multi-chunk segments via the *.chunks sidecar dirs —
   the population MemAlign can affect at all.

Usage (Cluster):
  python scripts/check_memalign_activity.py \
      --logs '~/LOGS/paper_ablation/**/*.log' '~/LOGS/gen_*.out' \
      --diagnostics outputs/memalign_diagnostics \
      --cell-dir ~/OUTPUTS/VideoGeneration/paper_ablation/anticipation_text/tedio+bachvid+memalign/1/captaincook
Exit code 1 when logs were provided and NO guide-capable setup was found
(memalign demonstrably inactive), else 0.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

SETUP_RE = re.compile(
    r"MemAlign: setup ok \(mode=(?P<mode>\w+), chunk=(?P<chunk>\d+)"
)
OOM_RE = re.compile(r"MemAlign: OOM during guided update")
INACTIVE_RE = re.compile(r"MemAlign: (?P<why>[^\n]*?plugin inactive[^\n]*)")
SKIP_RE = re.compile(
    r"MemAlign: (?P<why>(?:batched-CFG|latent shape|captured transformer|"
    r"sequence length)[^\n]*)"
)
NO_MATCH_RE = re.compile(r"MemAlign step \d+: no gated matches")


def scan_log(path: str) -> Counter:
    c: Counter = Counter()
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                m = SETUP_RE.search(line)
                if m:
                    mode, chunk = m.group("mode"), int(m.group("chunk"))
                    c[f"setup_ok_{mode}"] += 1
                    if mode == "guide" and chunk >= 1:
                        c["guide_capable_chunks"] += 1
                    continue
                if OOM_RE.search(line):
                    c["oom_self_disable"] += 1
                elif INACTIVE_RE.search(line):
                    c["inactive_warning"] += 1
                elif SKIP_RE.search(line):
                    c["step_skip_warning"] += 1
                elif NO_MATCH_RE.search(line):
                    c["no_gated_matches_steps"] += 1
    except OSError as e:
        print(f"  ! cannot read {path}: {e}", file=sys.stderr)
    return c


def report_logs(patterns) -> Counter:
    total: Counter = Counter()
    files = []
    for pat in patterns:
        files.extend(sorted(glob.glob(os.path.expanduser(pat),
                                      recursive=True)))
    if not files:
        print("LOGS: no files matched the given globs.", file=sys.stderr)
        return total
    print(f"LOGS — {len(files)} file(s)")
    for p in files:
        c = scan_log(p)
        if not c:
            continue
        total.update(c)
        parts = ", ".join(f"{k}={v}" for k, v in sorted(c.items()))
        print(f"  {os.path.basename(p):60s} {parts}")
    print("  " + "-" * 76)
    print("  TOTAL: " + ", ".join(f"{k}={v}"
                                  for k, v in sorted(total.items())))
    gc = total.get("guide_capable_chunks", 0)
    oom = total.get("oom_self_disable", 0)
    if gc == 0:
        print("  VERDICT: NO guide-capable MemAlign setup (mode=guide, "
              "chunk>=1) found — MemAlign did not influence this run.")
    elif oom:
        print(f"  VERDICT: {gc} guide-capable chunk setups, but "
              f"{oom} OOM self-disables — guidance was PARTIALLY off. "
              f"Compare the two counts per dataset before trusting the "
              f"FULL-stack label.")
    else:
        print(f"  VERDICT: {gc} guide-capable chunk setups, no OOM "
              f"self-disable. MemAlign was live (gate pass rate still "
              f"depends on gate_s0 — see --diagnostics).")
    return total


def report_diagnostics(diag_dir: str, gate_s0: float) -> None:
    d = Path(os.path.expanduser(diag_dir))
    metas = sorted(d.glob("memalign_chunk*.json"))
    if not metas:
        print(f"DIAGNOSTICS: no memalign_chunk*.json under {d}",
              file=sys.stderr)
        return
    print(f"\nDIAGNOSTICS — {len(metas)} chunk dump(s) under {d}")
    print(f"  gate-pass fraction at the shipped gate_s0={gate_s0:g} "
          f"(sigmoid midpoint; ~0 here = guide mode anchors nothing):")
    for p in metas:
        try:
            meta = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            print(f"  ! {p.name}: unreadable ({e})")
            continue
        gp = meta.get("gate_pass_fraction_by_s0", {}) or {}
        # Nearest tabulated s0 to the shipped one.
        near = min(gp, key=lambda k: abs(float(k) - gate_s0)) if gp else None
        frac = gp.get(near) if near else None
        print(f"  {p.name:32s} chunk={meta.get('chunk_idx')} "
              f"mode={meta.get('mode')} bank_chunks={meta.get('bank_chunks')} "
              f"pass@s0~{near}={frac if frac is not None else 'n/a'}")
    print("  (Full s0 grid inside each json — recalibrate gate_s0 from it "
          "if pass fractions are ~0 or ~1.)")


def report_cell(cell_dir: str) -> None:
    d = Path(os.path.expanduser(cell_dir))
    mp4s = [p for p in d.glob("*.mp4") if ".chunks" not in p.name]
    chunk_dirs = list(d.glob("*.chunks"))
    multi = 0
    for cd in chunk_dirs:
        n = len(list(cd.glob("*.mp4")))
        if n >= 2:
            multi += 1
    print(f"\nCELL {d}")
    print(f"  segments (mp4): {len(mp4s)}; .chunks sidecars: "
          f"{len(chunk_dirs)}; multi-chunk (>=2): {multi}")
    if mp4s:
        print(f"  -> MemAlign-eligible fraction (needs >=2 chunks to "
              f"retrieve): {multi}/{len(mp4s)}")
        print("  Single-chunk segments are IDENTICAL to the no-memalign "
              "stack by construction — exclude them (or report them "
              "separately) when measuring the memalign delta.")


def report_summary(paths, require_active):
    """Read plugin_stats out of one or more run-summary JSONs."""
    files = []
    for pat in paths:
        files.extend(sorted(glob.glob(os.path.expanduser(pat),
                                      recursive=True)))
    if not files:
        print(f"\nSUMMARY: no files matched {paths}")
        return None

    seg_total = 0
    seg_eligible = 0
    seg_active = 0
    chunks_capable = 0
    chunks_updated = 0
    chunks_oom = 0
    no_record = 0

    for f in files:
        try:
            with open(f, encoding="utf-8") as fh:
                rows = json.load(fh)
        except Exception as e:  # noqa: BLE001
            print(f"  {f}: unreadable ({e})")
            continue
        if isinstance(rows, dict):
            rows = rows.get("results", [])
        for row in rows:
            if "memalign" not in str(row.get("variant", "")):
                continue
            seg_total += 1
            rec = (row.get("plugin_stats") or {}).get("memalign")
            if not rec:
                no_record += 1
                continue
            capable = [c for c in rec.get("chunks", [])
                       if c.get("chunk", 0) > 0]
            if not capable:
                continue
            seg_eligible += 1
            chunks_capable += len(capable)
            upd = [c for c in capable if c.get("applied", 0) > 0]
            chunks_updated += len(upd)
            chunks_oom += sum(c.get("oom", 0) for c in capable)
            if len(upd) == len(capable):
                seg_active += 1

    print(f"\nSUMMARY ({len(files)} file(s))")
    print(f"  memalign segments:            {seg_total}")
    print(f"  with no plugin_stats record:  {no_record} "
          f"(pre-F2b run — activity UNKNOWN, not proven)")
    print(f"  guide-eligible (>=2 chunks):  {seg_eligible}")
    print(f"  fully active segments:        {seg_active}")
    print(f"  guide-capable chunks:         {chunks_capable}")
    print(f"  ... that got an update:       {chunks_updated}")
    print(f"  ... that OOMed:               {chunks_oom}")
    if not chunks_capable:
        print("  -> no guide-capable chunk in this run; coverage "
              "is undefined, NOT satisfied.")
        return 0.0
    frac = chunks_updated / chunks_capable
    print(f"  -> chunk coverage: {frac:.3f}")
    if require_active is not None:
        verdict = "PASS" if frac >= require_active else "FAIL"
        print(f"  -> --require-active {require_active}: {verdict}")
    return frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="*", default=[],
                    help="Log-file globs (** supported).")
    ap.add_argument("--diagnostics", default=None,
                    help="memalign diagnose-dump dir "
                         "(outputs/memalign_diagnostics).")
    ap.add_argument("--summary", nargs="*", default=[],
                    help="Run-summary JSON glob(s) carrying "
                         "per-segment plugin_stats.")
    ap.add_argument("--require-active", type=float, default=None,
                    help="Fail (exit 1) when the fraction of "
                         "guide-capable chunks that received an "
                         "update is below this (e.g. 0.95).")
    ap.add_argument("--cell-dir", default=None,
                    help="One ablation cell's dataset dir (the generated "
                         "mp4 tree) for chunk-count stats.")
    ap.add_argument("--gate-s0", type=float, default=0.55,
                    help="Shipped similarity-gate midpoint to look up in "
                         "the diagnostics grid (default 0.55).")
    args = ap.parse_args()

    if not (args.logs or args.diagnostics or args.cell_dir
            or args.summary):
        print("Nothing to do — pass --summary, --logs, --diagnostics "
              "and/or --cell-dir.", file=sys.stderr)
        return 2

    totals = report_logs(args.logs) if args.logs else Counter()
    if args.diagnostics:
        report_diagnostics(args.diagnostics, args.gate_s0)
    if args.cell_dir:
        report_cell(args.cell_dir)

    frac = None
    if args.summary:
        frac = report_summary(args.summary, args.require_active)

    if args.require_active is not None:
        if frac is None:
            print("--require-active needs --summary with a run that "
                  "recorded plugin_stats.", file=sys.stderr)
            return 2
        if frac < args.require_active:
            return 1
    if args.logs and totals.get("guide_capable_chunks", 0) == 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
