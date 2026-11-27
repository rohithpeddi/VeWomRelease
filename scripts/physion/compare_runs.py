#!/usr/bin/env python
"""One table for every evaluated model, plus the in-training test curves.

    python scripts/physion/compare_runs.py --evals ~/OUTPUTS/PhysionFT/evals \
        --runs ~/OUTPUTS/PhysionFT/runs --models base_v4 sft_lora sft_full rl_lora rl_full

Reads ``evals/<name>/scores.json`` (written by training/physics/infer_qwen3vl.py on the FULL test
set) and ``runs/<run>/test_log.jsonl`` (the in-loop test_mini points).  Prints markdown and
writes ``comparison.json`` next to the evals.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

COLS = [("detect_balanced_acc", "detect bal.acc"), ("category_acc", "category"),
        ("localise_time_hit", "localise"), ("contrast_pair_acc", "pair"),
        ("caption_rougeL", "caption R-L")]
CELLS = ["test-scene", "test-both", "test-gen"]


def fmt(x: Any) -> str:
    return "-" if x is None else ("%.3f" % x if isinstance(x, (int, float)) else str(x))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evals", required=True)
    ap.add_argument("--runs", default=None)
    ap.add_argument("--models", nargs="+", required=True)
    args = ap.parse_args(argv)

    evals = Path(args.evals)
    table: Dict[str, Any] = {}
    lines: List[str] = ["| model | " + " | ".join(c[1] for c in COLS) + " | invalid (loc/pair/verdict) |",
                        "|---" * (len(COLS) + 2) + "|"]
    for name in args.models:
        p = evals / name / "scores.json"
        if not p.exists():
            lines.append("| %s | %s | (not evaluated) |" % (name, " | ".join("-" for _ in COLS)))
            continue
        s = json.loads(p.read_text(encoding="utf-8"))
        h = s.get("headline", {})
        inv = {t: v.get("invalid") for t, v in (s.get("all") or {}).items()}
        table[name] = {"headline": h, "invalid": inv, "meta": s.get("meta"),
                       "by_cell": {c: {t: v for t, v in (s.get(c) or {}).items()} for c in CELLS}}
        lines.append("| %s | %s | %s/%s/%s |" % (
            name, " | ".join(fmt(h.get(k)) for k, _ in COLS),
            fmt(inv.get("salient_one")), fmt(inv.get("contrast")), fmt(inv.get("verdict"))))

    lines.append("")
    lines.append("Per cell (detect bal.acc / localise / caption R-L):")
    for name, t in table.items():
        parts = []
        for c in CELLS:
            v = t["by_cell"].get(c) or {}
            parts.append("%s %s/%s/%s" % (c, fmt((v.get("verdict") or {}).get("balanced_acc")),
                                          fmt((v.get("salient_one") or {}).get("time_hit")),
                                          fmt((v.get("caption") or {}).get("rougeL_f"))))
        lines.append("- %s: %s" % (name, "; ".join(parts)))

    if args.runs:
        lines.append("")
        lines.append("In-training test_mini curves:")
        for run in sorted(Path(args.runs).iterdir()):
            log = run / "test_log.jsonl"
            if not log.exists():
                continue
            pts = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines() if l.strip()]
            lines.append("- %s: %s" % (run.name, "  ".join(
                "s%d[%s]" % (p["step"], ",".join(fmt(p["headline"].get(k)) for k, _ in COLS))
                for p in pts)))
    out = "\n".join(lines)
    print(out)
    (evals / "comparison.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    (evals / "comparison.md").write_text(out + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
