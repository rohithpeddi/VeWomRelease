"""
Summarize Early Detection / Anticipation runs from their nohup logs + outputs.

Scans the per-GPU launch logs written by the 8-GPU pattern::

    {model}_{earlydet|anticipation}_{zeroshot|agent}_gpu{N}_{YYYYMMDD_HHMMSS}.log

joins them with the prediction JSONs under the output root, and prints:

  1. coverage matrix   — JSONs on disk per model x (pipeline, mode) vs expected
  2. latest-run status — FINISHED / RUNNING / STALLED, progress, DONE line
  3. error taxonomy    — known failure modes counted per latest log
  4. top error signatures — normalized, for diagnosing NEW failure modes fast
  5. throughput        — seg/min + rough ETA for running jobs
  6. thinking-cache counts (the detection -> anticipation handoff)
  7. suggested actions — backfill commands + fix hints per known signature

Stdlib-only (no torch/yaml) so it runs on a login node's bare python3.

Usage::

    python scripts/pipeline_status.py                          # cwd logs, default output root
    python scripts/pipeline_status.py --log-dir ~/CODE/VideoWorldModelsOOD \
        --output-root ~/OUTPUTS/VideoWorldOODAnticipation
    python scripts/pipeline_status.py --json status.json       # machine-readable dump
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_MODELS = [
    "qwen25_vl_7b", "qwen3vl_30b_a3b", "keyevl", "internvl35",
    "internvl", "llava_ov", "ovis", "kimikvl_a3b",
]

#: log-kind -> (output method prefix, entry-point script)
KINDS = {
    "earlydet": ("detection", "scripts/run_early_detection.py"),
    "anticipation": ("anticipation", "scripts/run_anticipation.py"),
}
#: log-mode token -> output method directory name
MODES = {"zeroshot": "zero_shot", "agent": "agent"}

_LOG_RE = re.compile(
    r"^(?P<model>.+?)_(?P<kind>earlydet|anticipation)_(?P<mode>zeroshot|agent)"
    r"_gpu(?P<gpu>\d+)_(?P<ts>\d{8}_\d{6})\.log$"
)
_DONE_RE = re.compile(r"DONE\s+processed=(\d+) skipped=(\d+) errors=(\d+)")
_PROGRESS_RE = re.compile(r"\[(\d+)/(\d+)\]")
_SEGTOTAL_RE = re.compile(
    r"(detection|anticipation)/(zero_shot|agent)/([\w.\-]+)/(\w+): (\d+) segments"
)
_FINISHED_TS_RE = re.compile(
    r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\][^\n]*\[\d+/\d+\] Finished "
)
#: console-format line (dedupes the dual console+file handlers in one log)
_CONSOLE_RE = re.compile(r"^\d{2}:\d{2}:\d{2} \[")
_CONSOLE_ERR_SIG_RE = re.compile(
    r"^\d{2}:\d{2}:\d{2} \[ERROR\].*?ERROR (\S+\.json): (.{0,140})"
)

#: known failure-mode markers -> (short name, fix hint)
MARKERS = {
    "weights_missing": (
        "Model weights not found",
        "weights path mismatch — run: bash setup/check_vlm_weights.sh --apply",
    ),
    "empty_image": (
        "multi_modal_data['image'] is empty",
        "pre-fix vLLM backend — pull the _build_vllm_input fix (omit empty image modality)",
    ),
    "overflow": (
        "longer than the maximum model length",
        "context overflow — lower vlm_overrides.<model>.vllm_kwargs.mm_processor_kwargs."
        "max_dynamic_patch (InternVL) or frames.max_frames_per_query",
    ),
    "oom": (
        "out of memory",
        "GPU OOM — lower parallel.num_workers / max_batch, or raise gpu_memory_utilization",
    ),
    "json_parse_fail": (
        "Failed to parse JSON from response",
        "model JSON non-compliance (e.g. keyevl <analysis> preamble) — re-run retries; "
        "persistent tail needs a prompt-level fix",
    ),
    "str_attr_bug": (
        "'str' object has no attribute",
        "schema parse bug — VLM returned a bare string where an object was expected "
        "(needs a from_dict string-tolerance fix)",
    ),
    "capacity_fallback": (
        "chunking to the",
        "capacity fallback engaged (informational — calls were auto-chunked)",
    ),
    "cache_missing": (
        "context_tool_cache_root",
        "PNR-truncated tool cache missing/unset — build with "
        "scripts/create_context_tool_cache.py",
    ),
    "detection_cache_missing": (
        "detection cache",
        "run run_early_detection.py first (same mode), or set "
        "forecast.run_detection_if_missing: true",
    ),
}


# ──────────────────────────────────────────────────────────────────────
#  Log parsing
# ──────────────────────────────────────────────────────────────────────

def parse_log_name(name: str) -> Optional[Dict[str, str]]:
    m = _LOG_RE.match(name)
    return m.groupdict() if m else None


def analyze_log(path: Path) -> Dict[str, Any]:
    """Single pass over one log; returns counters, progress, DONE, timestamps."""
    info: Dict[str, Any] = {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "mtime": path.stat().st_mtime,
        "done": None,                # (processed, skipped, errors)
        "last_progress": None,       # (i, N)
        "seg_totals": {},            # (method, model, dataset) -> N
        "finished_count": 0,
        "finished_first_ts": None,
        "finished_last_ts": None,
        "segment_errors": 0,         # console-format "ERROR <file>.json" lines
        "markers": {k: 0 for k in MARKERS},
        "error_signatures": Counter(),
    }
    marker_console = {k: 0 for k in MARKERS}
    marker_any = {k: 0 for k in MARKERS}

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            is_console = bool(_CONSOLE_RE.match(line))

            for key, (needle, _hint) in MARKERS.items():
                if needle in line:
                    marker_any[key] += 1
                    if is_console:
                        marker_console[key] += 1

            if "] Finished " in line:
                info["finished_count"] += 1 if is_console else 0
                m = _FINISHED_TS_RE.search(line)
                if m:
                    ts = m.group(1)
                    if info["finished_first_ts"] is None:
                        info["finished_first_ts"] = ts
                    info["finished_last_ts"] = ts

            m = _CONSOLE_ERR_SIG_RE.match(line)
            if m:
                info["segment_errors"] += 1
                sig = re.sub(r"ood_[a-z0-9_]+", "<vid>", m.group(2)).strip()
                sig = re.sub(r"\d+", "<n>", sig)
                info["error_signatures"][sig] += 1

            m = _DONE_RE.search(line)
            if m:
                info["done"] = tuple(int(x) for x in m.groups())

            m = _SEGTOTAL_RE.search(line)
            if m:
                method, mode, model, dataset, n = m.groups()
                info["seg_totals"][(f"{method}/{mode}", model, dataset)] = int(n)

            for m in _PROGRESS_RE.finditer(line):
                info["last_progress"] = (int(m.group(1)), int(m.group(2)))

    # Dedupe dual-handler double counting: prefer console-only counts; raw
    # traceback lines have no console prefix, so fall back to ceil(any/2).
    for key in MARKERS:
        info["markers"][key] = (
            marker_console[key] if marker_console[key] else (marker_any[key] + 1) // 2
        )
    info["error_signatures"] = dict(info["error_signatures"].most_common(10))
    return info


def log_status(info: Dict[str, Any], recent_min: float) -> str:
    if info["done"] is not None:
        return "FINISHED"
    age_min = (time.time() - info["mtime"]) / 60.0
    return f"RUNNING({age_min:.0f}m)" if age_min < recent_min else f"STALLED({age_min:.0f}m)"


def throughput(info: Dict[str, Any]) -> Optional[float]:
    """Processed segments per minute, from full-date Finished timestamps."""
    first, last, n = info["finished_first_ts"], info["finished_last_ts"], info["finished_count"]
    if not first or not last or n < 2:
        return None
    fmt = "%Y-%m-%d %H:%M:%S"
    span = (datetime.strptime(last, fmt) - datetime.strptime(first, fmt)).total_seconds()
    return (n - 1) / span * 60.0 if span > 0 else None


# ──────────────────────────────────────────────────────────────────────
#  Output-directory scanning
# ──────────────────────────────────────────────────────────────────────

def count_jsons(d: Path) -> int:
    return sum(1 for _ in d.glob("*.json")) if d.is_dir() else 0


def scan_outputs(output_root: Path, models: List[str], datasets: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"methods": {}, "thinking": {}}
    for method in ("detection/zero_shot", "detection/agent",
                   "anticipation/zero_shot", "anticipation/agent"):
        per_model = {}
        for m in models:
            per_model[m] = {ds: count_jsons(output_root / method / m / ds)
                            for ds in datasets}
        out["methods"][method] = per_model
    for ns in ("detection/zero_shot", "detection/agent", "anticipation/agent"):
        root = output_root / "thinking" / ns
        out["thinking"][ns] = (
            sum(1 for _ in root.rglob("*.json")) if root.is_dir() else 0
        )
    return out


# ──────────────────────────────────────────────────────────────────────
#  Report assembly
# ──────────────────────────────────────────────────────────────────────

def build_report(args) -> Dict[str, Any]:
    log_dir = Path(args.log_dir).expanduser()
    output_root = Path(args.output_root).expanduser()
    models = args.models.split(",") if args.models else DEFAULT_MODELS
    datasets = args.datasets.split(",")

    # Group logs: (kind, mode, model) -> [entries sorted newest first]
    groups: Dict[tuple, List[Dict[str, Any]]] = {}
    for p in sorted(log_dir.glob("*.log")):
        meta = parse_log_name(p.name)
        if not meta or meta["model"] not in models:
            continue
        groups.setdefault((meta["kind"], meta["mode"], meta["model"]), []).append(
            {"meta": meta, "path": p}
        )
    for entries in groups.values():
        entries.sort(key=lambda e: e["meta"]["ts"], reverse=True)

    # Analyze the LATEST log per combo (history kept as names only).
    latest: Dict[tuple, Dict[str, Any]] = {}
    for key, entries in groups.items():
        info = analyze_log(entries[0]["path"])
        info["launched"] = entries[0]["meta"]["ts"]
        info["gpu"] = entries[0]["meta"]["gpu"]
        info["history"] = [e["path"].name for e in entries[1:]]
        info["status"] = log_status(info, args.recent_min)
        info["rate_seg_per_min"] = throughput(info)
        latest[key] = info

    # Expected totals per (model, dataset): max seen across all latest logs.
    expected: Dict[tuple, int] = {}
    for info in latest.values():
        for (_method, model, dataset), n in info["seg_totals"].items():
            expected[(model, dataset)] = max(expected.get((model, dataset), 0), n)

    outputs = scan_outputs(output_root, models, datasets) if output_root.is_dir() else None

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "log_dir": str(log_dir),
        "output_root": str(output_root),
        "models": models,
        "datasets": datasets,
        "expected": {f"{m}/{d}": n for (m, d), n in expected.items()},
        "latest": {"/".join(k): v for k, v in latest.items()},
        "outputs": outputs,
    }


def _expected_total(report: Dict[str, Any], model: str) -> Optional[int]:
    vals = [n for key, n in report["expected"].items()
            if key.startswith(f"{model}/")]
    return sum(vals) if vals else None


def suggest_actions(report: Dict[str, Any], config: str) -> List[str]:
    actions: List[str] = []
    outputs = report["outputs"]
    for kind, (method_prefix, script) in KINDS.items():
        for mode_tok, mode_dir in MODES.items():
            method = f"{method_prefix}/{mode_dir}"
            combo_logs = {k: v for k, v in report["latest"].items()
                          if k.startswith(f"{kind}/{mode_tok}/")}
            if not combo_logs:
                actions.append(f"[{method}] not launched yet (no logs).")
                continue
            for key, info in combo_logs.items():
                model = key.split("/", 2)[2]
                exp = _expected_total(report, model)
                have = None
                if outputs and exp:
                    have = sum(outputs["methods"][method][model].values())
                    missing = exp - have
                    if missing > 0 and info["status"] == "FINISHED":
                        actions.append(
                            f"[{method}/{model}] {missing} segment(s) missing — backfill: "
                            f"python {script} --config {config} "
                            f"--mode {mode_dir} --models {model}"
                        )
                if info["status"].startswith("STALLED"):
                    actions.append(
                        f"[{method}/{model}] process looks dead mid-run — "
                        f"inspect: tail -40 {Path(info['path']).name}"
                    )
                for mk, cnt in info["markers"].items():
                    if cnt > 0 and mk != "capacity_fallback":
                        actions.append(
                            f"[{method}/{model}] {mk} x{cnt}: {MARKERS[mk][1]}"
                        )
    return actions


# ──────────────────────────────────────────────────────────────────────
#  Printing
# ──────────────────────────────────────────────────────────────────────

def print_report(report: Dict[str, Any], config: str, top_sig: int) -> None:
    models = report["models"]
    print(f"# Pipeline status  ({report['generated_at']})")
    print(f"  logs: {report['log_dir']}   outputs: {report['output_root']}")

    # 1. Coverage matrix
    print("\n## 1. Coverage (prediction JSONs on disk / expected)")
    outputs = report["outputs"]
    if outputs is None:
        print("  (output root not found — skipped)")
    else:
        hdr = f"  {'MODEL':<17}" + "".join(
            f"{m:>16}" for m in ("det/zero_shot", "det/agent", "ant/zero_shot", "ant/agent"))
        print(hdr)
        for model in models:
            exp = _expected_total(report, model)
            row = f"  {model:<17}"
            for method in ("detection/zero_shot", "detection/agent",
                           "anticipation/zero_shot", "anticipation/agent"):
                have = sum(outputs["methods"][method][model].values())
                cell = str(have)
                if exp:
                    cell += " OK" if have >= exp else f"(-{exp - have})"
                row += f"{cell:>16}"
            print(row)
        if report["expected"]:
            totals = ", ".join(f"{k}={v}" for k, v in sorted(report["expected"].items())
                               if k.startswith(models[0]))
            print(f"  expected per model: {totals}")

    # 2. Latest-run status
    print("\n## 2. Latest run per (pipeline, mode, model)")
    for kind in KINDS:
        for mode_tok in MODES:
            rows = [(k.split("/", 2)[2], v) for k, v in report["latest"].items()
                    if k.startswith(f"{kind}/{mode_tok}/")]
            if not rows:
                continue
            print(f"  --- {kind} / {mode_tok} ---")
            print(f"  {'MODEL':<17}{'LAUNCHED':<15}{'STATUS':<14}{'PROGRESS':<13}"
                  f"{'SEG-ERRS':<9}{'RATE':<10}DONE")
            for model, info in sorted(rows):
                prog = ("[%d/%d]" % info["last_progress"]) if info["last_progress"] else "-"
                done = ("p=%d s=%d e=%d" % info["done"]) if info["done"] else ""
                rate = (f"{info['rate_seg_per_min']:.1f}/min"
                        if info["rate_seg_per_min"] else "-")
                launched = info["launched"][4:8] + " " + info["launched"][9:13]
                print(f"  {model:<17}{launched:<15}{info['status']:<14}{prog:<13}"
                      f"{info['segment_errors']:<9}{rate:<10}{done}")

    # 3. Error taxonomy
    print("\n## 3. Error taxonomy (latest logs; known failure modes)")
    any_marker = False
    for key, info in sorted(report["latest"].items()):
        hits = {k: v for k, v in info["markers"].items() if v > 0}
        if hits:
            any_marker = True
            print(f"  {key:<44} " + "  ".join(f"{k}={v}" for k, v in hits.items()))
    if not any_marker:
        print("  (none detected)")

    # 4. Top error signatures
    print("\n## 4. Top error signatures (normalized; new failure modes show up here)")
    any_sig = False
    for key, info in sorted(report["latest"].items()):
        for sig, cnt in list(info["error_signatures"].items())[:top_sig]:
            any_sig = True
            print(f"  {key:<44} x{cnt:<6} {sig}")
    if not any_sig:
        print("  (none)")

    # 5. Thinking cache
    if outputs:
        print("\n## 5. ThinkingCache (detection -> anticipation handoff)")
        for ns, n in outputs["thinking"].items():
            print(f"  thinking/{ns:<24} {n} files")

    # 6. Suggested actions
    print("\n## 6. Suggested actions")
    actions = suggest_actions(report, config)
    if actions:
        for a in actions:
            print(f"  - {a}")
    else:
        print("  - nothing to do: all runs complete and clean")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--log-dir", default=".", help="Directory of nohup launch logs.")
    ap.add_argument("--output-root",
                    default="~/OUTPUTS/VideoWorldOODAnticipation",
                    help="Anticipation output root (predictions + thinking).")
    ap.add_argument("--models", default=None,
                    help="Comma-separated model keys (default: the 8 standard).")
    ap.add_argument("--datasets", default="oops,captaincook")
    ap.add_argument("--config", default="configs/anticipation/config_pragya.yaml",
                    help="Config path used in suggested backfill commands.")
    ap.add_argument("--recent-min", type=float, default=5.0,
                    help="Log mtime age (minutes) below which a run counts as RUNNING.")
    ap.add_argument("--top-sig", type=int, default=3,
                    help="Error signatures shown per run.")
    ap.add_argument("--json", default=None, metavar="PATH",
                    help="Also write the full machine-readable report to PATH.")
    args = ap.parse_args()

    report = build_report(args)
    if not report["latest"]:
        print(f"No matching logs in {report['log_dir']} "
              f"(expected {{model}}_{{earlydet|anticipation}}_{{zeroshot|agent}}_gpu*.log)")
        sys.exit(1)
    print_report(report, args.config, args.top_sig)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\nJSON report written to {args.json}")


if __name__ == "__main__":
    main()
