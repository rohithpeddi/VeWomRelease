"""
run_coverage — Per-model, per-dataset evaluation-metric coverage checker.

Answers three questions (report-only — it never runs anything itself):

1. **What is cached for each model × dataset?** Reads the generation manifests
   under ``output_dir`` to map every generated video → ``(model, dataset)``,
   locates its cache directory, and checks which perception/VBench steps (1–19)
   have been computed.
2. **What still needs running?** Aggregates the gaps per ``(model, dataset)``.
3. **Complete report.** Prints a per-step coverage table, totals, and the exact
   ``run_tools`` commands to fill every gap (and optionally writes a JSON report).

Dependency-light by design (no torch / model imports) so it runs anywhere.

Usage::

    python -m evaluation.run_coverage --config configs/evaluation/evaluation_utd.yaml
    python -m evaluation.run_coverage --config configs/evaluation/evaluation_utd.yaml --steps 15,16,17,18,19
    python -m evaluation.run_coverage --config configs/evaluation/evaluation_utd.yaml --report-json coverage.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from configs import get_cache_dir, get_output_dir, set_config_path

# ── Step → (display name, required cache stems) ────────────────────────────
# Mirrors evaluation/run_tools.py STEP_CACHE_NAMES (kept in sync manually to
# avoid importing run_tools, which pulls in torch and the model backends).
STEPS: List[Tuple[int, str, List[str]]] = [
    (1,  "VLM Discovery",        ["vlm_discovery"]),
    (2,  "Object Detect+Track",  ["object_detector", "object_tracker"]),
    (3,  "Depth Estimator",      ["depth_estimator"]),
    (4,  "BoxerNet 3D OBBs",     ["boxer_3d_obbs"]),
    (5,  "VitPose Poses",        ["vitpose_poses"]),
    (6,  "Computed Tools",       ["motion_estimator", "spatial_relation",
                                  "contact_detector", "scene_graph_builder"]),
    (7,  "Material Classifier",  ["material_classifier"]),
    (8,  "Point Tracker",        ["point_tracker"]),
    (9,  "Optical Flow",         ["optical_flow_estimator"]),
    (10, "Scene Graph (VLM)",    ["scene_graph_builder_vlm"]),
    (11, "Frame Captioner",      ["frame_captioner"]),
    (12, "Video Captioner",      ["video_captioner"]),
    (13, "Scene Flow",           ["scene_flow_estimator"]),
    (14, "CLIP Features",        ["clip_extractor"]),
    (15, "VBench Consistency",   ["vbench_consistency"]),
    (16, "VBench Quality",       ["vbench_quality"]),
    (17, "VBench Alignment",     ["vbench_alignment"]),
    (18, "VBench Motion",        ["vbench_motion"]),
    (19, "VBench Semantic+Agg",  ["vbench_semantic", "vbench"]),
    (20, "Pixel Metrics (paired)", ["pixel_metrics"]),
    (21, "V-JEPA 2 Embeddings",  ["vjepa2_extractor"]),
]
_STEP_BY_NUM = {n: (name, stems) for n, name, stems in STEPS}

# Steps excluded from the default sweep: step 20 needs
# --original-videos-root and applies only when pixel metrics are wanted —
# check it explicitly with --steps 20.
DEFAULT_EXCLUDED_STEPS = {20}

_MANIFEST_GLOBS = (
    "generation_manifest.json",
    "v2v_generation_manifest.json",
    "anticipation_manifest.json",
)

# ── ANSI styling ───────────────────────────────────────────────────────────
BOLD = "\033[1m"; GREEN = "\033[92m"; YELLOW = "\033[93m"; RED = "\033[91m"
CYAN = "\033[96m"; DIM = "\033[2m"; RESET = "\033[0m"


# ── Manifest → generated-video entries ─────────────────────────────────────

class VideoEntry:
    """One generated video, with its model/dataset and resolved cache dir."""

    def __init__(self, model: str, dataset: str, output_path: Path):
        self.model = model
        self.dataset = dataset
        self.output_path = output_path
        self.stem = output_path.stem
        self.cache_dir: Optional[Path] = None   # resolved later
        self.suffix: str = ""                    # e.g. "", "_original", "_gen_1"

    def base_id(self) -> str:
        h = hashlib.md5(str(self.output_path.resolve()).encode()).hexdigest()[:8]
        return f"{self.stem}_{h}"


def _load_manifest_entries(output_dir: Path) -> List[VideoEntry]:
    """Read all generation manifests under *output_dir* into VideoEntry list."""
    if not output_dir.exists():
        raise FileNotFoundError(
            f"output_dir not found: {output_dir}. The coverage checker needs the "
            f"generation manifests (generation_manifest.json etc.) to map videos "
            f"to (model, dataset)."
        )
    files: List[Path] = []
    for name in _MANIFEST_GLOBS:
        files.extend(output_dir.glob(name))
        files.extend(output_dir.glob(f"**/{name}"))

    entries: List[VideoEntry] = []
    seen: set = set()
    for mf in sorted(set(files)):
        with open(mf, "r", encoding="utf-8") as f:
            rows = json.load(f)
        if not isinstance(rows, list):
            raise ValueError(f"Manifest {mf} is not a JSON array.")
        for row in rows:
            out_path = row.get("output_path")
            if not out_path:
                continue
            model = str(row.get("model", "unknown"))
            dataset = str(row.get("dataset", Path(out_path).parent.name))
            key = (model, dataset, str(out_path))
            if key in seen:
                continue
            seen.add(key)
            entries.append(VideoEntry(model, dataset, Path(out_path)))
    if not entries:
        raise RuntimeError(
            f"No generation-manifest entries with 'output_path' found under "
            f"{output_dir}."
        )
    return entries


# ── Cache resolution ───────────────────────────────────────────────────────

def _resolve_cache_dir(entry: VideoEntry, cache_dir: Path) -> None:
    """Find *entry*'s cache directory (any suffix variant) and set it in place.

    Primary match: ``<base_id>`` or ``<base_id>_<suffix>`` (md5 of the resolved
    output path — what run_tools used). Searched under ``cache_dir`` and any
    dataset subdirectory.
    """
    base = entry.base_id()
    search_roots = [cache_dir]
    ds_root = cache_dir / entry.dataset
    if ds_root.exists():
        search_roots.insert(0, ds_root)

    for root in search_roots:
        if not root.exists():
            continue
        # exact, then suffixed
        exact = root / base
        if exact.is_dir():
            entry.cache_dir = exact
            entry.suffix = ""
            return
        candidates = sorted(d for d in root.iterdir()
                            if d.is_dir() and d.name.startswith(base + "_"))
        if candidates:
            entry.cache_dir = candidates[0]
            entry.suffix = candidates[0].name[len(base):]
            return
    # not found → leave cache_dir = None (nothing cached for this video)


def _step_present(cache_dir: Optional[Path], step_num: int) -> bool:
    """True iff ALL cache stems for *step_num* have valid cache files.

    A cache file is valid if it is non-empty, parseable as JSON, and
    contains meaningful data (a non-empty "data" dict for ToolResult
    wrappers, or at least one substantive key for raw-format files).
    """
    if cache_dir is None:
        return False
    _, stems = _STEP_BY_NUM[step_num]
    return all(_is_valid_cache(cache_dir / f"{stem}.json") for stem in stems)


def _is_valid_cache(path: Path) -> bool:
    """Check if a single cache file is non-empty and contains valid data."""
    if not path.exists():
        return False
    try:
        if path.stat().st_size == 0:
            return False
        with open(path, "r", encoding="utf-8") as f:
            content = json.load(f)
        if not isinstance(content, dict) or len(content) == 0:
            return False
        # ToolResult-wrapped: check "data" is non-empty
        if "data" in content:
            data = content["data"]
            if not isinstance(data, dict) or len(data) == 0:
                return False
        return True
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return False


# ── Coverage computation ─────────────────────────────────────────────────────

def compute_coverage(
    entries: List[VideoEntry], cache_dir: Path, step_nums: List[int],
) -> Dict[Tuple[str, str], Dict]:
    """Return coverage keyed by (model, dataset)."""
    for e in entries:
        _resolve_cache_dir(e, cache_dir)

    cov: Dict[Tuple[str, str], Dict] = {}
    grouped: Dict[Tuple[str, str], List[VideoEntry]] = defaultdict(list)
    for e in entries:
        grouped[(e.model, e.dataset)].append(e)

    for key, group in grouped.items():
        total = len(group)
        step_present: Dict[int, int] = {}
        step_missing: Dict[int, List[VideoEntry]] = defaultdict(list)
        for s in step_nums:
            present = 0
            for e in group:
                if _step_present(e.cache_dir, s):
                    present += 1
                else:
                    step_missing[s].append(e)
            step_present[s] = present
        fully = sum(
            1 for e in group if all(_step_present(e.cache_dir, s) for s in step_nums)
        )
        cov[key] = {
            "total": total,
            "step_present": step_present,
            "step_missing": step_missing,
            "fully_complete": fully,
            "videos": group,
        }
    return cov


# ── Suggested commands ───────────────────────────────────────────────────────

def _suffix_flags(suffix: str) -> str:
    """Translate a cache-dir suffix into run_tools --suffix/--iteration flags."""
    if suffix == "_original":
        return "--suffix original"
    if suffix.startswith("_gen_"):
        it = suffix[len("_gen_"):]
        return f"--suffix gen --iteration {it}"
    return ""


def build_commands(
    cov: Dict[Tuple[str, str], Dict], step_nums: List[int], config: Optional[str],
) -> List[str]:
    """Build run_tools commands to fill the gaps, grouped by (model, dataset,
    video-parent-dir, suffix)."""
    cmds: List[str] = []
    cfg_flag = f" --config {config}" if config else ""

    for (model, dataset), info in sorted(cov.items()):
        # Group missing videos by (parent dir, detected suffix).
        by_group: Dict[Tuple[str, str], set] = defaultdict(set)  # → set of step nums
        suffix_votes: Dict[str, Counter] = defaultdict(Counter)
        for s in step_nums:
            for e in info["step_missing"].get(s, []):
                parent = str(e.output_path.parent)
                by_group[(parent, e.suffix)].add(s)
                suffix_votes[parent][e.suffix] += 1

        for (parent, suffix), steps_needed in sorted(by_group.items()):
            # Prefer the dominant suffix seen among this parent's cached videos.
            dominant = suffix_votes[parent].most_common(1)[0][0] if suffix_votes[parent] else suffix
            steps_csv = ",".join(str(s) for s in sorted(steps_needed))
            sflags = _suffix_flags(dominant)
            sflags = f" {sflags}" if sflags else ""
            cmds.append(
                f"# {model} / {dataset}: {len(steps_needed)} step(s) missing\n"
                f"python -m evaluation.run_tools --video-dir {parent} "
                f"--dataset {dataset}{sflags} --steps {steps_csv}{cfg_flag}"
            )
    return cmds


# ── Reporting ────────────────────────────────────────────────────────────────

def _cell(present: int, total: int, width: int) -> str:
    frac = f"{present}/{total}"
    if total > 0 and present == total:
        return f"{GREEN}{frac:>{width}}{RESET}"
    if present == 0:
        return f"{DIM}{frac:>{width}}{RESET}"
    return f"{YELLOW}{frac:>{width}}{RESET}"


def print_report(cov: Dict[Tuple[str, str], Dict], cache_dir: Path,
                 step_nums: List[int], commands: List[str]) -> None:
    print()
    print(f"{BOLD}{'═' * 78}{RESET}")
    print(f"{BOLD}  Evaluation Metric Coverage  (per model × dataset){RESET}")
    print(f"{BOLD}  Cache: {CYAN}{cache_dir}{RESET}")
    print(f"{BOLD}{'═' * 78}{RESET}")

    total_missing_cells = 0
    for (model, dataset), info in sorted(cov.items()):
        total = info["total"]
        print()
        print(f"{BOLD}  {model}  /  {dataset}{RESET}   "
              f"({total} videos, {info['fully_complete']} fully complete)")
        print(f"  {'Step':>4}  {'Tool':<22}  {'Cached':>10}")
        print(f"  {'─'*4}  {'─'*22}  {'─'*10}")
        for s in step_nums:
            name, _ = _STEP_BY_NUM[s]
            present = info["step_present"][s]
            missing = total - present
            total_missing_cells += missing
            print(f"  {s:>4}  {name:<22}  {_cell(present, total, 10)}")

    print()
    print(f"{BOLD}{'─' * 78}{RESET}")
    n_videos = sum(i["total"] for i in cov.values())
    n_full = sum(i["fully_complete"] for i in cov.values())
    print(f"  {BOLD}Total:{RESET} {n_videos} videos across {len(cov)} model×dataset "
          f"group(s); {n_full} fully complete; "
          f"{total_missing_cells} (video × step) units missing.")

    print()
    print(f"{BOLD}  Suggested commands to fill the gaps:{RESET}")
    if not commands:
        print(f"    {GREEN}Nothing missing — all requested steps are cached.{RESET}")
    else:
        print()
        for c in commands:
            print("    " + c.replace("\n", "\n    "))
    print()
    print(f"{BOLD}{'═' * 78}{RESET}")


def _json_report(cov: Dict[Tuple[str, str], Dict], cache_dir: Path,
                 step_nums: List[int], commands: List[str]) -> dict:
    models: Dict[str, Dict] = defaultdict(dict)
    for (model, dataset), info in cov.items():
        steps_out = {}
        for s in step_nums:
            present = info["step_present"][s]
            steps_out[str(s)] = {
                "tool": _STEP_BY_NUM[s][0],
                "present": present,
                "total": info["total"],
                "missing_videos": [e.stem for e in info["step_missing"].get(s, [])],
            }
        models[model][dataset] = {
            "total_videos": info["total"],
            "fully_complete": info["fully_complete"],
            "steps": steps_out,
        }
    return {
        "cache_dir": str(cache_dir),
        "steps_checked": step_nums,
        "models": models,
        "suggested_commands": commands,
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Per-model, per-dataset evaluation-metric coverage checker (report-only).",
    )
    parser.add_argument("--config", type=str, default=None,
                        help="Path to evaluation config YAML (overrides auto-detection).")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="Cache root (default: from config).")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Generation output dir with manifests (default: from config).")
    parser.add_argument("--steps", type=str, default=None,
                        help="Comma-separated step numbers to check (default: all 1–19). "
                             "E.g. '15,16,17,18,19' for VBench only.")
    parser.add_argument("--report-json", type=Path, default=None,
                        help="Optional path to write the coverage report as JSON.")
    parser.add_argument(
        "--generation-model",
        type=str,
        default=None,
        choices=["wan2.7", "pixverse"],
        help="Closed-source generation model (wan2.7 or pixverse)."
    )
    parser.add_argument(
        "--generation-setting",
        type=str,
        default=None,
        choices=["zero_shot", "detection", "textual_anticipation"],
        help="Generation setting (zero_shot, detection, or textual_anticipation)."
    )
    args = parser.parse_args()

    if args.config:
        set_config_path(args.config)

    # Load and override base config parameters if provided via CLI
    from configs import load_base_config, update_config_segments_root
    cfg = load_base_config()
    if args.generation_model:
        cfg["generation_model"] = args.generation_model
    if args.generation_setting:
        cfg["generation_setting"] = args.generation_setting

    # Re-apply segments_root partitioning in case generation_model was overridden
    update_config_segments_root(cfg)

    cache_dir = args.cache_dir or get_cache_dir()
    output_dir = args.output_dir or get_output_dir()

    if args.steps:
        step_nums = [int(s.strip()) for s in args.steps.split(",")]
        unknown = [s for s in step_nums if s not in _STEP_BY_NUM]
        if unknown:
            print(f"{RED}Unknown step(s): {unknown}. Valid: 1–21.{RESET}")
            sys.exit(1)
    else:
        step_nums = [
            n for n, _, _ in STEPS if n not in DEFAULT_EXCLUDED_STEPS
        ]

    entries = _load_manifest_entries(output_dir)
    cov = compute_coverage(entries, cache_dir, step_nums)
    commands = build_commands(cov, step_nums, args.config)
    print_report(cov, cache_dir, step_nums, commands)

    if args.report_json:
        report = _json_report(cov, cache_dir, step_nums, commands)
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.report_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"  JSON report written to {CYAN}{args.report_json}{RESET}\n")


if __name__ == "__main__":
    main()
