"""
evaluation_progress — Report evaluation pipeline progress across datasets.

Scans the cache directory and reports how many videos have completed
each tool step, both per-dataset and overall.  Validates that cache
files are non-empty and contain valid JSON with meaningful data —
empty or corrupt files are flagged (and optionally auto-deleted).

Usage:
    python -m evaluation.evaluation_progress
    python -m evaluation.evaluation_progress --config configs/evaluation/evaluation_pragya.yaml
    python -m evaluation.evaluation_progress --cache-dir /path/to/VideoWorldOODCache
    python -m evaluation.evaluation_progress --cleanup          # delete empty/corrupt caches
    python -m evaluation.evaluation_progress --detailed         # per-video breakdown
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from tqdm import tqdm

from configs import load_base_config, get_cache_dir, set_config_path


# ── Tool cache files per step (in pipeline order) ──────────────────────
# Maps step number → (display name, cache file stem)
TOOL_STEPS: List[Tuple[int, str, str]] = [
    (1,  "VLM Discovery",           "vlm_discovery"),
    (2,  "Object Detector",         "object_detector"),
    (2,  "Object Tracker",          "object_tracker"),
    (3,  "Depth Estimator",         "depth_estimator"),
    (4,  "BoxerNet 3D OBBs",        "boxer_3d_obbs"),
    (5,  "VitPose Poses",           "vitpose_poses"),
    (6,  "Motion Estimator",        "motion_estimator"),
    (6,  "Spatial Relation",        "spatial_relation"),
    (6,  "Contact Detector",        "contact_detector"),
    (6,  "Scene Graph Builder",     "scene_graph_builder"),
    (7,  "Material Classifier",     "material_classifier"),
    (8,  "Point Tracker",           "point_tracker"),
    (9,  "Optical Flow",            "optical_flow_estimator"),
    (10, "Scene Graph (VLM)",       "scene_graph_builder_vlm"),
    (11, "Frame Captioner",         "frame_captioner"),
    (12, "Video Captioner",         "video_captioner"),
    (13, "Scene Flow (ZeroMSF)",    "scene_flow_estimator"),
    (14, "CLIP Features",           "clip_extractor"),
    (15, "VBench Consistency",      "vbench_consistency"),
    (16, "VBench Quality",          "vbench_quality"),
    (17, "VBench Alignment",        "vbench_alignment"),
    (18, "VBench Motion",           "vbench_motion"),
    (19, "VBench Semantic",         "vbench_semantic"),
    (19, "VBench Aggregate",        "vbench"),
    (21, "V-JEPA 2 Embeddings",     "vjepa2_extractor"),
]
# NOTE: step 20 (pixel_metrics) is deliberately absent — it exists only
# for generated sets scored against originals; listing it here would mark
# every original cache incomplete. Check it with run_coverage --steps 20.

# All unique cache file stems (for "all tools done" check)
ALL_TOOL_STEMS = [stem for _, _, stem in TOOL_STEPS]

# Cache stems that use the raw dict format (no ToolResult wrapper)
# These store data directly at the root level, not under a "data" key.
_RAW_FORMAT_STEMS = {"vlm_discovery", "boxer_3d_obbs"}


# ── Cache file validation ──────────────────────────────────────────────

def _is_valid_cache_file(path: Path) -> bool:
    """Check if a cache file is non-empty and contains valid JSON with data.

    A cache file is considered valid if:
    1. It exists and has size > 0
    2. It can be parsed as valid JSON
    3. The parsed JSON contains meaningful content:
       - For ToolResult-wrapped files: has a non-empty "data" dict
       - For raw-format files (vlm_discovery, boxer_3d_obbs): has at
         least one key with a non-empty value

    Returns *False* for missing, empty, corrupt, or data-less files.
    """
    if not path.exists():
        return False

    # Check file size first (fast path for empty files)
    try:
        if path.stat().st_size == 0:
            return False
    except OSError:
        return False

    # Parse JSON
    try:
        with open(path, "r", encoding="utf-8") as f:
            content = json.load(f)
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return False

    if not isinstance(content, dict):
        return False

    # Determine the format from the stem
    stem = path.stem

    # ToolResult-wrapped format: {"tool_name": ..., "data": {...}, ...}
    if "data" in content:
        data = content["data"]
        if not isinstance(data, dict) or len(data) == 0:
            return False
        return True

    # Raw format (vlm_discovery, boxer_3d_obbs, or unknown):
    # Must have at least one key with a non-trivial value
    if stem in _RAW_FORMAT_STEMS or "data" not in content:
        # Accept if the dict itself has substantive keys
        if len(content) == 0:
            return False
        # Check that at least one value is non-empty
        for v in content.values():
            if isinstance(v, (dict, list)):
                if len(v) > 0:
                    return True
            elif v is not None:
                return True
        # All values were empty containers or None
        return False

    return False


def _classify_cache_file(path: Path) -> str:
    """Classify a cache file as 'valid', 'missing', 'empty', or 'corrupt'.

    Used for detailed per-video reporting.
    """
    if not path.exists():
        return "missing"

    try:
        size = path.stat().st_size
    except OSError:
        return "corrupt"

    if size == 0:
        return "empty"

    try:
        with open(path, "r", encoding="utf-8") as f:
            content = json.load(f)
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return "corrupt"

    if not isinstance(content, dict):
        return "corrupt"

    # Check for meaningful data
    if _is_valid_cache_file(path):
        return "valid"

    return "empty"  # file exists with JSON but data is empty


# ── Discovery & Scanning helpers ───────────────────────────────────────

def _discover_datasets(cache_dir: Path) -> List[str]:
    """Find dataset subdirectories under the cache root.

    A directory is considered a dataset if it contains at least one
    subdirectory with a JSON file (i.e. video cache dirs).
    """
    datasets = []
    if not cache_dir.exists():
        return datasets
    for child in sorted(cache_dir.iterdir()):
        if child.is_dir() and child.name not in ("logs",):
            # Check if it looks like a dataset dir (has video subdirs with JSON)
            has_video_dirs = any(
                (sub / f).exists()
                for sub in child.iterdir() if sub.is_dir()
                for f in [f"{ALL_TOOL_STEMS[0]}.json"]
            )
            # Even if no vlm_discovery yet, count dirs with any json
            if not has_video_dirs:
                has_video_dirs = any(
                    any(sub.glob("*.json"))
                    for sub in child.iterdir() if sub.is_dir()
                )
            if has_video_dirs:
                datasets.append(child.name)
    return datasets


def _discover_video_dirs(dataset_dir: Path) -> List[Path]:
    """Find all video cache directories under a dataset."""
    return sorted(
        d for d in dataset_dir.iterdir()
        if d.is_dir() and d.name != "logs"
    )


def _scan_dataset(cache_dir: Path, ds: str) -> Dict[Path, Dict[str, str]]:
    """Scan all videos and tools in a dataset and return their statuses."""
    vdirs = _discover_video_dirs(cache_dir / ds)
    results = {}
    for vdir in tqdm(vdirs, desc=f"  Scanning {ds}", unit="video"):
        results[vdir] = {}
        for _, _, tool_stem in TOOL_STEPS:
            path = vdir / f"{tool_stem}.json"
            results[vdir][tool_stem] = _classify_cache_file(path)
    return results


# ── Cleanup ────────────────────────────────────────────────────────────

def _cleanup_invalid_caches(cache_dir: Path, datasets: List[str]) -> int:
    """Delete all empty/corrupt cache JSON files across all datasets.

    Returns the number of files deleted.
    """
    deleted = 0
    for ds in datasets:
        video_dirs = _discover_video_dirs(cache_dir / ds)
        for vdir in tqdm(video_dirs, desc=f"  Cleaning {ds}", unit="video", leave=False):
            for _, _, tool_stem in TOOL_STEPS:
                path = vdir / f"{tool_stem}.json"
                status = _classify_cache_file(path)
                if status in ("empty", "corrupt"):
                    try:
                        size = path.stat().st_size
                    except OSError:
                        size = 0
                    print(
                        f"  {RED}DELETING{RESET} [{status}] "
                        f"{path.relative_to(cache_dir)}  "
                        f"({size} bytes)"
                    )
                    try:
                        path.unlink()
                        deleted += 1
                    except OSError as e:
                        print(f"    {RED}Failed to delete: {e}{RESET}")
    return deleted


# ── Formatting helpers ─────────────────────────────────────────────────

BOLD = "\033[1m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"
DIM = "\033[2m"
MAGENTA = "\033[95m"
RESET = "\033[0m"


def _bar(done: int, total: int, width: int = 20) -> str:
    """Render a coloured progress bar."""
    if total == 0:
        return f"{DIM}{'░' * width}{RESET}"
    ratio = done / total
    filled = int(ratio * width)
    empty = width - filled
    if ratio >= 1.0:
        colour = GREEN
    elif ratio >= 0.5:
        colour = YELLOW
    else:
        colour = RED
    return f"{colour}{'█' * filled}{'░' * empty}{RESET}"


def _pct(done: int, total: int) -> str:
    if total == 0:
        return "  - "
    return f"{done / total * 100:5.1f}%"


def _frac(done: int, total: int) -> str:
    w = len(str(total))
    return f"{done:>{w}}/{total}"


# ── Main report ────────────────────────────────────────────────────────

def print_progress(
    cache_dir: Path,
    cleanup: bool = False,
    detailed: bool = False,
) -> None:
    """Print the evaluation pipeline progress report."""
    datasets = _discover_datasets(cache_dir)
    if not datasets:
        print(f"\n{RED}No datasets found under {cache_dir}{RESET}")
        print(f"Expected structure: {cache_dir}/<dataset>/<video_id>/<tool>.json")
        sys.exit(1)

    # ── Cleanup pass (before reporting/scanning) ───────────────────────
    if cleanup:
        print()
        print(f"{BOLD}{'═' * 72}{RESET}")
        print(f"{BOLD}  Cleanup: Removing empty/corrupt cache files{RESET}")
        print(f"{BOLD}{'═' * 72}{RESET}")
        print()
        deleted = _cleanup_invalid_caches(cache_dir, datasets)
        if deleted:
            print()
            print(f"  {BOLD}Deleted {deleted} invalid cache file(s).{RESET}")
        else:
            print(f"  {GREEN}No invalid cache files found — all clean.{RESET}")
        print()

    # ── Scanning pass ──────────────────────────────────────────────────
    print(f"{BOLD}Scanning cache directory...{RESET}")
    dataset_scans: Dict[str, Dict[Path, Dict[str, str]]] = {}
    for ds in datasets:
        dataset_scans[ds] = _scan_dataset(cache_dir, ds)

    # Gather summary data
    dataset_info: Dict[str, Tuple[List[Path], int]] = {}
    total_invalid = 0

    for ds in datasets:
        scan_res = dataset_scans[ds]
        vdirs = list(scan_res.keys())
        
        # Count all tools complete for each video
        all_done = sum(
            1 for vdir in vdirs
            if all(scan_res[vdir][stem] == "valid" for stem in ALL_TOOL_STEMS)
        )
        dataset_info[ds] = (vdirs, all_done)

        # Count total invalid files in this dataset
        for vdir in vdirs:
            for stem in ALL_TOOL_STEMS:
                if scan_res[vdir][stem] in ("empty", "corrupt"):
                    total_invalid += 1

    # Header
    print()
    print(f"{BOLD}{'═' * 72}{RESET}")
    print(f"{BOLD}  Evaluation Pipeline Progress{RESET}")
    print(f"{BOLD}  Cache: {CYAN}{cache_dir}{RESET}")
    if total_invalid > 0:
        print(f"{BOLD}  {RED}⚠ {total_invalid} empty/corrupt cache file(s) detected{RESET}")
        print(f"{BOLD}  {DIM}Run with --cleanup to auto-delete them{RESET}")
    print(f"{BOLD}{'═' * 72}{RESET}")

    # ── Overall summary (all tools done) ───────────────────────────────
    print()
    print(f"{BOLD}  All Tools Complete:{RESET}")
    print()
    for ds in datasets:
        vdirs, all_done = dataset_info[ds]
        total = len(vdirs)
        bar = _bar(all_done, total)
        print(f"    {ds:<20s}  {bar}  {_frac(all_done, total)}  {_pct(all_done, total)}")
    print()

    # ── Per-tool breakdown ─────────────────────────────────────────────
    print(f"{BOLD}{'─' * 72}{RESET}")
    print(f"{BOLD}  Per-Tool Breakdown:{RESET}")
    if total_invalid > 0:
        print(f"  {DIM}(counts exclude empty/corrupt files; "
              f"{MAGENTA}★{DIM} = has invalid files){RESET}")
    print()

    # Table header
    col_w = max(len(ds) for ds in datasets)
    col_w = max(col_w, 8)  # minimum width
    header = f"    {'Step':>4s}  {'Tool':<24s}"
    for ds in datasets:
        header += f"  {ds:>{col_w + 7}s}"
    print(f"{BOLD}{header}{RESET}")
    print(f"    {'─' * 4}  {'─' * 24}" + f"  {'─' * (col_w + 7)}" * len(datasets))

    prev_step = None
    for step_num, tool_name, tool_stem in TOOL_STEPS:
        # Step separator
        step_str = f"{step_num:>4d}" if step_num != prev_step else "    "
        prev_step = step_num

        row = f"    {step_str}  {tool_name:<24s}"
        for ds in datasets:
            vdirs, _ = dataset_info[ds]
            total = len(vdirs)
            scan_res = dataset_scans[ds]
            
            # Count valid / invalid
            done = sum(1 for vdir in vdirs if scan_res[vdir][tool_stem] == "valid")
            invalid = sum(1 for vdir in vdirs if scan_res[vdir][tool_stem] in ("empty", "corrupt"))
            
            frac = _frac(done, total)
            pct = _pct(done, total)
            # Add invalid marker
            marker = f"{MAGENTA}★{RESET}" if invalid > 0 else " "
            if total > 0 and done == total:
                row += f"  {GREEN}{frac:>{col_w}s}{RESET} {GREEN}{pct}{RESET}{marker}"
            elif done == 0:
                row += f"  {DIM}{frac:>{col_w}s} {pct}{RESET}{marker}"
            else:
                row += f"  {YELLOW}{frac:>{col_w}s}{RESET} {YELLOW}{pct}{RESET}{marker}"
        print(row)

    print()
    print(f"{BOLD}{'═' * 72}{RESET}")

    # Summary counts
    total_videos = sum(len(vdirs) for vdirs, _ in dataset_info.values())
    total_all_done = sum(ad for _, ad in dataset_info.values())
    print(f"  {BOLD}Total:{RESET} {total_videos} videos across {len(datasets)} dataset(s), "
          f"{total_all_done} fully complete")
    if total_invalid > 0:
        print(f"  {RED}{BOLD}Invalid:{RESET} {total_invalid} empty/corrupt cache file(s) "
              f"blocking re-processing")
    print()

    # Print aggregate table of incomplete videos
    _print_incomplete_videos_table(datasets, dataset_scans)

    # Save tables to progress directory
    _save_tables_to_progress_dir(cache_dir, datasets, dataset_scans, dataset_info)

    # ── Detailed per-video breakdown ───────────────────────────────────
    if detailed:
        _print_detailed_report(datasets, dataset_info, dataset_scans)


def _save_tables_to_progress_dir(
    cache_dir: Path,
    datasets: List[str],
    dataset_scans: Dict[str, Dict[Path, Dict[str, str]]],
    dataset_info: Dict[str, Tuple[List[Path], int]],
) -> None:
    """Save the progress tables to the 'progress' folder in the workspace."""
    progress_dir = Path("progress")
    try:
        progress_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        print(f"Warning: Could not create progress directory: {e}")
        return

    # 1. Save Incomplete Videos Table
    incomplete_rows = []
    for ds in datasets:
        scan_res = dataset_scans[ds]
        for vdir, tool_statuses in scan_res.items():
            valid_count = sum(1 for status in tool_statuses.values() if status == "valid")
            missing_count = sum(1 for status in tool_statuses.values() if status == "missing")
            invalid_count = sum(1 for status in tool_statuses.values() if status in ("empty", "corrupt"))
            
            if valid_count < len(TOOL_STEPS):
                incomplete_rows.append({
                    "dataset": ds,
                    "video_id": vdir.name,
                    "valid": f"{valid_count}/{len(TOOL_STEPS)}",
                    "missing": missing_count,
                    "invalid": invalid_count,
                })

    inc_txt_path = progress_dir / "incomplete_videos.txt"
    try:
        with open(inc_txt_path, "w", encoding="utf-8") as f:
            if not incomplete_rows:
                f.write("All videos are fully complete!\n")
            else:
                ds_w = max(max(len(r["dataset"]) for r in incomplete_rows), 7)
                vid_w = max(max(len(r["video_id"]) for r in incomplete_rows), 8)
                
                f.write("Incomplete Videos Summary Table:\n\n")
                header = f"{'Dataset':<{ds_w}s}  {'Video ID':<{vid_w}s}  {'Valid':>8s}  {'Missing':>8s}  {'Invalid':>8s}\n"
                f.write(header)
                f.write(f"{'-' * ds_w}  {'-' * vid_w}  {'-' * 8}  {'-' * 8}  {'-' * 8}\n")
                
                for r in sorted(incomplete_rows, key=lambda x: (x["dataset"], x["video_id"])):
                    f.write(f"{r['dataset']:<{ds_w}s}  {r['video_id']:<{vid_w}s}  {r['valid']:>8s}  {r['missing']:>8d}  {r['invalid']:>8d}\n")
        print(f"Saved incomplete videos table to: {CYAN}{inc_txt_path}{RESET}")
    except OSError as e:
        print(f"Warning: Could not save incomplete videos table: {e}")

    # 2. Save Dataset Wide Progress Table
    ds_txt_path = progress_dir / "dataset_progress.txt"
    try:
        with open(ds_txt_path, "w", encoding="utf-8") as f:
            f.write("Dataset-Wide Progress Report\n")
            f.write("============================\n")
            f.write(f"Cache Root: {cache_dir.resolve()}\n\n")
            
            for ds in datasets:
                vdirs, all_done = dataset_info[ds]
                total = len(vdirs)
                pct_done = (all_done / total * 100) if total > 0 else 0.0
                f.write(f"Dataset: {ds}\n")
                f.write(f"-------------------\n")
                f.write(f"Total Videos: {total}\n")
                f.write(f"Completed Evaluation: {all_done} / {total} ({pct_done:.1f}%)\n\n")
                
                f.write(f"{'Step':>4s}  {'Tool':<24s}  {'Completed / Total':>18s}  {'Percentage':>10s}\n")
                f.write(f"{'-' * 4}  {'-' * 24}  {'-' * 18}  {'-' * 10}\n")
                
                prev_step = None
                scan_res = dataset_scans[ds]
                for step_num, tool_name, tool_stem in TOOL_STEPS:
                    step_str = f"{step_num:>4d}" if step_num != prev_step else "    "
                    prev_step = step_num
                    
                    done = sum(1 for vdir in vdirs if scan_res[vdir][tool_stem] == "valid")
                    frac = f"{done} / {total}"
                    pct = f"{done / total * 100:.1f}%" if total > 0 else "  - "
                    
                    f.write(f"{step_str}  {tool_name:<24s}  {frac:>18s}  {pct:>10s}\n")
                f.write("\n\n")
        print(f"Saved dataset progress table to: {CYAN}{ds_txt_path}{RESET}")
    except OSError as e:
        print(f"Warning: Could not save dataset progress table: {e}")


def _print_incomplete_videos_table(
    datasets: List[str],
    dataset_scans: Dict[str, Dict[Path, Dict[str, str]]],
) -> None:
    """Print an aggregate table of missing/invalid items for each incomplete video."""
    incomplete_rows = []
    
    for ds in datasets:
        scan_res = dataset_scans[ds]
        for vdir, tool_statuses in scan_res.items():
            valid_count = sum(1 for status in tool_statuses.values() if status == "valid")
            missing_count = sum(1 for status in tool_statuses.values() if status == "missing")
            invalid_count = sum(1 for status in tool_statuses.values() if status in ("empty", "corrupt"))
            
            if valid_count < len(TOOL_STEPS):
                incomplete_rows.append({
                    "dataset": ds,
                    "video_id": vdir.name,
                    "valid": f"{valid_count}/{len(TOOL_STEPS)}",
                    "missing": missing_count,
                    "invalid": invalid_count,
                })
                
    if not incomplete_rows:
        return

    print(f"{BOLD}{'─' * 72}{RESET}")
    print(f"{BOLD}  Incomplete Videos Summary Table:{RESET}")
    print()
    
    # Calculate column widths
    ds_w = max(max(len(r["dataset"]) for r in incomplete_rows), 7)
    vid_w = max(max(len(r["video_id"]) for r in incomplete_rows), 8)
    
    header = f"    {BOLD}{'Dataset':<{ds_w}s}  {'Video ID':<{vid_w}s}  {'Valid':>8s}  {'Missing':>8s}  {'Invalid':>8s}{RESET}"
    print(header)
    print(f"    {'─' * ds_w}  {'─' * vid_w}  {'─' * 8}  {'─' * 8}  {'─' * 8}")
    
    for r in sorted(incomplete_rows, key=lambda x: (x["dataset"], x["video_id"])):
        m_str = f"{YELLOW}{r['missing']:>8d}{RESET}" if r["missing"] > 0 else f"{DIM}{r['missing']:>8d}{RESET}"
        i_str = f"{RED}{r['invalid']:>8d}{RESET}" if r["invalid"] > 0 else f"{DIM}{r['invalid']:>8d}{RESET}"
        v_str = f"{r['valid']:>8s}"
        
        print(f"    {r['dataset']:<{ds_w}s}  {r['video_id']:<{vid_w}s}  {v_str:>8s}  {m_str}  {i_str}")
        
    print()


def _print_detailed_report(
    datasets: List[str],
    dataset_info: Dict[str, Tuple[List[Path], int]],
    dataset_scans: Dict[str, Dict[Path, Dict[str, str]]],
) -> None:
    """Print a per-video breakdown showing status of each tool."""
    print(f"{BOLD}{'─' * 72}{RESET}")
    print(f"{BOLD}  Detailed Per-Video Report:{RESET}")
    print()

    status_icons = {
        "valid": f"{GREEN}✓{RESET}",
        "missing": f"{DIM}·{RESET}",
        "empty": f"{RED}✗{RESET}",
        "corrupt": f"{RED}!{RESET}",
    }

    for ds in datasets:
        vdirs, _ = dataset_info[ds]
        scan_res = dataset_scans[ds]
        print(f"  {BOLD}{ds}{RESET} ({len(vdirs)} videos)")
        print()

        # Only show videos that have issues (not fully complete)
        incomplete = []
        for vdir in vdirs:
            # Check if all tools are valid
            v_all_done = all(scan_res[vdir][stem] == "valid" for stem in ALL_TOOL_STEMS)
            if not v_all_done:
                issues: List[Tuple[str, str, str]] = []
                for _, tool_name, tool_stem in TOOL_STEPS:
                    status = scan_res[vdir][tool_stem]
                    if status != "valid":
                        issues.append((tool_name, tool_stem, status))
                incomplete.append((vdir, issues))

        if not incomplete:
            print(f"    {GREEN}All {len(vdirs)} videos fully complete!{RESET}")
            print()
            continue

        complete_count = len(vdirs) - len(incomplete)
        print(f"    {GREEN}{complete_count} complete{RESET}, "
              f"{YELLOW}{len(incomplete)} incomplete{RESET}")
        print()

        # Legend
        print(f"    Legend: {status_icons['valid']} valid  "
              f"{status_icons['missing']} missing  "
              f"{status_icons['empty']} empty  "
              f"{status_icons['corrupt']} corrupt")
        print()

        for vdir, issues in incomplete:
            vid_name = vdir.name
            
            # Count valid tools
            valid_count = sum(1 for _, _, stem in TOOL_STEPS if scan_res[vdir][stem] == "valid")
            total_tools = len(TOOL_STEPS)

            print(f"    {BOLD}{vid_name}{RESET}  "
                  f"({valid_count}/{total_tools} tools)")

            # Group issues by type
            missing = [t for t in issues if t[2] == "missing"]
            empty = [t for t in issues if t[2] == "empty"]
            corrupt = [t for t in issues if t[2] == "corrupt"]

            if missing:
                names = ", ".join(t[0] for t in missing)
                print(f"      {status_icons['missing']} Missing ({len(missing)}): "
                      f"{DIM}{names}{RESET}")
            if empty:
                names = ", ".join(t[0] for t in empty)
                print(f"      {status_icons['empty']} Empty ({len(empty)}): "
                      f"{RED}{names}{RESET}")
            if corrupt:
                names = ", ".join(t[0] for t in corrupt)
                print(f"      {status_icons['corrupt']} Corrupt ({len(corrupt)}): "
                      f"{RED}{names}{RESET}")
            print()

        print()


def main():
    parser = argparse.ArgumentParser(
        description="Report evaluation pipeline progress across datasets.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Cache directory root (default: from config).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to evaluation config YAML (overrides auto-detection).",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help=(
            "Auto-delete empty/corrupt cache JSON files before reporting. "
            "This allows the pipeline to re-process those videos on the "
            "next run."
        ),
    )
    parser.add_argument(
        "--detailed",
        action="store_true",
        help="Show a per-video breakdown of missing/empty/corrupt tools.",
    )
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

    cache_dir = args.cache_dir
    if cache_dir is None:
        cache_dir = get_cache_dir()

    print_progress(cache_dir, cleanup=args.cleanup, detailed=args.detailed)


if __name__ == "__main__":
    main()
