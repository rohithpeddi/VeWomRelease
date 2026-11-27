#!/usr/bin/env python3
"""
Sync RunningHub closed-loop generation outputs to/from Box.

Config-driven wrapper around ``dataloader/postprocess/box_service.SyncService``.
Reads all paths and sync parameters from a closed-generation YAML config
(``configs/closed/closed_generation.yaml`` for the local PC,
``configs/closed/closed_generation_utd.yaml`` for UTD Compute).

Default Box destination:
    <YOUR_BOX_FOLDER_URL>

Usage::

    # Upload from local PC -> Box (default mode in closed_generation.yaml)
    python scripts/sync_generation_closed_to_box.py configs/closed/closed_generation.yaml

    # Download from Box -> UTD (default mode in closed_generation_utd.yaml)
    python scripts/sync_generation_closed_to_box.py configs/closed/closed_generation_utd.yaml

    # Dry-run, only .mp4 files
    python scripts/sync_generation_closed_to_box.py configs/closed/closed_generation.yaml \\
        --dry-run --include-ext mp4

    # Override mode via CLI
    python scripts/sync_generation_closed_to_box.py configs/closed/closed_generation_utd.yaml \\
        --mode upload

    # Smoke-test: upload only the first 2 files
    python scripts/sync_generation_closed_to_box.py configs/closed/closed_generation.yaml \\
        --limit 2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Set

# ---------------------------------------------------------------------------
# Project root setup
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from configs import load_base_config, set_config_path
from scripts.box_sync_common import apply_proxy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_ext_list(val: Optional[str]) -> Optional[Set[str]]:
    """Parse 'mp4,json' or '.mp4,.json' into {'.mp4', '.json'}."""
    if not val:
        return None
    exts = {e.strip().lower() for e in val.split(",") if e.strip()}
    return {e if e.startswith(".") else f".{e}" for e in exts}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description=("Sync RunningHub closed-loop generation outputs to/from "
                     "a Box folder via dataloader/postprocess/box_service.SyncService."),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("config", nargs="?", type=str, default=None,
                    help="Path to a closed-generation YAML config file "
                         "(e.g. configs/closed/closed_generation.yaml or "
                         "configs/closed/closed_generation_utd.yaml).")
    ap.add_argument("--config", dest="config_flag", type=str, default=None,
                    help="Alternative: pass config via --config flag.")
    ap.add_argument("--local", type=Path, default=None,
                    help="Override: local source/destination root. "
                         "Defaults to output_dir from config.")
    ap.add_argument("--box-folder-id", type=str, default=None,
                    help="Override: Box folder ID. "
                         "Defaults to box_cache_dir.root from config.")
    ap.add_argument("--box-cred", type=str, default=None,
                    help="Override: path to box_cred.json. "
                         "Defaults to box_cache_dir.box_cred_path from config.")
    ap.add_argument("--mode", choices=["upload", "download", "sync"],
                    default=None,
                    help="Override: upload, download, or sync. "
                         "Defaults to scripts.sync_to_box.mode from config.")
    ap.add_argument("--workers", type=int, default=None,
                    help="Override: parallel upload/download workers.")
    ap.add_argument("--dry-run", action="store_true", default=None,
                    help="Print the plan; do not push or pull anything.")
    ap.add_argument("--include-ext", type=str, default=None,
                    help="Comma-separated extensions to include "
                         "(e.g. 'mp4' or 'mp4,json').")
    ap.add_argument("--exclude-ext", type=str, default=None,
                    help="Comma-separated extensions to exclude.")
    ap.add_argument("--limit", type=int, default=0,
                    help="Upload only the first N local files "
                         "(sorted by relative path). 0 = full sync. "
                         "Useful for smoke-testing a single file before a "
                         "full push.")
    args = ap.parse_args()

    # ---- Resolve config path ----
    config_path = args.config or args.config_flag
    if not config_path:
        ap.error("A config file is required. Pass it as a positional arg or "
                 "via --config.\n"
                 "  Example: python scripts/sync_generation_closed_to_box.py "
                 "configs/closed/closed_generation.yaml")

    set_config_path(config_path)
    cfg = load_base_config()

    # Export the config's box_proxy (e.g. cluster cluster proxy) if set, so Box is
    # reachable on clusters that require an HTTP proxy. No-op when box_proxy is
    # absent (local PC / UTD) and never overrides a hand-exported proxy.
    proxy = apply_proxy(cfg)

    # ---- Read defaults from config ----
    scripts_cfg = cfg.get("scripts", {})
    sync_cfg = scripts_cfg.get("sync_to_box", {})

    # Each CLI flag overrides its config value if explicitly passed.
    mode = args.mode or sync_cfg.get("mode", "upload")
    workers = args.workers if args.workers is not None else sync_cfg.get("workers", 4)
    dry_run = args.dry_run if args.dry_run else sync_cfg.get("dry_run", False)

    include_ext_str = args.include_ext or sync_cfg.get("include_ext", None)
    exclude_ext_str = args.exclude_ext or sync_cfg.get("exclude_ext", None)

    # ---- Resolve local directory ----
    if args.local is not None:
        local_dir = args.local.resolve()
    else:
        local_dir_str = cfg.get("output_dir")
        if not local_dir_str:
            sys.exit("ERROR: output_dir not found in config.")
        local_dir = Path(local_dir_str).resolve()

    # ---- Resolve Box folder ID ----
    box_cache = cfg.get("box_cache_dir", {})
    if not isinstance(box_cache, dict):
        box_cache = {}
    box_folder_id = (args.box_folder_id
                     or sync_cfg.get("box_folder_id")
                     or box_cache.get("root"))
    if not box_folder_id:
        sys.exit("ERROR: box_cache_dir.root not found in config and "
                 "--box-folder-id not set.")

    # ---- Resolve Box credentials ----
    box_cred_path = (args.box_cred
                     or sync_cfg.get("box_cred")
                     or box_cache.get("box_cred_path"))

    # ---- Banner ----
    config_name = cfg.get("_config_source", config_path)
    print("\n" + "=" * 60)
    print("  RunningHub closed-loop → Box sync")
    print("=" * 60)
    print(f"  Config          : {config_name}")
    print(f"  Local directory : {local_dir}")
    print(f"  Box folder ID   : {box_folder_id}")
    print(f"  Box credentials : {box_cred_path or 'auto-discover'}")
    print(f"  Box proxy       : {proxy or 'none (direct)'}")
    print(f"  Mode            : {mode}")
    print(f"  Workers         : {workers}")
    print(f"  Dry run         : {dry_run}")
    print(f"  Include ext     : {include_ext_str or 'all'}")
    print(f"  Exclude ext     : {exclude_ext_str or 'none'}")
    print("=" * 60 + "\n")

    # ---- Ensure local directory exists ----
    local_dir.mkdir(parents=True, exist_ok=True)

    # ---- Import and run SyncService ----
    from dataloader.postprocess.box_service import SyncService, should_include

    include_ext = parse_ext_list(include_ext_str)
    exclude_ext = parse_ext_list(exclude_ext_str)

    svc = SyncService(
        local_root=str(local_dir),
        box_folder_id=box_folder_id,
        mode=mode,
        workers=workers,
        dry_run=dry_run,
        include_ext=include_ext,
        exclude_ext=exclude_ext,
        box_cred_path=box_cred_path,
        config=cfg,
    )

    # Full sync path (the original behaviour).
    if args.limit <= 0:
        svc.process_files()
        return

    # ---- Limited upload path (smoke-test N files) -------------------------
    if mode != "upload":
        sys.exit(f"ERROR: --limit only supports --mode upload, got {mode}")

    print(f"--limit={args.limit} — smoke-testing the first {args.limit} "
          f"file(s) (sorted by relative path)\n")

    print("Scanning local files...")
    local_files = svc.get_local_files()
    if include_ext or exclude_ext:
        local_files = {k: v for k, v in local_files.items()
                       if should_include(k, include_ext, exclude_ext)}

    if not local_files:
        print("No local files matched. Nothing to upload."); return

    keys = sorted(local_files.keys())[: args.limit]
    local_subset = {k: local_files[k] for k in keys}
    total_bytes = sum(local_subset.values())
    print(f"Selected {len(local_subset)} file(s) "
          f"({total_bytes / 1e6:.2f} MB):")
    for k, v in local_subset.items():
        print(f"  {k:<60} {v / 1e6:>6.2f} MB")

    print("\nScanning Box folder (to avoid re-upload)...")
    box_files = svc.get_box_files(svc.box_folder_id)
    svc.upload_new(svc.box_folder_id, local_subset, box_files)


if __name__ == "__main__":
    main()
