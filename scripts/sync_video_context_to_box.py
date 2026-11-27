#!/usr/bin/env python3
"""
Sync VideoContext clips to/from Box.

Uploads (or downloads) the pre-PNR trimmed **VideoContext clips** — the
``{video_id}_seg{N}.mp4`` files produced by
``scripts/generate_video_context.py`` under
``scripts.anticipation.paths.context_root.{dataset}`` — to/from a single Box
folder.  This is the raw *video* counterpart to
``scripts/sync_eval_cache_to_box.py`` (which syncs the perception tool cache,
not the clips themselves).

Typical workflow
----------------
The clips are generated on a machine that has the source segment videos
(e.g. a UTD box), pushed to Box, then pulled down on any other machine
(e.g. a cluster node) that needs them as pipeline input::

    # ── On the UTD machine (has the segments): upload ──
    python scripts/sync_video_context_to_box.py \\
        configs/anticipation/config_utd.yaml --mode upload

    # ── On the cluster machine: download ──
    python scripts/sync_video_context_to_box.py \\
        configs/anticipation/config_pragya.yaml --mode download

    # Only one dataset
    python scripts/sync_video_context_to_box.py \\
        configs/anticipation/config_utd.yaml --mode upload --datasets oops

    # Plan only (no writes)
    python scripts/sync_video_context_to_box.py \\
        configs/anticipation/config_utd.yaml --mode upload --dry-run

Box layout
----------
Each dataset's clips land in a per-dataset subfolder of the target Box
folder, so both datasets share one folder id without colliding::

    <video_context_box_folder_id>/
        oops/{video_id}_seg{N}.mp4
        captaincook/{video_id}_seg{N}.mp4

Configuration
-------------
The target Box folder id and credentials are read from the anticipation
config (with CLI overrides):

* ``video_context_box_folder_id`` (top-level) — the destination folder.  The
  **same** id must be used on every machine (upload target == download source).
  Override with ``--box-folder-id``.
* ``box_credentials_path`` (top-level) — path to ``box_cred.json`` on this
  machine.  Override with ``--box-cred``; falls back to the ``BOX_CRED_PATH``
  env var or a ``box_cred.json`` next to ``box_service.py``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional, Set

# ---------------------------------------------------------------------------
# Project root setup
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

# Banners/progress use box-drawing chars + arrows. Windows consoles default to
# cp1252 and raise UnicodeEncodeError on them; force UTF-8 so the script runs
# anywhere (no-op on the Linux GPU boxes where UTF-8 is already default).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

# boxsdk logs every HTTP request/response, including the 429 rate-limit
# responses that SyncService transparently retries (honoring Retry-After).
# That floods the console and buries the progress bar. Quiet it — genuine
# failures still surface as raised BoxAPIExceptions, not just log lines.
logging.getLogger("boxsdk").setLevel(logging.ERROR)

from configs import load_base_config, set_config_path
from scripts.box_sync_common import apply_proxy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_ext_list(val: Optional[str]) -> Optional[Set[str]]:
    """Parse 'mp4,mov' or '.mp4,.mov' into {'.mp4', '.mov'}."""
    if not val:
        return None
    exts = {e.strip().lower() for e in val.split(",") if e.strip()}
    return {e if e.startswith(".") else f".{e}" for e in exts}


def resolve_box_folder_id(cfg: dict, override: Optional[str]) -> str:
    """Resolve the destination Box folder id.

    Priority: CLI override > ``box_sync.video_context.folder_id`` > the legacy
    top-level ``video_context_box_folder_id``.
    """
    box_sync = (cfg.get("box_sync", {}) or {}).get("video_context", {}) or {}
    folder_id = (
        override
        or box_sync.get("folder_id")
        or cfg.get("video_context_box_folder_id")
    )
    if not folder_id:
        sys.exit(
            "ERROR: no Box folder id for VideoContext clips.\n"
            "  Set 'box_sync.video_context.folder_id' (or the legacy "
            "'video_context_box_folder_id') in the anticipation config\n"
            "  (the SAME id on every machine), or pass --box-folder-id <id>.\n"
            "  Create the folder once on Box and paste its id."
        )
    return str(folder_id)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Sync VideoContext clips (pre-PNR trimmed .mp4) to/from a Box "
            "folder. Upload on the machine that generated them; download "
            "wherever they are needed as pipeline input."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "config", nargs="?", type=str, default=None,
        help="Path to an anticipation YAML config "
             "(e.g. configs/anticipation/config_utd.yaml).",
    )
    ap.add_argument(
        "--config", dest="config_flag", type=str, default=None,
        help="Alternative: pass the config via --config flag.",
    )
    ap.add_argument(
        "--datasets", type=str, default=None,
        help="Comma-separated datasets to sync (e.g. 'oops,captaincook'). "
             "Defaults to scripts.anticipation.datasets from the config.",
    )
    ap.add_argument(
        "--mode", choices=["upload", "download", "sync"], default="upload",
        help="'upload' pushes local clips missing on Box; "
             "'download' pulls Box clips missing locally; "
             "'sync' does download then upload.",
    )
    ap.add_argument(
        "--box-folder-id", type=str, default=None,
        help="Override: destination Box folder id. "
             "Defaults to video_context_box_folder_id from the config.",
    )
    ap.add_argument(
        "--box-cred", type=str, default=None,
        help="Override: path to box_cred.json. "
             "Defaults to box_credentials_path from the config.",
    )
    ap.add_argument(
        "--include-ext", type=str, default="mp4",
        help="Comma-separated extensions to sync. Default: mp4.",
    )
    ap.add_argument(
        "--exclude-ext", type=str, default=None,
        help="Comma-separated extensions to exclude.",
    )
    ap.add_argument(
        "--workers", type=int, default=4,
        help="Parallel upload/download workers. Kept low (4) because Box "
             "rate-limits (HTTP 429) video uploads; raise it only if you "
             "see no 429s, lower it (2-3) if throttling persists.",
    )
    ap.add_argument(
        "--dry-run", action="store_true", default=False,
        help="Print the plan; do not push or pull anything.",
    )
    args = ap.parse_args()

    # ---- Resolve config path ----
    config_path = args.config or args.config_flag
    if not config_path:
        ap.error(
            "A config file is required. Pass it as a positional arg or via "
            "--config.\n"
            "  Example: python scripts/sync_video_context_to_box.py "
            "configs/anticipation/config_utd.yaml --mode upload"
        )

    set_config_path(config_path)
    cfg = load_base_config()
    apply_proxy(cfg)  # export box_proxy (e.g. Cluster cluster proxy) if configured

    # ---- Resolve datasets, Box folder, credentials ----
    from anticipation.config import AnticipationConfig
    ant_cfg = AnticipationConfig.load()

    if args.datasets:
        datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    else:
        datasets = list(ant_cfg.datasets)
    if not datasets:
        sys.exit(
            "ERROR: no datasets to sync. Set scripts.anticipation.datasets in "
            "the config or pass --datasets."
        )

    root_box_folder_id = resolve_box_folder_id(cfg, args.box_folder_id)
    box_cred_path = args.box_cred or cfg.get("box_credentials_path")

    include_ext = parse_ext_list(args.include_ext)
    exclude_ext = parse_ext_list(args.exclude_ext)

    # ---- Resolve each dataset's local context_root ----
    # (fail fast if a dataset has no context_root configured)
    dataset_roots = []
    for ds in datasets:
        try:
            dataset_roots.append((ds, ant_cfg.context_root(ds)))
        except KeyError as exc:
            sys.exit(f"ERROR: {exc}")

    # ---- Banner ----
    print("\n" + "=" * 60)
    print("  VideoContext clips ↔ Box Sync")
    print("=" * 60)
    print(f"  Config          : {config_path}")
    print(f"  Datasets        : {', '.join(datasets)}")
    print(f"  Box folder id   : {root_box_folder_id}")
    print(f"  Box credentials : {box_cred_path or 'auto-discover'}")
    print(f"  Mode            : {args.mode}")
    print(f"  Include ext     : {args.include_ext or 'all'}")
    print(f"  Exclude ext     : {args.exclude_ext or 'none'}")
    print(f"  Workers         : {args.workers}")
    print(f"  Dry run         : {args.dry_run}")
    for ds, root in dataset_roots:
        print(f"    {ds:<12}: {root}")
    print("=" * 60 + "\n")

    from dataloader.postprocess.box_service import SyncService

    # ---- Sync each dataset into its own Box subfolder ----
    for ds, local_root in dataset_roots:
        print(f"\n{'─' * 60}")
        print(f"  Dataset: {ds}")
        print(f"{'─' * 60}")

        # Ensure local root exists (download creates it; upload needs it).
        local_root.mkdir(parents=True, exist_ok=True)

        svc = SyncService(
            local_root=str(local_root),
            box_folder_id=root_box_folder_id,
            mode=args.mode,
            workers=args.workers,
            dry_run=args.dry_run,
            include_ext=include_ext,
            exclude_ext=exclude_ext,
            box_cred_path=box_cred_path,
            config=cfg,
        )

        # Narrow to the per-dataset subfolder under the root Box folder, so both
        # datasets live under one folder id without colliding. Reassigning
        # box_folder_id reuses this service's client + folder cache.
        ds_box_folder_id = svc.ensure_box_folder_path(root_box_folder_id, ds)
        print(f"  Box subfolder   : {ds} → {ds_box_folder_id}\n")
        svc.box_folder_id = ds_box_folder_id

        svc.process_files()

    print("\nDone.")


if __name__ == "__main__":
    main()
