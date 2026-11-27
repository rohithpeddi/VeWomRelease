#!/usr/bin/env python3
"""
Sync Closed-Model Evaluation Scores to/from Box.

Uploads (or downloads) the ``run_scoring`` result JSONs for the closed
generation models to the dedicated Box folder **ClosedVideoWorldOODScores**
(id ``<YOUR_BOX_FOLDER_ID>``).

Scores are a FLAT set of per-cell JSONs::

    <local_root>/scores_{dataset}_{setting}_{model}.json
        e.g.  scores_oops_zero_shot_wan27.json
              scores_captaincook_detection_pixverse.json

The local root and Box folder id come from the ``box_sync.closed_scores``
entry of the active system config (folder id is the same on every machine,
``local_root`` is machine-specific) — see ``scripts/box_sync_common.py``.
Both are overridable with ``--local`` / ``--box-folder-id``.

Only ``.json`` files are considered; already-uploaded files are skipped, so
re-running after new cells finish is cheap and idempotent (safe to run from
multiple machines against the same Box folder). Credentials + the (Cluster)
cluster proxy are resolved from the config exactly like the other sync scripts.

Usage::

    # Upload the score JSONs from the cluster (login node — needs the cluster proxy).
    python scripts/sync_closed_scores_to_box.py \
        --config configs/anticipation/config_pragya.yaml --mode upload

    # Pull them all down on the local box to build the results table.
    python scripts/sync_closed_scores_to_box.py \
        --config configs/anticipation/config_local.yaml --mode download

    # Dry-run (plan only, no transfer).
    python scripts/sync_closed_scores_to_box.py \
        --config configs/anticipation/config_pragya.yaml --mode upload --dry-run

Requires ``boxsdk`` (Cluster: available in the ``vewom_eval`` / ``vgent`` env).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Project root setup
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

# Banner uses box-drawing/arrow chars; Windows consoles default to cp1252 and
# raise UnicodeEncodeError on them. Force UTF-8 so the script runs anywhere.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

from scripts.box_sync_common import (
    box_sync_folder_id,
    box_sync_local_root,
    load_config,
    resolve_box_cred,
)

# Box folder "ClosedVideoWorldOODScores" — same id on every machine.
DEFAULT_BOX_FOLDER_ID = "<YOUR_BOX_FOLDER_ID>"
_PURPOSE = "closed_scores"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sync closed-model evaluation score JSONs with Box "
                    "(flat scores_{dataset}_{setting}_{model}.json).",
    )
    parser.add_argument(
        "config", nargs="?", default=None,
        help="Path to a system config YAML holding box_sync.closed_scores "
             "(config_pragya.yaml / config_local.yaml / config_utd.yaml). "
             "Defaults to the local config.",
    )
    parser.add_argument(
        "--config", dest="config_flag", default=None,
        help="Alternative: pass the config via --config.",
    )
    parser.add_argument(
        "--mode", default="upload", choices=["upload", "download", "sync"],
        help="upload: push local score JSONs missing on Box (default). "
             "download: pull Box JSONs missing locally. "
             "sync: upload then download.",
    )
    parser.add_argument(
        "--local", default=None,
        help="Override the local scores root "
             "(default: box_sync.closed_scores.local_root from the config).",
    )
    parser.add_argument(
        "--box-folder-id", default=None,
        help="Override the target Box folder id "
             f"(default: box_sync.closed_scores.folder_id, "
             f"else {DEFAULT_BOX_FOLDER_ID}).",
    )
    parser.add_argument(
        "--box-cred", default=None,
        help="Path to box_cred.json "
             "(default: box_credentials_path from the config).",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_path = args.config or args.config_flag
    cfg = load_config(config_path)  # sets active config + applies box_proxy

    local_root = box_sync_local_root(cfg, _PURPOSE, cli=args.local)
    if local_root is None:
        print(
            "ERROR: no local scores root. Set box_sync.closed_scores.local_root "
            "in the config, or pass --local <path>."
        )
        sys.exit(1)
    local_root = Path(local_root)

    box_folder_id = box_sync_folder_id(
        cfg, _PURPOSE, cli=args.box_folder_id, fallback=DEFAULT_BOX_FOLDER_ID
    )
    box_cred_path = resolve_box_cred(cfg, args.box_cred)

    print(f"\n{'=' * 60}")
    print("  Closed-Model Scores ⇄ Box Sync")
    print(f"{'=' * 60}")
    print(f"  Config          : {config_path or 'default (local)'}")
    print(f"  Local root      : {local_root}")
    print(f"  Box folder ID   : {box_folder_id} (ClosedVideoWorldOODScores)")
    print(f"  Box credentials : {box_cred_path or 'auto-discover'}")
    print(f"  Mode            : {args.mode}")
    print(f"  Workers         : {args.workers}")
    print(f"  Dry run         : {args.dry_run}")
    print(f"{'=' * 60}\n")

    if args.mode in ("download", "sync"):
        local_root.mkdir(parents=True, exist_ok=True)
    elif not local_root.is_dir():
        print(f"ERROR: local scores root does not exist: {local_root}")
        sys.exit(1)

    from dataloader.postprocess.box_service import SyncService

    svc = SyncService(
        local_root=str(local_root),
        box_folder_id=box_folder_id,
        mode=args.mode,
        workers=args.workers,
        dry_run=args.dry_run,
        include_ext={".json"},
        box_cred_path=box_cred_path,
        config=cfg,
    )
    svc.process_files()


if __name__ == "__main__":
    main()
