#!/usr/bin/env python3
"""
Sync the TextualAnticipation ground-truth root with Box.

This syncs the whole per-model GT-annotation tree::

    <local_root>/                         (Box folder from box_sync.textual_anticipation)
        GroundTruth/{gt_model}/{dataset}/{video_id}_{seg_id}.json
            e.g.  GroundTruth/gemini31pro/captaincook/ood_captaincook_102_seg0.json
                  GroundTruth/qwen3vl/oops/ood_oops_10029_seg1.json

against the Box folder **TextualAnticipation** (default id ``<YOUR_BOX_FOLDER_ID>``).

Everything — folder id, local root, and credentials — is read from the active
config's ``box_sync.textual_anticipation`` / ``box_credentials_path`` entries
(see scripts/box_sync_common.py). Pass the machine's config; nothing is
hardcoded:

    Local (Windows)   config_local.yaml  -> /path/to/VideoWorldOOD\\TextualAnticipation
    Cluster            config_pragya.yaml  -> /path/to/.../TextualAnticipation

Box is the hub: push from one machine (``--mode upload``), then pull onto the
others (``--mode download``) — or ``--mode sync`` to reconcile both directions
additively.

Sync semantics (from ``dataloader.postprocess.box_service.SyncService``):
    * only ``.json`` files are considered;
    * ``_raw/`` (raw VLM response dumps) and ``.chunks_*`` are excluded — pass
      ``--include-raw`` to override;
    * matching is by relative path, and it is **additive only** — files present
      on one side but missing on the other are copied over; nothing is ever
      deleted or overwritten. Already-present files are skipped, so re-runs are
      cheap and idempotent.

      NOTE: because it never deletes, if Box still holds *old* filenames from
      before a local rename, ``download``/``sync`` will pull those stale names
      back down. Run ``--dry-run`` first and reconcile if in doubt.

Usage::

    # Push this machine's tree up to Box (uses config_local.yaml by default)
    python scripts/sync_textual_anticipation_to_box.py --mode upload

    # Explicit config (e.g. on the cluster) + pull down
    python scripts/sync_textual_anticipation_to_box.py \\
        --config configs/anticipation/config_pragya.yaml --mode download

Requires ``boxsdk`` (Cluster: available in the ``vgent`` env).
"""

import argparse
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Project root setup
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

# Windows consoles default to cp1252; force UTF-8 so any banner/progress glyphs
# print without a UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

from scripts.box_sync_common import (
    DEFAULT_CONFIG,
    box_sync_folder_id,
    box_sync_local_root,
    load_config,
    resolve_box_cred,
)

PURPOSE = "textual_anticipation"
# Fallbacks used only if the config lacks a box_sync.textual_anticipation entry.
FALLBACK_BOX_FOLDER_ID = "<YOUR_BOX_FOLDER_ID>"


def main():
    parser = argparse.ArgumentParser(
        description="Sync the TextualAnticipation GT tree with Box "
                    "(paths + folder id from the config's "
                    "box_sync.textual_anticipation entry).")
    parser.add_argument("config", nargs="?", default=None,
                        help=f"System config YAML (default: {DEFAULT_CONFIG}). "
                             "Selects the machine's local_root + credentials.")
    parser.add_argument("--config", dest="config_flag", default=None,
                        help="Alternative way to pass the config.")
    parser.add_argument("--box-folder-id", default=None,
                        help="Override the Box folder id "
                             "(default: box_sync.textual_anticipation.folder_id).")
    parser.add_argument("--mode", default="upload",
                        choices=["upload", "download", "sync"],
                        help="upload: this machine -> Box (default). "
                             "download: Box -> this machine. "
                             "sync: additive both directions.")
    parser.add_argument("--local-dir", default=None,
                        help="Override the local TextualAnticipation root "
                             "(default: box_sync.textual_anticipation.local_root).")
    parser.add_argument("--box-cred", default=None,
                        help="Path to box_cred.json "
                             "(default: box_credentials_path from the config).")
    parser.add_argument("--include-raw", action="store_true",
                        help="Also sync the _raw/ raw-response dumps "
                             "(excluded by default).")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true",
                        help="Scan and report the plan; write nothing.")
    args = parser.parse_args()

    cfg = load_config(args.config or args.config_flag)

    box_folder_id = box_sync_folder_id(
        cfg, PURPOSE, cli=args.box_folder_id, fallback=FALLBACK_BOX_FOLDER_ID)
    local_dir = box_sync_local_root(cfg, PURPOSE, cli=args.local_dir)
    if local_dir is None:
        print("ERROR: no local root for the TextualAnticipation sync.\n"
              "  Set box_sync.textual_anticipation.local_root in the config, "
              "or pass --local-dir.")
        sys.exit(1)
    box_cred_path = resolve_box_cred(cfg, args.box_cred)
    exclude_dirs = [".chunks_*"] if args.include_raw else ["_raw", ".chunks_*"]

    if args.mode in ("upload", "sync") and not local_dir.is_dir():
        print(f"ERROR: local TextualAnticipation root does not exist: {local_dir}")
        sys.exit(1)

    print(f"\n{'=' * 62}")
    print("  TextualAnticipation  <->  Box  sync")
    print(f"{'=' * 62}")
    print(f"  Config          : {args.config or args.config_flag or DEFAULT_CONFIG}")
    print(f"  Local directory : {local_dir}")
    print(f"  Box folder ID   : {box_folder_id} (TextualAnticipation)")
    print(f"  Box credentials : {box_cred_path or 'auto-discover (box_service)'}")
    print(f"  Mode            : {args.mode}")
    print(f"  Include _raw    : {args.include_raw}")
    print(f"  Workers         : {args.workers}")
    print(f"  Dry run         : {args.dry_run}")
    print(f"{'=' * 62}\n")

    if args.mode in ("download", "sync"):
        local_dir.mkdir(parents=True, exist_ok=True)

    from dataloader.postprocess.box_service import SyncService

    svc = SyncService(
        local_root=str(local_dir),
        box_folder_id=box_folder_id,
        mode=args.mode,
        workers=args.workers,
        dry_run=args.dry_run,
        include_ext={".json"},
        box_cred_path=box_cred_path,
        config=cfg,
        exclude_dir_patterns=exclude_dirs,
    )
    svc.process_files()


if __name__ == "__main__":
    main()
