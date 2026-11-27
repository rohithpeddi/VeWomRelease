#!/usr/bin/env python3
"""
Sync Textual-Anticipation Ground Truth from Box.

Downloads the ground-truth GlobalPrediction JSONs (produced by
``run_groundtruth.py`` and uploaded to Box) from the dedicated Box folder
**TextualAnticipations/GroundTruth** (id ``<YOUR_BOX_FOLDER_ID>``) onto this machine
(cluster / workstation), into::

    <output_dir>/TextualAnticipations/GroundTruth/
        {gt_model}/{dataset_name}/{video_id}.json

which is the layout ``scripts/evaluate_textual_anticipation.py`` reads.
The GT files use the same ``GlobalPrediction`` schema as the predictions
(anticipation/common/schema/global_schema.py), so scoring is field-by-field.

The reverse direction (``--mode upload``) pushes a locally generated GT tree
(default: ``scripts.groundtruth.paths.output_dir``, i.e.
``<output_dir>/groundtruth/{model_slug}/{dataset}/{video_id}.json``) up to the
same Box folder — run this once on the machine that ran ``run_groundtruth.py``.

Only ``.json`` files are considered; raw-response dumps (``_raw/``) are
excluded.  Already-present files are skipped, so re-runs are idempotent.

Credentials come from ``box_credentials_path`` (top level) in the config —
same as ``sync_video_context_to_box.py``.  The groundtruth configs don't
define it, so either add it there or pass the anticipation system config.

Usage::

    # Pull GT onto the cluster
    python scripts/sync_textual_groundtruth_from_box.py \
        configs/anticipation/config_pragya.yaml

    # Pull GT onto UTD
    python scripts/sync_textual_groundtruth_from_box.py \
        configs/anticipation/config_utd.yaml

    # Push freshly generated GT to Box (from the GT-generation machine)
    python scripts/sync_textual_groundtruth_from_box.py \
        configs/anticipation/groundtruth_utd.yaml \
        --mode upload --box-cred /path/to/box_cred.json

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

# Banner uses box-drawing/arrow chars; Windows consoles default to cp1252 and
# raise UnicodeEncodeError on them. Force UTF-8 so the script runs anywhere.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

from configs import load_base_config, set_config_path
from scripts.box_sync_common import apply_proxy

# Box folder "TextualAnticipations/GroundTruth"
DEFAULT_BOX_FOLDER_ID = "<YOUR_BOX_FOLDER_ID>"
# Download target under <output_dir> (evaluation-machine layout)
DOWNLOAD_SUBDIR = "TextualAnticipations/GroundTruth"


def _resolve_local_dir(cfg: dict, mode: str) -> Path:
    """Local GT root for the given sync direction.

    download → ``<output_dir>/TextualAnticipations/GroundTruth`` (eval layout)
    upload   → the run_groundtruth.py output tree
               (``scripts.groundtruth.paths.output_dir``), falling back to
               ``<output_dir>/groundtruth``.
    """
    output_dir = cfg.get("output_dir")
    gt = cfg.get("scripts", {}).get("groundtruth", {})
    gt_out = (gt.get("paths", {}) or {}).get("output_dir")

    if mode == "upload":
        out = gt_out or (str(Path(output_dir) / "groundtruth") if output_dir else None)
    else:
        out = str(Path(output_dir) / DOWNLOAD_SUBDIR) if output_dir else None

    if not out:
        print("ERROR: could not resolve the local GT directory from the "
              "config (need output_dir or scripts.groundtruth.paths."
              "output_dir). Pass --local-dir explicitly.")
        sys.exit(1)
    return Path(out)


def main():
    parser = argparse.ArgumentParser(
        description="Sync textual-anticipation ground-truth JSONs with Box "
                    "({gt_model}/{dataset}/{video_id}.json).")
    parser.add_argument("config", nargs="?", default=None,
                        help="Path to a system config YAML (anticipation "
                             "config for downloads; groundtruth config for "
                             "uploads).")
    parser.add_argument("--box-folder-id", default=None,
                        help="Source Box folder id (default: "
                             "box_sync.textual_groundtruth.folder_id from the "
                             f"config, else {DEFAULT_BOX_FOLDER_ID}).")
    parser.add_argument("--mode", default="download",
                        choices=["download", "upload"],
                        help="download: Box → this machine (default). "
                             "upload: push a locally generated GT tree to Box.")
    parser.add_argument("--local-dir", default=None,
                        help="Override the local GT root (default: derived "
                             "from the config, see --help header).")
    parser.add_argument("--box-cred", default=None,
                        help="Path to box_cred.json (default: "
                             "box_credentials_path from the config).")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.config:
        set_config_path(args.config)
    cfg = load_base_config()
    apply_proxy(cfg)  # export box_proxy (e.g. Cluster cluster proxy) if configured

    # Folder id: CLI > box_sync.textual_groundtruth.folder_id > legacy default.
    box_folder_id = (
        args.box_folder_id
        or (cfg.get("box_sync", {}) or {}).get("textual_groundtruth", {}).get("folder_id")
        or DEFAULT_BOX_FOLDER_ID
    )

    local_dir = Path(args.local_dir) if args.local_dir else _resolve_local_dir(cfg, args.mode)
    box_cred_path = args.box_cred or cfg.get("box_credentials_path")

    if args.mode == "upload" and not local_dir.is_dir():
        print(f"ERROR: local GT directory does not exist: {local_dir}")
        sys.exit(1)

    print(f"\n{'=' * 60}")
    print("  Textual Anticipation Ground Truth ⇄ Box Sync")
    print(f"{'=' * 60}")
    print(f"  Local directory : {local_dir}")
    print(f"  Box folder ID   : {box_folder_id} "
          f"(TextualAnticipations/GroundTruth)")
    print(f"  Box credentials : {box_cred_path or 'auto-discover'}")
    print(f"  Mode            : {args.mode}")
    print(f"  Workers         : {args.workers}")
    print(f"  Dry run         : {args.dry_run}")
    print(f"{'=' * 60}\n")

    if args.mode == "download":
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
        exclude_dir_patterns=["_raw", ".chunks_*"],
    )
    svc.process_files()


if __name__ == "__main__":
    main()
