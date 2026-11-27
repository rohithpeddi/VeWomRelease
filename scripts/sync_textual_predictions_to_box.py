#!/usr/bin/env python3
"""
Sync Textual-Anticipation Predictions to Box.

Uploads the final per-segment prediction JSONs produced by the zero-shot and
agent anticipation drivers (``run_anticipation.py`` / ``run_api_anticipation.py``)
to the dedicated Box folder **TextualAnticipations/Predictions**
(id ``<YOUR_BOX_FOLDER_ID>``), preserving the required structure::

    {method_type}/{model}/{dataset_name}/{video_id}.json
        e.g.  zero_shot/qwen25_vl_7b/oops/vid123.json
              agent/internvl35/captaincook/vid456_seg2.json

Locally the drivers write to
``<output_dir>/anticipation/{zero_shot,agent}/<model>/<dataset>/`` and
``<output_dir>/api_anticipation/{zero_shot,agent}/<model_slug>/<dataset>/``
(anticipation/common/driver.py, anticipation/api_based/api_driver.py).  Both
trees share the ``{zero_shot,agent}`` top level, so syncing each method root
against the same Box folder merges them into the single
``{method_type}/{model}/...`` layout (model names never collide: local VLM
keys vs API model slugs).

Only ``.json`` files are considered; already-uploaded files are skipped, so
re-running after new segments finish is cheap and idempotent (safe to run
from multiple machines against the same Box folder).

Credentials come from ``box_credentials_path`` (top level) in the anticipation
system config — same as ``sync_video_context_to_box.py``.

Usage::

    # Upload from the cluster (default: both anticipation + api_anticipation trees)
    python scripts/sync_textual_predictions_to_box.py \
        configs/anticipation/config_pragya.yaml

    # Upload from UTD, agent-mode local-VLM tree only, dry run first
    python scripts/sync_textual_predictions_to_box.py \
        configs/anticipation/config_utd.yaml \
        --method-dirs anticipation --dry-run

    # Pull EVERYTHING down on the evaluation machine
    # (→ <output_dir>/TextualAnticipations/Predictions)
    python scripts/sync_textual_predictions_to_box.py \
        configs/anticipation/config_utd.yaml --mode download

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

# Box folder "TextualAnticipations/Predictions"
DEFAULT_BOX_FOLDER_ID = "<YOUR_BOX_FOLDER_ID>"
# Local prediction roots under <output_dir> (each contains zero_shot/ + agent/)
DEFAULT_METHOD_DIRS = "anticipation,api_anticipation"
# Download target under <output_dir> (evaluation-machine layout)
DOWNLOAD_SUBDIR = "TextualAnticipations/Predictions"


def _resolve_output_dir(cfg: dict) -> str:
    """Prediction root: scripts.anticipation.paths.output_dir, else output_dir."""
    ant = cfg.get("scripts", {}).get("anticipation", {})
    out = (ant.get("paths", {}) or {}).get("output_dir") or cfg.get("output_dir")
    if not out:
        print("ERROR: output_dir not found in config "
              "(neither scripts.anticipation.paths.output_dir nor output_dir).")
        sys.exit(1)
    return str(out)


def main():
    parser = argparse.ArgumentParser(
        description="Sync textual-anticipation prediction JSONs with Box "
                    "({method_type}/{model}/{dataset}/{video_id}.json).")
    parser.add_argument("config", nargs="?", default=None,
                        help="Path to anticipation system config YAML "
                             "(config_pragya.yaml / config_utd.yaml)")
    parser.add_argument("--box-folder-id", default=None,
                        help="Target Box folder id (default: "
                             "box_sync.textual_predictions.folder_id from the "
                             f"config, else {DEFAULT_BOX_FOLDER_ID}).")
    parser.add_argument("--mode", default="upload",
                        choices=["upload", "download"],
                        help="upload: push local prediction trees to Box "
                             "(default). download: pull the full Box tree "
                             f"into <output_dir>/{DOWNLOAD_SUBDIR}.")
    parser.add_argument("--method-dirs", default=DEFAULT_METHOD_DIRS,
                        help="Comma-separated prediction roots under "
                             f"output_dir to upload (default: "
                             f"{DEFAULT_METHOD_DIRS}). Missing dirs are "
                             "skipped with a note.")
    parser.add_argument("--local-dir", default=None,
                        help="Override the local root (download target or a "
                             "single upload root, bypassing --method-dirs).")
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

    output_dir = Path(_resolve_output_dir(cfg))
    box_cred_path = args.box_cred or cfg.get("box_credentials_path")

    # Folder id: CLI > box_sync.textual_predictions.folder_id > legacy default.
    box_folder_id = (
        args.box_folder_id
        or (cfg.get("box_sync", {}) or {}).get("textual_predictions", {}).get("folder_id")
        or DEFAULT_BOX_FOLDER_ID
    )

    # Resolve the list of (label, local_root) sync jobs.
    if args.local_dir:
        jobs = [("custom", Path(args.local_dir))]
    elif args.mode == "download":
        jobs = [("predictions", output_dir / DOWNLOAD_SUBDIR)]
    else:
        jobs = []
        for name in [m.strip() for m in args.method_dirs.split(",") if m.strip()]:
            root = output_dir / name
            if not root.is_dir():
                print(f"NOTE: skipping '{name}' — {root} does not exist.")
                continue
            jobs.append((name, root))
        if not jobs:
            print("ERROR: no local prediction roots found to upload. "
                  f"Looked under {output_dir} for: {args.method_dirs}")
            sys.exit(1)

    print(f"\n{'=' * 60}")
    print("  Textual Anticipation Predictions ⇄ Box Sync")
    print(f"{'=' * 60}")
    print(f"  Output dir      : {output_dir}")
    print(f"  Box folder ID   : {box_folder_id} "
          f"(TextualAnticipations/Predictions)")
    print(f"  Box credentials : {box_cred_path or 'auto-discover'}")
    print(f"  Mode            : {args.mode}")
    print(f"  Workers         : {args.workers}")
    print(f"  Dry run         : {args.dry_run}")
    for label, root in jobs:
        print(f"  Local root      : [{label}] {root}")
    print(f"{'=' * 60}\n")

    from dataloader.postprocess.box_service import SyncService

    for label, root in jobs:
        if args.mode == "download":
            root.mkdir(parents=True, exist_ok=True)
        print(f"\n──── Syncing [{label}] {root} ({args.mode}) ────")
        svc = SyncService(
            local_root=str(root),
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
