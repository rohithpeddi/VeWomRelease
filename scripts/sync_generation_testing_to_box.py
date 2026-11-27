#!/usr/bin/env python3
"""
Sync Generation-Testing Outputs to Box.

Uploads the plugin generation-testing tree
(``<output_dir>/generation_testing/<method>/<iteration>/...``, produced by
``run_plugin_ablation.py --layout method --output-subdir generation_testing``)
to the dedicated Box folder **generation_testing** (id ``<YOUR_BOX_FOLDER_ID>``),
preserving the ``{method_name}/{iteration_number}`` structure.

Credentials come from ``box_cache_dir.box_cred_path`` in the generation
config (same as ``sync_generation_to_box.py``).

Usage::

    # Defaults: <output_dir>/generation_testing → Box folder <YOUR_BOX_FOLDER_ID>
    python scripts/sync_generation_testing_to_box.py \
        configs/generation/generation_pragya_wan.yaml

    # Dry run / overrides
    python scripts/sync_generation_testing_to_box.py \
        configs/generation/generation_pragya_wan.yaml \
        --dry-run --subdir generation_testing --box-folder-id <YOUR_BOX_FOLDER_ID>

Requires ``boxsdk`` (available in the ``vgent`` env on the cluster, not in
``vewom_wan`` — run generation and sync in their respective envs).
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

from configs import load_base_config, set_config_path

# Box folder "generation_testing"
DEFAULT_BOX_FOLDER_ID = "<YOUR_BOX_FOLDER_ID>"
DEFAULT_SUBDIR = "generation_testing"


def main():
    parser = argparse.ArgumentParser(
        description="Upload generation-testing outputs to Box "
                    "({method}/{iteration} tree).")
    parser.add_argument("config", nargs="?", default=None,
                        help="Path to generation config YAML")
    parser.add_argument("--subdir", default=DEFAULT_SUBDIR,
                        help=f"Subdir of output_dir to sync "
                             f"(default: {DEFAULT_SUBDIR})")
    parser.add_argument("--box-folder-id", default=DEFAULT_BOX_FOLDER_ID,
                        help=f"Target Box folder id "
                             f"(default: {DEFAULT_BOX_FOLDER_ID})")
    parser.add_argument("--mode", default="upload",
                        choices=["upload", "download"],
                        help="Sync direction (default: upload)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.config:
        set_config_path(args.config)
    cfg = load_base_config()

    output_dir = cfg.get("output_dir")
    if not output_dir:
        print("ERROR: output_dir not found in config.")
        sys.exit(1)
    local_dir = Path(output_dir) / args.subdir

    box_cache = cfg.get("box_cache_dir", {})
    if not isinstance(box_cache, dict):
        box_cache = {}
    box_cred_path = box_cache.get("box_cred_path")

    print(f"\n{'=' * 60}")
    print("  Generation Testing → Box Sync")
    print(f"{'=' * 60}")
    print(f"  Local directory : {local_dir}")
    print(f"  Box folder ID   : {args.box_folder_id} (generation_testing)")
    print(f"  Box credentials : {box_cred_path or 'auto-discover'}")
    print(f"  Mode            : {args.mode}")
    print(f"  Workers         : {args.workers}")
    print(f"  Dry run         : {args.dry_run}")
    print(f"{'=' * 60}\n")

    local_dir.mkdir(parents=True, exist_ok=True)

    from dataloader.postprocess.box_service import SyncService

    svc = SyncService(
        local_root=str(local_dir),
        box_folder_id=args.box_folder_id,
        mode=args.mode,
        workers=args.workers,
        dry_run=args.dry_run,
        box_cred_path=box_cred_path,
        config=cfg,
        exclude_dir_patterns=[".chunks_*"],
    )
    svc.process_files()


if __name__ == "__main__":
    main()
