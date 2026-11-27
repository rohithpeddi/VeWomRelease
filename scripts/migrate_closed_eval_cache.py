#!/usr/bin/env python3
"""
Utility script to migrate closed-source evaluation cache folders to the new partitioned structure.
It re-calculates the absolute path MD5 hashes and copies/moves cache data to:
  cache_dir/{generation_setting}/{generation_model}/{dataset}/{video_stem}_{new_hash}/
"""

import os
import sys
import argparse
import hashlib
import shutil
from pathlib import Path

# Add project root to path to allow importing configs
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configs import load_base_config, set_config_path, update_config_segments_root


def main():
    parser = argparse.ArgumentParser(
        description="Migrate old closed-source evaluation caches to the new partitioned structure."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to closed_evaluation_utd.yaml",
    )
    parser.add_argument(
        "--generation-model",
        type=str,
        default=None,
        choices=["wan2.7", "pixverse"],
        help="Closed-source generation model to migrate to (default: from config).",
    )
    parser.add_argument(
        "--generation-setting",
        type=str,
        default=None,
        choices=["zero_shot", "detection", "textual_anticipation"],
        help="Generation setting to migrate to (default: from config).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be migrated without moving/copying files.",
    )
    parser.add_argument(
        "--mode",
        choices=["copy", "move"],
        default="copy",
        help="Whether to copy or move cache files (default: copy).",
    )
    args = parser.parse_args()

    # Load config
    set_config_path(args.config)
    cfg = load_base_config()

    # Override config values with CLI arguments if provided
    if args.generation_model:
        cfg["generation_model"] = args.generation_model
    if args.generation_setting:
        cfg["generation_setting"] = args.generation_setting

    # Re-apply segments_root partitioning in case generation_model was overridden
    update_config_segments_root(cfg)

    # Extract parameters
    gen_model = cfg.get("generation_model")
    gen_setting = cfg.get("generation_setting")
    if not gen_model or not gen_setting:
        print("Error: generation_model and generation_setting must be configured in the YAML or passed via CLI.")
        sys.exit(1)

    # Get base cache dir (before partitioning it)
    base_cache_dir = Path(cfg.get("cache_dir", "~/.cache/video_eval")).expanduser()
    partitioned_cache_dir = base_cache_dir / gen_setting / gen_model

    print("=" * 60)
    print(" CLOSED-SOURCE EVALUATION CACHE MIGRATOR")
    print("=" * 60)
    print(f"Base Cache Directory:             {base_cache_dir}")
    print(f"Target Partitioned Cache Dir:     {partitioned_cache_dir}")
    print(f"Model:                            {gen_model}")
    print(f"Setting:                          {gen_setting}")
    print(f"Mode:                             {args.mode.upper()}")
    if args.dry_run:
        print("!!! RUNNING IN DRY-RUN MODE — NO FILES WILL BE MODIFIED !!!")
    print("=" * 60)

    # Resolve dataset segments roots from config
    datasets = cfg.get("datasets", {})
    dataset_video_dirs = {}
    for ds_name, ds_cfg in datasets.items():
        if isinstance(ds_cfg, dict) and "segments_root" in ds_cfg:
            dataset_video_dirs[ds_name] = Path(ds_cfg["segments_root"])
            print(f"Dataset '{ds_name}' video directory: {dataset_video_dirs[ds_name]}")

    print("=" * 60)

    if not base_cache_dir.exists():
        print(f"Error: Base cache directory {base_cache_dir} does not exist.")
        sys.exit(1)

    migrated_count = 0
    missing_videos_count = 0

    # Scan dataset cache directories nested inside the base cache directory
    for ds_name, video_dir in dataset_video_dirs.items():
        old_ds_cache_dir = base_cache_dir / ds_name
        if not old_ds_cache_dir.exists() or not old_ds_cache_dir.is_dir():
            print(f"No old cache folder found for dataset '{ds_name}' at {old_ds_cache_dir}. Skipping.")
            continue

        print(f"\nScanning old cache for dataset '{ds_name}' at {old_ds_cache_dir}...")
        
        # Find all subdirectories in the dataset cache directory
        old_cache_folders = []
        for item in old_ds_cache_dir.iterdir():
            if item.is_dir():
                # Check if the folder name matches the pattern {video_stem}_{hash}
                parts = item.name.rsplit("_", 1)
                if len(parts) == 2 and len(parts[1]) == 8:
                    old_cache_folders.append(item)

        if not old_cache_folders:
            print(f"No old cache folders found for dataset '{ds_name}' to migrate.")
            continue

        print(f"Found {len(old_cache_folders)} old cache folder(s) for '{ds_name}'.")
        print("-" * 60)

        for old_folder in old_cache_folders:
            folder_name = old_folder.name
            video_stem, old_hash = folder_name.rsplit("_", 1)

            # Search for this video in the dataset video directory
            found_video_path = None
            if video_dir.exists():
                for ext in [".mp4", ".mkv", ".avi", ".webm", ".mov"]:
                    test_path = video_dir / f"{video_stem}{ext}"
                    if test_path.exists():
                        found_video_path = test_path
                        break

            if not found_video_path:
                print(f"  [-] Skipped: '{folder_name}' -> Video file not found in {video_dir}.")
                missing_videos_count += 1
                continue

            # Compute the new absolute path and new hash
            new_abs_path = found_video_path.resolve()
            new_hash = hashlib.md5(str(new_abs_path).encode()).hexdigest()[:8]
            new_folder_name = f"{video_stem}_{new_hash}"

            # Target: partitioned_cache_dir / dataset / new_folder_name
            new_folder_path = partitioned_cache_dir / ds_name / new_folder_name

            print(f"  [+] Migrating: {folder_name}")
            print(f"      New Path:  {new_abs_path}")
            print(f"      New Hash:  {new_hash}")
            print(f"      Target:    {new_folder_path}")

            if not args.dry_run:
                new_folder_path.parent.mkdir(parents=True, exist_ok=True)
                if args.mode == "move":
                    if new_folder_path.exists():
                        # Merge files if target exists
                        for file_item in old_folder.iterdir():
                            shutil.copy2(file_item, new_folder_path / file_item.name)
                        shutil.rmtree(old_folder)
                    else:
                        shutil.move(str(old_folder), str(new_folder_path))
                else:  # copy mode
                    shutil.copytree(old_folder, new_folder_path, dirs_exist_ok=True)

            migrated_count += 1
            print("  " + "-" * 40)

    print("\n" + "=" * 60)
    print(f"Migration Complete! Mode: {'DRY RUN' if args.dry_run else args.mode.upper()}")
    print(f"Successfully migrated: {migrated_count} folder(s)")
    if missing_videos_count > 0:
        print(f"Skipped (video file not found): {missing_videos_count} folder(s)")
    print("=" * 60)


if __name__ == "__main__":
    main()
