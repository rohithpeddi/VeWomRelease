#!/usr/bin/env python3
"""
Merge duplicate video cache folders caused by path/signature changes.

When a video is moved or its absolute path changes, the MD5-based
``_video_id`` function generates a different hash suffix, creating a
second cache folder for the same logical video.  This script detects
such duplicates, merges their contents into one canonical folder, and
removes the old folder(s).

Duplicate detection heuristic
-----------------------------
Each cache folder name follows the pattern:

    {video_stem}_{md5_hash_8chars}[_suffix]

e.g. ``ood_captaincook_54_seg0_464p605_470p328_abc12345_original``

The "video stem" is everything except the last ``_XXXXXXXX`` hash
token (and optional ``_original`` / ``_gen_N`` suffix).  Two folders
sharing the same video stem (+ suffix) are considered duplicates.

Merge strategy
--------------
- The **newer** folder (by most-recent file mtime) is kept as the
  canonical target.
- Files from the older folder are copied into the target **only if**
  the file does not already exist there (no overwrites).
- After a successful merge the older folder is deleted.

Usage
-----
    # Dry run — shows what would be merged, no changes made
    python scripts/merge_duplicate_cache_folders.py \
        /path/to/VideoWorldOODCache/captaincook --dry-run

    # Actual merge
    python scripts/merge_duplicate_cache_folders.py \
        /path/to/VideoWorldOODCache/captaincook

    # Merge ALL datasets
    python scripts/merge_duplicate_cache_folders.py \
        /path/to/VideoWorldOODCache
"""

import argparse
import os
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


# Regex to strip the 8-char hex hash from folder names.
# Matches: _{8 hex chars} optionally followed by _original or _gen_N
# We capture: (stem_before_hash)(hash)(suffix)
_HASH_RE = re.compile(
    r"^(.+?)_([0-9a-f]{8})((?:_original|_gen_\d+)?)$"
)


def extract_video_stem(folder_name: str) -> Tuple[str, str]:
    """Return (video_stem, suffix) from a cache folder name.

    The video_stem is everything before the 8-char MD5 hash, and suffix
    is the optional ``_original`` or ``_gen_N`` part.

    Returns ("", "") if the name doesn't match the expected pattern.
    """
    m = _HASH_RE.match(folder_name)
    if m:
        return m.group(1), m.group(3)
    return "", ""


def get_newest_mtime(folder: Path) -> float:
    """Return the most recent modification time of any file in *folder*."""
    newest = 0.0
    for root, _dirs, files in os.walk(folder):
        for f in files:
            try:
                mt = os.path.getmtime(os.path.join(root, f))
                if mt > newest:
                    newest = mt
            except OSError:
                pass
    return newest


def count_files(folder: Path) -> int:
    """Count total files (recursively) under *folder*."""
    total = 0
    for _root, _dirs, files in os.walk(folder):
        total += len(files)
    return total


def merge_folders(src: Path, dst: Path, dry_run: bool = False) -> int:
    """Copy files from *src* into *dst*, skipping existing files.

    Returns the number of files actually copied.
    """
    copied = 0
    for root, dirs, files in os.walk(src):
        rel_root = Path(root).relative_to(src)
        dst_root = dst / rel_root
        for f in files:
            src_file = Path(root) / f
            dst_file = dst_root / f
            if dst_file.exists():
                continue  # don't overwrite
            if dry_run:
                print(f"    COPY {src_file.relative_to(src)} → {dst_file}")
                copied += 1
            else:
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(src_file), str(dst_file))
                copied += 1
    return copied


def find_duplicates(cache_dir: Path) -> Dict[str, List[Path]]:
    """Scan *cache_dir* for subfolders sharing the same video stem.

    Returns a dict mapping ``(video_stem, suffix)`` → list of folders
    (only entries with ≥ 2 folders, i.e. actual duplicates).
    """
    stem_to_folders: Dict[str, List[Path]] = defaultdict(list)

    if not cache_dir.is_dir():
        print(f"ERROR: {cache_dir} is not a directory.", file=sys.stderr)
        sys.exit(1)

    for entry in sorted(cache_dir.iterdir()):
        if not entry.is_dir():
            continue
        stem, suffix = extract_video_stem(entry.name)
        if stem:
            key = f"{stem}{suffix}"
            stem_to_folders[key].append(entry)

    # Keep only groups with duplicates
    return {k: v for k, v in stem_to_folders.items() if len(v) >= 2}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge duplicate video cache folders.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "cache_dir",
        help="Path to the dataset cache directory "
             "(e.g. /path/to/VideoWorldOODCache/captaincook).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be merged without making any changes.",
    )
    parser.add_argument(
        "--keep", choices=["newer", "older", "larger"],
        default="newer",
        help="Which duplicate folder to keep as the canonical target. "
             "'newer' = most recent file mtime, "
             "'older' = earliest file mtime, "
             "'larger' = most files. Default: newer.",
    )
    parser.add_argument(
        "--recursive", action="store_true",
        help="Scan all immediate subdirectories of cache_dir as "
             "separate dataset folders (e.g. pass the top-level "
             "VideoWorldOODCache dir and process captaincook, oops, etc.).",
    )
    args = parser.parse_args()

    root = Path(args.cache_dir)
    if not root.is_dir():
        print(f"ERROR: {root} does not exist or is not a directory.",
              file=sys.stderr)
        sys.exit(1)

    # Collect dataset directories to scan
    if args.recursive:
        dataset_dirs = sorted(
            d for d in root.iterdir() if d.is_dir() and d.name != "logs"
        )
    else:
        dataset_dirs = [root]

    grand_total_merged = 0
    grand_total_copied = 0
    grand_total_deleted = 0

    for ds_dir in dataset_dirs:
        duplicates = find_duplicates(ds_dir)
        if not duplicates:
            print(f"\n[{ds_dir.name}] No duplicates found.")
            continue

        print(f"\n{'=' * 70}")
        print(f"  {ds_dir.name}: {len(duplicates)} duplicate group(s) found")
        print(f"{'=' * 70}")

        for key, folders in sorted(duplicates.items()):
            print(f"\n  Video stem: {key}")
            print(f"  Folders ({len(folders)}):")

            # Gather stats
            folder_info = []
            for f in folders:
                mt = get_newest_mtime(f)
                fc = count_files(f)
                folder_info.append((f, mt, fc))
                print(f"    • {f.name}  ({fc} files, newest mtime: {mt:.0f})")

            # Pick the canonical target
            if args.keep == "newer":
                folder_info.sort(key=lambda x: x[1], reverse=True)
            elif args.keep == "older":
                folder_info.sort(key=lambda x: x[1])
            elif args.keep == "larger":
                folder_info.sort(key=lambda x: x[2], reverse=True)

            target = folder_info[0][0]
            sources = [fi[0] for fi in folder_info[1:]]

            print(f"  → Keep: {target.name}")
            for src in sources:
                print(f"  ← Merge & delete: {src.name}")

            # Merge
            for src in sources:
                copied = merge_folders(src, target, dry_run=args.dry_run)
                grand_total_copied += copied
                if copied:
                    print(f"    Copied {copied} new file(s) from {src.name}")
                else:
                    print(f"    No new files to copy from {src.name}")

                # Delete the source
                if not args.dry_run:
                    shutil.rmtree(str(src))
                    print(f"    Deleted {src.name}")
                else:
                    print(f"    [DRY-RUN] Would delete {src.name}")

                grand_total_deleted += 1

            grand_total_merged += 1

    # Summary
    print(f"\n{'=' * 70}")
    print(f"  Summary")
    print(f"{'=' * 70}")
    print(f"  Duplicate groups merged : {grand_total_merged}")
    print(f"  Files copied            : {grand_total_copied}")
    print(f"  Folders deleted         : {grand_total_deleted}")
    if args.dry_run:
        print(f"  Mode                    : DRY RUN (no changes made)")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()
