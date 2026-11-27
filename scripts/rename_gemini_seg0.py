#!/usr/bin/env python3
"""Normalize gemini31pro TextualAnticipation JSON filenames to {video_id}_{seg_id}.json.

The gemini31pro export dropped the `_seg0` suffix for segment-0 files (while
keeping `_seg1`, `_seg2`, ... explicit). This makes them inconsistent with the
qwen3vl folder, which always names files `<video_id>_seg<N>.json`.

For every top-level *.json in each dataset subfolder, if the name does NOT already
end in `_seg<N>.json`, insert `_seg0` before the extension. Files that already
carry a `_seg<N>` suffix and the `_raw/` subdirectories are left untouched.
"""
import argparse
import re
import sys
from pathlib import Path

# Matches a trailing _seg<digits> just before .json
SEG_RE = re.compile(r"_seg\d+$")

DEFAULT_ROOT = Path(r"/path/to/VideoWorldOOD\TextualAnticipation\gemini31pro")
SUBFOLDERS = ["captaincook", "oops"]


def plan_renames(sub_dir: Path):
    """Yield (src, dst) pairs for files that need a _seg0 suffix."""
    for src in sorted(sub_dir.glob("*.json")):
        stem = src.stem  # filename without .json
        if SEG_RE.search(stem):
            continue  # already has _seg<N>
        yield src, src.with_name(f"{stem}_seg0.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                    help="gemini31pro root folder")
    ap.add_argument("--apply", action="store_true",
                    help="perform the rename (default is a dry run)")
    args = ap.parse_args()

    if not args.root.is_dir():
        sys.exit(f"ERROR: root not found: {args.root}")

    total_renamed = 0
    total_skipped = 0
    for sub in SUBFOLDERS:
        sub_dir = args.root / sub
        if not sub_dir.is_dir():
            print(f"[warn] missing subfolder: {sub_dir}")
            continue

        renames = list(plan_renames(sub_dir))
        all_json = list(sub_dir.glob("*.json"))
        skipped = len(all_json) - len(renames)

        # Safety: refuse if any target already exists.
        collisions = [dst for _, dst in renames if dst.exists()]
        if collisions:
            for dst in collisions:
                print(f"[collision] target already exists: {dst}")
            sys.exit("Aborting due to collisions; no files changed.")

        print(f"\n== {sub}: {len(renames)} to rename, {skipped} already OK ==")
        for src, dst in renames:
            print(f"  {src.name}  ->  {dst.name}")
            if args.apply:
                src.rename(dst)
        total_renamed += len(renames)
        total_skipped += skipped

    mode = "RENAMED" if args.apply else "WOULD RENAME (dry run)"
    print(f"\n{mode}: {total_renamed} files; left untouched: {total_skipped}")
    if not args.apply:
        print("Re-run with --apply to perform the rename.")


if __name__ == "__main__":
    main()
