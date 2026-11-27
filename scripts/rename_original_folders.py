import os
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(
        description="Rename subfolders ending with '_original' in a directory to remove the suffix."
    )
    parser.add_argument(
        "directory",
        type=str,
        help="Path to the directory containing the subfolders."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be renamed without actually renaming them."
    )
    args = parser.parse_args()

    target_dir = Path(args.directory).resolve()

    if not target_dir.exists():
        print(f"Error: The directory '{target_dir}' does not exist.")
        return

    if not target_dir.is_dir():
        print(f"Error: '{target_dir}' is not a directory.")
        return

    print(f"Scanning subfolders in '{target_dir}'...")

    subfolders = [p for p in target_dir.iterdir() if p.is_dir()]
    targets = []

    for folder in subfolders:
        if folder.name.endswith("_original"):
            new_name = folder.name[:-len("_original")]
            new_path = folder.parent / new_name
            targets.append((folder, new_path))

    if not targets:
        print("No subfolders ending with '_original' were found.")
        return

    print(f"\nFound {len(targets)} subfolders to rename:")
    for old_path, new_path in targets:
        print(f"  - '{old_path.name}' -> '{new_path.name}'")

    if args.dry_run:
        print("\n[Dry Run] No folders were actually renamed.")
        return

    # Ask for confirmation
    confirm = input("\nDo you want to proceed with renaming these folders? (y/N): ").strip().lower()
    if confirm not in ('y', 'yes'):
        print("Renaming cancelled.")
        return

    print("\nRenaming folders...")
    success_count = 0
    for old_path, new_path in targets:
        if new_path.exists():
            print(f"Warning: Cannot rename '{old_path.name}' to '{new_path.name}' because the target folder already exists. Skipping.")
            continue
        try:
            old_path.rename(new_path)
            print(f"Successfully renamed: '{old_path.name}' -> '{new_path.name}'")
            success_count += 1
        except Exception as e:
            print(f"Error renaming '{old_path.name}': {e}")

    print(f"\nDone. Successfully renamed {success_count} out of {len(targets)} folders.")

if __name__ == "__main__":
    main()
