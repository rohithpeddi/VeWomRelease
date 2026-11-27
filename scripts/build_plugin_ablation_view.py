"""Build a per-variant symlink view over a plugin-ablation generation tree.

The plugin-ablation trees are laid out per SEGMENT::

    plugin_ablation_<model>/<dataset>/<segment_stem>/<variant>.mp4

which is hostile to the evaluation pipeline in two ways:

1. Every segment directory contains a file called ``baseline.mp4``, so
   ``cache_io.stem_of()`` returns ``"baseline"`` for hundreds of distinct
   videos. Cache *directories* stay unique (they carry an md5 of the
   resolved path), but any later pairing/scoring collapses.
2. ``run_tools._discover_videos`` globs recursively, so pointing it at
   ``<dataset>/`` sweeps up every variant of every segment in one run —
   there is no clean unit to shard on.

This script writes a sibling view::

    plugin_ablation_<model>_view/<variant>/<dataset>/<segment_stem>.mp4

where each entry is a symlink to the real clip. That restores the
conventional ``<cell>/<dataset>/<segment_stem>.mp4`` shape: stems are
unique and correct, each ``<variant>/<dataset>`` is a shardable cell, and
``run_tools._video_id`` still keys the cache on the RESOLVED target path,
so the two views never disagree about a video's identity.

Symlinks are relative, so the view survives the tree being moved as long
as it stays a sibling of the generation root.

Example::

    python scripts/build_plugin_ablation_view.py \\
        --generation-root ~/OUTPUTS/VideoGeneration/plugin_ablation_cosmos3 \\
        --datasets oops --mode build
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List


def build(root: Path, view: Path, datasets: List[str], dry_run: bool) -> Dict[str, int]:
    stats = {"linked": 0, "existing": 0, "skipped_nonvideo": 0, "retargeted": 0}
    for ds in sorted(datasets):
        ds_dir = root / ds
        if not ds_dir.is_dir():
            continue
        for seg_dir in sorted(ds_dir.iterdir()):
            if not seg_dir.is_dir() or seg_dir.name.startswith("."):
                continue
            for mp4 in sorted(seg_dir.glob("*.mp4")):
                variant = mp4.stem                    # baseline / tedio / ...
                dest_dir = view / variant / ds
                dest = dest_dir / f"{seg_dir.name}.mp4"
                # Relative target keeps the view portable alongside the tree.
                rel = os.path.relpath(mp4, dest_dir)
                if dest.is_symlink():
                    if os.readlink(dest) == rel:
                        stats["existing"] += 1
                        continue
                    if not dry_run:
                        dest.unlink()
                    stats["retargeted"] += 1
                elif dest.exists():
                    # A real file sitting where a link belongs — never clobber.
                    stats["skipped_nonvideo"] += 1
                    continue
                if not dry_run:
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    dest.symlink_to(rel)
                stats["linked"] += 1
    return stats


def verify(view: Path, datasets: List[str]) -> int:
    broken = total = 0
    per_cell: Dict[str, int] = {}
    for variant_dir in sorted(p for p in view.glob("*") if p.is_dir()):
        for ds in sorted(datasets):
            cell = variant_dir / ds
            if not cell.is_dir():
                continue
            n = 0
            for link in sorted(cell.glob("*.mp4")):
                total += 1
                n += 1
                if not link.resolve().exists():
                    broken += 1
                    if broken <= 20:
                        print(f"  BROKEN {link}")
            per_cell[f"{variant_dir.name}/{ds}"] = n
    for k in sorted(per_cell):
        print(f"  {k:<44} {per_cell[k]:6d}")
    print(f"verify: {total} links, {broken} broken")
    return 1 if broken else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--generation-root", type=Path, required=True)
    ap.add_argument("--view-root", type=Path, default=None,
                    help="Default: <generation-root>_view")
    ap.add_argument("--datasets", nargs="+", default=["oops", "captaincook"])
    ap.add_argument("--mode", default="build", choices=["build", "verify"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = args.generation_root.expanduser()
    view = (args.view_root.expanduser() if args.view_root
            else root.parent / (root.name + "_view"))

    if args.mode == "verify":
        print(f"verify view: {view}")
        return verify(view, args.datasets)

    stats = build(root, view, args.datasets, args.dry_run)
    print(f"build{' (dry-run)' if args.dry_run else ''} -> {view}")
    print(f"  linked={stats['linked']} existing={stats['existing']} "
          f"retargeted={stats['retargeted']} "
          f"skipped_nonvideo={stats['skipped_nonvideo']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
