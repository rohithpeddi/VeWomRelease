"""
One-time migration: rename detection/anticipation outputs + ThinkingCaches to
the ``{video_id}_seg{segment_id}`` convention.

Historically ``driver.out_stem`` dropped the ``_seg0`` suffix for segment 0, so
seg-0 predictions/caches were saved as ``{video_id}.json`` while the source
VideoContext clips are ``{video_id}_seg{N}.mp4`` (including ``_seg0``). This
brings the on-disk files in line with the (now-fixed) out_stem.

**Content-authoritative**: reads each JSON's ``video_id`` + ``segment_id`` and
renames to ``{video_id}_seg{segment_id}.json`` — never guesses from the
filename. Only renames files whose current stem is exactly the bare
``{video_id}`` (the old seg-dropped form); anything else (already-suffixed,
horizon-suffixed, or a filename/content mismatch) is left untouched and
reported. Dry-run by default; pass ``--apply`` to rename.

Idempotent: re-running after ``--apply`` reports everything as already-correct.

Usage::

    python scripts/rename_outputs_to_seg.py --root ~/OUTPUTS/VideoWorldOODAnticipation
    python scripts/rename_outputs_to_seg.py --root ~/OUTPUTS/VideoWorldOODAnticipation --apply
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterator, Optional, Tuple

# video_id + segment_id sit at the top of every prediction/cache JSON, so we
# read just the head instead of parsing the whole (potentially large) file.
_VID_RE = re.compile(r'"video_id"\s*:\s*"((?:[^"\\]|\\.)*)"')
_SEG_RE = re.compile(r'"segment_id"\s*:\s*(\d+)')
_HEAD_BYTES = 4096


def read_identity(path: Path) -> Optional[Tuple[str, int]]:
    """Return (video_id, segment_id) from the JSON head; None if unreadable.

    Fast path: regex over the first bytes. Falls back to a full parse only
    when the head doesn't contain both keys.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            head = f.read(_HEAD_BYTES)
    except OSError:
        return None
    mv, ms = _VID_RE.search(head), _SEG_RE.search(head)
    if mv and ms:
        return mv.group(1), int(ms.group(1))
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    vid, seg = data.get("video_id"), data.get("segment_id")
    if isinstance(vid, str) and isinstance(seg, int):
        return vid, seg
    return None

PRED_METHODS = [
    "detection/zero_shot", "detection/agent",
    "anticipation/zero_shot", "anticipation/agent",
]


def iter_leaf_dirs(root: Path) -> Iterator[Path]:
    """Yield every ``{method}/{model}/{dataset}`` dir holding prediction JSONs,
    plus the mirror under ``thinking/``."""
    for method in PRED_METHODS:
        base = root / method
        if base.is_dir():
            for model in sorted(p for p in base.iterdir() if p.is_dir()):
                for ds in sorted(p for p in model.iterdir() if p.is_dir()):
                    yield ds
    tbase = root / "thinking"
    if tbase.is_dir():
        for method in PRED_METHODS:
            base = tbase / method
            if base.is_dir():
                for model in sorted(p for p in base.iterdir() if p.is_dir()):
                    for ds in sorted(p for p in model.iterdir() if p.is_dir()):
                        yield ds


def process_dir(d: Path, apply: bool, stats: Counter, samples: list) -> None:
    for path in sorted(d.glob("*.json")):
        ident = read_identity(path)
        if ident is None:
            stats["no_id"] += 1
            continue
        vid, seg = ident

        correct = f"{vid}_seg{seg}"
        cur = path.stem
        if cur == correct:
            stats["already_ok"] += 1
            continue
        if cur != vid:
            # Neither the bare id nor the correct name — unexpected shape
            # (horizon suffix, or filename/content mismatch). Leave it alone.
            stats["unexpected"] += 1
            if len(samples) < 15:
                samples.append(f"UNEXPECTED  {path.parent}/{cur}.json "
                               f"(content: video_id={vid} segment_id={seg})")
            continue

        target = path.with_name(correct + ".json")
        if target.exists():
            stats["collision"] += 1
            if len(samples) < 15:
                samples.append(f"COLLISION   would overwrite {target}")
            continue

        if len(samples) < 15:
            samples.append(f"RENAME      {cur}.json -> {correct}.json  ({path.parent})")
        if apply:
            path.rename(target)
        stats["renamed"] += 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--root", default="~/OUTPUTS/VideoWorldOODAnticipation",
                    help="Anticipation output root (predictions + thinking).")
    ap.add_argument("--apply", action="store_true",
                    help="Actually rename (default: dry-run).")
    args = ap.parse_args()

    root = Path(os.path.expanduser(args.root))
    if not root.is_dir():
        raise SystemExit(f"root not found: {root}")

    stats: Counter = Counter()
    samples: list = []
    n_dirs = 0
    for d in iter_leaf_dirs(root):
        n_dirs += 1
        process_dir(d, args.apply, stats, samples)

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"[{mode}] root={root}  scanned {n_dirs} leaf dirs")
    print("-" * 60)
    for s in samples:
        print("  " + s)
    if not samples:
        print("  (no files to change)")
    print("-" * 60)
    print(f"  renamed     : {stats['renamed']}"
          f"{' (would rename)' if not args.apply else ''}")
    print(f"  already_ok  : {stats['already_ok']}")
    print(f"  unexpected  : {stats['unexpected']}  (left untouched — review if >0)")
    print(f"  collision   : {stats['collision']}  (left untouched — review if >0)")
    print(f"  no_id       : {stats['no_id']}  (no video_id/segment_id in JSON)")
    print(f"  read_error  : {stats['read_error']}")
    if not args.apply and stats["renamed"]:
        print("\n  Re-run with --apply to perform the renames above.")


if __name__ == "__main__":
    main()
