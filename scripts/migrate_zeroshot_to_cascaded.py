#!/usr/bin/env python3
"""
Migrate the anticipation method rename: ``zero_shot`` → ``cascaded``.

The historical anticipation "zero_shot" mode (detection-conditioned three-
phase prompt chain) is now named **cascaded**; the ``zero_shot`` key is taken
by the new single-pass pipeline (singlepass_pipeline.py).  This script renames
every on-disk artifact of the old mode so the vacated ``zero_shot`` name can
be reused WITHOUT ``skip_existing`` silently mixing the two methods.

**Run this BEFORE the first ``run_anticipation.py --mode zero_shot`` run.**

What it renames (each step skipped when the source is absent / already done):

  1. Prediction trees      <output-dir>/anticipation/zero_shot      → cascaded
                           <output-dir>/api_anticipation/zero_shot  → cascaded
  2. Predictions symlink   <textual-base>/Predictions/zero_shot     → cascaded
                           (recreated to point at the renamed target)
  3. Scores trees          <textual-base>/Scores/{direct,dtw}/{src}/zero_shot
                           → cascaded, plus summary*.csv/json rewritten
                           (method column/field + summary_zero_shot.csv →
                           summary_cascaded.csv)
  4. Embedding shards      <textual-base>/_embeddings/pred/zero_shot__*.npz
                           → cascaded__*.npz
  5. ``--rewrite-mode-field``   "mode": "zero_shot" → "cascaded" inside the
                           renamed prediction JSONs (provenance only)
  6. ``--box``             rename the ``zero_shot`` subfolder of the Box
                           Predictions folder → ``cascaded`` (needs boxsdk +
                           credentials + proxy on the cluster login nodes)

Detection trees/caches are untouched — detection's ``zero_shot`` is genuinely
zero-shot and keeps its name (cascaded anticipation still reads the
``detection/zero_shot`` / ``api_detection/zero_shot`` cache namespaces).

Usage (Cluster)::

    python scripts/migrate_zeroshot_to_cascaded.py \
        --output-dir /path/to/OUTPUTS/VideoWorldOODAnticipation \
        --textual-base /path/to/DATASETS/VideoWorldOOD/TextualAnticipation \
        --rewrite-mode-field --box \
        --box-cred /path/to/box_cred.json
    # add --dry-run first to preview every action
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

OLD, NEW = "zero_shot", "cascaded"
DEFAULT_BOX_PREDICTIONS_FOLDER = "<YOUR_BOX_FOLDER_ID>"


def _log(msg: str) -> None:
    print(f"  {msg}")


def rename_dir(src: Path, dst: Path, dry: bool) -> bool:
    """Rename src→dst; returns True when a rename happened (or would)."""
    if not src.exists() and not src.is_symlink():
        _log(f"[skip] {src} (absent)")
        return False
    if dst.exists() or dst.is_symlink():
        _log(f"[skip] {src} → {dst} (target already exists)")
        return False
    _log(f"[{'DRY' if dry else 'mv'}] {src} → {dst}")
    if not dry:
        src.rename(dst)
    return True


def migrate_prediction_trees(output_dir: Path, dry: bool) -> None:
    print("\n── 1. Prediction trees ──")
    for root in ("anticipation", "api_anticipation"):
        rename_dir(output_dir / root / OLD, output_dir / root / NEW, dry)


def migrate_predictions_symlink(base: Path, output_dir: Path, dry: bool) -> None:
    print("\n── 2. Predictions symlink ──")
    link = base / "Predictions" / OLD
    new_link = base / "Predictions" / NEW
    if not link.is_symlink():
        # Plain dir (copied layout) → simple rename covers it.
        rename_dir(link, new_link, dry)
        return
    # Read the RAW link target (os.readlink, not resolve(): by this point
    # step 1 has renamed the target dir, so the old link is dangling and
    # resolve() would fall back to the link's own path → self-reference).
    import os
    raw = Path(os.readlink(link))
    target = raw.parent / NEW if raw.name == OLD else raw
    _log(f"[{'DRY' if dry else 'ln'}] {new_link} → {target}  (remove old link)")
    if not dry:
        link.unlink()
        if not new_link.exists() and not new_link.is_symlink():
            new_link.symlink_to(target, target_is_directory=True)


def migrate_scores(base: Path, dry: bool) -> None:
    print("\n── 3. Scores trees + summaries ──")
    scores = base / "Scores"
    if not scores.is_dir():
        _log(f"[skip] {scores} (absent)")
        return
    for combo in sorted(scores.glob("*/*")):
        if not combo.is_dir():
            continue
        rename_dir(combo / OLD, combo / NEW, dry)
        # summary_zero_shot.csv → summary_cascaded.csv
        old_csv = combo / f"summary_{OLD}.csv"
        new_csv = combo / f"summary_{NEW}.csv"
        rename_dir(old_csv, new_csv, dry)
        # rewrite the method column/field in every summary file
        for f in [combo / "summary.csv", new_csv]:
            if f.is_file():
                _rewrite_csv_method(f, dry)
        sj = combo / "summary.json"
        if sj.is_file():
            _rewrite_json_method(sj, dry)


def _rewrite_csv_method(path: Path, dry: bool) -> None:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        fieldnames = rows[0].keys() if rows else []
    changed = sum(1 for r in rows if r.get("method") == OLD)
    if not changed:
        return
    _log(f"[{'DRY' if dry else 'csv'}] {path}: {changed} method cells → {NEW}")
    if dry:
        return
    for r in rows:
        if r.get("method") == OLD:
            r["method"] = NEW
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames))
        w.writeheader()
        w.writerows(rows)


def _rewrite_json_method(path: Path, dry: bool) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    changed = sum(1 for r in data if isinstance(r, dict) and r.get("method") == OLD)
    if not changed:
        return
    _log(f"[{'DRY' if dry else 'json'}] {path}: {changed} method fields → {NEW}")
    if dry:
        return
    for r in data:
        if isinstance(r, dict) and r.get("method") == OLD:
            r["method"] = NEW
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False),
                    encoding="utf-8")


def migrate_embedding_shards(base: Path, dry: bool) -> None:
    print("\n── 4. Embedding shards ──")
    pred_dir = base / "_embeddings" / "pred"
    if not pred_dir.is_dir():
        _log(f"[skip] {pred_dir} (absent)")
        return
    for shard in sorted(pred_dir.glob(f"{OLD}__*.npz")):
        rename_dir(shard, shard.with_name(shard.name.replace(f"{OLD}__", f"{NEW}__", 1)), dry)


def rewrite_mode_field(output_dir: Path, dry: bool) -> None:
    print("\n── 5. Rewrite \"mode\" field inside cascaded prediction JSONs ──")
    n = 0
    for root in ("anticipation", "api_anticipation"):
        tree = output_dir / root / NEW
        if not tree.is_dir():
            continue
        for fp in tree.glob("*/*/*.json"):
            try:
                d = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if d.get("mode") == OLD:
                n += 1
                if not dry:
                    d["mode"] = NEW
                    fp.write_text(json.dumps(d, indent=2, ensure_ascii=False),
                                  encoding="utf-8")
    _log(f"[{'DRY' if dry else 'ok'}] {n} prediction files "
         f"{'would be' if dry else ''} rewritten mode→{NEW}")


def migrate_box(folder_id: str, cred_path: str, dry: bool) -> None:
    print("\n── 6. Box Predictions subfolder rename ──")
    from boxsdk import Client, CCGAuth
    creds = json.loads(Path(cred_path).read_text(encoding="utf-8"))
    client = Client(CCGAuth(client_id=creds["client_id"],
                            client_secret=creds["client_secret"],
                            user=creds["user_id"]))
    old_id = new_exists = None
    for it in client.folder(folder_id).get_items(fields=["id", "name", "type"]):
        if it.type == "folder" and it.name == OLD:
            old_id = it.id
        if it.type == "folder" and it.name == NEW:
            new_exists = it.id
    if old_id is None:
        _log(f"[skip] no '{OLD}' subfolder under Box folder {folder_id}")
        return
    if new_exists is not None:
        _log(f"[skip] '{NEW}' already exists on Box (id {new_exists}) — "
             f"resolve manually to avoid merging")
        return
    _log(f"[{'DRY' if dry else 'box'}] rename Box folder {old_id}: {OLD} → {NEW}")
    if not dry:
        client.folder(old_id).update_info(data={"name": NEW})


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Rename the anticipation method zero_shot → cascaded "
                    "across all on-disk artifacts.")
    ap.add_argument("--output-dir", required=True,
                    help="Anticipation output root (contains anticipation/, "
                         "api_anticipation/).")
    ap.add_argument("--textual-base", default=None,
                    help="TextualAnticipation base (contains Predictions/, "
                         "Scores/, _embeddings/). Omit to skip steps 2-4.")
    ap.add_argument("--rewrite-mode-field", action="store_true",
                    help="Also rewrite \"mode\": \"zero_shot\" → \"cascaded\" "
                         "inside the renamed prediction JSONs.")
    ap.add_argument("--box", action="store_true",
                    help="Also rename the zero_shot subfolder of the Box "
                         "Predictions folder.")
    ap.add_argument("--box-folder-id", default=DEFAULT_BOX_PREDICTIONS_FOLDER)
    ap.add_argument("--box-cred", default=None,
                    help="box_cred.json path (required with --box).")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    print(f"{'=' * 60}\n  Migration: {OLD} → {NEW}  (dry_run={args.dry_run})\n{'=' * 60}")

    migrate_prediction_trees(output_dir, args.dry_run)
    if args.textual_base:
        base = Path(args.textual_base)
        migrate_predictions_symlink(base, output_dir, args.dry_run)
        migrate_scores(base, args.dry_run)
        migrate_embedding_shards(base, args.dry_run)
    if args.rewrite_mode_field:
        rewrite_mode_field(output_dir, args.dry_run)
    if args.box:
        if not args.box_cred:
            print("ERROR: --box needs --box-cred.")
            sys.exit(1)
        migrate_box(args.box_folder_id, args.box_cred, args.dry_run)

    print("\nDone. The 'zero_shot' name is now free for the single-pass "
          "pipeline (run_anticipation.py --mode zero_shot).")


if __name__ == "__main__":
    main()
