#!/usr/bin/env python3
"""
Sync the COMPLETE perception-cache folders for a hand-picked set of segment
``video_id``s from the cluster to a single Box folder.

This is the "visualise the caches" transfer step: it takes the five selected
segments and pushes **everything** in their cache folders (all tool JSON, the
``viz/`` overlay PNGs, ``depth_maps/``, ``scene_flow/``, ``clip_features/`` /
``vjepa2_features/`` ``.npy`` matrices, ``pipeline.log`` …) up to Box so the
caches can be browsed / inspected there.

It covers the full dataset x generation matrix in ONE run by *discovering*
matching cache folders under both roots, at any depth, instead of hard-coding
variant / setting names:

  OPEN root   ``VideoWorldOODCache``
     - originals            : ``{root}/{dataset}/{stem}_..._original/``
     - open-source gens     : ``{root}/paper_ablation/{cond}/{variant}/{iter}/{dataset}/{stem}_..._gen_{n}/``
                              (also any ``i2v/`` / ``v2v/`` / ``anticipation/`` subtrees)
  CLOSED root ``ClosedVideoWorldOODCache``
     - Wan2.7 / Pixverse    : ``{root}/{setting}/{model}/{dataset}/{stem}_.../``

A cache folder is selected iff its canonical segment key
(``dataloader.datasets.video_id_filter.cache_name_to_segment_key`` — strips the
timestamps, md5 hash and ``_original`` / ``_gen_{n}`` suffix) is EXACTLY one of
the requested ids.  Exact equality (not substring) means ``ood_oops_34_seg0``
never accidentally pulls in ``ood_oops_340_seg0``.

Box layout produced (under ``--box-folder-id``, default <YOUR_BOX_FOLDER_ID>)::

    <YOUR_BOX_FOLDER_ID>/
      VideoWorldOODCache/
        oops/ood_oops_2105_seg0_..._original/{object_detector.json, viz/, ...}
        paper_ablation/<cond>/<variant>/<iter>/oops/ood_oops_2105_seg0_..._gen_3/...
      ClosedVideoWorldOODCache/
        zero_shot/wan2.7/oops/ood_oops_2105_seg0_.../...
        detection/pixverse/captaincook/ood_captaincook_105_seg1_.../...

Each root's relative tree is preserved verbatim under a labelled Box subfolder,
so the original provenance (which generation variant / setting / model produced
the cache) is obvious on Box.

Idempotent: files already present on Box (same relative path) are skipped, so a
re-run after an interruption only uploads what is missing.

Run it ON Cluster (that is where the caches and the Box credentials live)::

    # 1) DRY RUN — prints exactly which folders/files would be uploaded.
    python scripts/sync_selected_video_caches_to_box.py --dry-run

    # 2) Real upload once the plan looks right.
    python scripts/sync_selected_video_caches_to_box.py

    # Long-running, detached (survives SSH drop):
    setsid nohup python scripts/sync_selected_video_caches_to_box.py \
        > ~/sync_selected_caches.log 2>&1 < /dev/null &

Common overrides::

    # A different set of ids / a different Box destination folder.
    python scripts/sync_selected_video_caches_to_box.py \
        --video-id ood_oops_2105_seg0 ood_captaincook_1_seg0 \
        --box-folder-id <YOUR_BOX_FOLDER_ID>

    # Point at explicit roots (e.g. UTD paths) instead of the cluster configs.
    python scripts/sync_selected_video_caches_to_box.py \
        --open-cache-root  /path/to/VideoWorldOODCache \
        --closed-cache-root /path/to/VideoWorldOOD/ClosedVideoWorldOODCache

    # Only one root:
    python scripts/sync_selected_video_caches_to_box.py --roots closed
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Project root + scripts dir on sys.path (so `configs`, `dataloader` and the
# sibling `box_sync_common` all import whether run as a script or a module).
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
for _p in (str(_PROJECT_ROOT), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import box_sync_common as bsc  # noqa: E402  (proxy + credential resolution)
from configs import _load_yaml_with_parents  # noqa: E402
from dataloader.datasets.video_id_filter import cache_name_to_segment_key  # noqa: E402

# ---------------------------------------------------------------------------
# Defaults for THIS task
# ---------------------------------------------------------------------------

# The five segments selected for caching / visualisation.
DEFAULT_VIDEO_IDS: List[str] = [
    "ood_oops_2105_seg0",
    "ood_oops_162_seg0",
    "ood_oops_34_seg0",
    "ood_captaincook_1_seg0",
    "ood_captaincook_105_seg1",
]

# Box destination folder — <YOUR_BOX_FOLDER_URL>
DEFAULT_BOX_FOLDER_ID = "<YOUR_BOX_FOLDER_ID>"

# Configs whose `cache_dir` gives each root's on-disk base path (Cluster).
DEFAULT_OPEN_CONFIG = "configs/evaluation/evaluation_pragya.yaml"
DEFAULT_CLOSED_CONFIG = "configs/closed/closed_evaluation_pragya.yaml"


# ---------------------------------------------------------------------------
# Root resolution
# ---------------------------------------------------------------------------

def read_cache_dir(config_rel_or_abs: str) -> Optional[str]:
    """Read the raw ``cache_dir`` from a (possibly inheriting) config file.

    Uses the inheritance-aware loader in isolation so it does NOT disturb the
    process-wide active config.  Returns the *base* root exactly as written in
    the YAML — for the closed config that is the un-partitioned
    ``…/ClosedVideoWorldOODCache`` (the ``{setting}/{model}`` split is applied
    at run time and we want to walk across all of them here).
    """
    cfg_path = Path(config_rel_or_abs)
    if not cfg_path.is_absolute():
        cfg_path = _PROJECT_ROOT / cfg_path
    if not cfg_path.exists():
        return None
    data = _load_yaml_with_parents(cfg_path)
    val = data.get("cache_dir")
    return str(val) if val else None


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def discover_video_dirs(root: Path, selected: Set[str]) -> List[Path]:
    """Find every per-video cache folder under *root* selected by segment key.

    Walks *root* and matches any directory whose name reduces (via
    :func:`cache_name_to_segment_key`) to one of *selected*.  A matched folder
    is not descended into further (its subfolders — ``viz/``, ``depth_maps/`` …
    — are part of the same cache and collected wholesale later).
    """
    matched: List[Path] = []
    root = root.resolve()
    for dirpath, dirnames, _files in os.walk(root):
        base = os.path.basename(dirpath)
        # Video-cache folder names always contain a `_seg<N>` marker; nothing
        # above them (dataset / variant / setting / model dirs) does — so this
        # only ever fires at the right level.
        if "_seg" in base and cache_name_to_segment_key(base) in selected:
            matched.append(Path(dirpath))
            dirnames[:] = []  # stop descending; collect wholesale
    return sorted(matched)


def collect_files(root: Path, video_dirs: List[Path]) -> Dict[str, int]:
    """Return ``{rel_posix_path: size}`` for EVERY file under each video dir.

    Paths are relative to *root* so they reproduce the source tree under the
    Box destination.  Nothing is excluded — viz, depth maps, scene flow,
    feature ``.npy`` matrices and logs are all included.
    """
    files: Dict[str, int] = {}
    root = root.resolve()
    for d in video_dirs:
        for f in d.rglob("*"):
            if f.is_file():
                try:
                    files[f.relative_to(root).as_posix()] = f.stat().st_size
                except (OSError, ValueError):
                    continue
    return files


def _human(nbytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(nbytes) < 1024.0 or unit == "TB":
            return f"{nbytes:.1f} {unit}" if unit != "B" else f"{nbytes} B"
        nbytes /= 1024.0
    return f"{nbytes:.1f} TB"


def _source_label(root: Path, video_dir: Path) -> str:
    """Human label for a matched folder: its path relative to *root*'s parent
    up to (but not including) the video-cache folder name.

    e.g. ``VideoWorldOODCache/paper_ablation/anticipation_text/tedio/3/oops``.
    """
    rel_parent = video_dir.parent.resolve().relative_to(root.resolve().parent)
    return rel_parent.as_posix()


# ---------------------------------------------------------------------------
# Per-root sync
# ---------------------------------------------------------------------------

def sync_root(
    *,
    root: Path,
    dest_subfolder: str,
    box_folder_id: str,
    selected: Set[str],
    cfg: dict,
    box_cred_path: Optional[str],
    workers: int,
    dry_run: bool,
) -> Tuple[int, int]:
    """Discover + upload the selected videos' caches under one root.

    Returns ``(num_files, total_bytes)`` planned for this root.  On ``dry_run``
    this is purely local — no Box client is constructed, so no credentials or
    network are needed to review the plan.
    """
    print("\n" + "-" * 70)
    print(f"  ROOT: {root}")
    print(f"  ->    Box {box_folder_id}/{dest_subfolder}")
    print("-" * 70)

    if not root.exists():
        print("  [skip] root does not exist on this machine.")
        return (0, 0)

    print("  Scanning for matching video-cache folders ...")
    video_dirs = discover_video_dirs(root, selected)

    # Group matched folders by canonical segment key for the plan table.
    by_key: Dict[str, List[Path]] = {k: [] for k in sorted(selected)}
    for d in video_dirs:
        by_key.setdefault(cache_name_to_segment_key(d.name), []).append(d)

    print(f"\n  Matched {len(video_dirs)} cache folder(s):")
    for key in sorted(by_key):
        dirs = by_key.get(key, [])
        if not dirs:
            print(f"    - {key:<28} : (none found under this root)")
            continue
        for d in sorted(dirs):
            print(f"    - {key:<28} : {_source_label(root, d)}/{d.name}")

    if not video_dirs:
        print("\n  Nothing to upload for this root.")
        return (0, 0)

    local_files = collect_files(root, video_dirs)
    total_bytes = sum(local_files.values())
    print(
        f"\n  Plan: {len(local_files)} file(s), {_human(total_bytes)} "
        f"across {len(video_dirs)} folder(s)."
    )

    if dry_run:
        print("  [dry-run] no Box connection made, nothing uploaded.")
        return (len(local_files), total_bytes)

    # Import + construct the Box client only for a real upload.
    from dataloader.postprocess.box_service import SyncService

    svc = SyncService(
        local_root=str(root),
        box_folder_id=box_folder_id,
        mode="upload",
        workers=workers,
        dry_run=dry_run,
        box_cred_path=box_cred_path,
        config=cfg,
    )

    # Create (or resolve) the labelled destination subfolder under the target.
    dest_id = svc.ensure_box_folder_path(box_folder_id, dest_subfolder)
    print(f"  Destination Box folder id: {dest_id}")

    # Skip files already on Box (idempotent / resumable).
    print("  Scanning Box destination for existing files ...")
    box_files = svc.get_box_files(dest_id)
    svc.upload_new(dest_id, local_files, box_files)
    return (len(local_files), total_bytes)


# ---------------------------------------------------------------------------
# Zipped mode: one .zip per video_id (all its folders, both roots)
# ---------------------------------------------------------------------------
#
# Instead of uploading tens of thousands of tiny files, bundle every cache
# folder belonging to a video_id into a single ``<video_id>.zip`` and upload
# that.  A handful of large streamed transfers is dramatically faster over the
# proxy than ~54k per-file round-trips.  Inside each zip, arcnames keep the
# full provenance path ``<RootLabel>/<rel-from-root>/...`` so extraction
# rebuilds the exact same tree the files-mode sync would have produced.

def build_key_zip(
    zip_path: Path,
    entries: List[Tuple[str, Path, Path]],
    compresslevel: int = 1,
) -> int:
    """Zip every file under each of *entries* into *zip_path*.

    *entries* is a list of ``(root_label, root_path, video_dir)``.  Returns the
    number of files written.  ``compresslevel=1`` keeps CPU low — most of the
    payload (PNG/npy/mp4) is already incompressible; the JSON still shrinks.
    """
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_path.with_suffix(".zip.part")
    n = 0
    with zipfile.ZipFile(str(tmp), "w", zipfile.ZIP_DEFLATED,
                         compresslevel=compresslevel) as zf:
        for root_label, root, video_dir in entries:
            for f in sorted(video_dir.rglob("*")):
                if f.is_file():
                    arc = f"{root_label}/{f.relative_to(root).as_posix()}"
                    zf.write(str(f), arc)
                    n += 1
    tmp.replace(zip_path)  # atomic — a partial .part is never mistaken for done
    return n


def zipped_sync(
    *,
    jobs: List[Tuple[str, Path, str]],
    selected: Set[str],
    target_folder_id: str,
    cfg: dict,
    box_cred_path: Optional[str],
    workers: int,
    staging_dir: Path,
    compresslevel: int,
    dry_run: bool,
) -> Tuple[int, int]:
    """Discover, bundle per video_id, and upload one ``.zip`` per id.

    Returns ``(num_zips, total_source_bytes)``.
    """
    # key -> [(root_label, root_path, video_dir), ...]  across all roots
    groups: Dict[str, List[Tuple[str, Path, Path]]] = {k: [] for k in sorted(selected)}
    for _label, root, dest_sub in jobs:
        if not root.exists():
            print(f"  [skip] root does not exist: {root}")
            continue
        print(f"  Scanning {root} ...")
        for vd in discover_video_dirs(root, selected):
            groups.setdefault(cache_name_to_segment_key(vd.name), []).append(
                (dest_sub, root, vd)
            )

    # ---- Plan ----
    print("\n  Per-video-id zip plan:")
    key_bytes: Dict[str, int] = {}
    total_bytes = 0
    for key in sorted(groups):
        entries = groups[key]
        if not entries:
            print(f"    - {key:<28} : (no folders found)")
            continue
        b = sum(
            f.stat().st_size
            for _l, _r, vd in entries for f in vd.rglob("*") if f.is_file()
        )
        key_bytes[key] = b
        total_bytes += b
        print(f"    - {key:<28} : {len(entries)} folder(s), {_human(b)}  -> {key}.zip")

    zip_keys = [k for k in sorted(groups) if groups[k]]
    print(f"\n  Plan: {len(zip_keys)} zip(s), {_human(total_bytes)} of source data.")
    print(f"  Staging dir       : {staging_dir}")
    print(f"  Destination       : Box {target_folder_id} (zips at top level)")

    if dry_run:
        print("  [dry-run] no zips built, no Box connection made.")
        return (len(zip_keys), total_bytes)

    if not zip_keys:
        print("  Nothing to upload.")
        return (0, 0)

    from dataloader.postprocess.box_service import SyncService

    staging_dir.mkdir(parents=True, exist_ok=True)
    svc = SyncService(
        local_root=str(staging_dir),
        box_folder_id=target_folder_id,
        mode="upload",
        workers=workers,
        dry_run=False,
        box_cred_path=box_cred_path,
        config=cfg,
    )

    # Skip ids whose zip is already on Box (resumable).
    print("  Scanning Box destination for existing zips ...")
    existing = {Path(rel).name for rel in svc.get_box_files(target_folder_id)}
    todo = [k for k in zip_keys if f"{k}.zip" not in existing]
    already = [k for k in zip_keys if f"{k}.zip" in existing]
    if already:
        print(f"  Already on Box    : {len(already)} ({', '.join(already)})")
    print(f"  To build+upload   : {len(todo)}")

    def _one(key: str) -> Tuple[str, bool, str]:
        zip_path = staging_dir / f"{key}.zip"
        try:
            nfiles = build_key_zip(zip_path, groups[key], compresslevel)
            svc._upload_one(target_folder_id, f"{key}.zip")
            size = zip_path.stat().st_size
            zip_path.unlink(missing_ok=True)  # free scratch as we go
            return (key, True, f"{nfiles} files, {_human(size)} zip")
        except Exception as e:  # noqa: BLE001
            zip_path.unlink(missing_ok=True)
            return (key, False, str(e))

    done = 0
    errors: List[Tuple[str, str]] = []
    # Bound concurrency so we don't build too many big zips at once.
    pool = max(1, min(workers, len(todo)))
    with ThreadPoolExecutor(max_workers=pool) as ex:
        futs = {ex.submit(_one, k): k for k in todo}
        for fut in as_completed(futs):
            key, ok, msg = fut.result()
            done += 1
            if ok:
                print(f"  [{done}/{len(todo)}] OK  {key}.zip  ({msg})")
            else:
                errors.append((key, msg))
                print(f"  [{done}/{len(todo)}] FAIL {key}.zip  ({msg})")

    if errors:
        print(f"\n  {len(errors)} zip(s) failed:")
        for k, m in errors:
            print(f"    x {k}: {m}")

    return (len(todo) - len(errors), total_bytes)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Sync the complete cache folders for a selected set of segment "
            "video_ids (originals + open-source + closed-source generations) "
            "to a single Box folder."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--video-id", nargs="+", default=DEFAULT_VIDEO_IDS,
        help="Canonical segment keys to sync (e.g. ood_oops_2105_seg0). "
             "Matched by EXACT segment-key equality against cache folder names.",
    )
    ap.add_argument(
        "--box-folder-id", default=DEFAULT_BOX_FOLDER_ID,
        help="Destination Box folder id (the parent that receives the labelled "
             "per-root subfolders).",
    )
    ap.add_argument(
        "--roots", choices=["both", "open", "closed"], default="both",
        help="Which cache root(s) to sync.",
    )
    # Root resolution: explicit path overrides > config's cache_dir.
    ap.add_argument(
        "--open-cache-root", default=None,
        help="Override the open-source root (VideoWorldOODCache). "
             "Default: cache_dir from --open-config.",
    )
    ap.add_argument(
        "--closed-cache-root", default=None,
        help="Override the closed-source root (ClosedVideoWorldOODCache). "
             "Default: cache_dir from --closed-config.",
    )
    ap.add_argument("--open-config", default=DEFAULT_OPEN_CONFIG,
                    help="Config whose cache_dir gives the open-source root.")
    ap.add_argument("--closed-config", default=DEFAULT_CLOSED_CONFIG,
                    help="Config whose cache_dir gives the closed-source root.")
    ap.add_argument(
        "--open-box-subfolder", default="VideoWorldOODCache",
        help="Name of the Box subfolder for open-source caches.",
    )
    ap.add_argument(
        "--closed-box-subfolder", default="ClosedVideoWorldOODCache",
        help="Name of the Box subfolder for closed-source caches.",
    )
    ap.add_argument(
        "--config", default=None,
        help="Config used only to resolve Box credentials + proxy. "
             "Default: --open-config (falls back to box_sync_common default).",
    )
    ap.add_argument("--box-cred", default=None,
                    help="Override path to box_cred.json.")
    ap.add_argument("--workers", type=int, default=10,
                    help="Parallel upload workers (files mode) / concurrent "
                         "zip-build+upload tasks (zipped mode).")
    ap.add_argument(
        "--zipped", action="store_true",
        help="Bundle ALL folders of each video_id into one <video_id>.zip and "
             "upload the zips (few large transfers instead of ~54k tiny files "
             "— much faster over the proxy). Zips go to the top level of "
             "--box-folder-id; provenance paths are preserved inside each zip.",
    )
    ap.add_argument(
        "--staging-dir", default=None,
        help="Where to build the .zip files (zipped mode). "
             "Default: <open-root>/../_selected_cache_zips.",
    )
    ap.add_argument(
        "--compresslevel", type=int, default=1,
        help="zlib level for zipped mode (0=store, 1=fast..9=max). "
             "Most payload is incompressible; 1 keeps CPU low.",
    )
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the plan (folders + sizes); upload nothing.")
    args = ap.parse_args()

    selected: Set[str] = set(args.video_id)

    # ---- Credentials + proxy (Cluster reaches Box only via the cluster proxy) ----
    cred_cfg = bsc.load_config(args.config or args.open_config)
    box_cred_path = bsc.resolve_box_cred(cred_cfg, args.box_cred)

    # ---- Resolve roots ----
    jobs: List[Tuple[str, Path, str]] = []  # (label, root_path, dest_subfolder)
    if args.roots in ("both", "open"):
        open_root = args.open_cache_root or read_cache_dir(args.open_config)
        if open_root:
            jobs.append(("open", Path(open_root).expanduser(),
                         args.open_box_subfolder))
        else:
            print(f"WARNING: could not resolve open root from {args.open_config}; "
                  "pass --open-cache-root.")
    if args.roots in ("both", "closed"):
        closed_root = args.closed_cache_root or read_cache_dir(args.closed_config)
        if closed_root:
            jobs.append(("closed", Path(closed_root).expanduser(),
                         args.closed_box_subfolder))
        else:
            print(f"WARNING: could not resolve closed root from "
                  f"{args.closed_config}; pass --closed-cache-root.")

    # ---- Banner ----
    print("\n" + "=" * 70)
    print("  Selected-video cache  ->  Box sync")
    print("=" * 70)
    print(f"  Box folder id     : {args.box_folder_id}")
    print(f"  Video ids ({len(selected)})     : {', '.join(sorted(selected))}")
    print(f"  Box credentials   : {box_cred_path or 'auto-discover'}")
    print(f"  Mode              : {'zipped (per video_id)' if args.zipped else 'files'}")
    print(f"  Workers           : {args.workers}")
    print(f"  Dry run           : {args.dry_run}")
    for label, root, dest in jobs:
        print(f"  {label:<6} root       : {root}  ->  {dest}")
    print("=" * 70)

    if not jobs:
        sys.exit("ERROR: no cache roots resolved — nothing to do.")

    # ---- Zipped mode: one <video_id>.zip per id, uploaded to the target ----
    if args.zipped:
        if args.staging_dir:
            staging = Path(args.staging_dir).expanduser()
        else:
            staging = jobs[0][1].parent / "_selected_cache_zips"
        n, b = zipped_sync(
            jobs=jobs,
            selected=selected,
            target_folder_id=args.box_folder_id,
            cfg=cred_cfg,
            box_cred_path=box_cred_path,
            workers=args.workers,
            staging_dir=staging,
            compresslevel=args.compresslevel,
            dry_run=args.dry_run,
        )
        print("\n" + "=" * 70)
        verb = "Planned" if args.dry_run else "Uploaded (existing skipped)"
        print(f"  {verb}: {n} zip(s), {_human(b)} of source data.")
        print("=" * 70)
        return

    # ---- Files mode (default): mirror each folder's files ----
    grand_files = grand_bytes = 0
    for _label, root, dest in jobs:
        n, b = sync_root(
            root=root,
            dest_subfolder=dest,
            box_folder_id=args.box_folder_id,
            selected=selected,
            cfg=cred_cfg,
            box_cred_path=box_cred_path,
            workers=args.workers,
            dry_run=args.dry_run,
        )
        grand_files += n
        grand_bytes += b

    print("\n" + "=" * 70)
    verb = "Planned" if args.dry_run else "Uploaded (new + existing skipped)"
    print(f"  {verb}: {grand_files} file(s), {_human(grand_bytes)} total.")
    print("=" * 70)


if __name__ == "__main__":
    main()
