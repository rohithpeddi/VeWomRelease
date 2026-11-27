#!/usr/bin/env python3
"""
Sync Evaluation Caches to/from Box.

Convenience wrapper around ``dataloader/postprocess/box_service.SyncService``
for uploading (or downloading) the perception-pipeline evaluation caches
to/from Box.

Supports two cache layouts:

* **Open-source** (``VideoWorldOODCache``):
    ``<cache_dir>/<dataset>/<video_id>/``
    → Box folder ``<YOUR_BOX_FOLDER_ID>``

* **Closed-source** (``ClosedVideoWorldOODCache``):
    ``<cache_dir>/<generation_setting>/<generation_model>/<dataset>/<video_id>/``
    → Box folder ``<YOUR_BOX_FOLDER_ID>``

Two cache *selectors* (``--cache-type``) share the same per-video layout and the
same completed-cache allowlist (canonical ``{video_id}_seg{N}`` keys):

* ``tool``    — the perception ToolCache (``cache_dir``) → open/closed folder.
* ``context`` — the PNR-truncated ContextCache
                (``scripts.anticipation.paths.context_tool_cache_root``,
                e.g. ``VideoWorldOODContextCache``) → ``BOX_FOLDER_CONTEXT``.

Both are gated to completed videos on upload (see ``--all-videos``).

Two transfer strategies are available:

* ``--files``  (default) — sync individual files via SyncService.
* ``--zipped`` — compress each video folder into a ``.zip``, sync the
  zips to/from Box, and extract on download.  Much faster for initial
  bulk transfers and simpler to manage on Box.

By default the ``viz/`` subdirectories (debug visualisation PNGs) under
each video_id are **excluded** to keep transfers lean.  Pass
``--include-viz`` to sync them as well.

Usage::

    # ---- Files mode (default) ----
    python scripts/sync_eval_cache_to_box.py \\
        --config configs/evaluation/evaluation_utd.yaml --mode upload --files

    # ---- Zipped mode ----
    # Upload: zip each video folder, push zips to Box
    python scripts/sync_eval_cache_to_box.py \\
        --config configs/evaluation/evaluation_utd.yaml --mode upload --zipped

    # Download: pull zips from Box, extract to cache
    python scripts/sync_eval_cache_to_box.py \\
        --config configs/evaluation/evaluation_utd.yaml --mode download --zipped

    # ---- Download + unzip onto a cluster machine ----
    # (run ON the cluster node; uses the cluster config's cache_dir + box creds)
    # ToolCache:
    python scripts/sync_eval_cache_to_box.py \\
        --config configs/evaluation/evaluation_pragya.yaml \\
        --mode download --zipped --cache-type VideoWorldOODCache

    # ContextCache (root read from configs/anticipation/config_pragya.yaml):
    python scripts/sync_eval_cache_to_box.py \\
        --config configs/evaluation/evaluation_pragya.yaml \\
        --mode download --zipped --cache-type VideoWorldOODContextCache

    # Generated caches have no config key yet → give the local target with --local:
    python scripts/sync_eval_cache_to_box.py \\
        --config configs/evaluation/evaluation_pragya.yaml \\
        --mode download --zipped --cache-type GeneratedToolCache \\
        --local /path/to/GeneratedToolCache

    # Closed-source + zipped
    python scripts/sync_eval_cache_to_box.py \\
        --config configs/closed/closed_evaluation_utd.yaml --mode sync --zipped

    # Sync only a specific dataset
    python scripts/sync_eval_cache_to_box.py \\
        --config configs/evaluation/evaluation_utd.yaml --mode upload --zipped --dataset oops

    # Include visualisations in the zip
    python scripts/sync_eval_cache_to_box.py \\
        --config configs/evaluation/evaluation_utd.yaml --mode upload --zipped --include-viz

    # Dry-run (plan only, no writes)
    python scripts/sync_eval_cache_to_box.py \\
        --config configs/evaluation/evaluation_utd.yaml --mode upload --zipped --dry-run
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Project root setup
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from configs import load_base_config, set_config_path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BOX_FOLDER_CLOSED = ""     # ClosedVideoWorldOODCache


# ---------------------------------------------------------------------------
# Cache-type registry
# ---------------------------------------------------------------------------
# Each cache is selected by name (``--cache-type <name>``).  The name is *also*
# the Box folder name and the on-disk cache folder name.  A cache resolves to:
#   * a local root  (where the ``<dataset>/<video_id>/`` tree lives), and
#   * a Box folder id (upload destination).
#
# ``root_kind`` says how to find the local root:
#   * ``config_cache_dir``   — ``cache_dir`` from the (evaluation) config.
#   * ``anticipation_context`` — ``context_tool_cache_root`` from the
#                                anticipation config (sibling of --config).
#   * ``local_required``     — no config key yet; must pass ``--local``.
#
# ``--local`` and ``--box-folder-id`` always override the resolved values.

@dataclass(frozen=True)
class CacheSpec:
    box_folder_id: str          # "" ⇒ unknown, must be supplied via --box-folder-id
    label: str
    root_kind: str


CACHE_TYPES = {
    "VideoWorldOODCache": CacheSpec(
        box_folder_id="",
        label="Perception tool cache",
        root_kind="config_cache_dir",
    ),
    "VideoWorldOODContextCache": CacheSpec(
        box_folder_id="",
        label="Context cache (PNR-truncated)",
        root_kind="anticipation_context",
    ),
    "GeneratedToolCache": CacheSpec(
        box_folder_id="",
        label="Tool cache over generated videos",
        root_kind="local_required",
    ),
    "ConditionedGeneratedToolCache": CacheSpec(
        box_folder_id="",
        label="Tool cache over conditioned generated videos",
        root_kind="local_required",
    ),
}

# Back-compat aliases for the earlier --cache-type {tool,context} values.
CACHE_TYPE_ALIASES = {
    "tool": "VideoWorldOODCache",
    "context": "VideoWorldOODContextCache",
}


# ---------------------------------------------------------------------------
# Helpers — shared
# ---------------------------------------------------------------------------

def parse_ext_list(val: Optional[str]) -> Optional[Set[str]]:
    """Parse 'json,npy' or '.json,.npy' into {'.json', '.npy'}."""
    if not val:
        return None
    exts = {e.strip().lower() for e in val.split(",") if e.strip()}
    return {e if e.startswith(".") else f".{e}" for e in exts}


def normalize_cache_type(cache_type: str) -> str:
    """Resolve a --cache-type value (name or back-compat alias) to a spec key."""
    return CACHE_TYPE_ALIASES.get(cache_type, cache_type)


def derive_anticipation_config(eval_config: str) -> Optional[Path]:
    """Best-effort map an evaluation config path to its anticipation sibling.

    ``configs/evaluation/evaluation_utd.yaml`` → ``configs/anticipation/config_utd.yaml``.
    Returns ``None`` when no matching file exists.
    """
    stem = Path(eval_config).stem                     # e.g. "evaluation_utd"
    if stem.startswith("evaluation_"):
        suffix = stem[len("evaluation_"):]            # "utd"
        candidate = _PROJECT_ROOT / "configs" / "anticipation" / f"config_{suffix}.yaml"
        if candidate.exists():
            return candidate
    return None


def read_context_tool_cache_root(anticipation_config: Path) -> Optional[str]:
    """Read ``scripts.anticipation.paths.context_tool_cache_root`` from a config.

    Uses the project's inheritance-aware YAML loader in isolation, so it does
    not disturb the active (evaluation) config already loaded for this run.
    """
    from configs import _load_yaml_with_parents

    data = _load_yaml_with_parents(Path(anticipation_config))
    paths = (
        data.get("scripts", {})
            .get("anticipation", {})
            .get("paths", {})
        or {}
    )
    return paths.get("context_tool_cache_root")


def resolve_cache(
    cache_type: str,
    cfg: dict,
    config_path: str,
    local_override: Optional[Path],
    box_folder_override: Optional[str],
    anticipation_config: Optional[str],
) -> Tuple[Path, str, str]:
    """Resolve a cache type to ``(local_dir, box_folder_id, label)``.

    ``--local`` / ``--box-folder-id`` overrides win over the registry defaults.
    Exits with a helpful message when a required value cannot be resolved.
    """
    name = normalize_cache_type(cache_type)
    spec = CACHE_TYPES.get(name)
    if spec is None:
        sys.exit(f"ERROR: unknown cache type {cache_type!r}. "
                 f"Choices: {', '.join(CACHE_TYPES)}")

    # ---- Local root ----
    if local_override is not None:
        local_dir = local_override.resolve()
    elif spec.root_kind == "config_cache_dir":
        cache_dir_str = cfg.get("cache_dir")
        if not cache_dir_str:
            sys.exit("ERROR: cache_dir not found in config.")
        local_dir = Path(cache_dir_str).resolve()
    elif spec.root_kind == "anticipation_context":
        anticip_cfg = (
            Path(anticipation_config)
            if anticipation_config
            else derive_anticipation_config(config_path)
        )
        if not anticip_cfg or not Path(anticip_cfg).exists():
            sys.exit(
                f"ERROR: could not locate an anticipation config for "
                f"--cache-type {name}.\n"
                "  Pass --anticipation-config <path> (holding "
                "scripts.anticipation.paths.context_tool_cache_root),\n"
                "  or override the root directly with --local <path>."
            )
        ctx_root = read_context_tool_cache_root(Path(anticip_cfg))
        if not ctx_root:
            sys.exit(
                f"ERROR: context_tool_cache_root not set in {anticip_cfg}.\n"
                "  Set it, or override with --local <path>."
            )
        local_dir = Path(ctx_root).expanduser().resolve()
    else:  # local_required
        sys.exit(
            f"ERROR: --cache-type {name} has no configured local root.\n"
            f"  Pass --local <path to {name} on this server>."
        )

    # ---- Box folder id ----
    if box_folder_override:
        box_folder_id = box_folder_override
    elif name == "VideoWorldOODCache" and "ClosedVideoWorldOODCache" in str(local_dir):
        # Closed-source runs reuse the tool-cache selector but a distinct folder.
        box_folder_id = BOX_FOLDER_CLOSED
    elif spec.box_folder_id:
        box_folder_id = spec.box_folder_id
    else:
        sys.exit(
            f"ERROR: no Box folder id configured for --cache-type {name}.\n"
            f"  Set CACHE_TYPES[{name!r}].box_folder_id in this script, "
            "or pass --box-folder-id <id>."
        )

    return local_dir, box_folder_id, spec.label


# ---------------------------------------------------------------------------
# Helpers — zipped mode
# ---------------------------------------------------------------------------

def find_video_dirs(cache_root: Path) -> List[str]:
    """Find video-cache directories by looking for dirs that contain *.json.

    Returns a sorted list of POSIX-style relative paths from *cache_root*.
    """
    results: List[str] = []
    for dirpath, dirnames, files in os.walk(str(cache_root)):
        if any(f.endswith(".json") for f in files):
            rel = Path(dirpath).relative_to(cache_root).as_posix()
            results.append(rel)
            # Video dirs don't contain nested video dirs — stop recursion
            dirnames.clear()
    results.sort()
    return results


def zip_video_dir(
    video_dir: Path,
    zip_path: Path,
    exclude_dirs: Optional[Set[str]] = None,
) -> None:
    """Compress *video_dir* into *zip_path* (ZIP_DEFLATED, level 6).

    Any subdirectory whose name is in *exclude_dirs* (matched at every level,
    e.g. ``viz`` or ``depth_maps``) is omitted from the archive.
    """
    exclude_dirs = exclude_dirs or set()
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        str(zip_path), "w", zipfile.ZIP_DEFLATED, compresslevel=6,
    ) as zf:
        for dp, dns, fnames in os.walk(str(video_dir)):
            if exclude_dirs:
                dns[:] = [d for d in dns if d not in exclude_dirs]
            for fn in fnames:
                full = Path(dp) / fn
                arcname = full.relative_to(video_dir).as_posix()
                zf.write(str(full), arcname)


def extract_zip(zip_path: Path, target_dir: Path) -> None:
    """Extract *zip_path* into *target_dir*, overwriting existing files."""
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(zip_path), "r") as zf:
        zf.extractall(str(target_dir))


# ---------------------------------------------------------------------------
# Strategy: --files (individual file sync via SyncService)
# ---------------------------------------------------------------------------

def run_files_sync(
    local_dir: Path,
    box_folder_id: str,
    mode: str,
    include_viz: bool,
    workers: int,
    dry_run: bool,
    box_cred_path: Optional[str],
    cfg: dict,
    include_ext: Optional[Set[str]],
    exclude_ext: Optional[Set[str]],
) -> None:
    """Sync individual cache files to/from Box."""
    from dataloader.postprocess.box_service import SyncService

    exclude_dir_patterns = [] if include_viz else ["viz"]

    svc = SyncService(
        local_root=str(local_dir),
        box_folder_id=box_folder_id,
        mode=mode,
        workers=workers,
        dry_run=dry_run,
        include_ext=include_ext,
        exclude_ext=exclude_ext,
        box_cred_path=box_cred_path,
        config=cfg,
        exclude_dir_patterns=exclude_dir_patterns,
    )
    svc.process_files()


# ---------------------------------------------------------------------------
# Strategy: --zipped (zip each video folder, sync zips)
# ---------------------------------------------------------------------------

def filter_complete_video_dirs(
    video_rels: List[str],
    allowed: Optional[Set[str]],
) -> List[str]:
    """Keep only video dirs whose segment is in the completed-cache allowlist.

    ``video_rels`` are POSIX relative paths whose final component is the cache
    folder name; it reduces to the canonical ``{video_id}_seg{N}`` key.  When
    ``allowed`` is ``None`` (no allowlist configured) the list is returned
    unchanged.
    """
    from dataloader.datasets.video_id_filter import cache_name_to_segment_key

    if allowed is None:
        return video_rels

    kept = [
        rel for rel in video_rels
        if cache_name_to_segment_key(Path(rel).name) in allowed
    ]
    return kept


def run_zipped_sync(
    local_dir: Path,
    box_folder_id: str,
    mode: str,
    include_viz: bool,
    workers: int,
    dry_run: bool,
    box_cred_path: Optional[str],
    cfg: dict,
    allowed_ids: Optional[Set[str]] = None,
    exclude_dirs: Optional[Set[str]] = None,
) -> None:
    """Zip-based sync: each video folder is compressed as a ``.zip``.

    **Upload**: zip video folders → upload zips to Box (skip if already present
    with matching name).

    **Download**: pull zips from Box → extract each into the cache directory,
    overwriting existing files.

    **Sync**: upload then download.
    """
    from dataloader.postprocess.box_service import SyncService

    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover
        def tqdm(it, **_kw):  # type: ignore[misc]
            return it

    # Directory names to omit from every zip (viz + any extra, e.g. depth_maps).
    exclude_dirs = set(exclude_dirs or set())
    if not include_viz:
        exclude_dirs.add("viz")
    if exclude_dirs:
        print(f"Excluding subfolders from zips: {', '.join(sorted(exclude_dirs))}")

    # ------------------------------------------------------------------ #
    #  UPLOAD: zip video dirs → push zips to Box                         #
    #  Pipelined: each zip starts uploading as soon as it's created.     #
    # ------------------------------------------------------------------ #
    if mode in ("upload", "sync"):
        print("\n--- Phase: Zip & Upload (pipelined) ---\n")

        # 1. Discover video directories
        print("Scanning for video directories…")
        video_rels = find_video_dirs(local_dir)
        print(f"Found {len(video_rels)} video cache directory(ies)")

        # Gate to completed-cache video ids (skip incomplete videos).
        if allowed_ids is not None:
            before = len(video_rels)
            video_rels = filter_complete_video_dirs(video_rels, allowed_ids)
            print(
                f"Completed-cache filter: keeping {len(video_rels)}/{before} "
                f"(skipped {before - len(video_rels)} incomplete)"
            )
        print()

        # 2. Scan Box once upfront so we know which zips already exist
        print("Scanning Box for existing zips…")
        svc = SyncService(
            local_root=str(local_dir),
            box_folder_id=box_folder_id,
            mode="upload",
            workers=workers,
            dry_run=dry_run,
            include_ext={".zip"},
            box_cred_path=box_cred_path,
            config=cfg,
        )
        box_files = svc.get_box_files(box_folder_id)
        box_file_names = set(box_files.keys())
        print(f"Found {len(box_file_names)} zip(s) on Box\n")

        # 3. Zip & upload pipeline
        if video_rels:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            created = skipped = up_to_date = already_on_box = 0
            upload_futures = {}

            ex = ThreadPoolExecutor(max_workers=workers)
            pbar = tqdm(total=len(video_rels), desc="Zip+Upload", unit="vid")
            try:
                for rel in video_rels:
                    video_path = local_dir / rel
                    zip_rel = f"{rel}.zip"
                    zip_path = local_dir / zip_rel

                    # Skip if zip is up-to-date (newer than all source files)
                    needs_zip = True
                    if zip_path.exists():
                        zip_mtime = zip_path.stat().st_mtime
                        newest_src = max(
                            (f.stat().st_mtime
                             for f in video_path.rglob("*") if f.is_file()),
                            default=0,
                        )
                        if zip_mtime >= newest_src:
                            needs_zip = False

                    # Skip if already on Box and zip is up-to-date
                    if not needs_zip and zip_rel in box_file_names:
                        already_on_box += 1
                        pbar.update(1)
                        continue

                    if needs_zip:
                        if not dry_run:
                            zip_video_dir(video_path, zip_path, exclude_dirs)
                        created += 1
                    else:
                        up_to_date += 1

                    # Submit upload immediately (unless dry-run or already on Box)
                    if zip_rel not in box_file_names and not dry_run:
                        fut = ex.submit(svc._upload_one, box_folder_id, zip_rel)
                        upload_futures[fut] = zip_rel
                    elif zip_rel in box_file_names:
                        already_on_box += 1

                    pbar.update(1)

                # Wait for all uploads to finish
                upload_errors = []
                if upload_futures:
                    pbar.set_description("Waiting for uploads")
                    for fut in as_completed(upload_futures):
                        try:
                            fut.result()
                        except Exception as e:
                            upload_errors.append(
                                (upload_futures[fut], str(e))
                            )
            finally:
                pbar.close()
                ex.shutdown(wait=True)

            print(f"\n  Zipped          : {created}")
            print(f"  Zip up-to-date  : {up_to_date}")
            print(f"  Already on Box  : {already_on_box}")
            uploaded = len(upload_futures) - len(upload_errors)
            print(f"  Uploaded        : {uploaded}")
            if upload_errors:
                print(f"  Upload errors   : {len(upload_errors)}")
                for rel, err in upload_errors[:10]:
                    print(f"    ✗ {rel}: {err}")
            print()

    # ------------------------------------------------------------------ #
    #  DOWNLOAD: pull zips from Box → extract into cache                 #
    # ------------------------------------------------------------------ #
    if mode in ("download", "sync"):
        print("\n--- Phase: Download & Extract ---\n")

        # 1. Download zips from Box directly into the cache directory
        print("Downloading zips from Box…\n")
        svc = SyncService(
            local_root=str(local_dir),
            box_folder_id=box_folder_id,
            mode="download",
            workers=workers,
            dry_run=dry_run,
            include_ext={".zip"},
            box_cred_path=box_cred_path,
            config=cfg,
        )
        svc.process_files()

        # 2. Extract all zips to cache
        if not dry_run:
            zip_files = sorted(local_dir.rglob("*.zip"))
            if zip_files:
                print(f"\nExtracting {len(zip_files)} archive(s) to cache…")
                extracted = 0
                for zp in tqdm(zip_files, desc="Extracting", unit="zip"):
                    rel = zp.relative_to(local_dir)
                    # e.g. "assembly/vid_abc123.zip" → "assembly/vid_abc123"
                    target_dir = local_dir / rel.with_suffix("")
                    extract_zip(zp, target_dir)
                    extracted += 1
                print(f"  Extracted : {extracted} archive(s)\n")
            else:
                print("\nNo zip files to extract.\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Sync evaluation caches (VideoWorldOODCache / "
            "ClosedVideoWorldOODCache) to/from Box. "
            "Use --files for individual-file sync or --zipped for "
            "per-video-folder zip-based sync."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "config", nargs="?", type=str, default=None,
        help="Path to an evaluation YAML config file "
             "(e.g. configs/evaluation/evaluation_utd.yaml or "
             "configs/closed/closed_evaluation_utd.yaml).",
    )
    ap.add_argument(
        "--config", dest="config_flag", type=str, default=None,
        help="Alternative: pass config via --config flag.",
    )

    # ---- Transfer strategy ----
    strategy = ap.add_mutually_exclusive_group()
    strategy.add_argument(
        "--files", action="store_true", default=True,
        help="Sync individual cache files (default).",
    )
    strategy.add_argument(
        "--zipped", action="store_true",
        help="Zip each video folder and sync the .zip archives. "
             "Faster for bulk transfers; on download the zips are "
             "extracted into the cache directory.",
    )

    ap.add_argument(
        "--cache-type",
        choices=list(CACHE_TYPES) + list(CACHE_TYPE_ALIASES),
        default="VideoWorldOODCache",
        help="Which cache to sync (name = Box folder name = local folder name): "
             "VideoWorldOODCache (perception tool cache), "
             "VideoWorldOODContextCache (PNR-truncated context cache), "
             "GeneratedToolCache, ConditionedGeneratedToolCache. "
             "'tool'/'context' remain as aliases. "
             "Default: VideoWorldOODCache.",
    )
    ap.add_argument(
        "--anticipation-config", type=str, default=None,
        help="Config holding scripts.anticipation.paths.context_tool_cache_root, "
             "used to resolve the ContextCache root for --cache-type context. "
             "Defaults to the anticipation sibling of --config "
             "(e.g. configs/anticipation/config_utd.yaml).",
    )
    ap.add_argument(
        "--local", type=Path, default=None,
        help="Override: local cache root directory. "
             "Defaults to the cache root for the selected --cache-type.",
    )
    ap.add_argument(
        "--box-folder-id", type=str, default=None,
        help="Override: Box folder ID. "
             "Auto-detected from cache_dir path by default.",
    )
    ap.add_argument(
        "--box-cred", type=str, default=None,
        help="Override: path to box_cred.json. "
             "Defaults to box_credentials_path from config.",
    )
    ap.add_argument(
        "--mode", choices=["upload", "download", "sync"],
        default="upload",
        help="Transfer mode: "
             "'upload' pushes local files missing on Box; "
             "'download' pulls Box files missing locally; "
             "'sync' does upload then download.",
    )
    ap.add_argument(
        "--dataset", type=str, default=None,
        help="Sync only a specific dataset (e.g. 'oops', 'assembly'). "
             "Narrows both the local path and the Box subfolder to the "
             "dataset level. For closed-source configs the generation_setting "
             "and generation_model from the config are prepended "
             "automatically ({setting}/{model}/{dataset}).",
    )
    ap.add_argument(
        "--include-viz", action="store_true", default=False,
        help="Include the viz/ visualisation subdirectories in the sync. "
             "By default they are excluded to reduce transfer size.",
    )
    ap.add_argument(
        "--include-depth-maps", action="store_true", default=False,
        help="Include the depth_maps/ subdirectories in the zips. "
             "By default they are excluded (large, regenerable) to reduce "
             "zip size. Only affects --zipped mode.",
    )
    ap.add_argument(
        "--include-scene-flow", action="store_true", default=False,
        help="Include the scene_flow/ subdirectories in the zips. "
             "By default they are excluded (large, regenerable) to reduce "
             "zip size. Only affects --zipped mode.",
    )
    ap.add_argument(
        "--workers", type=int, default=10,
        help="Parallel upload/download workers.",
    )
    ap.add_argument(
        "--dry-run", action="store_true", default=False,
        help="Print the plan; do not push or pull anything.",
    )
    ap.add_argument(
        "--all-videos", action="store_true", default=False,
        help="Upload every video cache dir, including incomplete ones. "
             "By default (upload/zipped) only videos present in the "
             "completed-cache allowlists "
             "(dataloader/datasets/<dataset>_video_ids.txt) are uploaded.",
    )
    ap.add_argument(
        "--include-ext", type=str, default=None,
        help="Comma-separated extensions to include "
             "(e.g. 'json' or 'json,npy'). Only used with --files.",
    )
    ap.add_argument(
        "--exclude-ext", type=str, default=None,
        help="Comma-separated extensions to exclude. Only used with --files.",
    )
    args = ap.parse_args()

    # ---- Resolve config path ----
    config_path = args.config or args.config_flag
    if not config_path:
        ap.error(
            "A config file is required. Pass it as a positional arg or "
            "via --config.\n"
            "  Example: python scripts/sync_eval_cache_to_box.py "
            "configs/evaluation/evaluation_utd.yaml"
        )

    set_config_path(config_path)
    cfg = load_base_config()

    # ---- Resolve local root + Box folder id (by --cache-type) ----
    cache_name = normalize_cache_type(args.cache_type)
    local_dir, box_folder_id, cache_spec_label = resolve_cache(
        cache_type=args.cache_type,
        cfg=cfg,
        config_path=config_path,
        local_override=args.local,
        box_folder_override=args.box_folder_id,
        anticipation_config=args.anticipation_config,
    )

    # ---- Resolve Box credentials ----
    box_cred_path = args.box_cred or cfg.get("box_credentials_path")

    # ---- Narrow to a specific dataset (if requested) ----
    dataset_prefix: Optional[str] = None
    if args.dataset:
        # Closed-source configs have generation_model + generation_setting;
        # open-source configs don't.
        gen_model = cfg.get("generation_model")
        gen_setting = cfg.get("generation_setting")
        if gen_model and gen_setting:
            dataset_prefix = f"{gen_setting}/{gen_model}/{args.dataset}"
        else:
            dataset_prefix = args.dataset

        # Narrow local path
        local_dir = local_dir / dataset_prefix

    # ---- Determine strategy ----
    use_zipped = args.zipped
    strategy_label = "zipped" if use_zipped else "files"

    # ---- Load completed-cache allowlist (upload only) ----
    # None → no allowlist configured / disabled → upload everything.
    allowed_ids: Optional[Set[str]] = None
    if args.mode in ("upload", "sync") and not args.all_videos:
        from dataloader.datasets.video_id_filter import load_all_allowed_segment_ids
        ds_names = [args.dataset] if args.dataset else None
        allowed_ids = load_all_allowed_segment_ids(ds_names)

    # ---- Banner ----
    print("\n" + "=" * 60)
    print("  Evaluation Cache ↔ Box Sync")
    print("=" * 60)
    print(f"  Config          : {config_path}")
    print(f"  Cache type      : {cache_name}  ({cache_spec_label})")
    print(f"  Strategy        : {strategy_label}")
    if args.dataset:
        print(f"  Dataset         : {args.dataset}")
        print(f"  Dataset prefix  : {dataset_prefix}")
    print(f"  Local directory : {local_dir}")
    print(f"  Box folder ID   : {box_folder_id}")
    print(f"  Box credentials : {box_cred_path or 'auto-discover'}")
    print(f"  Mode            : {args.mode}")
    print(f"  Include viz     : {args.include_viz}")
    if use_zipped:
        print(f"  Include depth   : {args.include_depth_maps}")
        print(f"  Include sceneflw: {args.include_scene_flow}")
    print(f"  Workers         : {args.workers}")
    print(f"  Dry run         : {args.dry_run}")
    if args.mode in ("upload", "sync"):
        if args.all_videos:
            print(f"  Completed filter: OFF (--all-videos)")
        elif allowed_ids is None:
            print(f"  Completed filter: no allowlist found → uploading all")
        else:
            print(f"  Completed filter: ON ({len(allowed_ids)} allowed ids)")
    if not use_zipped:
        print(f"  Include ext     : {args.include_ext or 'all'}")
        print(f"  Exclude ext     : {args.exclude_ext or 'none'}")
    print("=" * 60 + "\n")

    # ---- Ensure local directory exists ----
    local_dir.mkdir(parents=True, exist_ok=True)

    # ---- Narrow Box folder to dataset subfolder (if requested) ----
    # We need a SyncService instance to navigate/create the Box subfolder.
    # This is done once before the main sync so both strategies see the
    # same narrowed folder.
    if dataset_prefix:
        from dataloader.postprocess.box_service import SyncService as _Svc
        _nav = _Svc(
            local_root=str(local_dir),
            box_folder_id=box_folder_id,
            mode="upload",       # mode irrelevant — we only navigate
            workers=1,
            dry_run=args.dry_run,
            box_cred_path=box_cred_path,
            config=cfg,
        )
        box_folder_id = _nav.ensure_box_folder_path(box_folder_id, dataset_prefix)
        print(f"  Narrowed Box folder to: {dataset_prefix} → {box_folder_id}\n")

    # ---- Warn if the completed-cache filter cannot be applied ----
    if allowed_ids is not None and not use_zipped:
        print(
            "  ⚠ WARNING: the completed-cache filter is only applied in "
            "--zipped mode. With --files, ALL videos will be uploaded.\n"
            "    Use --zipped to gate, or --all-videos to silence this.\n"
        )

    # ---- Extra subfolders to omit from zips (beyond viz) ----
    zip_exclude_dirs: Set[str] = set()
    if not args.include_depth_maps:
        zip_exclude_dirs.add("depth_maps")
    if not args.include_scene_flow:
        zip_exclude_dirs.add("scene_flow")

    # ---- Dispatch ----
    if use_zipped:
        run_zipped_sync(
            local_dir=local_dir,
            box_folder_id=box_folder_id,
            mode=args.mode,
            include_viz=args.include_viz,
            workers=args.workers,
            dry_run=args.dry_run,
            box_cred_path=box_cred_path,
            cfg=cfg,
            allowed_ids=allowed_ids,
            exclude_dirs=zip_exclude_dirs,
        )
    else:
        run_files_sync(
            local_dir=local_dir,
            box_folder_id=box_folder_id,
            mode=args.mode,
            include_viz=args.include_viz,
            workers=args.workers,
            dry_run=args.dry_run,
            box_cred_path=box_cred_path,
            cfg=cfg,
            include_ext=parse_ext_list(args.include_ext),
            exclude_ext=parse_ext_list(args.exclude_ext),
        )


if __name__ == "__main__":
    main()
