#!/usr/bin/env python3
"""
Sync Generated Videos to Box.

Convenience wrapper around ``dataloader/postprocess/box_service.py`` for the
specific use case of uploading (or downloading) generation pipeline outputs
to/from Box.

Reads ``output_dir`` (local root) and ``box_cache_dir`` (Box folder ID +
credentials) from the generation config, then delegates to ``SyncService``.

All parameters are read from the config YAML file (``scripts.sync_to_box``
section). When ``scripts.sync_to_box.subdirs`` is set (a list of paths
relative to ``output_dir``), only those subtrees are synced — each into the
matching subfolder path under the Box root — instead of scanning the whole
generation tree on both ends. This is how the per-model configs
(generation_pragya_ltx25 / generation_pragya_cosmos) upload just their own
``v2v/<prompt_style>/<model>`` outputs without re-listing the full wan/ltx23
history on Box.

Usage::

    # Use auto-detected config
    python scripts/sync_generation_to_box.py

    # Use explicit config
    python scripts/sync_generation_to_box.py configs/generation/generation_pragya.yaml

    # Only the LTX-2.5 outputs (subdirs come from the config)
    python scripts/sync_generation_to_box.py configs/generation/generation_pragya_ltx25.yaml

    # Override subdirs / dry-run from the CLI
    python scripts/sync_generation_to_box.py configs/generation/generation_pragya.yaml \\
        --subdirs v2v/baseline/ltx25,v2v/baseline/cosmos3_super --dry-run

    # Wan2.2 paper_ablation tree, ALSO replacing the stale 832x480 videos on
    # Box with the conformed (native-shape) re-encodes: a plain upload only
    # pushes paths absent from Box, so an in-place re-encode never lands
    # without --replace-changed (uploads a new Box version, old kept in the
    # file's version history).
    python scripts/sync_generation_to_box.py configs/generation/generation_pragya_wan.yaml \\
        --replace-changed
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Set

# ---------------------------------------------------------------------------
# Project root setup
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from configs import load_base_config, set_config_path
from scripts.box_sync_common import apply_proxy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_ext_list(val: Optional[str]) -> Optional[Set[str]]:
    """Parse a comma-separated extension list into a set like ``{'.mp4', '.json'}``."""
    if not val:
        return None
    exts = {e.strip().lower() for e in val.split(",") if e.strip()}
    exts = {e if e.startswith(".") else f".{e}" for e in exts}
    return exts


def parse_subdirs(val) -> Optional[List[dict]]:
    """Normalize the ``subdirs`` setting into ``[{local, box, filter}, ...]``.

    Accepts three spellings, so the simple case stays simple:

    * comma-separated string — ``"v2v/baseline/ltx25,i2v/ltx25"``
    * list of strings        — local path, uploaded to the SAME path on Box
    * list of mappings       — ``{local: ..., box: ..., filter: ...}`` when the
      Box path differs from the local one (the generation drivers do not
      encode the model in their output paths, so an ltx25 run and a wan22 run
      write to identical relative paths; ``box:`` is what keeps them apart on
      Box) or when only a subset of the subtree should go up.
    """
    if not val:
        return None
    if isinstance(val, str):
        raw = [s.strip() for s in val.split(",")]
    else:
        raw = list(val)

    out: List[dict] = []
    for item in raw:
        if isinstance(item, dict):
            local = str(item.get("local") or item.get("path") or "").strip()
            if not local:
                continue
            box = str(item.get("box") or local).strip()
            filt = item.get("filter") or None
        else:
            local = str(item).strip()
            if not local:
                continue
            box, filt = local, None
        out.append({
            "local": Path(local).as_posix().strip("/"),
            "box": Path(box).as_posix().strip("/"),
            "filter": str(filt) if filt else None,
        })
    return out or None


def drop_recent(local_files: dict, root: Path, min_age_min: float) -> dict:
    """Drop files modified within *min_age_min* minutes.

    Generation writes videos while a sync may be running, and an upload only
    pushes paths ABSENT from Box — so a file caught half-written is uploaded
    truncated and then never replaced, because its path now exists remotely.
    Requiring a quiet period makes "finished" observable without a sidecar:
    a video that has not been touched for several minutes is done.
    """
    if min_age_min <= 0:
        return local_files
    import time
    cutoff = time.time() - min_age_min * 60.0
    kept = {}
    for rel, size in local_files.items():
        try:
            if (root / rel).stat().st_mtime <= cutoff:
                kept[rel] = size
        except OSError:
            continue           # vanished mid-scan; skip
    return kept


def _run_json_model(run_json: Path) -> Optional[str]:
    """Return the ``model`` recorded in a ``<video>.run.json`` sidecar."""
    import json
    try:
        with open(run_json, "r", encoding="utf-8") as fh:
            return json.load(fh).get("model")
    except (OSError, ValueError):
        return None


def apply_local_filter(local_files: dict, root: Path, spec: str) -> dict:
    """Restrict *local_files* (``{rel_posix: size}``) per a filter *spec*.

    Two specs, mirror images of each other, because only SOME drivers write a
    ``<video>.mp4.run.json`` sidecar (ltx25 does; cosmos3_super does not) and
    models otherwise share one output tree:

    ``run_json_model:<model>``
        Keep only completed runs of that model — a video counts as complete
        exactly when its sidecar exists (the driver writes it last), which
        drops other models' errored variants and the orphaned sidecars of
        runs that died before writing their video. The kept video's
        ``.run.json`` and ``.align.json`` companions ride along.

    ``no_run_json``
        Keep only videos that have NO sidecar — i.e. the output of a driver
        that never writes one (cosmos3_super). Every non-video file is
        dropped, which is what removes another model's stray sidecars and
        prompt JSONs when its files have been moved into this tree.
    """
    kind, _, arg = spec.partition(":")
    if kind not in ("run_json_model", "no_run_json"):
        raise ValueError(f"Unknown subdir filter: {spec!r}")

    keep: set = set()

    if kind == "no_run_json":
        for rel in local_files:
            if rel.endswith(".mp4") and f"{rel}.run.json" not in local_files:
                keep.add(rel)
        return {k: v for k, v in local_files.items() if k in keep}

    for rel in local_files:
        if not rel.endswith(".mp4"):
            continue
        sidecar = f"{rel}.run.json"
        if sidecar not in local_files:
            continue                       # errored / incomplete run
        if _run_json_model(root / sidecar) != arg:
            continue                       # a different model's output
        keep.add(rel)
        keep.add(sidecar)
        align = f"{rel[: -len('.mp4')]}.align.json"
        if align in local_files:
            keep.add(align)

    return {k: v for k, v in local_files.items() if k in keep}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Sync generation pipeline outputs to/from Box.",
    )
    ap.add_argument("config", nargs="?", default=None,
                    help="Path to a generation YAML config "
                         "(default: auto-discovered).")
    ap.add_argument("--config", dest="config_flag", default=None,
                    help="Alternative: pass config via --config flag.")
    ap.add_argument("--subdirs", default=None,
                    help="Comma-separated subtrees of output_dir to sync "
                         "(e.g. 'v2v/baseline/ltx25'). Overrides "
                         "scripts.sync_to_box.subdirs from the config.")
    ap.add_argument("--dry-run", action="store_true", default=None,
                    help="Print the plan; do not push or pull anything. "
                         "Overrides scripts.sync_to_box.dry_run.")
    ap.add_argument("--min-age-minutes", type=float, default=None,
                    help="Skip files modified more recently than this, so a "
                         "video still being written is never uploaded "
                         "truncated (an upload only pushes paths absent from "
                         "Box, so a partial file would never be replaced). "
                         "Overrides scripts.sync_to_box.min_age_minutes. "
                         "Use while generation is running.")
    ap.add_argument("--replace-changed", action="store_true", default=None,
                    help="Also upload a NEW VERSION of every file that exists "
                         "on both ends with a different byte size (a video "
                         "re-encoded in place, e.g. by "
                         "conform_generated_videos.py). Box keeps the old "
                         "version in the file's history. Overrides "
                         "scripts.sync_to_box.replace_changed.")
    ap.add_argument("--refresh-index", action="store_true", default=False,
                    help="Force a fresh recursive Box listing instead of "
                         "reusing the cached one. The cache is written after "
                         "every run and kept accurate by folding in what this "
                         "run uploaded, so you rarely need this - use it if "
                         "Box was changed by something other than this script.")
    ap.add_argument("--index-max-age-hours", type=float, default=None,
                    help="Re-scan when the cached Box listing is older than "
                         "this (default: no age limit; the cache is updated "
                         "in place after each run). Overrides "
                         "scripts.sync_to_box.index_max_age_hours.")
    ap.add_argument("--workers", type=int, default=None,
                    help="Parallel upload workers. Overrides "
                         "scripts.sync_to_box.workers (default 4). Lower it "
                         "(2-3) when Box answers 429 or the login node is "
                         "loaded; each worker holds one HTTPS stream through "
                         "the cluster proxy.")
    ap.add_argument("--local-dir", default=None,
                    help="Local root the subdirs are relative to. Overrides "
                         "scripts.sync_to_box.local_dir, which itself "
                         "overrides output_dir - for trees that live "
                         "outside the generation output_dir (the wan22 "
                         "paper_ablation tree does).")
    args = ap.parse_args()

    config_path = args.config or args.config_flag
    if config_path:
        set_config_path(config_path)

    cfg = load_base_config()

    # Export the config's box_proxy (e.g. cluster cluster proxy) if set, so Box
    # is reachable on clusters that require an HTTP proxy. No-op when
    # box_proxy is absent and never overrides a hand-exported proxy.
    proxy = apply_proxy(cfg)

    scripts_cfg = cfg.get("scripts", {})
    sync_cfg = scripts_cfg.get("sync_to_box", {})

    # Read parameters from config
    mode = sync_cfg.get("mode", "upload")
    workers = max(1, int(args.workers if args.workers
                         else sync_cfg.get("workers", 4) or 4))
    dry_run = args.dry_run if args.dry_run else sync_cfg.get("dry_run", False)
    include_ext_str = sync_cfg.get("include_ext", None)
    exclude_ext_str = sync_cfg.get("exclude_ext", None)
    subdirs = parse_subdirs(args.subdirs or sync_cfg.get("subdirs", None))
    min_age = (args.min_age_minutes if args.min_age_minutes is not None
               else float(sync_cfg.get("min_age_minutes", 0) or 0))
    replace_changed = bool(args.replace_changed
                           or sync_cfg.get("replace_changed", False))
    index_max_age = (args.index_max_age_hours
                     if args.index_max_age_hours is not None
                     else sync_cfg.get("index_max_age_hours", None))

    # ---- Resolve local output directory ----
    # CLI > scripts.sync_to_box.local_dir > output_dir. The override exists
    # because not every generation tree lives under output_dir (the wan22
    # paper_ablation tree is under OUTPUTS/VideoWorldOOD/VideoGeneration on
    # Cluster, while output_dir is OUTPUTS/VideoGeneration).
    local_dir = (args.local_dir or sync_cfg.get("local_dir")
                 or cfg.get("output_dir"))
    if not local_dir:
        print("ERROR: output_dir not found in config.")
        sys.exit(1)
    local_dir = str(Path(local_dir).expanduser())

    # ---- Resolve Box folder ID ----
    box_cache = cfg.get("box_cache_dir", {})
    if not isinstance(box_cache, dict):
        box_cache = {}
    box_folder_id = sync_cfg.get("box_folder_id", None) or box_cache.get("root")
    if not box_folder_id:
        print("ERROR: box_cache_dir.root not found in config and "
              "scripts.sync_to_box.box_folder_id not set.")
        sys.exit(1)

    # ---- Resolve Box credentials ----
    box_cred_path = sync_cfg.get("box_cred", None) or box_cache.get("box_cred_path")

    # ---- Print configuration ----
    print(f"\n{'=' * 60}")
    print(f"  Generation → Box Sync")
    print(f"{'=' * 60}")
    print(f"  Local directory : {local_dir}")
    print(f"  Box folder ID   : {box_folder_id}")
    print(f"  Box credentials : {box_cred_path or 'auto-discover'}")
    print(f"  Box proxy       : {proxy or 'none (direct)'}")
    print(f"  Mode            : {mode}")
    print(f"  Workers         : {workers}")
    print(f"  Dry run         : {dry_run}")
    print(f"  Include ext     : {include_ext_str or 'all'}")
    print(f"  Exclude ext     : {exclude_ext_str or 'none'}")
    print(f"  Min age         : "
          f"{f'{min_age:g} min (skip files still being written)' if min_age > 0 else 'off'}")
    print(f"  Replace changed : "
          f"{'YES (new Box version for size-mismatched files)' if replace_changed else 'no (new paths only)'}")
    if subdirs:
        print(f"  Subdirs         : {len(subdirs)}")
        for s in subdirs:
            dest = "" if s["box"] == s["local"] else f"  →  Box:{s['box']}"
            filt = f"  [{s['filter']}]" if s["filter"] else ""
            print(f"      - {s['local']}{dest}{filt}")
    else:
        print(f"  Subdirs         : ALL (full tree)")
    print(f"{'=' * 60}\n")

    # ---- Ensure local directory exists ----
    Path(local_dir).mkdir(parents=True, exist_ok=True)

    # ---- Import and run SyncService ----
    from dataloader.postprocess.box_service import SyncService

    include_ext = parse_ext_list(include_ext_str)
    exclude_ext = parse_ext_list(exclude_ext_str)

    svc = SyncService(
        local_root=local_dir,
        box_folder_id=box_folder_id,
        mode=mode,
        workers=workers,
        dry_run=dry_run,
        include_ext=include_ext,
        exclude_ext=exclude_ext,
        box_cred_path=box_cred_path,
        config=cfg,
        exclude_dir_patterns=[".chunks_*", "_quarantine_*"],
        replace_changed=replace_changed,
    )

    if not subdirs:
        # Original behaviour: sync the whole output tree.
        svc.process_files()
        return

    # ---- Subtree sync: one pass per subdir --------------------------------
    # Each subdir maps to a (possibly renamed) path under the Box root,
    # created on demand. Scanning is then bounded to that subtree on BOTH
    # ends — avoids the (slow) recursive Box listing of every historical
    # model run.
    failures: List[str] = []
    for sub in subdirs:
        sub_local = Path(local_dir) / sub["local"]
        arrow = sub["local"] if sub["box"] == sub["local"] \
            else f"{sub['local']}  →  Box:{sub['box']}"
        print(f"\n{'-' * 60}")
        print(f"  Subtree: {arrow}")
        if sub["filter"]:
            print(f"  Filter : {sub['filter']}")
        print(f"{'-' * 60}")

        if mode == "upload" and not sub_local.is_dir():
            print(f"  SKIP — local subtree does not exist: {sub_local}")
            continue

        svc.local_root = str(sub_local.resolve()) if sub_local.exists() \
            else str(sub_local)

        # A filter only makes sense for upload (it selects LOCAL files).
        if sub["filter"] and mode != "upload":
            sys.exit(f"ERROR: subdir filter {sub['filter']!r} requires "
                     f"mode 'upload', got {mode!r}.")

        # Selecting local files by hand is needed for a filter, for the age
        # guard, and for replace-changed (whose dry-run must not touch Box —
        # the non-selective path fabricates DRYRUN_ folder ids and then
        # 404s descending into them); plain process_files() can do none.
        selective = mode == "upload" and (sub["filter"] or min_age > 0
                                          or replace_changed)

        if not selective:
            sub_box_id = svc.ensure_box_folder_path(str(box_folder_id),
                                                    sub["box"])
            if str(sub_box_id).startswith("DRYRUN_"):
                n_files = sum(1 for p in sub_local.rglob("*") if p.is_file())
                print(f"  [dry-run] would create Box folder '{sub['box']}' "
                      f"and upload {n_files} file(s).")
                continue
            svc.box_folder_id = str(sub_box_id)
            svc.process_files()
            continue

        # ---- Selective upload (filter and/or age guard) ----------------
        print("Scanning local files…")
        local_files = svc.get_local_files()
        if sub["filter"]:
            before = len(local_files)
            local_files = apply_local_filter(local_files, sub_local,
                                             sub["filter"])
            print(f"Filter kept {len(local_files)}/{before} local file(s).")
        if min_age > 0:
            before = len(local_files)
            local_files = drop_recent(local_files, sub_local, min_age)
            held = before - len(local_files)
            print(f"Age guard kept {len(local_files)}/{before} "
                  f"({held} still being written, retry after they settle).")
        if not local_files:
            print("  Nothing to upload from this subtree.")
            continue
        n_mp4 = sum(1 for r in local_files if r.endswith(".mp4"))
        n_bytes = sum(local_files.values())
        print(f"  Candidates: {len(local_files)} file(s), {n_mp4} mp4, "
              f"{n_bytes / 1e9:.2f} GB (paths already on Box are skipped "
              f"{'or replaced' if replace_changed else ''})")
        listed = sorted(local_files)
        for rel in listed[:40]:
            print(f"    + {rel}")
        if len(listed) > 40:
            print(f"    ... {len(listed) - 40} more")

        if dry_run:
            print(f"  [dry-run] would upload the new ones of {len(local_files)} "
                  f"file(s) to Box '{sub['box']}'"
                  f"{' and replace size-mismatched ones' if replace_changed else ''}.")
            continue

        sub_box_id = svc.ensure_box_folder_path(str(box_folder_id), sub["box"])
        svc.box_folder_id = str(sub_box_id)
        # Listing a Box subtree costs one API call per FOLDER, so it is cheap
        # per run but wasteful once a campaign restarts after every dropped
        # proxy session. Reuse the saved listing; it is rewritten below with
        # this run's uploads folded in, so it stays correct without a re-scan.
        print("Box listing (cached when available)\u2026")
        box_files = svc.box_files_for(str(sub_box_id),
                                      max_age_hours=index_max_age,
                                      refresh=args.refresh_index)
        n_new = sum(1 for r in local_files if r not in box_files)
        n_chg = len(svc.changed_files(local_files, box_files))
        print(f"  Box has {len(box_files)} file(s); new={n_new}, "
              f"size-mismatched={n_chg}"
              f"{'' if replace_changed else ' (left untouched)'}")
        # A batch raises RuntimeError after finishing if SOME files failed
        # (they are reported inline). Keep going with the other stages and
        # subtrees - the run is idempotent - and fail the exit code at the end.
        try:
            for stage in ("upload", "replace"):
                if stage == "replace" and not replace_changed:
                    continue
                try:
                    if stage == "upload":
                        svc.upload_new(str(sub_box_id), local_files, box_files)
                    else:
                        # Paths Box rejected as already-present during the
                        # upload pass join the replace pass: recorded with
                        # size -1, so changed_files always selects them.
                        box_files = {**box_files, **svc._conflicts}
                        svc.upload_changed(local_files, box_files)
                except RuntimeError as e:
                    failures.append(f"{sub['local']} [{stage}]: {e}")
        finally:
            # Persist what actually landed even if the pass died part way, so
            # a resume neither re-scans nor re-uploads what already went up.
            svc.save_box_index(str(sub_box_id),
                               svc.apply_index_updates(box_files))

    if failures:
        print(f"\n{'=' * 60}\n  {len(failures)} stage(s) had failures - re-run to retry:")
        for f in failures:
            print(f"    - {f}")
        print(f"{'=' * 60}")
        sys.exit(1)
    print("\nAll subtrees synced.")


if __name__ == "__main__":
    main()
