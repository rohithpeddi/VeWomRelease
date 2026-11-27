#!/usr/bin/env python3
import fnmatch
import json
import os
import socket
import sys
import argparse
import time

import requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from typing import Callable, Dict, List, Tuple, Iterable, Optional, Set

from boxsdk import Client, CCGAuth
from boxsdk.exception import BoxAPIException
from tqdm import tqdm

# Ensure repo root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from configs import load_base_config, set_config_path


# --------------- Config helpers (replaces core.config_loader) --------------- #

def load_config(path: Optional[str] = None) -> dict:
    """Load the project config, optionally from an explicit YAML path.

    Wraps :func:`configs.set_config_path` / :func:`configs.load_base_config`.
    """
    if path:
        set_config_path(path)
    return load_base_config()


def get_box_folder_ids(cfg: dict) -> Dict[str, str]:
    """Extract named Box folder IDs from the config.

    Looks under ``box_folders`` (evaluation configs) and
    ``box_cache_dir`` (generation configs).  Returns a flat
    ``{target_name: folder_id}`` mapping.
    """
    ids: Dict[str, str] = {}

    # Evaluation-style: box_folders.{name}: {id: "...", ...}
    for name, val in cfg.get("box_folders", {}).items():
        if isinstance(val, dict) and "id" in val:
            ids[name] = str(val["id"])
        elif isinstance(val, str):
            ids[name] = val

    # Generation-style: box_cache_dir.root
    box_cache = cfg.get("box_cache_dir", {})
    if isinstance(box_cache, dict) and "root" in box_cache:
        ids["generation_cache"] = str(box_cache["root"])

    return ids


def get_path(cfg: dict, dotted_key: str) -> Optional[str]:
    """Dot-notation lookup into a config dict.

    Example: ``get_path(cfg, "paths.ag_videos")`` →
    ``cfg["paths"]["ag_videos"]``.
    """
    obj = cfg
    for part in dotted_key.split("."):
        if isinstance(obj, dict) and part in obj:
            obj = obj[part]
        else:
            return None
    return str(obj) if obj is not None else None


# ------------------------- Box Credentials ------------------------- #

def load_box_credentials(cred_path: Optional[str] = None) -> dict:
    """Load Box CCG credentials from a JSON file.

    Searches (in order):
      1. Explicit *cred_path*
      2. ``BOX_CRED_PATH`` environment variable
      3. ``box_cred.json`` in the same directory as this script

    Expected JSON keys: client_id, client_secret, user_id
    """
    candidates = [
        cred_path,
        os.environ.get("BOX_CRED_PATH"),
        str(Path(__file__).resolve().parent / "box_cred.json"),
    ]
    for p in candidates:
        if p and Path(p).is_file():
            with open(p) as f:
                return json.load(f)
    raise FileNotFoundError(
        "Box credentials file not found. Provide --box-cred, set "
        "BOX_CRED_PATH env var, or place box_cred.json next to this script."
    )


# ------------------------- Helpers ------------------------- #

def human_gb(nbytes: int) -> str:
    return f"{nbytes / 1e9:.2f} GB"


def should_include(path: str, include_ext: Optional[Set[str]], exclude_ext: Optional[Set[str]]) -> bool:
    if include_ext is None and exclude_ext is None:
        return True
    ext = Path(path).suffix.lower()
    if include_ext is not None and ext not in include_ext:
        return False
    if exclude_ext is not None and ext in exclude_ext:
        return False
    return True


def backoff_sleep(attempt: int, retry_after: Optional[float] = None):
    # If Box returns Retry-After, respect it; else exponential backoff with jitter
    if retry_after is not None:
        time.sleep(retry_after)
    else:
        base = 0.75
        delay = min(30.0, base * (2 ** attempt))
        time.sleep(delay)



# ------------------------- Progress wrapper ------------------------- #

class _ProgressFileWriter:
    """Wraps a file object to update a tqdm bar on each write()."""

    def __init__(self, fobj, pbar):
        self._fobj = fobj
        self._pbar = pbar

    def write(self, data):
        self._fobj.write(data)
        self._pbar.update(len(data))


# ------------------------- Sync Service ------------------------- #

class SyncService:
    def __init__(self, local_root: str, box_folder_id: str, mode: str,
                 workers: int = 4, dry_run: bool = False,
                 include_ext: Optional[Set[str]] = None,
                 exclude_ext: Optional[Set[str]] = None,
                 box_cred_path: Optional[str] = None,
                 config: Optional[dict] = None,
                 split_filter: Optional[Set[str]] = None,
                 exclude_dir_patterns: Optional[List[str]] = None,
                 replace_changed: bool = False):
        self.local_root = str(Path(local_root).resolve())
        self.box_folder_id = box_folder_id
        self.mode = mode
        self.workers = max(1, workers)
        self.dry_run = dry_run
        # Upload a NEW VERSION of files present on both ends whose size
        # differs (upload_new alone never touches an existing Box path).
        self.replace_changed = replace_changed
        self.include_ext = include_ext
        self.exclude_ext = exclude_ext
        self.exclude_dir_patterns = exclude_dir_patterns or []

        # ---- Resolve box_cred_path: CLI > config > env > same-dir fallback ----
        if box_cred_path is None and config is not None:
            box_cred_path = config.get("box_folders", {}).get("box_cred_path")

        # ---- CCG (JWT/Server-to-Server) Auth via box_cred.json ----
        creds = load_box_credentials(box_cred_path)
        ccg_auth = CCGAuth(
            client_id=creds["client_id"],
            client_secret=creds["client_secret"],
            user=creds["user_id"],
        )
        self.client = Client(ccg_auth)

        # Optional split filter: set of filenames to restrict sync to
        self.split_filter = split_filter

        # Cache {folder_id: {child_folder_name: child_folder_id}}
        self._folder_children_cache: Dict[str, Dict[str, str]] = {}
        # Serialize folder creation to prevent 409 race conditions
        self._folder_lock = Lock()
        # One proxy-wait loop at a time (see _wait_for_proxy)
        self._proxy_wait_lock = Lock()
        self._proxy_gave_up = False

        # {rel_path: (size, box_file_id)} for everything this run put on Box,
        # plus paths Box reported as already existing. Folded into the cached
        # index at the end so the next run needs no scan. See box_files_for.
        self._index_updates: Dict[str, Tuple[int, str]] = {}
        self._conflicts: Dict[str, Tuple[int, str]] = {}
        self._index_lock = Lock()

    # --------------- Robust Box calls with retries --------------- #

    # Seconds between probes while an HTTP proxy requires authentication,
    # and how long to keep waiting before giving up on the whole run.
    PROXY_WAIT_POLL_S = 30
    PROXY_WAIT_MAX_S = 6 * 3600

    @staticmethod
    def _is_proxy_wall(exc: BaseException) -> bool:
        """True when a network error is an HTTP proxy authentication redirect.

        With no authenticated proxy session, squid answers EVERY CONNECT
        with a 302 to its login page, which requests surfaces as
        ``ProxyError(... 'Tunnel connection failed: 302 Moved Temporarily')``.
        That is not transient in the retry sense: nothing succeeds until a
        person logs in again, so it is handled by waiting, not by backoff.
        """
        msg = str(exc)
        return "302" in msg and ("Tunnel connection failed" in msg
                                 or "Unable to connect to proxy" in msg)

    def _proxy_open(self) -> bool:
        """Cheap probe: can we reach Box through the current proxy settings?

        Only the transport matters (a 401 from Box is a success here), so
        this uses requests directly rather than an authenticated SDK call.
        """
        try:
            requests.get("https://api.box.com/2.0/", timeout=20)
            return True
        except requests.exceptions.ProxyError as e:
            return not self._is_proxy_wall(e)
        except requests.exceptions.RequestException:
            return False

    def _wait_for_proxy(self):
        """Block until the proxy is authenticated again (or give up).

        Serialised on a lock so a burst of failing workers produces one
        message and one probe loop, not ``workers`` of them.
        """
        with self._proxy_wait_lock:
            if self._proxy_gave_up:
                # One worker already waited the full budget; don't make every
                # remaining job wait it again in turn.
                raise RuntimeError("Proxy unauthenticated; run already gave up.")
            if self._proxy_open():
                return
            host = socket.gethostname()
            print(f"\n*** HTTP proxy session lost on {host} (CONNECT -> 302 "
                  f"redirect). Uploads are PAUSED; re-authenticate the proxy "
                  f"on this node and they resume "
                  f"automatically. Probing every {self.PROXY_WAIT_POLL_S}s, "
                  f"up to {self.PROXY_WAIT_MAX_S // 3600}h. ***", flush=True)
            waited = 0
            while waited < self.PROXY_WAIT_MAX_S:
                time.sleep(self.PROXY_WAIT_POLL_S)
                waited += self.PROXY_WAIT_POLL_S
                if self._proxy_open():
                    print(f"*** Proxy is back after {waited // 60} min; "
                          f"resuming. ***", flush=True)
                    return
            self._proxy_gave_up = True
            raise RuntimeError(
                f"Proxy still unauthenticated after {waited // 3600}h; "
                f"giving up. Re-run the sync once the proxy is open.")

    def _with_retries(self, fn, *args, **kwargs):
        max_attempts = 7
        attempt = 0
        proxy_waits = 0
        while attempt < max_attempts:
            try:
                return fn(*args, **kwargs)
            except BoxAPIException as e:
                # Retry on typical transient statuses
                if e.status in (429, 500, 502, 503, 504):
                    retry_after = None
                    try:
                        retry_after = float(e.network_response.headers.get("Retry-After", ""))
                    except Exception:
                        pass
                    backoff_sleep(attempt, retry_after)
                    attempt += 1
                    continue
                raise
            except requests.exceptions.RequestException as e:
                # Transport-level failure (proxy, DNS, reset, timeout). The
                # SDK re-raises these raw, so without this clause one dropped
                # proxy session killed the whole batch (2026-09-09, 1,249
                # ProxyErrors in one wan run).
                if self._is_proxy_wall(e):
                    # Does not count as an attempt: the wait itself is the
                    # remedy, and it can legitimately take a while.
                    proxy_waits += 1
                    if proxy_waits > 3:
                        raise
                    self._wait_for_proxy()
                    continue
                backoff_sleep(attempt)
                attempt += 1
                continue
        # Exhausted attempts: one final try so the real exception surfaces.
        return fn(*args, **kwargs)

    # --------------- Local scanning --------------- #

    def _is_excluded_dir(self, dirname: str) -> bool:
        """Return True if *dirname* matches any exclude_dir_patterns (fnmatch)."""
        return any(fnmatch.fnmatch(dirname, pat) for pat in self.exclude_dir_patterns)

    def get_local_files(self) -> Dict[str, int]:
        """
        Walk the local tree and return {rel_posix_path: size_in_bytes}.
        Directories matching ``exclude_dir_patterns`` are pruned entirely.
        """
        local: Dict[str, int] = {}
        for dirpath, dirnames, files in os.walk(self.local_root):
            # Prune excluded directories in-place so os.walk skips them
            dirnames[:] = [d for d in dirnames if not self._is_excluded_dir(d)]
            for fname in files:
                full = os.path.join(dirpath, fname)
                rel = os.path.relpath(full, self.local_root)
                rel_posix = Path(rel).as_posix()
                if should_include(rel_posix, self.include_ext, self.exclude_ext):
                    try:
                        local[rel_posix] = os.path.getsize(full)
                    except FileNotFoundError:
                        # File disappeared between list and stat; skip
                        continue
        return local

    # --------------- Box listing (paginated + minimal fields) --------------- #

    def _iter_box_folder_items(self, folder_id: str, fields: Iterable[str]) -> Iterable:
        """
        Iterate items in a Box folder using offset pagination.
        """
        limit = 1000
        offset = 0
        fields = list(fields)
        while True:
            items_page = self._with_retries(
                self.client.folder(folder_id=folder_id).get_items,
                limit=limit, offset=offset, fields=fields
            )
            items_list = list(items_page)
            if not items_list:
                break
            for it in items_list:
                yield it
            if len(items_list) < limit:
                break
            offset += len(items_list)

    def get_box_files(self, root_folder_id: str) -> Dict[str, Tuple[int, str]]:
        """
        Recursively list Box from the given root folder.
        Returns {rel_posix_path: (size_in_bytes, file_id)}.
        """
        out: Dict[str, Tuple[int, str]] = {}
        stack = [(root_folder_id, "")]  # (folder_id, parent_rel)
        fields = ["id", "name", "type", "size", "sha1"]

        with tqdm(desc="Scanning Box (recursive)", unit="item") as pbar:
            while stack:
                folder_id, parent = stack.pop()
                for item in self._iter_box_folder_items(folder_id, fields):
                    pbar.update(1)
                    rel = (Path(parent) / item.name).as_posix()
                    if item.type == "file":
                        size = item.size or 0
                        out[rel] = (size, item.id)
                    elif item.type == "folder":
                        stack.append((item.id, rel))

        return out

    # --------------- Cached Box index --------------- #
    #
    # get_box_files costs one API call per Box folder (measured 2026-09-09:
    # paper_ablation = 36,704 files in 55 folders = 62 calls, ~60 s direct and
    # slower through the cluster proxy). That is cheap per run, but a campaign
    # that restarts after every dropped proxy session pays it every time. The
    # listing is therefore persisted and reused, and kept accurate by folding
    # in every file this process uploads or replaces.
    #
    # A stale cache cannot corrupt anything: _upload_one treats a Box
    # name-conflict as "already there" rather than an error, and records it so
    # the file is replaced instead when --replace-changed is on.

    @staticmethod
    def default_index_path(box_folder_id: str) -> Path:
        """Shared /home on the cluster, so any login node reuses the cache."""
        return Path.home() / ".cache" / "box_sync_index" / f"{box_folder_id}.json"

    def load_box_index(self, box_folder_id: str,
                       cache_path: Optional[str] = None,
                       max_age_hours: Optional[float] = None
                       ) -> Optional[Dict[str, Tuple[int, str]]]:
        p = Path(cache_path) if cache_path else self.default_index_path(box_folder_id)
        if not p.is_file():
            return None
        try:
            with open(p, "r", encoding="utf-8") as fh:
                blob = json.load(fh)
        except (OSError, ValueError):
            return None
        if str(blob.get("box_folder_id")) != str(box_folder_id):
            return None
        age_h = (time.time() - float(blob.get("saved_at", 0))) / 3600.0
        if max_age_hours is not None and age_h > max_age_hours:
            print(f"  Box index cache is {age_h:.1f} h old "
                  f"(max {max_age_hours} h) - re-scanning.")
            return None
        try:
            files = {k: (int(v[0]), str(v[1]))
                     for k, v in (blob.get("files") or {}).items()}
        except (TypeError, ValueError):
            return None
        print(f"  Box index cache HIT: {len(files)} file(s), {age_h:.1f} h old "
              f"- skipping the recursive scan.")
        print(f"    {p}")
        return files

    def save_box_index(self, box_folder_id: str,
                       box_files: Dict[str, Tuple[int, str]],
                       cache_path: Optional[str] = None):
        p = Path(cache_path) if cache_path else self.default_index_path(box_folder_id)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.name + ".tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"box_folder_id": str(box_folder_id),
                           "saved_at": time.time(),
                           "files": {k: [v[0], v[1]] for k, v in box_files.items()}},
                          fh)
            tmp.replace(p)          # atomic; a killed run never leaves a torn cache
            print(f"  Box index cached: {len(box_files)} file(s) -> {p}")
        except OSError as e:
            print(f"  WARNING: could not write Box index cache: {e}")

    def box_files_for(self, root_folder_id: str,
                      cache_path: Optional[str] = None,
                      max_age_hours: Optional[float] = None,
                      refresh: bool = False) -> Dict[str, Tuple[int, str]]:
        """Listing of a Box subtree, served from cache when allowed."""
        if not refresh:
            cached = self.load_box_index(root_folder_id, cache_path, max_age_hours)
            if cached is not None:
                return cached
        box_files = self.get_box_files(root_folder_id)
        self.save_box_index(root_folder_id, box_files, cache_path)
        return box_files

    def apply_index_updates(self, box_files: Dict[str, Tuple[int, str]]
                            ) -> Dict[str, Tuple[int, str]]:
        """Fold this run's uploads/replacements into a listing, so the cache
        saved afterwards reflects reality without a second scan."""
        merged = dict(box_files)
        with self._index_lock:
            merged.update(self._index_updates)
        return merged

    # --------------- Folder children cache --------------- #

    def _get_folder_children(self, folder_id: str) -> Dict[str, str]:
        """
        Return {child_folder_name: child_folder_id} for a Box folder, cached.
        """
        if folder_id in self._folder_children_cache:
            return self._folder_children_cache[folder_id]

        children: Dict[str, str] = {}
        for it in self._iter_box_folder_items(folder_id, fields=["id", "name", "type"]):
            if it.type == "folder":
                children[it.name] = it.id

        self._folder_children_cache[folder_id] = children
        return children

    def ensure_box_folder_path(self, root_id: str, rel_dir: str) -> str:
        """
        Ensure that 'rel_dir' exists under Box 'root_id'. Returns target folder_id.
        Uses cache to avoid repeated list calls.

        Thread-safe: serialises folder creation with a lock and handles
        409 conflicts (item_name_in_use / name_temporarily_reserved)
        that can occur when multiple workers create the same path.
        """
        rel_dir = Path(rel_dir).as_posix()
        if rel_dir in ("", "."):
            return root_id

        current = root_id
        for part in Path(rel_dir).parts:
            with self._folder_lock:
                children = self._get_folder_children(current)
                if part in children:
                    current = children[part]
                    continue

                # Create subfolder (inside lock to prevent duplicate calls)
                if self.dry_run:
                    created_id = f"DRYRUN_{part}"
                else:
                    created_id = self._create_subfolder_safe(current, part)

                # Update cache
                children[part] = created_id
                current = created_id
        return current

    def _create_subfolder_safe(self, parent_id: str, name: str) -> str:
        """Create a subfolder, handling 409 conflicts gracefully.

        - ``item_name_in_use``: folder already exists → return its ID.
        - ``name_temporarily_reserved``: retry with backoff.
        """
        max_attempts = 7
        for attempt in range(max_attempts):
            try:
                created = self._with_retries(
                    self.client.folder(parent_id).create_subfolder, name,
                )
                return created.id
            except BoxAPIException as e:
                if e.status == 409:
                    # Case 1: folder already exists
                    context = getattr(e, 'context_info', None) or {}
                    conflicts = context.get('conflicts', [])
                    if conflicts:
                        existing_id = conflicts[0].get('id') or conflicts[0].get('id', '')
                        if existing_id:
                            return str(existing_id)

                    # Case 2: name temporarily reserved — retry
                    backoff_sleep(attempt)

                    # After waiting, re-check if the folder now exists
                    # Invalidate cache for parent so we get fresh listing
                    self._folder_children_cache.pop(parent_id, None)
                    children = self._get_folder_children(parent_id)
                    if name in children:
                        return children[name]
                    continue
                raise
        # Final fallback: list parent and hope it exists now
        self._folder_children_cache.pop(parent_id, None)
        children = self._get_folder_children(parent_id)
        if name in children:
            return children[name]
        raise RuntimeError(
            f"Failed to create or find folder '{name}' under {parent_id} "
            f"after {max_attempts} attempts."
        )

    # --------------- Upload / Download (parallel) --------------- #

    def _upload_one(self, dest_root_id: str, rel_path: str):
        src = Path(self.local_root) / rel_path
        dest_dir = Path(rel_path).parent.as_posix()
        target_folder_id = self.ensure_box_folder_path(dest_root_id, dest_dir)

        if self.dry_run:
            return

        size = src.stat().st_size
        folder = self.client.folder(target_folder_id)

        try:
            # Use chunked upload for large files.
            # Good threshold: 100 MB.
            if size >= 100 * 1024 * 1024:
                uploader = folder.get_chunked_uploader(str(src))
                obj = self._with_retries(uploader.start)
            else:
                # preflight_check also returns the Box Accelerator URL that the
                # POST then uploads to (verified available for this app), so
                # the extra ~300 ms round trip buys both conflict detection and
                # a nearer upload endpoint. Do not set upload_using_accelerator
                # without preflight: that fetches the same URL in its own call.
                obj = self._with_retries(
                    folder.upload,
                    str(src),
                    file_name=src.name,
                    preflight_check=True,
                    preflight_expected_size=size,
                    upload_using_accelerator=True,
                )
        except BoxAPIException as e:
            if e.status == 409 and "item_name_in_use" in str(e.code or ""):
                # The index said this path was free but Box already has it —
                # normal with a cached index that a previous run moved past.
                # Record it as present with an impossible size so that, with
                # --replace-changed, it is picked up as changed and replaced.
                conflicts = (e.context_info or {}).get("conflicts")
                fid = conflicts.get("id") if isinstance(conflicts, dict) else None
                with self._index_lock:
                    self._conflicts[rel_path] = (-1, str(fid) if fid else "")
                return None
            raise

        fid = getattr(obj, "id", None)
        if fid:
            with self._index_lock:
                self._index_updates[rel_path] = (size, str(fid))
        return obj
        
    def _download_one(self, fid: str, rel_path: str) -> int:
        """
        Download a single file from Box. Returns the file size in bytes.
        Shows a per-file tqdm progress bar.
        """
        dst = Path(self.local_root) / rel_path
        if self.dry_run:
            return 0
        dst.parent.mkdir(parents=True, exist_ok=True)

        # Get file size for progress bar
        try:
            file_info = self._with_retries(
                self.client.file(fid).get, fields=["size", "name"]
            )
            total_size = file_info.size or 0
            file_name = file_info.name or Path(rel_path).name
        except Exception:
            total_size = 0
            file_name = Path(rel_path).name

        with open(dst, "wb") as f:
            if total_size > 0:
                pbar = tqdm(
                    total=total_size,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=f"  ↓ {file_name[:40]}",
                    leave=False,
                    miniters=1,
                )
                writer = _ProgressFileWriter(f, pbar)
                try:
                    self._with_retries(self.client.file(fid).download_to, writer)
                finally:
                    pbar.close()
            else:
                self._with_retries(self.client.file(fid).download_to, f)

        try:
            return dst.stat().st_size
        except OSError:
            return 0

    def _run_batch(self, label: str, jobs: List[Tuple[str, Callable[[], object]]]):
        """Run per-file jobs on the worker pool, tolerating individual failures.

        A failed file is recorded and the batch carries on (the run is
        idempotent, so a re-run picks up exactly what failed); previously the
        first ``fut.result()`` exception aborted the whole batch while the
        other workers kept going. Raises at the end if anything failed, so
        the caller's exit code still reflects it.
        """
        failed: List[Tuple[str, str]] = []
        with ThreadPoolExecutor(max_workers=self.workers) as ex, \
                tqdm(total=len(jobs), unit="file") as pbar:
            futures = {ex.submit(fn): rel for rel, fn in jobs}
            for fut in as_completed(futures):
                rel = futures[fut]
                try:
                    fut.result()
                except Exception as e:  # noqa: BLE001 - report and continue
                    failed.append((rel, f"{type(e).__name__}: {str(e)[:200]}"))
                    pbar.write(f"  FAILED {rel}: {type(e).__name__}")
                pbar.update(1)
        if failed:
            print(f"\n{label}: {len(failed)}/{len(jobs)} file(s) FAILED; "
                  f"re-run to retry them. First few:")
            for rel, err in failed[:10]:
                print(f"    {rel}\n        {err}")
            raise RuntimeError(f"{label}: {len(failed)} file(s) failed")
        print(f"{label}: all {len(jobs)} file(s) done.")

    def upload_new(self, root_id: str, local_files: Dict[str, int], box_files: Dict[str, Tuple[int, str]]):
        to_upload = [rel for rel in local_files.keys() if rel not in box_files]
        if not to_upload:
            print("Nothing to upload.")
            return

        print(f"Uploading {len(to_upload)} new files to Box (workers={self.workers})...")
        self._run_batch("Upload",
                        [(rel, (lambda r=rel: self._upload_one(root_id, r)))
                         for rel in to_upload])
        if self._conflicts:
            print(f"  {len(self._conflicts)} path(s) already existed on Box "
                  f"(cached index was behind); no bytes were stored for them."
                  f"{' They are queued for replacement.' if self.replace_changed else ''}")

    # --------------- Replace changed files (new Box versions) --------------- #

    @staticmethod
    def changed_files(local_files: Dict[str, int],
                      box_files: Dict[str, Tuple[int, str]]) -> List[str]:
        """Paths present on BOTH ends whose byte size differs.

        Size is the only cheap signal both listings carry; it is decisive for
        the case this exists for - a video re-encoded in place (e.g. the
        832x480 -> native-shape conform pass), which never keeps its size.
        """
        return sorted(rel for rel, size in local_files.items()
                      if rel in box_files and box_files[rel][0] != size)

    def _replace_one(self, fid: str, rel_path: str):
        src = Path(self.local_root) / rel_path
        if self.dry_run:
            return
        size = src.stat().st_size
        f = self.client.file(fid)
        if size >= 100 * 1024 * 1024:
            uploader = f.get_chunked_uploader(str(src))
            obj = self._with_retries(uploader.start)
        else:
            obj = self._with_retries(
                f.update_contents, str(src),
                preflight_check=True, preflight_expected_size=size,
                upload_using_accelerator=True,
            )
        # The file id survives a new version, so the cached index stays valid
        # with only the size refreshed.
        with self._index_lock:
            self._index_updates[rel_path] = (size, str(fid))
        return obj

    def upload_changed(self, local_files: Dict[str, int],
                       box_files: Dict[str, Tuple[int, str]]):
        """Upload a new version of every size-mismatched file (see
        :meth:`changed_files`). Box keeps the previous version in the
        file's version history, so this is reversible from the Box UI.
        The file id - and therefore any shared link - is unchanged."""
        to_replace = self.changed_files(local_files, box_files)
        if not to_replace:
            print("Nothing to replace (no size mismatches).")
            return
        n_bytes = sum(local_files[r] for r in to_replace)
        print(f"Replacing {len(to_replace)} changed files on Box "
              f"({human_gb(n_bytes)}, workers={self.workers})...")
        if self.dry_run:
            for rel in to_replace[:40]:
                print(f"    ~ {rel}  local={local_files[rel]}  box={box_files[rel][0]}")
            if len(to_replace) > 40:
                print(f"    ... {len(to_replace) - 40} more")
            print("  [dry-run] no versions uploaded.")
            return
        self._run_batch("Replace",
                        [(rel, (lambda r=rel, f=box_files[rel][1]:
                                self._replace_one(f, r)))
                         for rel in to_replace])

    def download_new(self, root_id: str, local_files: Dict[str, int], box_files: Dict[str, Tuple[int, str]]):
        to_download = [(rel, fid) for rel, (_, fid) in box_files.items() if rel not in local_files]
        if not to_download:
            print("Nothing to download.")
            return

        print(f"Downloading {len(to_download)} new files from Box (workers={self.workers})...")
        with ThreadPoolExecutor(max_workers=self.workers) as ex, tqdm(total=len(to_download), unit="file") as pbar:
            futures = [ex.submit(self._download_one, fid, rel) for (rel, fid) in to_download]
            for fut in as_completed(futures):
                _ = fut.result()
                pbar.update(1)

    # --------------- Selective download --------------- #

    def download_selected(
        self,
        required_keys: Set[str],
        match_by_stem: bool = False,
        box_path_prefix: Optional[str] = None,
        rename_map: Optional[Dict[str, str]] = None,
    ):
        """
        Download only the Box files whose relative path (or filename stem)
        matches one of the *required_keys*, skipping files already present
        locally.

        Args:
            required_keys: Set of identifiers to match against Box files.
                - If match_by_stem=False, each key is compared to the full
                  relative posix path on Box (e.g. "train/video.mp4").
                - If match_by_stem=True, each key is compared to the filename
                  stem of Box files (e.g. "video" matches "video.mp4").
            match_by_stem: When True, match on filename stem instead of
                full relative path.
            box_path_prefix: Optional prefix to strip from Box relative paths
                before matching and saving locally.  For example, if Box
                stores files under ``oops_video/train/file.mp4`` but the
                required_keys contain ``train/file.mp4``, pass
                ``box_path_prefix="oops_video/"``.
            rename_map: Optional mapping from matched key to the local save
                path (relative to local_root).  For example,
                ``{"train/file.mp4": "ood_oops_1.mp4"}`` saves the Box file
                as ``<local_root>/ood_oops_1.mp4`` instead of preserving
                its original name.
        """
        print(f"\nRequired files: {len(required_keys)}")

        # Normalise prefix
        if box_path_prefix and not box_path_prefix.endswith("/"):
            box_path_prefix += "/"

        # Scan local
        print("Scanning local files...")
        local_files = self.get_local_files()
        local_stems = {Path(k).stem for k in local_files}

        # Pre-compute the set of already-saved rename targets for skip checks
        rename_targets = set()
        if rename_map:
            rename_targets = {Path(v).stem for v in rename_map.values()}

        # Scan Box
        print("Scanning Box files...")
        box_files = self.get_box_files(self.box_folder_id)
        print(f"Total files on Box: {len(box_files)}")

        # Build download list
        to_download = []
        matched_keys = set()

        for rel_path, (size, fid) in box_files.items():
            # Strip box_path_prefix if present
            effective_path = rel_path
            if box_path_prefix and rel_path.startswith(box_path_prefix):
                effective_path = rel_path[len(box_path_prefix):]

            if match_by_stem:
                key = Path(effective_path).stem
            else:
                key = effective_path

            if key not in required_keys:
                continue

            matched_keys.add(key)

            # Determine local save path
            if rename_map and key in rename_map:
                save_path = rename_map[key]
            else:
                save_path = effective_path

            # Skip if already local
            save_stem = Path(save_path).stem
            if save_path in local_files or save_stem in local_stems:
                continue

            to_download.append((save_path, fid))

        missing_on_box = required_keys - matched_keys
        skipped = len(matched_keys) - len(to_download)

        print(f"\nAlready downloaded : {skipped}")
        print(f"To download        : {len(to_download)}")
        if missing_on_box:
            print(f"Missing on Box     : {len(missing_on_box)}")
            for m in sorted(missing_on_box)[:10]:
                print(f"  - {m}")
            if len(missing_on_box) > 10:
                print(f"  ... and {len(missing_on_box) - 10} more")

        if not to_download:
            print("\nNothing to download.")
            return

        # Compute total download size
        total_bytes = 0
        download_sizes: Dict[str, int] = {}
        for save_path, fid in to_download:
            # Look up size from box_files by finding the matching entry
            for rel_path, (size, box_fid) in box_files.items():
                if box_fid == fid:
                    download_sizes[save_path] = size
                    total_bytes += size
                    break
            else:
                download_sizes[save_path] = 0

        print(f"\nDownloading {len(to_download)} files "
              f"({human_gb(total_bytes)}, workers={self.workers})...")

        errors = []
        downloaded_bytes = 0
        completed_count = 0
        start_time = time.time()

        ex = ThreadPoolExecutor(max_workers=self.workers)
        pbar = tqdm(
            total=len(to_download), unit="file", desc="Downloading",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} "
                       "[{elapsed}<{remaining}, {rate_fmt}] {postfix}",
        )
        try:
            futures = {
                ex.submit(self._download_one, fid, rel): rel
                for rel, fid in to_download
            }
            for fut in as_completed(futures):
                rel = futures[fut]
                try:
                    fut.result()
                    fsize = download_sizes.get(rel, 0)
                    downloaded_bytes += fsize
                except Exception as e:
                    errors.append((rel, str(e)))
                completed_count += 1
                pbar.set_postfix_str(
                    f"{Path(rel).name[:40]}  "
                    f"({human_gb(downloaded_bytes)}/{human_gb(total_bytes)})",
                    refresh=False,
                )
                pbar.update(1)
        except KeyboardInterrupt:
            print("\n\nInterrupted! Cancelling pending downloads...")
            for fut in futures:
                fut.cancel()
            ex.shutdown(wait=False, cancel_futures=True)
            pbar.close()
            elapsed = time.time() - start_time
            print(f"Completed {completed_count}/{len(to_download)} files "
                  f"({human_gb(downloaded_bytes)}) in {elapsed:.1f}s before interrupt.")
            print("Re-run to resume (already-downloaded files are skipped).")
            return
        finally:
            pbar.close()
            ex.shutdown(wait=False)

        elapsed = time.time() - start_time
        print(f"\n{'=' * 50}")
        print(f"  Download complete!")
        print(f"  Files      : {len(to_download) - len(errors)}/{len(to_download)} succeeded")
        print(f"  Size       : {human_gb(downloaded_bytes)}")
        print(f"  Time       : {elapsed:.1f}s")
        if elapsed > 0:
            print(f"  Avg speed  : {human_gb(int(downloaded_bytes / elapsed))}/s")
        print(f"{'=' * 50}")

        if errors:
            print(f"\n{len(errors)} download errors:")
            for rel, err in errors[:20]:
                print(f"  ✗ {rel}: {err}")

    # --------------- Direct-path download (no full scan) --------------- #

    def _get_all_children(self, folder_id: str) -> Dict[str, Tuple[str, str]]:
        """
        Return {child_name: (child_id, child_type)} for a Box folder.
        Includes both files and folders. Cached by folder_id.
        """
        cache_key = f"_all_{folder_id}"
        if cache_key in self._folder_children_cache:
            return self._folder_children_cache[cache_key]

        children: Dict[str, Tuple[str, str]] = {}
        for it in self._iter_box_folder_items(folder_id, fields=["id", "name", "type", "size"]):
            children[it.name] = (it.id, it.type)

        self._folder_children_cache[cache_key] = children
        return children

    def _resolve_box_path(self, root_id: str, rel_path: str, verbose: bool = False) -> Optional[str]:
        """
        Navigate the Box folder tree following 'rel_path' from 'root_id'.
        Returns the file ID if found, or None if any part of the path is missing.
        """
        parts = Path(rel_path).parts
        if not parts:
            return None

        current_folder = root_id
        # Navigate to the parent folder
        for folder_name in parts[:-1]:
            cache_key = f"_all_{current_folder}"
            is_cached = cache_key in self._folder_children_cache
            children = self._get_all_children(current_folder)
            if verbose:
                status = "cache-hit" if is_cached else f"listed {len(children)} items"
                print(f"    📂 {folder_name}/ ({status})")
            if folder_name not in children:
                if verbose:
                    print(f"    ✗ Folder '{folder_name}' not found")
                return None
            child_id, child_type = children[folder_name]
            if child_type != "folder":
                if verbose:
                    print(f"    ✗ '{folder_name}' is a {child_type}, not a folder")
                return None
            current_folder = child_id

        # Find the file in the final folder
        file_name = parts[-1]
        cache_key = f"_all_{current_folder}"
        is_cached = cache_key in self._folder_children_cache
        children = self._get_all_children(current_folder)
        if verbose:
            status = "cache-hit" if is_cached else f"listed {len(children)} items"
            print(f"    📄 {file_name} ({status})")
        if file_name not in children:
            if verbose:
                print(f"    ✗ File '{file_name}' not found")
            return None
        file_id, file_type = children[file_name]
        if file_type != "file":
            if verbose:
                print(f"    ✗ '{file_name}' is a {file_type}, not a file")
            return None
        if verbose:
            print(f"    ✓ Resolved → file_id={file_id}")
        return file_id

    def download_by_paths(
        self,
        path_to_save: Dict[str, str],
        box_path_prefix: Optional[str] = None,
    ):
        """
        Download files from Box by navigating directly to each known path,
        without scanning the entire folder tree upfront.

        This is much faster than download_selected() when the Box folder
        contains many files but only a subset is needed.

        Args:
            path_to_save: Dict mapping Box relative path (from root) to
                the local save name (relative to local_root).
                E.g. {"data/vid1/C10390_rgb.mp4": "ood_assembly_1.mp4"}
            box_path_prefix: Optional prefix prepended to each key in
                path_to_save before navigating Box. E.g. "oops_video"
                would look up "oops_video/train/file.mp4" on Box when
                the key is "train/file.mp4".
        """
        # Normalise prefix
        if box_path_prefix and not box_path_prefix.endswith("/"):
            box_path_prefix += "/"

        # Scan local to skip already-downloaded
        print("Scanning local files...")
        local_files = self.get_local_files()
        local_stems = {Path(k).stem for k in local_files}

        # Filter out already-downloaded
        to_resolve = {}
        skipped = 0
        for box_path, save_name in path_to_save.items():
            save_stem = Path(save_name).stem
            if save_name in local_files or save_stem in local_stems:
                skipped += 1
                continue
            full_box_path = f"{box_path_prefix}{box_path}" if box_path_prefix else box_path
            to_resolve[full_box_path] = save_name

        print(f"\nTotal required  : {len(path_to_save)}")
        print(f"Already local   : {skipped}")
        print(f"To resolve      : {len(to_resolve)}")

        if not to_resolve:
            print("\nNothing to download.")
            return

        # Resolve Box paths to file IDs (navigating folder-by-folder)
        print(f"\nResolving {len(to_resolve)} file paths on Box...")
        print(f"(Showing navigation detail for first 3 files)\n")
        to_download = []  # (save_name, file_id)
        not_found = []
        resolve_count = 0
        for box_path, save_name in tqdm(to_resolve.items(), desc="Resolving", unit="path"):
            verbose = resolve_count < 3
            if verbose:
                print(f"  [{resolve_count + 1}] {box_path} → {save_name}")
            fid = self._resolve_box_path(self.box_folder_id, box_path, verbose=verbose)
            if fid:
                to_download.append((save_name, fid))
            else:
                not_found.append(box_path)
            resolve_count += 1

        # Cache stats
        cache_entries = len(self._folder_children_cache)
        print(f"\n  Folder cache: {cache_entries} directories cached")
        print(f"  Resolved    : {len(to_download)} files found")

        if not_found:
            print(f"  Not found   : {len(not_found)}")
            for p in not_found[:10]:
                print(f"    ✗ {p}")
            if len(not_found) > 10:
                print(f"    ... and {len(not_found) - 10} more")

        if not to_download:
            print("\nNo files to download after resolving.")
            return

        # Download in parallel
        print(f"\nDownloading {len(to_download)} files (workers={self.workers})...")
        print(f"{'─' * 50}")
        errors = []
        completed_count = 0
        downloaded_bytes = 0
        start_time = time.time()
        active_downloads: set = set()  # Track in-flight files
        active_lock = __import__("threading").Lock()

        def _tracked_download(fid: str, save_name: str) -> int:
            with active_lock:
                active_downloads.add(save_name)
            try:
                return self._download_one(fid, save_name)
            finally:
                with active_lock:
                    active_downloads.discard(save_name)

        ex = ThreadPoolExecutor(max_workers=self.workers)
        pbar = tqdm(
            total=len(to_download), unit="file", desc="Downloading",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} "
                       "[{elapsed}<{remaining}, {rate_fmt}] {postfix}",
        )
        try:
            futures = {
                ex.submit(_tracked_download, fid, save_name): save_name
                for save_name, fid in to_download
            }
            for fut in as_completed(futures):
                save_name = futures[fut]
                try:
                    fsize = fut.result()
                    downloaded_bytes += fsize
                    status = f"✓ {human_gb(fsize)}"
                except Exception as e:
                    errors.append((save_name, str(e)))
                    fsize = 0
                    status = f"✗ {str(e)[:50]}"
                completed_count += 1
                elapsed_so_far = time.time() - start_time
                speed = downloaded_bytes / elapsed_so_far if elapsed_so_far > 0 else 0

                # Log each completed file above the progress bar
                with active_lock:
                    n_active = len(active_downloads)
                tqdm.write(
                    f"  {status:>12}  {Path(save_name).name}"
                    f"  [{n_active} active]"
                )

                pbar.set_postfix_str(
                    f"{human_gb(downloaded_bytes)} @ {human_gb(int(speed))}/s "
                    f"| {n_active} active",
                    refresh=False,
                )
                pbar.update(1)
        except KeyboardInterrupt:
            print("\n\nInterrupted! Cancelling pending downloads...")
            for fut in futures:
                fut.cancel()
            ex.shutdown(wait=False, cancel_futures=True)
            pbar.close()
            elapsed = time.time() - start_time
            print(f"{'─' * 50}")
            print(f"  Stopped after {elapsed:.1f}s")
            print(f"  Completed : {completed_count}/{len(to_download)} files")
            print(f"  Downloaded: {human_gb(downloaded_bytes)}")
            if elapsed > 0:
                print(f"  Avg speed : {human_gb(int(downloaded_bytes / elapsed))}/s")
            print(f"{'─' * 50}")
            print("Re-run to resume (already-downloaded files are skipped).")
            return
        finally:
            pbar.close()
            ex.shutdown(wait=False)

        elapsed = time.time() - start_time
        succeeded = len(to_download) - len(errors)
        print(f"\n{'═' * 50}")
        print(f"  ✓ Download complete!")
        print(f"  Files      : {succeeded}/{len(to_download)} succeeded")
        if errors:
            print(f"  Errors     : {len(errors)} failed")
        print(f"  Total size : {human_gb(downloaded_bytes)}")
        print(f"  Time       : {elapsed:.1f}s")
        if elapsed > 0:
            print(f"  Avg speed  : {human_gb(int(downloaded_bytes / elapsed))}/s")
        if completed_count > 0:
            print(f"  Per file   : {elapsed / completed_count:.1f}s avg")
        print(f"{'═' * 50}")

        if errors:
            print(f"\n{len(errors)} download errors:")
            for save_name, err in errors[:20]:
                print(f"  ✗ {save_name}: {err}")

    # --------------- Summary & Orchestration --------------- #

    def print_summary(self, local_files: Dict[str, int], box_files: Dict[str, Tuple[int, str]]):
        n_local, s_local = len(local_files), sum(local_files.values())
        n_box, s_box = len(box_files), sum(size for size, _ in box_files.values())
        print("\n-------------------- SUMMARY --------------------")
        print(f"Local: {n_local} files, {human_gb(s_local)}")
        print(f"Box  : {n_box} files, {human_gb(s_box)}")
        print("-------------------------------------------------")

    def _apply_split_filter(self, files: dict) -> dict:
        """Keep only files whose basename is in the split filter set."""
        if not self.split_filter:
            return files
        return {k: v for k, v in files.items()
                if Path(k).name in self.split_filter}

    def process_files(self):
        print("Scanning local files…")
        local_files = self.get_local_files()

        print("Scanning Box files…")
        box_files = self.get_box_files(self.box_folder_id)

        # Optional extension filters apply to both ends
        if self.include_ext or self.exclude_ext:
            local_files = {k: v for k, v in local_files.items()
                           if should_include(k, self.include_ext, self.exclude_ext)}
            box_files = {k: v for k, v in box_files.items()
                         if should_include(k, self.include_ext, self.exclude_ext)}

        # Optional split filter (test/train from video_splits.json)
        if self.split_filter:
            before_local, before_box = len(local_files), len(box_files)
            local_files = self._apply_split_filter(local_files)
            box_files = self._apply_split_filter(box_files)
            print(f"Split filter applied: local {before_local}→{len(local_files)}, "
                  f"Box {before_box}→{len(box_files)}")

        self.print_summary(local_files, box_files)

        if self.mode in ("download", "sync"):
            print("\nDownloading new files from Box…")
            self.download_new(self.box_folder_id, local_files, box_files)

        if self.mode in ("upload", "sync"):
            print("\nUploading new files to Box…")
            self.upload_new(self.box_folder_id, local_files, box_files)
            if self.replace_changed:
                print("\nReplacing changed files on Box...")
                self.upload_changed(local_files, box_files)


# ------------------------- CLI ------------------------- #

def parse_ext_list(val: Optional[str]) -> Optional[Set[str]]:
    if not val:
        return None
    exts = {e.strip().lower() for e in val.split(",") if e.strip()}
    exts = {e if e.startswith(".") else f".{e}" for e in exts}
    return exts


def main():
    p = argparse.ArgumentParser(description="Fast parallel sync between local folder and a Box folder.")
    p.add_argument("--local_dir", required=False, default=None,
                   help="Local directory to sync. Auto-resolved from config when --box-target is given.")
    p.add_argument("--box_folder_id", required=False, default=None,
                   help="Explicit Box folder ID. Overrides --box-target.")
    p.add_argument("--box-target", type=str, default=None,
                   choices=["videos", "frames_zipped", "frames_annotated_zipped",
                            "annotations", "world_annotations", "generation_cache"],
                   help="Named Box folder from config. "
                        "'generation_cache' syncs the generation output_dir "
                        "to/from the box_cache_dir.root folder. "
                        "Auto-resolves --local_dir from config paths.")
    p.add_argument("--config", type=str, default=None,
                   help="Path to config YAML (default: auto-discovered)")
    p.add_argument("--box-cred", type=str, default=None,
                   help="Path to box_cred.json (default: auto-discovered)")
    p.add_argument("--mode", choices=["upload", "download", "sync"], default="sync")
    p.add_argument("--workers", type=int, default=10, help="Parallel workers for up/downloading (default: 10)")
    p.add_argument("--dry-run", action="store_true", help="Plan only; do not perform writes.")
    p.add_argument("--include-ext", type=str, default=None,
                   help="Comma-separated list of file extensions to include (e.g. 'mp4,mov').")
    p.add_argument("--exclude-ext", type=str, default=None,
                   help="Comma-separated list of file extensions to exclude.")
    p.add_argument("--split", type=str, default=None,
                   choices=["test", "train"],
                   help="Sync only videos belonging to this split "
                        "(from video_splits.json). E.g. --split test")
    args = p.parse_args()

    # Resolve Box folder ID (always load config for credential resolution)
    cfg = load_config(args.config)
    box_folder_id = args.box_folder_id
    if box_folder_id is None and args.box_target:
        box_ids = get_box_folder_ids(cfg)
        if args.box_target not in box_ids:
            print(f"ERROR: '{args.box_target}' not found in config box_folders. "
                  f"Available: {list(box_ids.keys())}")
            sys.exit(1)
        box_folder_id = box_ids[args.box_target]
    if box_folder_id is None:
        box_folder_id = "349043947160"  # legacy default

    # Auto-resolve local_dir from config paths when --box-target is given
    # Mapping: box-target name → config paths key
    _TARGET_TO_PATH_KEY = {
        "videos": "ag_videos",
        "frames_zipped": "ag_frames",
        "frames_annotated_zipped": "ag_frames_annotated",
        "annotations": "ag_annotations",
        "world_annotations": "annotations.world_annotations",
    }
    local_dir = args.local_dir
    if local_dir is None and args.box_target:
        if args.box_target == "generation_cache":
            # Generation outputs: local root is output_dir
            local_dir = cfg.get("output_dir")
            # Also auto-resolve box credentials from generation config
            if args.box_cred is None:
                box_cache = cfg.get("box_cache_dir", {})
                if isinstance(box_cache, dict) and "box_cred_path" in box_cache:
                    args.box_cred = box_cache["box_cred_path"]
        else:
            path_key = _TARGET_TO_PATH_KEY.get(args.box_target)
            if path_key:
                local_dir = get_path(cfg, path_key)
        if local_dir:
            print(f"Auto-resolved --local_dir for '{args.box_target}': {local_dir}")
        else:
            print(f"WARNING: Could not auto-resolve local_dir for --box-target '{args.box_target}'. "
                  f"Pass --local_dir explicitly.")
            sys.exit(1)
    if local_dir is None:
        print("ERROR: --local_dir is required (or use --box-target with paths configured in config).")
        sys.exit(1)
    args.local_dir = local_dir

    Path(args.local_dir).mkdir(parents=True, exist_ok=True)

    print("\n-------------------- CONFIGURATION --------------------")
    print(f"Local directory   : {args.local_dir}")
    print(f"Box folder ID    : {box_folder_id}")
    if args.box_target:
        print(f"Box target       : {args.box_target}")
    print(f"Mode             : {args.mode}")
    print(f"Workers          : {args.workers}")
    print(f"Dry run          : {args.dry_run}")
    print(f"Include ext      : {args.include_ext or 'None'}")
    print(f"Exclude ext      : {args.exclude_ext or 'None'}")
    print(f"Split filter     : {args.split or 'None'}")
    print("-------------------------------------------------------\n")

    include_ext = parse_ext_list(args.include_ext)
    exclude_ext = parse_ext_list(args.exclude_ext)

    # Load split filter from video_splits.json if requested
    split_filter = None
    if args.split:
        splits_path = Path(__file__).resolve().parent / "video_splits.json"
        if not splits_path.is_file():
            print(f"ERROR: video_splits.json not found at {splits_path}")
            sys.exit(1)
        with open(splits_path) as f:
            splits_data = json.load(f)
        if args.split not in splits_data:
            print(f"ERROR: split '{args.split}' not in video_splits.json. "
                  f"Available: {list(splits_data.keys())}")
            sys.exit(1)
        split_filter = set(splits_data[args.split])  # e.g. {"00607.mp4", ...}
        print(f"Loaded {len(split_filter)} video IDs for split '{args.split}'")

    svc = SyncService(
        local_root=args.local_dir,
        box_folder_id=box_folder_id,
        mode=args.mode,
        workers=args.workers,
        dry_run=args.dry_run,
        include_ext=include_ext,
        exclude_ext=exclude_ext,
        box_cred_path=args.box_cred,
        config=cfg,
        split_filter=split_filter,
    )
    svc.process_files()


if __name__ == "__main__":
    main()