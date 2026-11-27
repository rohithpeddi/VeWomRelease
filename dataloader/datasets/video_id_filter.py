"""
Completed-cache segment allowlist shared by every pipeline.

The ``<dataset>_video_ids.txt`` files in this directory are produced by
``scripts/compile_complete_video_ids.py``.  Each line is a canonical segment
key ``{video_id}_seg{segment_id}`` identifying a segment whose full perception
cache is present and valid.  Pipelines use these to skip segments that could
not be fully processed (e.g. object detection found no objects).

The canonical ``{video_id}_seg{segment_id}`` key is deliberately independent of
the on-disk filename (which also encodes start/end timestamps and an md5 hash),
so that all pipelines can compute it from their own segment representation:

- dataloader (generation)  : ``SegmentInfo.video_id`` / ``segment_id``
- textual anticipation     : ``SegmentItem.video_id`` / ``segment_id``
- ground truth             : ``FullSegmentItem.video_id`` / ``segment_id``

This module has **no third-party dependencies** (stdlib only) so it can be
imported from lightweight, torch-free code paths such as the anticipation
iterators.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional, Set

# Directory holding the per-dataset allowlist text files (this directory).
DATASETS_DIR = Path(__file__).resolve().parent

# Allowlist files are named ``<dataset>_video_ids.txt``.
_ALLOWLIST_SUFFIX = "_video_ids.txt"

# Single combined allowlist of the segments we ran closed-source (RunningHub)
# video generation for. Keys are ``{video_id}_seg{N}`` (globally unique, so a
# single cross-dataset file suffices), one per line. Regenerated from the
# generation output tree by ``scripts/compile_generation_video_ids.py``.
GENERATION_ALLOWLIST_FILE = "runninghub_generation_video_ids.txt"

# Cache folder names look like ``{video_id}_seg{N}_{start}_{end}_{hash8}{suffix}``
# (see ``evaluation.run_tools._video_id`` + ``build_segment_dir_name``).  The
# canonical key keeps only the leading ``{video_id}_seg{N}``.
_SEG_KEY_RE = re.compile(r"^(?P<key>.+?_seg\d+)(?:_.*)?$")
# Fallbacks for the (unexpected) case of a name without a ``_seg`` marker.
_HASH_RE = re.compile(r"_[0-9a-f]{8}$")
_GEN_SUFFIX_RE = re.compile(r"_gen_\d+$")


def segment_key(video_id: str, segment_id) -> str:
    """Return the canonical per-segment key shared across all pipelines."""
    return f"{video_id}_seg{segment_id}"


def cache_name_to_segment_key(name: str) -> str:
    """Reduce a cache folder name to its canonical ``{video_id}_seg{N}`` key.

    Strips the start/end timestamps, the md5 hash, and any
    ``_original`` / ``_gen_{n}`` suffix that ``_video_id`` appends.
    """
    m = _SEG_KEY_RE.match(name)
    if m:
        return m.group("key")
    # No ``_seg`` marker — best-effort strip of ``_{hash}{suffix}``.
    if name.endswith("_original"):
        name = name[: -len("_original")]
    else:
        name = _GEN_SUFFIX_RE.sub("", name)
    return _HASH_RE.sub("", name)


def allowlist_path(dataset_name: str) -> Path:
    """Return the path to a dataset's completed-cache allowlist file."""
    return DATASETS_DIR / f"{dataset_name}{_ALLOWLIST_SUFFIX}"


def load_allowed_segment_ids(
    dataset_name: str,
    video_ids_file: Optional[str] = None,
) -> Optional[Set[str]]:
    """Load the set of allowed segment keys for a dataset.

    Parameters
    ----------
    dataset_name : str
        Dataset name (e.g. ``"oops"``); selects
        ``<dataset_name>_video_ids.txt`` unless ``video_ids_file`` is given.
    video_ids_file : str or Path, optional
        Explicit allowlist path overriding the default lookup.

    Returns
    -------
    set of str or None
        The allowed segment keys, or ``None`` when no allowlist file exists.
        ``None`` signals "no allowlist configured" — callers should then
        process everything rather than filtering to an empty set.
    """
    path = Path(video_ids_file) if video_ids_file else allowlist_path(dataset_name)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        ids = {line.strip() for line in f if line.strip()}
    return ids or None


def generation_allowlist_path() -> Path:
    """Path to the combined RunningHub generation-subset allowlist."""
    return DATASETS_DIR / GENERATION_ALLOWLIST_FILE


def load_generation_segment_ids(
    video_ids_file: Optional[str] = None,
) -> Optional[Set[str]]:
    """Load the segments we ran closed-source video generation for.

    Reads the single combined ``runninghub_generation_video_ids.txt`` (or an
    explicit ``video_ids_file``) — one ``{video_id}_seg{N}`` key per line,
    spanning all datasets. Used to restrict downstream steps (prompt
    compilation, evaluation, Box sync) to the generated subset.

    Returns the key set, or ``None`` when the file is absent/empty
    (signalling "no subset configured" → do not filter).
    """
    path = Path(video_ids_file) if video_ids_file else generation_allowlist_path()
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        ids = {line.strip() for line in f if line.strip()}
    return ids or None


def load_all_allowed_segment_ids(
    dataset_names: Optional[Iterable[str]] = None,
) -> Optional[Set[str]]:
    """Return the union of allowed segment keys across datasets.

    Segment keys (``{video_id}_seg{N}``) are globally unique because the
    ``video_id`` already encodes the dataset, so a single union set can gate a
    cache tree without knowing which dataset each entry belongs to — useful for
    the Box sync, which walks arbitrary ``<dataset>/<video_id>`` layouts.

    Parameters
    ----------
    dataset_names : iterable of str, optional
        Which datasets' allowlists to union.  When ``None``, every
        ``*_video_ids.txt`` file in :data:`DATASETS_DIR` is used.

    Returns
    -------
    set of str or None
        The unioned keys, or ``None`` when no allowlist file exists at all
        (signalling "no allowlist configured" → do not filter).
    """
    if dataset_names is None:
        paths = sorted(DATASETS_DIR.glob(f"*{_ALLOWLIST_SUFFIX}"))
    else:
        paths = [allowlist_path(ds) for ds in dataset_names]

    combined: Set[str] = set()
    found_any = False
    for path in paths:
        if not path.exists():
            continue
        found_any = True
        with open(path, "r", encoding="utf-8") as f:
            combined.update(line.strip() for line in f if line.strip())

    if not found_any:
        return None
    return combined
