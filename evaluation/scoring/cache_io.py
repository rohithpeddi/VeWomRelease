"""
Cache I/O — locate, match and load per-video tool caches.

Handles both cache layouts:

- Open-source (suffix scheme):
  ``{cache_dir}/{dataset}/{stem}_{hash}_original/`` vs
  ``{cache_dir}/{dataset}/{stem}_{hash}_gen_{iter}/``
- Closed-source (partitioned scheme):
  ``{cache_dir}/{dataset}/{stem}_{hash}_original/`` (originals) vs
  ``{cache_dir}/{model}/{setting}/{dataset}/{stem}_{hash}/`` (generated,
  no suffix — the setting is encoded in the directory path).

Both wrapper formats are supported: most tools write
``{"data": {...}}`` wrappers; ``boxer_3d_obbs.json`` and
``vlm_discovery.json`` are written raw (no ``data`` key).
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Tools written raw (top-level payload, no {"data": ...} wrapper).
_RAW_TOOLS = {"boxer_3d_obbs", "vlm_discovery"}

# Presence of any of these marks a directory as a per-video cache dir.
_MARKER_FILES = (
    "object_detector.json",
    "vlm_discovery.json",
    "clip_extractor.json",
    "vbench.json",
)

_SUFFIX_RE = re.compile(r"(_original|_gen_\d+)$")
_HASH_RE = re.compile(r"_[0-9a-f]{8}$")
_EXT_RE = re.compile(r"__ext\d+p?\d*s$")
_SEG_BASE_RE = re.compile(r"^(.+?_seg\d+)")


# ---------------------------------------------------------------------------
# Video-id handling
# ---------------------------------------------------------------------------


def stem_of(video_id: str) -> str:
    """Strip the run suffix and the 8-hex path hash from a cache video id.

    ``ood_oops_3670_seg0_5p050_7p294_a1b2c3d4_original`` →
    ``ood_oops_3670_seg0_5p050_7p294`` (== segment directory name).
    """
    vid = _SUFFIX_RE.sub("", video_id)
    return _HASH_RE.sub("", vid)


def seg_base_of(video_id: str) -> str:
    """The ``{video_id}_seg{N}`` base of a cache id, dropping any
    time-window and closed-extend suffixes.

    Closed-model clips are named after the CONTEXT window while segment
    files carry the full-segment window (``..._seg0_0p040_2p433__ext7s``
    vs ``..._seg0_0p040_3p445``) — the seg base is the stable join key.
    """
    stem = _EXT_RE.sub("", stem_of(video_id))
    m = _SEG_BASE_RE.match(stem)
    return m.group(1) if m else stem


def discover_videos(cache_root: Path) -> List[str]:
    """List per-video cache directory names under a cache root."""
    if not cache_root.exists():
        return []
    out = []
    for d in sorted(cache_root.iterdir()):
        if d.is_dir() and any((d / m).exists() for m in _MARKER_FILES):
            out.append(d.name)
    return out


def match_pairs(
    original_ids: List[str], generated_ids: List[str]
) -> List[Tuple[str, str]]:
    """Match original/generated cache dirs by segment stem.

    Exact-stem matches first; ids left unmatched on both sides are then
    joined on the ``{video_id}_seg{N}`` base (``seg_base_of``) — needed
    for the closed-model scheme, whose clip names carry the context
    window's timestamps rather than the full segment's.
    """
    orig_by_stem = {stem_of(v): v for v in original_ids}
    gen_by_stem = {stem_of(v): v for v in generated_ids}
    pairs = []
    for stem in sorted(set(orig_by_stem) & set(gen_by_stem)):
        pairs.append((orig_by_stem[stem], gen_by_stem[stem]))

    orig_rest = {
        s: v for s, v in orig_by_stem.items() if s not in gen_by_stem
    }
    gen_rest = {
        s: v for s, v in gen_by_stem.items() if s not in orig_by_stem
    }
    if orig_rest and gen_rest:
        orig_by_base: Dict[str, str] = {}
        for s in sorted(orig_rest):
            orig_by_base.setdefault(seg_base_of(s), orig_rest[s])
        gen_by_base: Dict[str, str] = {}
        for s in sorted(gen_rest):
            gen_by_base.setdefault(seg_base_of(s), gen_rest[s])
        for base in sorted(set(orig_by_base) & set(gen_by_base)):
            pairs.append((orig_by_base[base], gen_by_base[base]))
        pairs.sort(key=lambda p: stem_of(p[0]))
    return pairs


# ---------------------------------------------------------------------------
# Tool cache loading
# ---------------------------------------------------------------------------


def index_by_stem(cache_root: Path) -> Dict[str, Path]:
    """``stem_of(dirname) -> directory`` for every per-video cache under ``cache_root``.

    The same segment is cached under DIFFERENT directory names in different roots: the run that
    wrote ``VideoWorldOODCache`` and the one that wrote ``VideoWorldOODContextCache`` each stamped
    their own 8-hex path hash, and only the first appends ``_original``.  ``stem_of`` strips
    exactly those two things, so it is the join key between roots — and the measured overlap on
    this project is total (1434/1434 oops, 144/144 captaincook, nothing root-only).

    A stem that appears twice in one root keeps the FIRST directory in sorted order and logs it;
    silently picking one of two caches for the same segment is how a run becomes unreproducible.
    """
    out: Dict[str, Path] = {}
    for name in discover_videos(Path(cache_root)):
        stem = stem_of(name)
        if not stem:
            continue
        if stem in out:
            logger.warning("cache root %s has two directories for stem %s (%s, %s): keeping the "
                           "first", cache_root, stem, out[stem].name, name)
            continue
        out[stem] = Path(cache_root) / name
    return out


def load_tool_data(video_dir: Path, tool: str) -> Dict[str, Any]:
    """Load one tool's cache payload for a video ({} when absent/corrupt)."""
    path = video_dir / f"{tool}.json"
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("Corrupt cache %s: %s", path, e)
        return {}
    if not isinstance(payload, dict):
        return {}
    if tool in _RAW_TOOLS:
        return payload
    data = payload.get("data", {}) or {}
    return data if isinstance(data, dict) else {}


def load_tool_metadata(video_dir: Path, tool: str) -> Dict[str, Any]:
    """Load one tool's wrapper ``metadata`` block ({} when absent).

    Carries ``frame_interval``/``frame_skip`` and (for caches written after
    the geometry upgrade) ``width``/``height``/``fps``/``video_relpath``.
    """
    path = video_dir / f"{tool}.json"
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("Corrupt cache %s: %s", path, e)
        return {}
    if not isinstance(payload, dict):
        return {}
    meta = payload.get("metadata", {}) or {}
    return meta if isinstance(meta, dict) else {}


def load_alignment_meta(video_dir: Path) -> Dict[str, Any]:
    """Load the cache-side ``alignment.json`` for a generated video.

    Written at extraction time (mirrored from the generation sidecar) or
    injected by ``scripts/backfill_alignment_metadata.py``. Returns {}
    when absent.
    """
    path = Path(video_dir) / "alignment.json"
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("Corrupt alignment metadata %s: %s", path, e)
        return {}
    return payload if isinstance(payload, dict) else {}


def load_clip_features(video_dir: Path) -> Optional[np.ndarray]:
    """Load the (T, D) L2-normalised CLIP feature matrix, if cached."""
    return _load_feature_matrix(video_dir, "clip_features", "clip_extractor")


def load_vjepa2_features(video_dir: Path) -> Optional[np.ndarray]:
    """Load the (num_windows, D) V-JEPA 2 window-embedding matrix, if cached."""
    return _load_feature_matrix(video_dir, "vjepa2_features", "vjepa2_extractor")


def _load_feature_matrix(
    video_dir: Path, subdir: str, tool: str
) -> Optional[np.ndarray]:
    npy = video_dir / subdir / "features.npy"
    if not npy.exists():
        # Fall back to the path recorded in the JSON summary.
        data = load_tool_data(video_dir, tool)
        rec = data.get("features_path")
        if rec:
            npy = Path(rec)
    if not npy.exists():
        return None
    try:
        feats = np.load(str(npy))
    except (OSError, ValueError) as e:
        logger.warning("Failed to load %s features %s: %s", tool, npy, e)
        return None
    if feats.ndim != 2 or feats.size == 0:
        return None
    return feats.astype(np.float32)


# ---------------------------------------------------------------------------
# Segment metadata (PNR frame, fps) and anticipation prompts
# ---------------------------------------------------------------------------


def load_segment_metadata(
    segments_root: Optional[Path], stem: str
) -> Dict[str, Any]:
    """Load ``metadata.json`` for a segment (written by extract_pnr_frames).

    Contains ``pnr_frame_relative`` (PNR index within the segment frames)
    and ``fps`` — the two fields required for post-PNR temporal alignment.
    Returns {} when unavailable.
    """
    if segments_root is None:
        return {}
    seg_dir = Path(segments_root) / stem
    candidates = [seg_dir / "metadata.json"]
    if not seg_dir.exists():
        # Tolerate a frames-subdir level or prefix match.
        candidates += sorted(Path(segments_root).glob(f"{stem}*/metadata.json"))
    for cand in candidates:
        if cand.exists():
            try:
                with open(cand, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                logger.warning("Corrupt segment metadata %s: %s", cand, e)
    return {}


def load_anticipation_prompts(
    anticipation_dir: Optional[Path], stem: str
) -> List[Dict[str, str]]:
    """Load per-chunk anticipated prompts for a segment.

    Reads ``{anticipation_dir}/{stem}_anticipation.json`` →
    ``anticipation_prompts: [{positive_prompt, negative_prompt?}, ...]``.
    """
    if anticipation_dir is None:
        return []
    path = Path(anticipation_dir) / f"{stem}_anticipation.json"
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("Corrupt anticipation JSON %s: %s", path, e)
        return []
    prompts = payload.get("anticipation_prompts", [])
    return [p for p in prompts if isinstance(p, dict) and p.get("positive_prompt")]
