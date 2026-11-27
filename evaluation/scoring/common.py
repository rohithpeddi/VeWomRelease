"""
Common helpers shared by all scoring axes.

Label normalisation, bbox geometry, token similarity and small numeric
utilities. Everything here is pure numpy / stdlib — no torch.
"""

from __future__ import annotations

import functools
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Numeric utilities
# ---------------------------------------------------------------------------


def clamp01(x: float) -> float:
    """Clamp a value to [0, 1]."""
    return float(min(1.0, max(0.0, x)))


def safe_mean(values: Sequence[float]) -> Optional[float]:
    """Mean of the non-None entries, or None when nothing remains."""
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return None
    return float(np.mean(vals))


def ratio_score(a: float, b: float) -> float:
    """min/max ratio in [0, 1]; 1.0 when both are ~zero."""
    hi = max(abs(a), abs(b))
    if hi < 1e-9:
        return 1.0
    return clamp01(min(abs(a), abs(b)) / hi)


def cosine_to_unit(cos_sim: float) -> float:
    """Map a cosine similarity in [-1, 1] to a score in [0, 1]."""
    return clamp01((float(cos_sim) + 1.0) / 2.0)


def pearson(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    """Pearson correlation of two equal-length 1-D series (None if degenerate)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = min(a.size, b.size)
    if n < 3:
        return None
    a, b = a[:n], b[:n]
    if np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return None
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

# Tool caches key objects inconsistently: "cup", "cup_0" (label_detIdx),
# "cup#2" (duplicate counter) or "cup_3" (label_trackId). norm_label maps
# all of them onto the bare label so objects can be matched across videos.
_IDX_SUFFIX = re.compile(r"(#\d+|_\d+)$")


def norm_label(label: str) -> str:
    """Normalise an object key to its bare lowercase label (memoised: a pure function of the
    label, called millions of times per clip by participant matching)."""
    try:
        return _norm_label_cached(label)
    except TypeError:                       # unhashable label
        return _norm_label(label)


def _norm_label(label: str) -> str:
    lbl = str(label).strip().lower()
    prev = None
    while prev != lbl:
        prev = lbl
        lbl = _IDX_SUFFIX.sub("", lbl)
    return lbl.strip()


_norm_label_cached = functools.lru_cache(maxsize=1 << 16, typed=True)(_norm_label)


# Detector labels drift between videos of the same scene ("man", "people", "beach volleyball
# player"). Semantic set comparisons match on a canonical class instead (agentic §5.6.1).
_PERSON_WORDS = frozenset({
    "man", "men", "woman", "women", "person", "people", "human", "boy", "girl", "child", "children", "kid",
    "kids", "guy", "lady", "adult", "baby", "toddler", "teen", "teenager", "athlete", "player", "players",
    "skater", "skateboarder", "rider", "biker", "cyclist", "runner", "swimmer", "dancer", "gymnast", "worker",
    "chef", "cook", "pedestrian", "individual", "someone", "spectator", "crowd", "male", "female",
})
_LABEL_ALIASES = {
    "cell phone": "phone", "cellphone": "phone", "mobile phone": "phone", "smartphone": "phone",
    "couch": "sofa", "tv": "television", "bike": "bicycle", "motorbike": "motorcycle",
}


def canonical_label(label: str) -> str:
    """Bare label -> canonical class: every person-like label becomes ``person``, common
    synonyms collapse, underscores become spaces. Used by the tempo-free semantic metrics.
    Memoised like :func:`norm_label`."""
    try:
        return _canonical_label_cached(label)
    except TypeError:                       # unhashable label
        return _canonical_label(label)


def _canonical_label(label: str) -> str:
    lbl = norm_label(label).replace("_", " ").replace("-", " ").strip()
    if not lbl:
        return lbl
    tokens = lbl.split()
    if any(t in _PERSON_WORDS for t in tokens):
        return "person"
    return _LABEL_ALIASES.get(lbl, lbl)


_canonical_label_cached = functools.lru_cache(maxsize=1 << 16, typed=True)(_canonical_label)


def is_degenerate_pair_key(key: str) -> bool:
    """True for 'A__B' keys whose two sides collapse to the same bare
    label (cup_0__cup_1 → cup__cup). Instance-id stripping turns such
    pairs into self-pairs with no cross-video correspondence — they must
    be skipped by relational/contact metrics, not scored."""
    parts = str(key).split("__")
    return len(parts) == 2 and norm_label(parts[0]) == norm_label(parts[1])


def norm_pair_key(key: str) -> Tuple[str, str]:
    """Normalise a relation pair key 'A__B' to sorted bare labels."""
    parts = key.split("__")
    if len(parts) != 2:
        return (norm_label(key), "")
    a, b = norm_label(parts[0]), norm_label(parts[1])
    return (a, b) if a <= b else (b, a)


# Directional RCC-8 codes must be inverted when a pair key is reordered:
# cup TPP table  ==  table TPPi cup.
RCC8_INVERSE = {
    "TPP": "TPPi", "TPPi": "TPP", "NTPP": "NTPPi", "NTPPi": "NTPP",
    "DC": "DC", "EC": "EC", "PO": "PO", "EQ": "EQ",
}


def norm_pair_rel(key: str, rel: str) -> Tuple[str, str]:
    """Normalise an 'A__B' key to sorted bare labels, inverting a
    directional RCC-8 relation when the sort flips the pair order."""
    parts = key.split("__")
    if len(parts) != 2:
        return norm_label(key), rel
    a, b = norm_label(parts[0]), norm_label(parts[1])
    if a <= b:
        return f"{a}__{b}", rel
    return f"{b}__{a}", RCC8_INVERSE.get(rel, rel)


def rekey_by_label(obj_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Re-key an object-keyed dict by bare label (first entry per label wins)."""
    out: Dict[str, Any] = {}
    for key, value in obj_dict.items():
        lbl = norm_label(value.get("label", key) if isinstance(value, dict) else key)
        out.setdefault(lbl, value)
    return out


# ---------------------------------------------------------------------------
# Boxes
# ---------------------------------------------------------------------------


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def bbox_center(b: Sequence[float]) -> Tuple[float, float]:
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def bbox_area(b: Sequence[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def bbox_diag(b: Sequence[float]) -> float:
    return float(np.hypot(b[2] - b[0], b[3] - b[1]))


def greedy_match(
    score_matrix: np.ndarray, min_score: float = 0.0
) -> List[Tuple[int, int]]:
    """Greedy one-to-one assignment maximising per-pair score.

    Returns (row, col) pairs with score > min_score.
    """
    if score_matrix.size == 0:
        return []
    mat = score_matrix.copy().astype(np.float64)
    matches: List[Tuple[int, int]] = []
    while True:
        idx = int(np.argmax(mat))
        r, c = divmod(idx, mat.shape[1])
        if mat[r, c] <= min_score:
            break
        matches.append((r, c))
        mat[r, :] = -np.inf
        mat[:, c] = -np.inf
    return matches


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset(
    "a an the and or of to in on at for with from by is are was were be been "
    "being it its this that these those as into onto then there here he she "
    "they them his her their we you i".split()
)


def content_tokens(text: str) -> List[str]:
    """Lowercased alphanumeric content tokens with stopwords removed."""
    toks = re.findall(r"[a-z0-9]+", str(text).lower())
    return [t for t in toks if t not in _STOPWORDS and len(t) > 1]


def token_f1(text_a: str, text_b: str) -> Optional[float]:
    """Bag-of-content-words F1 between two texts (None if either is empty)."""
    ta, tb = content_tokens(text_a), content_tokens(text_b)
    if not ta or not tb:
        return None
    set_a, set_b = set(ta), set(tb)
    overlap = len(set_a & set_b)
    if overlap == 0:
        return 0.0
    p = overlap / len(set_b)
    r = overlap / len(set_a)
    return float(2 * p * r / (p + r))


def token_recall(reference: str, candidate: str) -> Optional[float]:
    """Fraction of reference content words present in candidate."""
    ref, cand = content_tokens(reference), content_tokens(candidate)
    if not ref:
        return None
    return float(len(set(ref) & set(cand)) / len(set(ref)))
