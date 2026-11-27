"""
Dynamic Time Warping alignment + scoring for temporal-sequence comparison.

The textual-anticipation scorer compares a predicted rollout (a sequence of
per-frame interaction/scene-graph sets) against a ground-truth rollout.  Under
the **direct** setting frames align by index (frame *i* ↔ frame *i*).  Under the
**dtw** setting we instead find the optimal monotonic alignment between the two
sequences, so a prediction generated at a different *speed* than the ground
truth (e.g. 3 predicted frames spanning 30 GT frames) can still be matched
one-to-many.

The caller supplies a per-frame **similarity matrix** ``S`` (m×n, each in
[0, 1]) whose ``S[i][j]`` is how well predicted frame *i* matches GT frame *j*
(here: the mean similarity of the Hungarian-matched items in the two frames).
DTW minimises the total cost ``sum(1 - S)`` along a monotonic path.

Warping is **unconstrained** by default (predictions are short, GT rollouts are
long, so the alignment is intentionally many-to-one); a Sakoe–Chiba ``band`` is
applied automatically only when ``m·n`` is large enough to matter, purely as a
compute guard.

Pure-numpy; no other project deps.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

# Above this many DP cells, apply a safety band so a pathologically long
# captaincook rollout can't blow up the O(m·n) dynamic program.
_SAFETY_CELL_CAP = 250_000


def dtw_align(cost, band: Optional[int] = None) -> Tuple[List[Tuple[int, int]], float]:
    """Optimal monotonic warp of an m×n cost matrix.

    Steps allowed: diagonal (i-1, j-1), up (i-1, j), left (i, j-1).
    Returns ``(path, total_cost)`` where *path* is the list of aligned
    ``(i, j)`` index pairs from (0, 0) to (m-1, n-1).  ``band`` (if given)
    restricts cell (i, j) to ``|i·n/m - j| <= band``.
    """
    import numpy as np

    cost = np.asarray(cost, dtype=np.float64)
    m, n = cost.shape
    INF = np.inf
    D = np.full((m, n), INF)
    bp = np.zeros((m, n), dtype=np.int8)  # 0=diag, 1=up, 2=left
    ratio = (n / m) if m else 1.0

    for i in range(m):
        if band is not None:
            center = i * ratio
            j0 = max(0, int(center - band))
            j1 = min(n - 1, int(center + band) + 1)
        else:
            j0, j1 = 0, n - 1
        for j in range(j0, j1 + 1):
            if i == 0 and j == 0:
                D[i, j] = cost[i, j]
                continue
            best, b = INF, 0
            if i > 0 and j > 0 and D[i - 1, j - 1] < best:
                best, b = D[i - 1, j - 1], 0
            if i > 0 and D[i - 1, j] < best:
                best, b = D[i - 1, j], 1
            if j > 0 and D[i, j - 1] < best:
                best, b = D[i, j - 1], 2
            D[i, j] = cost[i, j] + best
            bp[i, j] = b

    # Backtrack from (m-1, n-1).
    i, j = m - 1, n - 1
    path = [(i, j)]
    while (i, j) != (0, 0):
        b = bp[i, j]
        if b == 0 and i > 0 and j > 0:
            i, j = i - 1, j - 1
        elif b == 1 and i > 0:
            i, j = i - 1, j
        elif j > 0:
            i, j = i, j - 1
        else:
            i, j = max(i - 1, 0), max(j - 1, 0)
        path.append((i, j))
    path.reverse()
    return path, float(D[m - 1, n - 1])


def dtw_path_scores(S, threshold: float,
                    p_nonempty: Optional[List[bool]] = None,
                    g_nonempty: Optional[List[bool]] = None) -> Optional[Dict[str, float]]:
    """Score a predicted↔GT frame-similarity matrix via DTW.

    Returns ``None`` when either sequence is empty (nothing to align).

    ``p_nonempty`` / ``g_nonempty`` flag which pred/GT frames actually contain
    items.  When given, jointly-empty aligned pairs are **excluded** from the
    similarity/F1 (so an empty↔empty alignment can't pad the score, bug #7),
    and the F1 denominators use the count of non-empty frames on each side.

    Metrics:
      * ``dtw_similarity``  — mean S over informative path pairs ([0, 1]).
      * ``dtw_distance``    — mean cost (1 - S) along the full path.
      * ``aligned_precision/recall/f1`` — a non-empty pred (resp. GT) frame is a
        hit if aligned to a frame with ``S >= threshold``.
      * ``warp_amount``, ``path_len``, ``n_frames_pred``, ``n_frames_gt``.
    """
    import numpy as np

    S = np.asarray(S, dtype=np.float64)
    if S.ndim != 2 or S.size == 0:
        return None
    m, n = S.shape

    band = None
    if m * n > _SAFETY_CELL_CAP:
        band = max(2 * abs(m - n) + 16, 128)

    path, total = dtw_align(1.0 - S, band=band)

    def informative(i, j):
        pe = p_nonempty[i] if p_nonempty is not None else True
        ge = g_nonempty[j] if g_nonempty is not None else True
        return pe or ge

    inf_pairs = [(i, j) for i, j in path if informative(i, j)]
    scoring = inf_pairs or path        # fall back if everything is empty↔empty
    dtw_similarity = sum(float(S[i, j]) for i, j in scoring) / len(scoring)

    # F1 over non-empty frames only.
    hit_pred = {i for i, j in inf_pairs if S[i, j] >= threshold and
                (p_nonempty[i] if p_nonempty is not None else True)}
    hit_gt = {j for i, j in inf_pairs if S[i, j] >= threshold and
              (g_nonempty[j] if g_nonempty is not None else True)}
    denom_p = sum(p_nonempty) if p_nonempty is not None else m
    denom_g = sum(g_nonempty) if g_nonempty is not None else n
    precision = (len(hit_pred) / denom_p) if denom_p else (1.0 if not denom_g else 0.0)
    recall = (len(hit_gt) / denom_g) if denom_g else (1.0 if not denom_p else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    def _norm_pos(x, size):
        return (x / (size - 1)) if size > 1 else 0.0
    warp = sum(abs(_norm_pos(i, m) - _norm_pos(j, n)) for i, j in path) / len(path)

    return {
        "dtw_similarity": dtw_similarity,
        "dtw_distance": total / len(path),
        "aligned_precision": precision,
        "aligned_recall": recall,
        "aligned_f1": f1,
        "warp_amount": warp,
        "path_len": len(path),
        "n_frames_pred": m,
        "n_frames_gt": n,
    }
