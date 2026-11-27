"""
Horizon panels — evaluate any per-aligned-frame series at fixed
anticipation horizons after the PNR (0.5 s, 1 s, 2 s, 4 s, full future).

A model that predicts the immediate consequence correctly but drifts later
shows high short-horizon means and a decaying profile; the AUC condenses
the profile into one number (time-weighted mean over the future window).

Horizons are measured in seconds after the PNR on the generated clock in
both comparison modes; pre-PNR samples (possible in full_video mode) are
excluded from the panel but untouched in the whole-video metric means.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from evaluation.scoring.alignment import AlignmentSpec

DEFAULT_HORIZONS_S: Tuple[Optional[float], ...] = (0.5, 1.0, 2.0, 4.0, None)


def pair_times_s(spec: AlignmentSpec) -> np.ndarray:
    """Seconds after the PNR for each aligned pair (generated clock)."""
    if not spec.pairs:
        return np.zeros(0)
    return np.asarray([spec.gen_time_s(g) for _, g in spec.pairs])


def horizon_key(h: Optional[float]) -> str:
    return "full" if h is None else f"{h:g}s"


def horizon_panel(
    series: Sequence[float],
    times_s: Sequence[float],
    horizons_s: Sequence[Optional[float]] = DEFAULT_HORIZONS_S,
) -> Dict[str, Any]:
    """Per-horizon means + AUC of a per-frame score series.

    ``series[i]`` is the metric value at ``times_s[i]`` seconds after the
    PNR. Returns ``{"horizons": {"0.5s": {...}, ...}, "auc": float|None}``.
    The AUC is the time-weighted (trapezoidal) mean of the series over the
    post-PNR window — equal weighting per second, not per frame, so fps
    differences between runs don't skew it.
    """
    s = np.asarray(series, dtype=np.float64)
    t = np.asarray(times_s, dtype=np.float64)
    if s.size == 0 or s.size != t.size:
        return {"horizons": {}, "auc": None}
    order = np.argsort(t)
    s, t = s[order], t[order]
    future = t >= -1e-9
    s_f, t_f = s[future], t[future]

    out: Dict[str, Any] = {"horizons": {}}
    for h in horizons_s:
        mask = np.ones(s_f.size, dtype=bool) if h is None else (t_f <= h)
        vals = s_f[mask]
        out["horizons"][horizon_key(h)] = {
            "mean": float(np.mean(vals)) if vals.size else None,
            "num_frames": int(vals.size),
        }
    if s_f.size >= 2 and t_f[-1] > t_f[0]:
        _trapezoid = getattr(np, "trapezoid", np.trapz)
        out["auc"] = float(
            _trapezoid(s_f, t_f) / (t_f[-1] - t_f[0])
        )
    elif s_f.size:
        out["auc"] = float(np.mean(s_f))
    else:
        out["auc"] = None
    return out
