"""
Axis J — Pixel/perceptual fidelity + boundary continuity (paired).

Consumes the ``pixel_metrics.json`` cache written by pipeline step 20
(phase 5). All metrics return None when the cache is absent — step 20 is
optional and axis J degrades exactly like any other missing tool cache.

Metrics
-------
- ``lpips_future``    : 1 − mean LPIPS over aligned future frames.
- ``ssim_future``     : mean SSIM over aligned future frames.
- ``tlp_ratio``       : agreement of perceptual frame-to-frame change
  (generated future vs true future) — a temporal-texture proxy.
- ``boundary_lpips``  : |LPIPS(C₋₁, Ŷ₀) − LPIPS(C₋₁, Y₀)| mapped to [0, 1]
  — does the generated future start with the same perceptual step as the
  real one, rather than a seam?
- ``boundary_change`` : same with a mean-pixel-change proxy (available
  even without the lpips package).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from evaluation.scoring.common import clamp01, ratio_score, safe_mean
from evaluation.scoring.context import VideoPairContext


def _score_from_lpips(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    return clamp01(1.0 - float(value))


def compute(ctx: VideoPairContext) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    data = ctx.gen("pixel_metrics")
    if not data:
        for name in ("lpips_future", "ssim_future", "tlp_ratio",
                     "boundary_lpips", "boundary_change"):
            metrics[name] = {"score": None, "reason": "pixel_metrics cache missing"}
        return metrics

    lpips_future = data.get("lpips_future_mean")
    metrics["lpips_future"] = {
        "score": _score_from_lpips(lpips_future),
        "mean_lpips": lpips_future,
        "num_pairs": data.get("num_pairs"),
    }
    if data.get("lpips_context_mean") is not None:
        # full_video mode: expose the context/future split so closed-model
        # scores can't hide behind the copied input.
        metrics["lpips_future"]["context_mean_lpips"] = data["lpips_context_mean"]

    ssim_future = data.get("ssim_future_mean")
    metrics["ssim_future"] = {
        "score": clamp01(float(ssim_future)) if ssim_future is not None else None,
        "mean_ssim": ssim_future,
    }
    if data.get("ssim_context_mean") is not None:
        metrics["ssim_future"]["context_mean_ssim"] = data["ssim_context_mean"]

    tlp = data.get("tlp") or {}
    if tlp.get("orig_mean_step_lpips") is not None:
        metrics["tlp_ratio"] = {
            "score": ratio_score(
                float(tlp["orig_mean_step_lpips"]),
                float(tlp["gen_mean_step_lpips"]),
            ),
            **tlp,
        }
    else:
        metrics["tlp_ratio"] = {"score": None}

    boundary = data.get("boundary") or {}
    tau_b = float(ctx.param("boundary_lpips_tau", 0.2))
    if boundary.get("lpips_error") is not None:
        metrics["boundary_lpips"] = {
            "score": float(np.exp(-float(boundary["lpips_error"]) / tau_b)),
            **{k: v for k, v in boundary.items() if k.startswith("lpips")},
        }
    else:
        metrics["boundary_lpips"] = {"score": None}
    if boundary.get("change_error") is not None:
        tau_c = float(ctx.param("boundary_change_tau", 0.05))
        metrics["boundary_change"] = {
            "score": float(np.exp(-float(boundary["change_error"]) / tau_c)),
            **{k: v for k, v in boundary.items() if k.startswith("change")},
        }
    else:
        metrics["boundary_change"] = {"score": None}

    return metrics
