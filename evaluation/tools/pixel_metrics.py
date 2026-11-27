"""
Pixel-level paired metrics between an original segment and a generated
video (pipeline step 20, phase 5).

Unlike every other tool this one needs BOTH videos of a pair: it decodes
temporally aligned frames (via the alignment sidecar / AlignmentSpec) and
computes reference-based perceptual metrics that the cache-only scoring
layer cannot:

- ``lpips`` / ``ssim`` per aligned frame (LPIPS is torch + the ``lpips``
  package, import-guarded; SSIM uses scikit-image with a numpy fallback).
- ``tlp`` — temporal LPIPS: |perceptual frame-to-frame change of the
  generated future − that of the true future|.
- boundary panel — last context frame C₋₁ vs the true first future frame
  Y₀ and the generated one Ŷ₀ (LPIPS + mean-pixel-change proxy).

Everything is written into a normal step cache ``pixel_metrics.json`` in
the generated video's cache dir; ``axis_j_pixel`` consumes it.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from evaluation.scoring.alignment import MODE_FULL_VIDEO, AlignmentSpec

logger = logging.getLogger(__name__)

_LPIPS_SIDE = 256  # frames are resized so the short side is this for LPIPS


def probe_video(path: Path) -> Tuple[int, float]:
    """(num_frames, fps) of a video file."""
    cap = cv2.VideoCapture(str(path))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    finally:
        cap.release()
    return n, fps


def read_frames(path: Path, indices: List[int]) -> Dict[int, np.ndarray]:
    """Decode the requested frame indices (RGB uint8) in one sequential pass."""
    wanted = sorted(set(i for i in indices if i >= 0))
    if not wanted:
        return {}
    out: Dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(path))
    try:
        pos = 0
        for target in wanted:
            if target != pos:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                pos = target
            ret, bgr = cap.read()
            pos += 1
            if not ret:
                break
            out[target] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
    return out


def _resize_pair(
    a: np.ndarray, b: np.ndarray,
    target_hw: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resize both frames to a common LPIPS-friendly resolution.

    The target aspect comes from ``b`` unless ``target_hw`` pins it
    explicitly — pass the same ``target_hw`` to related calls whose
    outputs are compared against each other, so every comparison is
    computed under the same warp.
    """
    h, w = target_hw if target_hw is not None else b.shape[:2]
    scale = _LPIPS_SIDE / max(1, min(h, w))
    tw, th = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
    return (
        cv2.resize(a, (tw, th), interpolation=cv2.INTER_AREA),
        cv2.resize(b, (tw, th), interpolation=cv2.INTER_AREA),
    )


def ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM between two RGB frames (scikit-image, numpy global fallback)."""
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float64)
    try:
        from skimage.metrics import structural_similarity  # noqa: PLC0415
        return float(structural_similarity(ga, gb, data_range=255.0))
    except ImportError:
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        mu_a, mu_b = ga.mean(), gb.mean()
        va, vb = ga.var(), gb.var()
        cov = ((ga - mu_a) * (gb - mu_b)).mean()
        return float(
            ((2 * mu_a * mu_b + c1) * (2 * cov + c2))
            / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
        )


def mean_pixel_change(a: np.ndarray, b: np.ndarray) -> float:
    """Cheap motion/change proxy: mean absolute pixel difference in [0, 1]."""
    return float(
        np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))) / 255.0
    )


class LpipsModel:
    """Lazy LPIPS wrapper (AlexNet). ``None`` scores when unavailable."""

    def __init__(self, device: str = "cuda"):
        self._model = None
        self._torch = None
        self.device = device
        self.available = False
        try:
            import torch  # noqa: PLC0415
            import lpips  # noqa: PLC0415
            self._torch = torch
            if device.startswith("cuda") and not torch.cuda.is_available():
                self.device = "cpu"
            self._model = lpips.LPIPS(net="alex", verbose=False).to(self.device)
            self._model.eval()
            self.available = True
        except ImportError as e:
            logger.warning(
                "lpips/torch unavailable (%s) — LPIPS metrics will be null.",
                e,
            )

    def distance(self, a: np.ndarray, b: np.ndarray) -> Optional[float]:
        if not self.available:
            return None
        torch = self._torch
        with torch.no_grad():
            ta = self._to_tensor(a)
            tb = self._to_tensor(b)
            return float(self._model(ta, tb).item())

    def _to_tensor(self, img: np.ndarray):
        torch = self._torch
        t = torch.from_numpy(img).float().permute(2, 0, 1) / 127.5 - 1.0
        return t.unsqueeze(0).to(self.device)


def sample_pairs(
    spec: AlignmentSpec, max_pairs: int
) -> List[Tuple[int, int]]:
    """Evenly subsample the aligned pairs to bound decode/LPIPS cost."""
    pairs = spec.pairs
    if len(pairs) <= max_pairs:
        return list(pairs)
    idx = np.round(np.linspace(0, len(pairs) - 1, max_pairs)).astype(int)
    return [pairs[i] for i in idx]


def compute_pixel_metrics_pair(
    orig_path: Path,
    gen_path: Path,
    spec: AlignmentSpec,
    lpips_model: Optional[LpipsModel] = None,
    max_pairs: int = 64,
) -> Dict[str, Any]:
    """All pixel metrics for one (original, generated) pair."""
    pairs = sample_pairs(spec, max_pairs)
    if not pairs:
        return {}

    o_indices = [o for o, _ in pairs]
    g_indices = [g for _, g in pairs]
    # Boundary frames: C₋₁ (last context frame), Y₀ (true first future
    # frame), Ŷ₀ (generated first future frame).
    pnr_g = spec.pnr_gen_frame
    boundary_ready = spec.pnr_known and pnr_g >= 1
    if boundary_ready:
        g_indices += [pnr_g - 1, pnr_g]
        o_indices += [spec.pnr_frame]

    o_frames = read_frames(orig_path, o_indices)
    g_frames = read_frames(gen_path, g_indices)

    frames_out: List[Dict[str, Any]] = []
    lp_model = lpips_model or LpipsModel()
    shape_warned = False
    for o, g in pairs:
        fo, fg = o_frames.get(o), g_frames.get(g)
        if fo is None or fg is None:
            continue
        if not shape_warned and fo.shape[:2] != fg.shape[:2]:
            logger.warning(
                "Shape mismatch %s vs %s (%sx%s orig, %sx%s gen) — "
                "SSIM/LPIPS will be computed under an anisotropic warp. "
                "Conform the generated video before trusting these values.",
                orig_path.name, gen_path.name,
                fo.shape[1], fo.shape[0], fg.shape[1], fg.shape[0],
            )
            shape_warned = True
        ro, rg = _resize_pair(fo, fg)
        entry = {
            "orig_frame": int(o),
            "gen_frame": int(g),
            "t_s": round(spec.gen_time_s(g), 4),
            "ssim": round(ssim_gray(ro, rg), 5),
        }
        d = lp_model.distance(ro, rg)
        if d is not None:
            entry["lpips"] = round(d, 5)
        frames_out.append(entry)

    if not frames_out:
        return {}

    def _seg_mean(key: str, future: bool) -> Optional[float]:
        vals = [
            f[key] for f in frames_out
            if key in f and ((f["t_s"] >= 0) == future)
        ]
        return float(np.mean(vals)) if vals else None

    data: Dict[str, Any] = {
        "num_pairs": len(frames_out),
        "comparison_mode": spec.mode,
        "frames": frames_out,
        "lpips_future_mean": _seg_mean("lpips", future=True),
        "ssim_future_mean": _seg_mean("ssim", future=True),
    }
    if spec.mode == MODE_FULL_VIDEO:
        # Expose how much of the whole-video agreement is just the copied
        # / reconstructed input.
        data["lpips_context_mean"] = _seg_mean("lpips", future=False)
        data["ssim_context_mean"] = _seg_mean("ssim", future=False)

    # -- Temporal LPIPS (perceptual frame-to-frame change) -------------------
    tlp_orig: List[float] = []
    tlp_gen: List[float] = []
    prev = None
    for o, g in pairs:
        if spec.gen_time_s(g) < 0:
            continue
        fo, fg = o_frames.get(o), g_frames.get(g)
        if fo is None or fg is None:
            continue
        if prev is not None:
            po, pg = prev
            ro, rp = _resize_pair(fo, po)
            do = lp_model.distance(ro, rp)
            rg2, rpg = _resize_pair(fg, pg)
            dg = lp_model.distance(rg2, rpg)
            if do is not None and dg is not None:
                tlp_orig.append(do)
                tlp_gen.append(dg)
        prev = (fo, fg)
    if tlp_orig:
        data["tlp"] = {
            "orig_mean_step_lpips": round(float(np.mean(tlp_orig)), 5),
            "gen_mean_step_lpips": round(float(np.mean(tlp_gen)), 5),
            "abs_diff": round(
                float(abs(np.mean(tlp_gen) - np.mean(tlp_orig))), 5
            ),
            "num_steps": len(tlp_orig),
        }

    # -- Boundary panel -------------------------------------------------------
    if boundary_ready:
        c_minus1 = g_frames.get(pnr_g - 1)
        y0 = o_frames.get(spec.pnr_frame)
        y0_hat = g_frames.get(pnr_g)
        if c_minus1 is not None and y0 is not None and y0_hat is not None:
            # Both boundary comparisons must be computed under the SAME
            # warp (anchored to the ground-truth frame), otherwise
            # change_error/lpips_error subtracts numbers measured in two
            # different geometries when orig and gen shapes differ.
            t_hw = y0.shape[:2]
            ca, ya = _resize_pair(c_minus1, y0, target_hw=t_hw)
            cb, yb = _resize_pair(c_minus1, y0_hat, target_hw=t_hw)
            boundary: Dict[str, Any] = {
                "change_c_to_gt": round(mean_pixel_change(ca, ya), 5),
                "change_c_to_gen": round(mean_pixel_change(cb, yb), 5),
            }
            d_gt = lp_model.distance(ca, ya)
            d_gen = lp_model.distance(cb, yb)
            if d_gt is not None and d_gen is not None:
                boundary["lpips_c_to_gt"] = round(d_gt, 5)
                boundary["lpips_c_to_gen"] = round(d_gen, 5)
                boundary["lpips_error"] = round(abs(d_gen - d_gt), 5)
            boundary["change_error"] = round(
                abs(boundary["change_c_to_gen"] - boundary["change_c_to_gt"]),
                5,
            )
            data["boundary"] = boundary

    data["lpips_available"] = lp_model.available
    return data
