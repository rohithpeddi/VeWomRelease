"""
Dataset-level distribution metrics between true and generated futures.

Where per-pair scoring (run_scoring) asks "does THIS generation match THIS
future?", this compares the two SETS: are generated futures distributed
like real ones? Computed per (setting, model, dataset) run over all
matched pairs.

Primary metrics (cache-only, CPU, numpy):

- ``frechet_clip``  : Fréchet distance between Gaussians fitted to the
  mean-pooled CLIP embeddings of the true vs generated future windows
  (an FVD analogue in the repo's own CLIP feature space).
- ``density`` / ``coverage`` : k-NN manifold metrics (Naeem et al.) in
  the same space — density ≈ realism, coverage ≈ mode coverage.
- Percentile-bootstrap 95% CI for ``frechet_clip``.

Optional (``--fvd``, torch + torchvision on the GPU host): FVD-style
Fréchet on r3d_18 video features of the decoded future clips.

Usage::

    python -m evaluation.run_distribution_metrics \
        --original-cache  ~/VideoWorldOODCache/oops \
        --generated-cache ~/VideoWorldOODCache/oops \
        --iteration 1 --setting zero_shot \
        --segments-root /path/to/VideoWorldOOD/segments/oops \
        --output outputs/distribution_zero_shot_oops.json
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from evaluation.run_scoring import discover_pairs
from evaluation.scoring import cache_io
from evaluation.scoring.alignment import build_alignment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Embedding extraction
# ---------------------------------------------------------------------------


def _future_embedding(
    video_dir: Path, start_frame: int, interval: int
) -> Optional[np.ndarray]:
    """Mean-pooled CLIP embedding of a video's future window."""
    feats = cache_io.load_clip_features(video_dir)
    if feats is None:
        return None
    row0 = max(0, start_frame // max(1, interval))
    rows = feats[row0:]
    if rows.shape[0] == 0:
        return None
    v = rows.mean(axis=0)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _future_vjepa2_embedding(
    video_dir: Path, start_frame: int
) -> Optional[np.ndarray]:
    """Mean-pooled V-JEPA 2 embedding over windows centered in the future.

    ``start_frame`` is the future boundary in native frames on this
    video's own timeline (PNR for originals, pnr_gen_frame for
    generated). JEDi-style: the resulting set-level Fréchet distance is
    computed in a video-dynamics representation.
    """
    feats = cache_io.load_vjepa2_features(video_dir)
    data = cache_io.load_tool_data(video_dir, "vjepa2_extractor")
    if feats is None or not data:
        return None
    interval = max(1, int(data.get("frame_interval", 1) or 1))
    window_size = max(1, int(data.get("window_size", 16) or 16))
    stride = max(1, int(data.get("window_stride", 8) or 8))
    starts = data.get("window_start_rows") or [
        w * stride for w in range(feats.shape[0])
    ]
    keep = [
        w for w in range(min(feats.shape[0], len(starts)))
        if (int(starts[w]) + window_size / 2.0) * interval >= start_frame
    ]
    if not keep:
        return None
    v = feats[keep].mean(axis=0)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def collect_embeddings(
    original_cache: Path,
    generated_cache: Path,
    pairs: List[Tuple[str, str]],
    segments_root: Optional[Path],
    gen_fps: float,
    comparison_mode: Optional[str],
    embedding_space: str = "clip",
) -> Tuple[np.ndarray, np.ndarray, List[str], Dict[str, Tuple[int, int]]]:
    """Paired (orig, gen) future embeddings for every matched pair.

    ``embedding_space``: ``clip`` (per-frame appearance features, step 14)
    or ``vjepa2`` (windowed video-dynamics features, step 21 — a
    JEDi-style space).

    Also returns ``{stem: (pnr_frame, pnr_gen_frame)}`` — the future
    boundary on each side's own native timeline — so downstream clip
    extraction (FVD) can start at the future instead of frame 0.
    """
    e_orig: List[np.ndarray] = []
    e_gen: List[np.ndarray] = []
    stems: List[str] = []
    future_starts: Dict[str, Tuple[int, int]] = {}
    for orig_id, gen_id in pairs:
        stem = cache_io.stem_of(orig_id)
        orig_dir = original_cache / orig_id
        gen_dir = generated_cache / gen_id
        seg_meta = cache_io.load_segment_metadata(segments_root, stem)
        align_meta = cache_io.load_alignment_meta(gen_dir)
        if not align_meta and comparison_mode:
            align_meta = {
                "comparison_mode": comparison_mode,
                "gen_start": 0,
                "exact": comparison_mode == "full_video",
            }
        spec = build_alignment(seg_meta, 10 ** 6, 10 ** 6, gen_fps,
                               align_meta or None)
        if embedding_space == "vjepa2":
            eo = _future_vjepa2_embedding(orig_dir, spec.pnr_frame)
            eg = _future_vjepa2_embedding(gen_dir, spec.pnr_gen_frame)
        else:
            o_int = max(1, int(
                cache_io.load_tool_data(orig_dir, "clip_extractor")
                .get("frame_interval", 1) or 1
            ))
            g_int = max(1, int(
                cache_io.load_tool_data(gen_dir, "clip_extractor")
                .get("frame_interval", 1) or 1
            ))
            eo = _future_embedding(orig_dir, spec.pnr_frame, o_int)
            eg = _future_embedding(gen_dir, spec.pnr_gen_frame, g_int)
        if eo is None or eg is None:
            continue
        e_orig.append(eo)
        e_gen.append(eg)
        stems.append(stem)
        future_starts[stem] = (int(spec.pnr_frame), int(spec.pnr_gen_frame))
    if not e_orig:
        return np.zeros((0, 0)), np.zeros((0, 0)), [], {}
    return np.stack(e_orig), np.stack(e_gen), stems, future_starts


# ---------------------------------------------------------------------------
# Distribution metrics
# ---------------------------------------------------------------------------


def frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Fréchet distance between Gaussians fitted to two sample sets.

    ``tr(sqrtm(cov_a @ cov_b))`` is computed exactly and scipy-free via
    the similarity transform ``S = sqrt(cov_a) @ cov_b @ sqrt(cov_a)``:
    S is symmetric PSD and SIMILAR to ``cov_a @ cov_b``, so their
    eigenvalues coincide and ``tr_sqrt = sum(sqrt(eigvalsh(S)))``.

    (Symmetrising ``cov_a @ cov_b`` directly — ``(P + P.T)/2`` — is NOT
    valid: the product of two PSD matrices is not symmetric, and the
    symmetrised matrix has different eigenvalues, biasing the distance.)
    """
    mu_a, mu_b = a.mean(axis=0), b.mean(axis=0)
    cov_a = np.atleast_2d(np.cov(a, rowvar=False))
    cov_b = np.atleast_2d(np.cov(b, rowvar=False))
    diff = float(np.sum((mu_a - mu_b) ** 2))
    # sqrt(cov_a) via eigendecomposition (cov_a symmetric PSD).
    va, Ua = np.linalg.eigh(cov_a)
    va = np.clip(va, 0.0, None)
    sqrt_a = (Ua * np.sqrt(va)) @ Ua.T
    S = sqrt_a @ cov_b @ sqrt_a
    S = (S + S.T) / 2.0  # numerical clean-up only; S is symmetric
    eigvals = np.clip(np.linalg.eigvalsh(S), 0.0, None)
    tr_sqrt = float(np.sum(np.sqrt(eigvals)))
    return diff + float(np.trace(cov_a) + np.trace(cov_b)) - 2.0 * tr_sqrt


def density_coverage(
    real: np.ndarray, fake: np.ndarray, k: int = 5
) -> Tuple[float, float]:
    """k-NN density and coverage (Naeem et al., 2020)."""
    n = real.shape[0]
    if n < k + 1 or fake.shape[0] == 0:
        return float("nan"), float("nan")
    d_rr = np.linalg.norm(real[:, None, :] - real[None, :, :], axis=2)
    np.fill_diagonal(d_rr, np.inf)
    radii = np.sort(d_rr, axis=1)[:, k - 1]  # distance to k-th neighbour
    d_rf = np.linalg.norm(real[:, None, :] - fake[None, :, :], axis=2)
    within = d_rf <= radii[:, None]  # (n_real, n_fake)
    density = float(within.sum() / (k * fake.shape[0]))
    coverage = float(within.any(axis=1).mean())
    return density, coverage


def kid_score(
    a: np.ndarray,
    b: np.ndarray,
    subset_size: Optional[int] = None,
    n_subsets: int = 100,
    seed: int = 13,
) -> Dict[str, float]:
    """Kernel Inception Distance — unbiased MMD² with the standard
    polynomial kernel k(x, y) = (x·y/d + 1)³ (Bińkowski et al., 2018).

    Finite-sample-stable alternative to the Fréchet distance: FD fits a
    d x d covariance, which is badly conditioned when the embedding
    dimensionality is large relative to the number of videos (d=768 CLIP
    vs a few hundred pairs); the unbiased MMD estimator has no such
    requirement and E[KID]=0 for identical distributions at any n.
    Reported as mean ± std over ``n_subsets`` random subsets.
    """
    n = min(a.shape[0], b.shape[0])
    m = min(subset_size or 100, n)
    d = a.shape[1]
    rng = np.random.default_rng(seed)

    def poly(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (x @ y.T / d + 1.0) ** 3

    vals = []
    for _ in range(n_subsets):
        ia = rng.choice(a.shape[0], m, replace=False)
        ib = rng.choice(b.shape[0], m, replace=False)
        x, y = a[ia], b[ib]
        k_xx = poly(x, x)
        k_yy = poly(y, y)
        k_xy = poly(x, y)
        np.fill_diagonal(k_xx, 0.0)
        np.fill_diagonal(k_yy, 0.0)
        mmd2 = (
            k_xx.sum() / (m * (m - 1))
            + k_yy.sum() / (m * (m - 1))
            - 2.0 * k_xy.mean()
        )
        vals.append(float(mmd2))
    return {
        "kid_mean": float(np.mean(vals)),
        "kid_std": float(np.std(vals)),
        "kid_subset_size": m,
        "kid_num_subsets": n_subsets,
    }


_SEG_STEM_RE = re.compile(r"^(?P<vid>.+?)_seg\d+")


def _cluster_of(stem: str) -> str:
    """Source-video cluster id (vid_123_seg2 → vid_123)."""
    m = _SEG_STEM_RE.match(stem)
    return m.group("vid") if m else stem


def bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    stems: Optional[List[str]] = None,
    iters: int = 500,
    seed: int = 13,
    statistic=None,
) -> Tuple[float, float]:
    """Percentile-bootstrap 95% CI of a paired set statistic.

    When ``stems`` are given, resampling is by SOURCE-VIDEO cluster —
    segments cut from one video move together, since treating them as
    independent understates the CI width.
    """
    stat = statistic or frechet_distance
    rng = random.Random(seed)
    n = a.shape[0]
    if stems and len(stems) == n:
        by_cluster: Dict[str, List[int]] = {}
        for i, s in enumerate(stems):
            by_cluster.setdefault(_cluster_of(s), []).append(i)
        clusters = list(by_cluster.values())
        k = len(clusters)
        stats = []
        for _ in range(iters):
            idx: List[int] = []
            for _ in range(k):
                idx.extend(clusters[rng.randrange(k)])
            stats.append(stat(a[idx], b[idx]))
    else:
        stats = []
        for _ in range(iters):
            idx = [rng.randrange(n) for _ in range(n)]
            stats.append(stat(a[idx], b[idx]))
    stats.sort()
    return stats[int(0.025 * iters)], stats[int(0.975 * iters)]


# ---------------------------------------------------------------------------
# Optional FVD (torch-guarded)
# ---------------------------------------------------------------------------


def fvd_r3d(
    pairs_paths: List[Tuple[Path, Path, int, int]], device: str = "cuda"
) -> Optional[Dict[str, Any]]:  # pragma: no cover - GPU-only path
    """FVD-style Fréchet on torchvision r3d_18 features of future clips.

    Each entry is ``(orig_path, gen_path, orig_start, gen_start)`` —
    clips are sampled from each side's future boundary onward, not from
    frame 0 (which would fold the shared conditioning context into the
    distribution and shrink the distance toward zero).
    """
    try:
        import torch  # noqa: PLC0415
        import torchvision  # noqa: PLC0415
        from evaluation.tools.pixel_metrics import read_frames, probe_video  # noqa: PLC0415
    except ImportError as e:
        logger.warning("FVD unavailable (%s) — skipping.", e)
        return None
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    model = torchvision.models.video.r3d_18(weights="DEFAULT")
    model.fc = torch.nn.Identity()
    model = model.to(device).eval()

    def _clip_features(path: Path, start: int) -> Optional[np.ndarray]:
        n, _fps = probe_video(path)
        if n <= start:
            return None
        idx = np.round(np.linspace(start, n - 1, 16)).astype(int).tolist()
        frames = read_frames(path, idx)
        if len(frames) < 8:
            return None
        import cv2  # noqa: PLC0415
        arr = np.stack([
            cv2.resize(frames[i], (112, 112)) for i in sorted(frames)
        ]).astype(np.float32) / 255.0
        mean = np.array([0.43216, 0.394666, 0.37645])
        std = np.array([0.22803, 0.22145, 0.216989])
        arr = (arr - mean) / std
        t = torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0).float()
        with torch.no_grad():
            return model(t.to(device)).cpu().numpy()[0]

    feats_o, feats_g = [], []
    for orig_path, gen_path, orig_start, gen_start in pairs_paths:
        fo = _clip_features(orig_path, max(0, int(orig_start)))
        fg = _clip_features(gen_path, max(0, int(gen_start)))
        if fo is not None and fg is not None:
            feats_o.append(fo)
            feats_g.append(fg)
    if len(feats_o) < 2:
        return None
    return {
        "fvd_r3d18": frechet_distance(np.stack(feats_o), np.stack(feats_g)),
        "num_clips": len(feats_o),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Distribution metrics between true and generated futures.",
    )
    parser.add_argument("--original-cache", type=Path, required=True)
    parser.add_argument("--generated-cache", type=Path, required=True)
    parser.add_argument("--setting", type=str, default="")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--segments-root", type=Path, default=None)
    parser.add_argument("--gen-fps", type=float, default=16.0)
    parser.add_argument("--comparison-mode", type=str, default=None,
                        choices=["future_only", "full_video"])
    parser.add_argument("--iteration", type=int, default=None,
                        help="Select the single generated cache to score.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--embedding-space", type=str, default="clip",
                        choices=["clip", "vjepa2"],
                        help="Feature space for the set-level metrics: "
                             "clip (step-14 frame features) or vjepa2 "
                             "(step-21 video-dynamics windows — "
                             "JEDi-style).")
    parser.add_argument("--knn-k", type=int, default=5)
    parser.add_argument("--bootstrap-iters", type=int, default=500)
    parser.add_argument("--fvd", action="store_true",
                        help="Also compute r3d_18 FVD (torch + decoding; "
                             "needs --original-videos-root/--generated-"
                             "videos-root).")
    parser.add_argument("--original-videos-root", type=Path, default=None)
    parser.add_argument("--generated-videos-root", type=Path, default=None)
    args = parser.parse_args(argv)
    # Pre-rename arm names ("cinematic") -> "baseline"; input dirs fall back
    # to their pre-rename spelling (configs/setting_aliases.py).
    from configs.setting_aliases import apply_cli_aliases
    apply_cli_aliases(args)

    try:
        pairs = discover_pairs(
            args.original_cache, args.generated_cache, args.iteration,
        )
    except ValueError as e:
        logger.error("%s", e)
        return 1
    if args.limit:
        pairs = pairs[: args.limit]
    logger.info("Matched %d pairs.", len(pairs))
    if len(pairs) < 3:
        logger.error("Need at least 3 pairs for distribution metrics.")
        return 1

    e_orig, e_gen, stems, future_starts = collect_embeddings(
        args.original_cache, args.generated_cache, pairs,
        args.segments_root, args.gen_fps, args.comparison_mode,
        embedding_space=args.embedding_space,
    )
    if e_orig.shape[0] < 3:
        logger.error("Only %d pairs had %s features — aborting.",
                     e_orig.shape[0], args.embedding_space)
        return 1

    frechet = frechet_distance(e_orig, e_gen)
    ci_lo, ci_hi = bootstrap_ci(
        e_orig, e_gen, stems=stems, iters=args.bootstrap_iters,
    )
    kid = kid_score(e_orig, e_gen)
    density, coverage = density_coverage(e_orig, e_gen, k=args.knn_k)

    payload: Dict[str, Any] = {
        "setting": args.setting,
        "original_cache": str(args.original_cache),
        "generated_cache": str(args.generated_cache),
        "num_pairs": int(e_orig.shape[0]),
        "embedding_space": f"{args.embedding_space}_mean_pooled_future",
        f"frechet_{args.embedding_space}": frechet,
        f"frechet_{args.embedding_space}_ci95": [ci_lo, ci_hi],
        "bootstrap": "source_video_clusters",
        f"kid_{args.embedding_space}": kid["kid_mean"],
        f"kid_{args.embedding_space}_std": kid["kid_std"],
        "kid_subset_size": kid["kid_subset_size"],
        "kid_num_subsets": kid["kid_num_subsets"],
        "density": density,
        "coverage": coverage,
        "knn_k": args.knn_k,
        "stems": stems,
    }

    if args.fvd:
        if not (args.original_videos_root and args.generated_videos_root):
            logger.warning("--fvd needs both videos roots — skipping FVD.")
        else:
            from evaluation.run_tools import _find_original_video  # noqa: PLC0415
            vid_pairs = []
            for stem in stems:
                o = _find_original_video(args.original_videos_root, stem)
                g = _find_original_video(args.generated_videos_root, stem)
                if o and g:
                    o_start, g_start = future_starts.get(stem, (0, 0))
                    vid_pairs.append((o, g, o_start, g_start))
            fvd = fvd_r3d(vid_pairs)
            if fvd:
                payload.update(fvd)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    logger.info("Distribution metrics written to %s", out_path)
    logger.info(
        "frechet_%s=%.4f  ci95=[%.4f, %.4f]  density=%.3f  coverage=%.3f",
        args.embedding_space, frechet, ci_lo, ci_hi, density, coverage,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
