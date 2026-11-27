"""
CoTrackerBackend — Dense point tracking via CoTracker3 (offline mode).

Uses the ``cotracker3_offline`` model variant for full-video temporal
attention-based point tracking.  Tracks either a uniform grid of points
or a set of user-supplied query points across all frames.

When the video exceeds ``window_size`` frames, tracking is performed in
overlapping temporal windows and stitched together to bound GPU memory.

Backing model: facebook/cotracker3 (scaled_offline.pth, ~200 MB).
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from configs import get_model_dir, validate_model_path

logger = logging.getLogger(__name__)


@dataclass
class CoTrackerResult:
    """Structured output from CoTracker3 inference."""

    tracks: np.ndarray = field(default_factory=lambda: np.empty(0))
    """Per-point XY coordinates per frame — shape (T, N, 2)."""

    visibility: np.ndarray = field(default_factory=lambda: np.empty(0))
    """Per-point boolean visibility flags — shape (T, N)."""

    grid_size: int = 0
    """Grid size used for tracking (0 if query points were supplied)."""


class CoTrackerBackend:
    """CoTracker3 offline model for dense point tracking.

    Loads weights from the local checkpoint populated by
    ``bash setup/download_perception_models.sh``.

    Parameters
    ----------
    model_path : str or None
        Path to the ``scaled_offline.pth`` checkpoint.  When *None*
        the path is resolved from the active config
        (``model_dir/cotracker3/scaled_offline.pth``).
    device : str
        Target device.
    window_size : int
        Maximum frames per tracking window.  Videos longer than this
        are processed in overlapping windows and stitched.
    window_overlap : int
        Number of overlapping frames between consecutive windows used
        for trajectory alignment.
    """

    #: Subdirectory name used by ``download_perception_models.sh``.
    LOCAL_DIR = "cotracker3"
    CHECKPOINT = "scaled_offline.pth"

    def __init__(
        self,
        model_path: str | None = None,
        device: str = "cuda",
        window_size: int = 60,
        window_overlap: int = 10,
    ):
        if model_path is None:
            model_path = str(get_model_dir() / self.LOCAL_DIR / self.CHECKPOINT)
        self.model_path = model_path
        self.device = device
        self.window_size = max(window_size, 16)
        self.window_overlap = min(window_overlap, self.window_size // 2)
        self._model = None

    # -- lifecycle --------------------------------------------------------

    def load(self) -> None:
        """Load CoTracker3 offline model onto the target device."""
        if self._model is not None:
            logger.info("CoTrackerBackend already loaded.")
            return

        # Block any HuggingFace Hub / torch hub downloads
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        validated = validate_model_path(self.model_path)
        logger.info("Loading CoTracker3: %s → %s", validated, self.device)

        # Load checkpoint directly — avoid torch.hub runtime downloads
        from cotracker.predictor import CoTrackerOnlinePredictor  # noqa: F401
        from cotracker.predictor import CoTrackerPredictor

        self._model = CoTrackerPredictor(
            checkpoint=validated,
        )
        self._model = self._model.to(self.device)
        logger.info("CoTrackerBackend loaded successfully.")

    def unload(self) -> None:
        """Unload model and free GPU memory."""
        if self._model is not None:
            del self._model
            self._model = None
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            logger.info("CoTrackerBackend unloaded.")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    # -- inference --------------------------------------------------------

    def track_video(
        self,
        frames: List[np.ndarray],
        grid_size: int = 20,
        query_points: Optional[np.ndarray] = None,
    ) -> CoTrackerResult:
        """Track points across all video frames.

        If the video has more frames than ``window_size``, tracking is
        split into overlapping temporal windows and stitched to keep GPU
        memory bounded.

        Parameters
        ----------
        frames : list of np.ndarray
            Video frames as (H, W, 3) uint8 arrays.
        grid_size : int
            When *query_points* is None, sample a ``grid_size × grid_size``
            uniform grid on the first frame.
        query_points : np.ndarray, optional
            Shape (N, 3) with columns ``[frame_idx, x, y]``.
            If provided, *grid_size* is ignored.

        Returns
        -------
        CoTrackerResult
            Contains ``tracks`` (T, N, 2) and ``visibility`` (T, N).
        """
        assert self._model is not None, "Call load() first."

        T = len(frames)
        logger.info(
            "CoTracker3: tracking %d frames, grid=%d, queries=%s, "
            "window_size=%d, window_overlap=%d",
            T, grid_size,
            query_points.shape if query_points is not None else "None",
            self.window_size, self.window_overlap,
        )

        # If the video fits in a single window, run directly
        if T <= self.window_size:
            logger.info("  Video fits in a single window — running directly.")
            return self._track_chunk(frames, grid_size, query_points)

        # --- Windowed tracking ---
        stride = self.window_size - self.window_overlap
        windows: List[tuple] = []  # (start_frame, end_frame)
        start = 0
        while start < T:
            end = min(start + self.window_size, T)
            windows.append((start, end))
            if end >= T:
                break
            start += stride

        n_windows = len(windows)
        logger.info(
            "  Splitting into %d windows (size=%d, overlap=%d, stride=%d):",
            n_windows, self.window_size, self.window_overlap, stride,
        )
        for i, (ws, we) in enumerate(windows):
            logger.info("    Window %d/%d: frames [%d, %d)", i + 1, n_windows, ws, we)

        # Track each window and collect results
        window_tracks: List[np.ndarray] = []   # each (W_T, N, 2)
        window_vis: List[np.ndarray] = []       # each (W_T, N)

        for w_idx, (w_start, w_end) in enumerate(windows):
            t0 = time.perf_counter()
            logger.info(
                "  Window %d/%d: frames [%d, %d) (%d frames) …",
                w_idx + 1, n_windows, w_start, w_end, w_end - w_start,
            )
            chunk_frames = frames[w_start:w_end]

            # Remap query points into window-local frame indices
            chunk_queries = None
            if query_points is not None:
                chunk_queries = query_points.copy()
                chunk_queries[:, 0] = np.clip(
                    chunk_queries[:, 0] - w_start, 0, len(chunk_frames) - 1,
                )

            result = self._track_chunk(chunk_frames, grid_size, chunk_queries)
            window_tracks.append(result.tracks)
            window_vis.append(result.visibility)

            # Free GPU memory between windows
            torch.cuda.empty_cache()

            dt = time.perf_counter() - t0
            logger.info(
                "    Window %d/%d done — %d points, %.2fs",
                w_idx + 1, n_windows, result.tracks.shape[1], dt,
            )

        # --- Stitch windows ---
        N = window_tracks[0].shape[1]
        stitched_tracks = np.zeros((T, N, 2), dtype=np.float32)
        stitched_vis = np.zeros((T, N), dtype=bool)

        # Place first window directly
        w0_start, w0_end = windows[0]
        w0_len = w0_end - w0_start
        stitched_tracks[w0_start:w0_end] = window_tracks[0][:w0_len]
        stitched_vis[w0_start:w0_end] = window_vis[0][:w0_len]

        for w_idx in range(1, n_windows):
            w_start, w_end = windows[w_idx]
            w_prev_start, w_prev_end = windows[w_idx - 1]
            overlap_start = w_start
            overlap_end = w_prev_end
            overlap_len = overlap_end - overlap_start

            curr_tracks = window_tracks[w_idx]   # (W_T, N, 2)
            curr_vis = window_vis[w_idx]          # (W_T, N)

            if overlap_len > 0:
                # Compute alignment offset from the overlap region
                # Compare stitched positions with current window's overlap
                stitched_overlap = stitched_tracks[overlap_start:overlap_end]  # (OL, N, 2)
                curr_overlap = curr_tracks[:overlap_len]                        # (OL, N, 2)

                # Use visible points in both for alignment
                stitched_vis_overlap = stitched_vis[overlap_start:overlap_end]  # (OL, N)
                curr_vis_overlap = curr_vis[:overlap_len]                        # (OL, N)
                both_visible = stitched_vis_overlap & curr_vis_overlap            # (OL, N)

                if np.sum(both_visible) > 0:
                    # Per-point offset: mean difference over overlap frames
                    diff = stitched_overlap - curr_overlap  # (OL, N, 2)
                    # Mask invisible points
                    mask = both_visible[:, :, None]  # (OL, N, 1)
                    diff_masked = np.where(mask, diff, 0.0)
                    count = np.sum(mask, axis=0).clip(1)  # (N, 1)
                    offset = np.sum(diff_masked, axis=0) / count  # (N, 2)
                else:
                    offset = np.zeros((N, 2), dtype=np.float32)

                # Apply offset to entire current window
                corrected = curr_tracks + offset[None, :, :]  # broadcast over time

                # Copy only the non-overlapping portion (overlap was already placed)
                new_start = overlap_end
                new_local_start = overlap_len
            else:
                corrected = curr_tracks
                new_start = w_start
                new_local_start = 0
                logger.warning(
                    "    Window %d: no overlap with previous — direct splice.",
                    w_idx + 1,
                )

            new_end = w_end
            new_len = new_end - new_start
            stitched_tracks[new_start:new_end] = corrected[new_local_start:new_local_start + new_len]
            stitched_vis[new_start:new_end] = curr_vis[new_local_start:new_local_start + new_len]

        logger.info(
            "  Stitching complete: %d frames, %d points.", T, N,
        )

        return CoTrackerResult(
            tracks=stitched_tracks,
            visibility=stitched_vis,
            grid_size=grid_size if query_points is None else 0,
        )

    # -- single-window inference ------------------------------------------

    def _track_chunk(
        self,
        frames: List[np.ndarray],
        grid_size: int = 20,
        query_points: Optional[np.ndarray] = None,
    ) -> CoTrackerResult:
        """Run CoTracker3 on a single chunk of frames (must fit in GPU)."""
        # Stack frames → (T, H, W, 3) → (1, T, 3, H, W) float32
        video_np = np.stack(frames, axis=0)  # (T, H, W, 3)
        video_tensor = (
            torch.from_numpy(video_np)
            .permute(0, 3, 1, 2)     # (T, 3, H, W)
            .unsqueeze(0)            # (1, T, 3, H, W)
            .float()
            .to(self.device)
        )

        # Prepare query points tensor if provided
        queries_tensor = None
        if query_points is not None:
            queries_tensor = (
                torch.from_numpy(query_points.astype(np.float32))
                .unsqueeze(0)          # (1, N, 3)
                .to(self.device)
            )

        # Run inference
        with torch.no_grad():
            pred_tracks, pred_visibility = self._model(
                video_tensor,
                grid_size=grid_size if query_points is None else 0,
                queries=queries_tensor,
            )

        # Convert outputs to numpy: (1, T, N, 2) → (T, N, 2)
        tracks_np = pred_tracks[0].cpu().numpy()         # (T, N, 2)
        visibility_np = pred_visibility[0].cpu().numpy()  # (T, N)

        # Binarize visibility (model returns float logits)
        visibility_bool = visibility_np > 0.5

        # Free intermediate GPU tensors immediately
        del video_tensor, pred_tracks, pred_visibility, queries_tensor

        return CoTrackerResult(
            tracks=tracks_np,
            visibility=visibility_bool,
            grid_size=grid_size if query_points is None else 0,
        )

