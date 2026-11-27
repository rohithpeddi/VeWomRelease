"""
Abstract base PyTorch Dataset for PNR-annotated video segments.

Provides a unified interface for loading pre-extracted frames from any
dataset (CaptainCook, HoloAssist, Oops, Assembly).  Subclasses only need
to implement ``_load_segments()`` to parse their annotation format into a
list of ``SegmentInfo`` objects.
"""

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
from PIL import Image
from torch.utils.data import Dataset

from .video_id_filter import load_allowed_segment_ids, segment_key


@dataclass
class SegmentInfo:
    """Unified representation of a single PNR-annotated video segment.

    Used internally by :class:`PNRSegmentDataset` and its subclasses
    to decouple annotation parsing from frame loading.
    """

    video_id: str                   # e.g. "ood_captaincook_54"
    orig_video_id: str              # e.g. "8_26"
    segment_id: int                 # PNR annotation index within the video
    frames_dir: str                 # absolute path to extracted frames directory
    pnr_frame_index: int            # PNR frame index (relative to segment start)
    pnr_frame_ts: float             # PNR timestamp in seconds
    start_time: float               # segment start in seconds
    end_time: float                 # segment end in seconds (-1 = end of video)
    pnr_start: float = -1.0        # PNR window start in seconds (-1 if absent)
    pnr_end: float = -1.0          # PNR window end in seconds (-1 if absent)
    dataset: str = ""               # dataset name ("captaincook", "holoassist", ...)
    metadata: Dict[str, Any] = field(default_factory=dict)  # dataset-specific extras


def build_segment_dir_name(
    video_id: str,
    seg_idx: int,
    pnr_start: float,
    pnr_end: float,
    ann_start: float = 0.0,
    ann_end: float = -1.0,
) -> str:
    """Build the segment directory name matching the segment video filename.

    The naming convention mirrors the segment video files produced by
    ``segment_videos.py``::

        {video_id}_seg{N}_{start}_{end}

    where timestamps use ``p`` as decimal separator (e.g. ``464p605``).
    Uses ``pnr_start``/``pnr_end`` when available, falling back to
    ``ann_start``/``ann_end``.

    Parameters
    ----------
    video_id : str
        Video identifier (e.g. "ood_captaincook_102").
    seg_idx : int
        Segment index (0-based).
    pnr_start, pnr_end : float
        PNR window bounds (-1 if absent).
    ann_start, ann_end : float
        Annotation start/end bounds (fallback).

    Returns
    -------
    str
        Directory name, e.g. "ood_captaincook_102_seg0_464p605_470p328".
    """
    if pnr_start >= 0 and pnr_end > 0:
        start_val = pnr_start
        end_val = pnr_end
    elif ann_end > 0:
        start_val = ann_start
        end_val = ann_end
    else:
        # No valid bounds — fall back to simple naming
        return f"{video_id}_seg{seg_idx}"

    start_str = f"{start_val:.3f}".replace(".", "p")
    end_str = f"{end_val:.3f}".replace(".", "p")
    return f"{video_id}_seg{seg_idx}_{start_str}_{end_str}"


class PNRSegmentDataset(Dataset, ABC):
    """Abstract base dataset for PNR-annotated video segments.

    Each ``__getitem__`` call returns a dictionary containing the frame
    tensors for one PNR segment, the PNR frame index, and associated
    metadata.

    Subclasses must implement :meth:`_load_segments` to parse their
    dataset-specific annotation file into a list of :class:`SegmentInfo`.

    Parameters
    ----------
    pnr_annotations_path : str or Path
        Path to the ``*_pnr.json`` annotation file.
    frames_root : str or Path
        Root directory containing pre-extracted frames.
    transform : callable, optional
        A ``torchvision.transforms`` pipeline applied to each frame image.
    filter_missing_frames : bool
        If ``True``, remove segments whose frames directory does not exist
        or contains no image files.  Useful for generation pipelines where
        only segments with extracted frames should be processed.
    filter_by_video_ids : bool
        If ``True`` (default), keep only segments whose canonical key
        ``{video_id}_seg{segment_id}`` appears in the dataset's completed-cache
        allowlist file (``dataloader/datasets/<DATASET_NAME>_video_ids.txt``,
        produced by ``scripts/compile_complete_video_ids.py``).  If the file is
        absent, no filtering is applied.
    video_ids_file : str or Path, optional
        Explicit path to the completed-cache allowlist file.  Overrides the
        default ``<DATASET_NAME>_video_ids.txt`` lookup.
    """

    def __init__(
        self,
        pnr_annotations_path: str,
        frames_root: str,
        transform: Optional[Callable] = None,
        filter_missing_frames: bool = False,
        filter_by_video_ids: bool = True,
        video_ids_file: Optional[str] = None,
    ):
        self.pnr_annotations_path = Path(pnr_annotations_path)
        self.frames_root = Path(frames_root)
        self.transform = transform

        # Load annotations JSON
        with open(self.pnr_annotations_path, "r", encoding="utf-8") as f:
            self.raw_annotations = json.load(f)

        # Parse into unified segment list (implemented by subclass)
        self.segments: List[SegmentInfo] = self._load_segments()

        # Keep only segments whose cache is complete (allowlist file)
        self._apply_video_id_filter(filter_by_video_ids, video_ids_file)

        # Optionally drop segments with no extracted frames on disk
        if filter_missing_frames:
            total_before = len(self.segments)
            self.segments = [
                seg for seg in self.segments
                if self._has_extracted_frames(Path(seg.frames_dir))
            ]
            dropped = total_before - len(self.segments)
            if dropped > 0:
                print(
                    f"  [{self.__class__.__name__}] Filtered out "
                    f"{dropped}/{total_before} segments with missing frames "
                    f"({len(self.segments)} remaining)"
                )

    def _apply_video_id_filter(
        self,
        enabled: bool,
        video_ids_file: Optional[str],
    ) -> None:
        """Filter ``self.segments`` to the completed-cache allowlist.

        A segment is kept when its canonical key ``{video_id}_seg{segment_id}``
        is present in the allowlist file.  Silently no-ops when filtering is
        disabled or the allowlist file does not exist, so existing callers keep
        working until the file has been generated.
        """
        if not enabled:
            return

        ds_name = getattr(self, "DATASET_NAME", "")
        allowed = load_allowed_segment_ids(ds_name, video_ids_file)
        if allowed is None:
            return  # no allowlist configured → process everything

        total_before = len(self.segments)
        self.segments = [
            seg for seg in self.segments
            if segment_key(seg.video_id, seg.segment_id) in allowed
        ]
        dropped = total_before - len(self.segments)
        print(
            f"  [{self.__class__.__name__}] Video-ID filter: "
            f"kept {len(self.segments)}/{total_before} segments "
            f"({dropped} not in completed-cache list)"
        )

    @abstractmethod
    def _load_segments(self) -> List[SegmentInfo]:
        """Parse dataset-specific annotations into a list of SegmentInfo.

        Must be implemented by each dataset subclass.

        Returns
        -------
        list of SegmentInfo
            One entry per PNR-annotated segment across all videos.
        """
        ...

    def __len__(self) -> int:
        return len(self.segments)

    def get_segment_info(self, idx: int) -> SegmentInfo:
        """Return segment metadata without loading frames.

        Useful for lightweight iteration (e.g., label lookup,
        horizon planning) without the cost of frame I/O.

        Parameters
        ----------
        idx : int
            Segment index.

        Returns
        -------
        SegmentInfo
            Metadata for the segment at ``idx``.
        """
        return self.segments[idx]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Load frames and metadata for a single PNR segment.

        Returns
        -------
        dict with keys:
            frames : Tensor (T, C, H, W)
                All RGB frames from segment start to end.
            pnr_index : int
                Index of the PNR frame within ``frames``.
            pnr_frame : Tensor (C, H, W)
                The PNR frame tensor (convenience duplicate).
            num_frames : int
                Number of frames in the segment (T).
            video_id, orig_video_id, segment_id : str/int
                Identifiers.
            frames_dir : str
                Absolute path to the extracted frames directory.
            start_time, end_time : float
                Segment temporal bounds.
            pnr_frame_ts, pnr_start, pnr_end : float
                PNR temporal info.
            dataset : str
                Dataset name.
            metadata : dict
                Dataset-specific extras.
        """
        seg = self.segments[idx]
        frames_dir = Path(seg.frames_dir)

        # Load frames
        frames = self._load_frames(frames_dir)
        num_frames = len(frames)

        # Clamp PNR index
        pnr_index = seg.pnr_frame_index
        if num_frames > 0:
            pnr_index = max(0, min(pnr_index, num_frames - 1))
        else:
            pnr_index = 0

        # Stack into tensor
        if num_frames > 0:
            frames_tensor = torch.stack(frames)                  # (T, C, H, W)
            pnr_frame_tensor = frames_tensor[pnr_index]         # (C, H, W)
        else:
            # Empty segment fallback
            frames_tensor = torch.empty(0, 3, 224, 224)
            pnr_frame_tensor = torch.zeros(3, 224, 224)

        return {
            "frames": frames_tensor,
            "pnr_index": pnr_index,
            "pnr_frame": pnr_frame_tensor,
            "num_frames": num_frames,
            "video_id": seg.video_id,
            "orig_video_id": seg.orig_video_id,
            "segment_id": seg.segment_id,
            "frames_dir": seg.frames_dir,
            "start_time": seg.start_time,
            "end_time": seg.end_time,
            "pnr_frame_ts": seg.pnr_frame_ts,
            "pnr_start": seg.pnr_start,
            "pnr_end": seg.pnr_end,
            "dataset": seg.dataset,
            "metadata": seg.metadata,
        }

    @staticmethod
    def _has_extracted_frames(frames_dir: Path) -> bool:
        """Check whether a frames directory exists and contains images."""
        if not frames_dir.exists():
            return False
        return any(
            f.suffix.lower() in (".jpg", ".jpeg", ".png")
            for f in frames_dir.iterdir()
        )

    def _load_frames(self, frames_dir: Path) -> List[torch.Tensor]:
        """Load all frame images from a directory, sorted by filename.

        Applies ``self.transform`` if set; otherwise converts to tensor
        with shape (C, H, W) in [0, 1] range.
        """
        if not frames_dir.exists():
            return []

        frame_files = sorted(
            f
            for f in frames_dir.iterdir()
            if f.suffix.lower() in (".jpg", ".jpeg", ".png")
        )

        frames = []
        for fpath in frame_files:
            img = Image.open(fpath).convert("RGB")
            if self.transform is not None:
                img = self.transform(img)
            else:
                # Default: convert to tensor (C, H, W), float [0, 1]
                import torchvision.transforms.functional as TF
                img = TF.to_tensor(img)
            frames.append(img)

        return frames

    def _read_segment_metadata(self, frames_dir: Path) -> Optional[Dict]:
        """Read the metadata.json file from a segment directory if it exists."""
        meta_path = frames_dir / "metadata.json"
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

    def _compute_pnr_relative_index(
        self,
        pnr_frame_ts: float,
        start_time: float,
        fps: float,
    ) -> int:
        """Compute PNR frame index relative to segment start.

        Falls back to timestamp-based calculation if the extraction
        metadata is not available.
        """
        if fps > 0:
            return max(0, int((pnr_frame_ts - start_time) * fps))
        return 0
