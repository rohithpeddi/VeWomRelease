"""
Oops PNR Dataset.

Parses ``oops_pnr.json`` and produces :class:`SegmentInfo` entries
for each PNR-annotated segment.  Handles Oops-specific quirks:

- ``end`` may be ``-1`` (segment extends to end of video)
- ``pnr_start`` / ``pnr_end`` are optional (some entries lack them)
"""

from pathlib import Path
from typing import List

from .pnr_dataset import PNRSegmentDataset, SegmentInfo, build_segment_dir_name


class OopsPNRDataset(PNRSegmentDataset):
    """Oops dataset for PNR-annotated video segments.

    Annotation schema (per video in ``oops_pnr.json``)::

        {
          "video_id": "ood_oops_1",
          "orig_video_id": "train/...0.mp4",
          "box_id": "train/...0.mp4",
          "pnr_annotations": [
            {
              "start": 0,
              "end": -1,
              "pnr_frame": 92,
              "pnr_frame_ts": 3.067
            }
          ]
        }

    Notes
    -----
    - ``end: -1`` means the segment extends to the end of the video.
      The actual frame count is determined from ``metadata.json``
      written by the frame extraction script.
    - ``pnr_start`` and ``pnr_end`` may be absent (default to -1).
    """

    DATASET_NAME = "oops"

    def _load_segments(self) -> List[SegmentInfo]:
        segments = []

        for video in self.raw_annotations:
            video_id = video.get("video_id", "")
            orig_video_id = video.get("orig_video_id", "")
            box_id = video.get("box_id", "")
            pnr_list = video.get("pnr_annotations", [])

            for seg_idx, pnr in enumerate(pnr_list):
                start_time = float(pnr.get("start", 0))
                end_time = float(pnr.get("end", -1))
                pnr_frame_ts = float(pnr.get("pnr_frame_ts", 0))
                pnr_start = float(pnr.get("pnr_start", -1))
                pnr_end = float(pnr.get("pnr_end", -1))

                # Build frames directory name matching segment video filename
                seg_dir_name = build_segment_dir_name(
                    video_id, seg_idx, pnr_start, pnr_end, start_time, end_time,
                )
                frames_dir = self.frames_root / seg_dir_name
                meta = self._read_segment_metadata(frames_dir)
                if meta and "pnr_frame_relative" in meta:
                    pnr_frame_index = int(meta["pnr_frame_relative"])
                else:
                    fps = meta["fps"] if meta and "fps" in meta else 30.0
                    pnr_frame_index = self._compute_pnr_relative_index(
                        pnr_frame_ts, start_time, fps
                    )

                segments.append(
                    SegmentInfo(
                        video_id=video_id,
                        orig_video_id=orig_video_id,
                        segment_id=seg_idx,
                        frames_dir=str(frames_dir),
                        pnr_frame_index=pnr_frame_index,
                        pnr_frame_ts=pnr_frame_ts,
                        start_time=start_time,
                        end_time=end_time,
                        pnr_start=pnr_start,
                        pnr_end=pnr_end,
                        dataset=self.DATASET_NAME,
                        metadata={
                            "pnr_frame_abs": int(pnr.get("pnr_frame", 0)),
                            "box_id": box_id,
                        },
                    )
                )

        return segments
