"""
CaptainCook PNR Dataset.

Parses ``captaincook_pnr.json`` and produces :class:`SegmentInfo` entries
for each PNR-annotated segment.  Metadata includes ``activity_id``,
``step_annotations``, and error tags.
"""

from pathlib import Path
from typing import List

from .pnr_dataset import PNRSegmentDataset, SegmentInfo, build_segment_dir_name


class CaptainCookPNRDataset(PNRSegmentDataset):
    """CaptainCook dataset for PNR-annotated video segments.

    Annotation schema (per video in ``captaincook_pnr.json``)::

        {
          "video_id": "ood_captaincook_54",
          "orig_video_id": "8_26",
          "activity_id": 8,
          "is_error": true,
          "pnr_annotations": [
            {
              "start": 1.98, "end": 44.02,
              "pnr_frame": 602, "pnr_frame_ts": 20.067,
              "pnr_start": 18.408, "pnr_end": 24.686
            }
          ],
          "step_annotations": [
            {
              "description": "...", "step_id": 88,
              "start_time": 1.98, "end_time": 44.02,
              "errors": [{"tag": "...", "description": "..."}]
            }
          ]
        }
    """

    DATASET_NAME = "captaincook"

    def _load_segments(self) -> List[SegmentInfo]:
        segments = []

        for video in self.raw_annotations:
            video_id = video.get("video_id", "")
            orig_video_id = video.get("orig_video_id", "")
            activity_id = video.get("activity_id", -1)
            is_error = video.get("is_error", False)
            step_annotations = video.get("step_annotations", [])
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
                    # Fallback: estimate from timestamps using default 30fps
                    fps = meta["fps"] if meta and "fps" in meta else 30.0
                    pnr_frame_index = self._compute_pnr_relative_index(
                        pnr_frame_ts, start_time, fps
                    )

                # Match PNR segment to a step_annotation by overlapping time range
                matched_step = None
                for step in step_annotations:
                    step_start = float(step.get("start_time", 0))
                    step_end = float(step.get("end_time", 0))
                    if abs(step_start - start_time) < 1.0 and abs(step_end - end_time) < 1.0:
                        matched_step = step
                        break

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
                            "activity_id": activity_id,
                            "is_error": is_error,
                            "pnr_frame_abs": int(pnr.get("pnr_frame", 0)),
                            "step_description": (
                                matched_step.get("description", "")
                                if matched_step
                                else ""
                            ),
                            "modified_description": (
                                matched_step.get("modified_description", "")
                                if matched_step
                                else ""
                            ),
                            "errors": (
                                matched_step.get("errors", [])
                                if matched_step
                                else []
                            ),
                            "step_id": (
                                matched_step.get("step_id", -1)
                                if matched_step
                                else -1
                            ),
                        },
                    )
                )

        return segments
