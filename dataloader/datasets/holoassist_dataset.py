"""
HoloAssist PNR Dataset.

Parses ``holoassist_pnr.json`` and produces :class:`SegmentInfo` entries
for each PNR-annotated segment.  Metadata includes the video's mistake
annotations (start/end pairs).
"""

from pathlib import Path
from typing import List

from .pnr_dataset import PNRSegmentDataset, SegmentInfo, build_segment_dir_name


class HoloAssistPNRDataset(PNRSegmentDataset):
    """HoloAssist dataset for PNR-annotated video segments.

    Annotation schema (per video in ``holoassist_pnr.json``)::

        {
          "video_id": "ood_holoassist_100",
          "orig_video_id": "z145-aug-18-22-dslr",
          "pnr_annotations": [
            {
              "start": 34.483, "end": 36.3,
              "pnr_frame": 1051, "pnr_frame_ts": 35.033,
              "pnr_start": 34.483, "pnr_end": 36.3
            }
          ],
          "mistakes": [
            {"start": 16.033, "end": 17.2},
            ...
          ]
        }

    A video can have **multiple PNR segments**.
    """

    DATASET_NAME = "holoassist"

    def _load_segments(self) -> List[SegmentInfo]:
        segments = []

        for video in self.raw_annotations:
            video_id = video.get("video_id", "")
            orig_video_id = video.get("orig_video_id", "")
            mistakes = video.get("mistakes", [])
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
                            "mistakes": mistakes,
                        },
                    )
                )

        return segments
