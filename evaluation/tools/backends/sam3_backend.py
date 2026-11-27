"""
SAM3Backend — Unified detection, segmentation, and tracking via
Meta's Segment Anything Model 3 (ViT-Large).

Uses HuggingFace ``Sam3Model`` / ``Sam3Processor`` for concept-based
prompting (text -> detect + segment) and built-in video propagation
for cross-frame tracking with persistent object IDs.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp
from PIL import Image
from transformers import Sam3Model, Sam3Processor
from transformers import Sam3VideoModel, Sam3VideoProcessor

from configs import get_model_dir, load_model_config, validate_model_path
from evaluation.tools.video_loading import load_video_frames as _load_video_frames

logger = logging.getLogger(__name__)


class SAM3Backend:
    """SAM3 ViT-Large for detection + segmentation + tracking.

    Loads weights from the local directory populated by
    ``bash setup/download_perception_models.sh``.

    Parameters
    ----------
    model_path : str or None
        Local path to model weights.  When *None* the path is resolved
        from the active config (``model_dir/sam3``).
    device : str
        Target device (``"cuda"`` or ``"cpu"``).
    """

    LOCAL_DIR = "sam3"

    def __init__(
        self,
        model_path: str | None = None,
        device: str = "cuda",
    ):
        if model_path is None:
            try:
                perception_cfg = load_model_config("perception")
                sam3_cfg = perception_cfg.get("sam3", {})
                local_dir = sam3_cfg.get("local_dir", self.LOCAL_DIR)
            except Exception:
                local_dir = self.LOCAL_DIR

            resolved_path = get_model_dir() / local_dir

            # Robust fallback: check both 'sam3' and 'sam3-vit-large' directories if not found
            if not resolved_path.exists():
                for alt_dir in ["sam3", "sam3-vit-large"]:
                    alt_path = get_model_dir() / alt_dir
                    if alt_path.exists():
                        resolved_path = alt_path
                        break

            model_path = str(resolved_path)

        self.model_path = model_path
        self.device = device
        self._model = None
        self._processor = None
        self._video_model = None
        self._video_processor = None

    # -- lifecycle --------------------------------------------------------

    def load(self) -> None:
        """Load SAM3 model and processor onto the target device."""
        if self._model is not None:
            logger.info("SAM3Backend already loaded.")
            return

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        validated = validate_model_path(self.model_path)
        logger.info("Loading SAM3: %s -> %s", validated, self.device)
        self._processor = Sam3Processor.from_pretrained(
            validated, local_files_only=True,
        )
        self._model = Sam3Model.from_pretrained(
            validated, local_files_only=True,
        )
        self._model.to(self.device)
        self._model.eval()

        # Video model (shares same checkpoint)
        logger.info("Loading SAM3 Video model …")
        self._video_processor = Sam3VideoProcessor.from_pretrained(
            validated, local_files_only=True,
        )
        self._video_model = Sam3VideoModel.from_pretrained(
            validated, local_files_only=True,
        )
        self._video_model.to(self.device)
        self._video_model.eval()
        logger.info("SAM3Backend loaded successfully (image + video).")

    def unload(self) -> None:
        """Unload model and free GPU memory."""
        if self._model is not None:
            del self._model
            del self._processor
            del self._video_model
            del self._video_processor
            self._model = None
            self._processor = None
            self._video_model = None
            self._video_processor = None
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            logger.info("SAM3Backend unloaded.")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    # -- detection + segmentation -----------------------------------------

    def detect_and_segment(
        self,
        frames: List[np.ndarray],
        text_prompts: List[str],
        confidence_threshold: float = 0.3,
    ) -> Dict[str, Any]:
        """Detect and segment objects in frames using text prompts.

        Parameters
        ----------
        frames : list of np.ndarray
            Video frames as (H, W, 3) uint8 arrays.
        text_prompts : list of str
            Object names to detect (e.g. from VLM discovery).
        confidence_threshold : float
            Minimum confidence for detections.

        Returns
        -------
        dict
            ``frame_detections``: per-frame list of detections.
        """
        assert self._model is not None, "Call load() first."

        n_frames = len(frames)
        n_prompts = len(text_prompts)
        logger.info(
            "detect_and_segment: %d frame(s), %d prompt(s) %s, conf>=%.2f",
            n_frames, n_prompts, text_prompts, confidence_threshold,
        )
        t0_total = time.perf_counter()

        frame_detections: Dict[str, list] = {}
        unique_objects = set()

        for frame_idx, frame_np in enumerate(frames):
            t0_frame = time.perf_counter()
            h, w = frame_np.shape[:2]
            logger.info(
                "  Frame %d/%d (%dx%d) — segmenting with %d prompts …",
                frame_idx + 1, n_frames, w, h, n_prompts,
            )
            image = Image.fromarray(frame_np)
            frame_dets = []

            for p_idx, prompt in enumerate(text_prompts):
                logger.info(
                    "    Prompt %d/%d: '%s'", p_idx + 1, n_prompts, prompt,
                )
                t0_prompt = time.perf_counter()

                inputs = self._processor(
                    images=image,
                    text=prompt,
                    return_tensors="pt",
                ).to(self.device)

                with torch.no_grad():
                    outputs = self._model(**inputs)

                # Use the official post_process_instance_segmentation API.
                # Returns a list (one per batch image) of dicts with keys:
                #   masks  – list of binary masks at original resolution
                #   boxes  – bounding boxes in xyxy pixel coords
                #   scores – confidence scores
                results_list = self._processor.post_process_instance_segmentation(
                    outputs,
                    threshold=confidence_threshold,
                    mask_threshold=0.5,
                    target_sizes=inputs.get("original_sizes").tolist(),
                )

                prompt_det_count = 0
                for result in results_list:
                    result_masks = result.get("masks", [])
                    result_boxes = result.get("boxes", [])
                    result_scores = result.get("scores", [])

                    for i in range(len(result_masks)):
                        score = float(result_scores[i])

                        mask_np = result_masks[i].cpu().numpy().astype(bool)
                        ys, xs = np.where(mask_np)
                        if len(ys) == 0:
                            continue

                        # Prefer the post-processed box; fall back to mask bounds.
                        if i < len(result_boxes):
                            box = result_boxes[i]
                            if hasattr(box, "tolist"):
                                box = box.tolist()
                            bbox = [int(box[0]), int(box[1]), int(box[2]), int(box[3])]
                        else:
                            bbox = [int(xs.min()), int(ys.min()),
                                    int(xs.max()), int(ys.max())]

                        centroid = [float(xs.mean()), float(ys.mean())]
                        mask_area = int(mask_np.sum())

                        frame_dets.append({
                            "label": prompt,
                            "bbox_2d": bbox,
                            "confidence": round(score, 4),
                            "mask_area_px": mask_area,
                            "centroid": centroid,
                            "mask_rle": _mask_to_rle(mask_np),
                        })
                        unique_objects.add(prompt)
                        prompt_det_count += 1
                        logger.info(
                            "      → detection #%d: bbox=%s, conf=%.4f, area=%dpx",
                            prompt_det_count, bbox, score, mask_area,
                        )

                dt_prompt = time.perf_counter() - t0_prompt
                logger.info(
                    "    Prompt '%s' done — %d detection(s) in %.2fs",
                    prompt, prompt_det_count, dt_prompt,
                )

            frame_detections[str(frame_idx)] = frame_dets
            dt_frame = time.perf_counter() - t0_frame
            logger.info(
                "  Frame %d/%d complete — %d total detection(s) in %.2fs",
                frame_idx + 1, n_frames, len(frame_dets), dt_frame,
            )

        dt_total = time.perf_counter() - t0_total
        logger.info(
            "detect_and_segment finished: %d frame(s), %d unique object(s) %s in %.2fs",
            n_frames, len(unique_objects), sorted(unique_objects), dt_total,
        )
        return {
            "num_frames": len(frames),
            "frame_detections": frame_detections,
            "unique_objects": sorted(unique_objects),
        }

    # -- video tracking ---------------------------------------------------

    # Maximum prompts tracked in a single SAM3 video session.  Tracking
    # more objects simultaneously causes the memory bank and the IoU
    # association tensors (N_det × M_trk × H × W) to exceed GPU memory.
    MAX_PROMPTS_PER_SESSION = 8

    # Maximum frames processed in a single SAM3 video session.  Long
    # videos cause the memory bank to grow beyond GPU capacity.  Videos
    # exceeding this limit are automatically split into overlapping
    # temporal windows and stitched back together.
    # 60 frames keeps peak VRAM under ~20 GB even with 8 tracked objects
    # on a 44 GB A40; increase if running on 80 GB A100s.
    MAX_FRAMES_PER_WINDOW = 60
    WINDOW_OVERLAP = 10

    def track_video(
        self,
        video_path: str,
        text_prompts: List[str],
        frame_interval: int = 1,
        max_long_edge: int = 1024,
    ) -> Dict[str, Any]:
        """Track objects across a video using SAM3's video propagation API.

        Uses ``Sam3VideoModel.propagate_in_video_iterator`` which runs
        a SAM2-style memory-based tracker with SAM3 as the detector.

        When the number of text prompts exceeds
        ``MAX_PROMPTS_PER_SESSION``, prompts are automatically split
        into smaller batches tracked independently and merged, to bound
        GPU memory usage.

        Parameters
        ----------
        video_path : str
            Path to the video file.
        text_prompts : list of str
            Object names to track.
        frame_interval : int
            Process every N-th frame.
        max_long_edge : int
            Maximum long edge resolution for downscaling to prevent CUDA OOM.

        Returns
        -------
        dict
            ``tracks``: per-track trajectory info with visibility flags.
            ``occlusion_events``: detected occlusion intervals.
        """
        # ── Chunk large prompt lists to prevent OOM ─────────────────────
        if len(text_prompts) > self.MAX_PROMPTS_PER_SESSION:
            return self._track_video_chunked(
                video_path, text_prompts, frame_interval, max_long_edge,
            )

        # ── Check if temporal windowing is needed ───────────────────────
        import cv2 as _cv2
        _cap = _cv2.VideoCapture(video_path)
        _total_raw = int(_cap.get(_cv2.CAP_PROP_FRAME_COUNT))
        _cap.release()
        _num_sampled = len(range(0, _total_raw, frame_interval))
        if _num_sampled > self.MAX_FRAMES_PER_WINDOW:
            logger.info(
                "Video '%s' has %d sampled frames (> %d limit) — "
                "using windowed tracking.",
                os.path.basename(video_path), _num_sampled,
                self.MAX_FRAMES_PER_WINDOW,
            )
            return self._track_video_windowed(
                video_path, text_prompts, frame_interval, max_long_edge,
            )

        # ── Single-session tracking with OOM retry at lower resolution ──
        try:
            return self._track_video_internal(
                video_path=video_path,
                text_prompts=text_prompts,
                frame_interval=frame_interval,
                max_long_edge=max_long_edge,
            )
        except Exception as e:
            is_oom = False
            if isinstance(e, torch.cuda.OutOfMemoryError):
                is_oom = True
            else:
                msg = str(e).lower()
                if "out of memory" in msg or "cuda error: out of memory" in msg:
                    is_oom = True

            if is_oom and max_long_edge >= 512:
                next_max = max_long_edge // 2
                logger.warning(
                    "CUDA OOM during SAM3 tracking for '%s' "
                    "(max_long_edge=%d, %d prompts). "
                    "Retrying with max_long_edge=%d …",
                    os.path.basename(video_path), max_long_edge,
                    len(text_prompts), next_max,
                )
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                return self.track_video(
                    video_path=video_path,
                    text_prompts=text_prompts,
                    frame_interval=frame_interval,
                    max_long_edge=next_max,
                )
            raise e
        finally:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def _track_video_chunked(
        self,
        video_path: str,
        text_prompts: List[str],
        frame_interval: int,
        max_long_edge: int,
    ) -> Dict[str, Any]:
        """Track a video in prompt-batched chunks and merge results.

        Each chunk of ``MAX_PROMPTS_PER_SESSION`` prompts is tracked in
        an independent SAM3 video session.  GPU memory is freed between
        chunks.  The resulting tracks and occlusion events are merged
        into a single result dict identical to what a single-session
        call would return.
        """
        chunk_size = self.MAX_PROMPTS_PER_SESSION
        n_chunks = (len(text_prompts) + chunk_size - 1) // chunk_size
        logger.info(
            "Splitting %d prompts into %d chunk(s) of ≤%d for '%s' "
            "to prevent OOM.",
            len(text_prompts), n_chunks, chunk_size,
            os.path.basename(video_path),
        )

        merged_tracks: Dict[str, Any] = {}
        merged_occlusion_events: list = []
        num_frames = 0

        for ci in range(n_chunks):
            chunk = text_prompts[ci * chunk_size : (ci + 1) * chunk_size]
            logger.info(
                "  Chunk %d/%d: %d prompt(s) %s",
                ci + 1, n_chunks, len(chunk), chunk,
            )

            # Delegate to track_video which handles OOM retry internally
            result = self.track_video(
                video_path=video_path,
                text_prompts=chunk,
                frame_interval=frame_interval,
                max_long_edge=max_long_edge,
            )

            num_frames = result["num_frames"]
            merged_tracks.update(result["tracks"])
            merged_occlusion_events.extend(result["occlusion_events"])

            # Aggressively free between chunks
            del result
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

        logger.info(
            "Chunked tracking complete for '%s': %d total track(s), "
            "%d occlusion event(s).",
            os.path.basename(video_path), len(merged_tracks),
            len(merged_occlusion_events),
        )
        return {
            "num_frames": num_frames,
            "tracks": merged_tracks,
            "occlusion_events": merged_occlusion_events,
        }

    # -- temporal windowed tracking ----------------------------------------

    @staticmethod
    def _bbox_iou(a: List[int], b: List[int]) -> float:
        """Compute IoU between two [x1, y1, x2, y2] bounding boxes."""
        x1 = max(a[0], b[0])
        y1 = max(a[1], b[1])
        x2 = min(a[2], b[2])
        y2 = min(a[3], b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
        area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def _track_video_windowed(
        self,
        video_path: str,
        text_prompts: List[str],
        frame_interval: int,
        max_long_edge: int,
    ) -> Dict[str, Any]:
        """Track a long video by splitting it into temporal windows.

        Each window of ``MAX_FRAMES_PER_WINDOW`` frames is tracked in
        an independent SAM3 video session.  Adjacent windows share an
        overlap of ``WINDOW_OVERLAP`` frames.  Track IDs are matched
        across windows using IoU-based bbox matching on the overlap
        frames to maintain consistent identities.

        Parameters
        ----------
        video_path : str
            Path to the video file.
        text_prompts : list of str
            Object names to track.
        frame_interval : int
            Process every N-th frame.
        max_long_edge : int
            Maximum long edge for downscaling.

        Returns
        -------
        dict
            Same format as ``_track_video_internal``.
        """
        import cv2

        t0 = time.perf_counter()
        win_size = self.MAX_FRAMES_PER_WINDOW
        overlap = self.WINDOW_OVERLAP

        # Count total sampled frames
        cap = cv2.VideoCapture(video_path)
        total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        frame_indices = list(range(0, total_raw, frame_interval))
        total_frames = len(frame_indices)

        # Compute window boundaries (in sampled-frame space)
        stride = win_size - overlap
        windows = []
        start = 0
        while start < total_frames:
            end = min(start + win_size, total_frames)
            windows.append((start, end))
            if end >= total_frames:
                break
            start += stride

        logger.info(
            "Windowed tracking: %d total frames → %d window(s) "
            "(size=%d, overlap=%d, stride=%d)",
            total_frames, len(windows), win_size, overlap, stride,
        )

        # Read ALL frames once (as PIL), applying downscale.
        # We only hold PIL images (CPU), not GPU tensors.
        inv_scale_x = 1.0
        inv_scale_y = 1.0
        all_pil_frames: List[Image.Image] = []
        cap = cv2.VideoCapture(video_path)
        for raw_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, raw_idx)
            ret, bgr = cap.read()
            if ret:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                orig_w, orig_h = img.size
                long_edge = max(orig_w, orig_h)
                if long_edge > max_long_edge:
                    scale = max_long_edge / long_edge
                    new_w, new_h = int(orig_w * scale), int(orig_h * scale)
                    img = img.resize((new_w, new_h), Image.LANCZOS)
                    if not all_pil_frames:
                        inv_scale_x = orig_w / new_w
                        inv_scale_y = orig_h / new_h
                all_pil_frames.append(img)
        cap.release()

        if not all_pil_frames:
            raise RuntimeError("No frames loaded from '%s'" % video_path)

        # Recompute window boundaries from the actual number of loaded
        # frames — cv2.read() can silently fail for some indices, so
        # len(all_pil_frames) may be < total_frames.
        actual_frames = len(all_pil_frames)
        if actual_frames != total_frames:
            logger.warning(
                "  Loaded %d/%d frames (some cv2.read() calls failed). "
                "Recomputing windows from actual count.",
                actual_frames, total_frames,
            )
            total_frames = actual_frames
            windows = []
            start = 0
            while start < total_frames:
                end = min(start + win_size, total_frames)
                windows.append((start, end))
                if end >= total_frames:
                    break
                start += stride
            logger.info(
                "  Recomputed: %d window(s) for %d frames.",
                len(windows), total_frames,
            )

        # Unified track storage.  We build a global_id → track dict.
        # Window-local track IDs are mapped to global IDs.
        global_tracks: Dict[str, Dict[str, Any]] = {}
        # Mapping: previous window's local_tid → global_tid
        prev_tid_map: Dict[str, str] = {}
        # Previous window's last-overlap-frame bboxes: local_tid → bbox
        prev_overlap_bboxes: Dict[str, List[int]] = {}
        global_id_counter = 0

        for wi, (w_start, w_end) in enumerate(windows):
            logger.info(
                "  Window %d/%d: frames [%d, %d) (%d frames)",
                wi + 1, len(windows), w_start, w_end, w_end - w_start,
            )

            window_frames = all_pil_frames[w_start:w_end]

            if not window_frames:
                raise RuntimeError(
                    "Window %d/%d has 0 frames (slice [%d:%d] of %d loaded). "
                    "Video: '%s'"
                    % (wi + 1, len(windows), w_start, w_end,
                       len(all_pil_frames), video_path)
                )

            # Run SAM3 on this window
            try:
                session = self._video_processor.init_video_session(
                    video=window_frames,
                    inference_device=self.device,
                    processing_device="cpu",
                    video_storage_device="cpu",
                )
                self._video_processor.add_text_prompt(
                    inference_session=session, text=text_prompts,
                )

                outputs_per_frame = {}
                with torch.no_grad():
                    for model_outputs in self._video_model.propagate_in_video_iterator(
                        inference_session=session, show_progress_bar=False,
                    ):
                        processed = self._video_processor.postprocess_outputs(
                            session, model_outputs,
                        )
                        outputs_per_frame[model_outputs.frame_idx] = processed

                del session
            except Exception:
                logger.exception(
                    "  Window %d/%d FAILED for '%s'",
                    wi + 1, len(windows), video_path,
                )
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                raise  # stop the process on any window failure
            finally:
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

            # Build window-local prompt→obj_id map
            w_prompt_to_obj_ids: Dict[str, List[int]] = {}
            w_all_obj_ids: set = set()
            for fi, out in outputs_per_frame.items():
                if "object_ids" in out:
                    for oid in out["object_ids"].tolist():
                        w_all_obj_ids.add(oid)
                if "prompt_to_obj_ids" in out and not w_prompt_to_obj_ids:
                    for prompt, oids in out["prompt_to_obj_ids"].items():
                        w_prompt_to_obj_ids[prompt] = (
                            oids if isinstance(oids, list) else oids.tolist()
                        )

            w_obj_id_to_label: Dict[int, str] = {}
            for prompt, oids in w_prompt_to_obj_ids.items():
                for idx, oid in enumerate(oids):
                    w_obj_id_to_label[oid] = (
                        f"{prompt}_{idx}" if len(oids) > 1 else prompt
                    )

            # Build window-local tracks with GLOBAL frame indices
            w_tracks: Dict[str, Dict[str, Any]] = {}
            for oid in sorted(w_all_obj_ids):
                label = w_obj_id_to_label.get(oid, f"object_{oid}")
                local_tid = f"{label}_{oid}"
                w_tracks[local_tid] = {
                    "label": label.rsplit("_", 1)[0] if "_" in label else label,
                    "trajectory": [],
                    "frames_visible": [],
                    "frames_occluded": [],
                    "first_seen": None,
                    "last_seen": None,
                }

            for fi in sorted(outputs_per_frame.keys()):
                global_fi = fi + w_start  # map to global frame index
                out = outputs_per_frame[fi]

                frame_obj_ids = (
                    out["object_ids"].tolist() if "object_ids" in out else []
                )
                try:
                    frame_boxes = (
                        out["boxes"].cpu().numpy() if "boxes" in out else None
                    )
                except Exception:
                    frame_boxes = None
                try:
                    frame_masks = (
                        out["masks"].cpu().numpy() if "masks" in out else None
                    )
                except Exception:
                    frame_masks = None

                visible_oids = set()
                for det_idx, oid in enumerate(frame_obj_ids):
                    label = w_obj_id_to_label.get(oid, f"object_{oid}")
                    local_tid = f"{label}_{oid}"
                    if local_tid not in w_tracks:
                        continue

                    # Extract bbox
                    mask_np = None
                    if frame_masks is not None and det_idx < len(frame_masks):
                        m = frame_masks[det_idx]
                        while m.ndim > 2:
                            m = m[0]
                        mask_np = m.astype(bool)

                    if frame_boxes is not None and det_idx < len(frame_boxes):
                        bbox_raw = frame_boxes[det_idx].tolist()
                    elif mask_np is not None:
                        ys, xs = np.where(mask_np)
                        if len(ys) > 0:
                            bbox_raw = [
                                float(xs.min()), float(ys.min()),
                                float(xs.max()), float(ys.max()),
                            ]
                        else:
                            bbox_raw = [0, 0, 0, 0]
                    else:
                        bbox_raw = [0, 0, 0, 0]

                    bbox = [
                        int(bbox_raw[0] * inv_scale_x),
                        int(bbox_raw[1] * inv_scale_y),
                        int(bbox_raw[2] * inv_scale_x),
                        int(bbox_raw[3] * inv_scale_y),
                    ]
                    cx = (bbox[0] + bbox[2]) / 2.0
                    cy = (bbox[1] + bbox[3]) / 2.0

                    mask_rle = None
                    mask_area = 0
                    if mask_np is not None:
                        try:
                            if inv_scale_x != 1.0 or inv_scale_y != 1.0:
                                h_ds, w_ds = mask_np.shape[:2]
                                orig_w_r = int(w_ds * inv_scale_x)
                                orig_h_r = int(h_ds * inv_scale_y)
                                mask_pil = Image.fromarray(
                                    mask_np.astype(np.uint8) * 255
                                ).resize((orig_w_r, orig_h_r), Image.NEAREST)
                                mask_np = np.array(mask_pil) > 127
                            mask_area = int(mask_np.sum())
                            mask_rle = _mask_to_rle(mask_np)
                        except Exception:
                            mask_rle = None
                            mask_area = 0

                    traj_entry = {
                        "frame": global_fi,
                        "bbox": bbox,
                        "center": [cx, cy],
                        "visible": True,
                    }
                    if mask_rle is not None:
                        traj_entry["mask_rle"] = mask_rle
                        traj_entry["mask_area_px"] = mask_area

                    w_tracks[local_tid]["trajectory"].append(traj_entry)
                    w_tracks[local_tid]["frames_visible"].append(global_fi)
                    if w_tracks[local_tid]["first_seen"] is None:
                        w_tracks[local_tid]["first_seen"] = global_fi
                    w_tracks[local_tid]["last_seen"] = global_fi
                    visible_oids.add(oid)

                # Mark occluded objects
                for oid in w_all_obj_ids:
                    if oid in visible_oids:
                        continue
                    label = w_obj_id_to_label.get(oid, f"object_{oid}")
                    local_tid = f"{label}_{oid}"
                    if local_tid not in w_tracks:
                        continue
                    prev_traj = w_tracks[local_tid]["trajectory"]
                    last_bbox = (
                        prev_traj[-1]["bbox"] if prev_traj else [0, 0, 0, 0]
                    )
                    last_center = (
                        prev_traj[-1]["center"] if prev_traj else [0, 0]
                    )
                    w_tracks[local_tid]["trajectory"].append({
                        "frame": global_fi,
                        "bbox": last_bbox,
                        "center": last_center,
                        "visible": False,
                    })
                    w_tracks[local_tid]["frames_occluded"].append(global_fi)

            del outputs_per_frame

            # ── Match window-local tracks to global tracks via IoU ──
            if wi == 0:
                # First window: all tracks become global directly
                for local_tid, track in w_tracks.items():
                    gtid = f"{track['label']}_{global_id_counter}"
                    global_id_counter += 1
                    global_tracks[gtid] = track
                    prev_tid_map[local_tid] = gtid
            else:
                # Match using IoU on the first overlap frame of this window
                # (= the last overlap frames from the previous window).
                # Collect bboxes at the first frame of the overlap region.
                overlap_global_start = w_start  # overlap begins here

                # Current window: bbox at the overlap start frame
                curr_overlap_bboxes: Dict[str, List[int]] = {}
                for local_tid, track in w_tracks.items():
                    for tpt in track["trajectory"]:
                        if tpt["frame"] == overlap_global_start and tpt.get("visible", False):
                            curr_overlap_bboxes[local_tid] = tpt["bbox"]
                            break

                # Greedy IoU matching: match current→previous
                matched: Dict[str, str] = {}  # local_tid → global_tid
                used_prev: set = set()

                for c_tid, c_bbox in curr_overlap_bboxes.items():
                    best_iou = 0.3  # minimum IoU threshold
                    best_gtid = None
                    c_label = w_tracks[c_tid]["label"]
                    for p_tid, p_bbox in prev_overlap_bboxes.items():
                        if p_tid in used_prev:
                            continue
                        p_gtid = prev_tid_map.get(p_tid)
                        if p_gtid is None:
                            continue
                        # Only match tracks with the same label
                        p_label = global_tracks[p_gtid]["label"]
                        if c_label != p_label:
                            continue
                        iou = self._bbox_iou(c_bbox, p_bbox)
                        if iou > best_iou:
                            best_iou = iou
                            best_gtid = p_gtid
                            best_ptid = p_tid
                    if best_gtid is not None:
                        matched[c_tid] = best_gtid
                        used_prev.add(best_ptid)
                        logger.info(
                            "    Matched '%s' → '%s' (IoU=%.3f)",
                            c_tid, best_gtid, best_iou,
                        )

                # Build new tid map for this window
                new_tid_map: Dict[str, str] = {}

                for local_tid, track in w_tracks.items():
                    if local_tid in matched:
                        gtid = matched[local_tid]
                        # Append non-overlap trajectory points
                        for tpt in track["trajectory"]:
                            if tpt["frame"] >= overlap_global_start + overlap:
                                global_tracks[gtid]["trajectory"].append(tpt)
                                if tpt.get("visible", False):
                                    global_tracks[gtid]["frames_visible"].append(
                                        tpt["frame"]
                                    )
                                    global_tracks[gtid]["last_seen"] = tpt["frame"]
                                else:
                                    global_tracks[gtid]["frames_occluded"].append(
                                        tpt["frame"]
                                    )
                    else:
                        # New track not matched to previous window.
                        # Strip overlap-region frames to avoid duplicates
                        # with tracks from the previous window.
                        non_overlap_cutoff = overlap_global_start + overlap
                        trimmed_traj = [
                            t for t in track["trajectory"]
                            if t["frame"] >= non_overlap_cutoff
                        ]
                        trimmed_visible = [
                            f for f in track["frames_visible"]
                            if f >= non_overlap_cutoff
                        ]
                        trimmed_occluded = [
                            f for f in track["frames_occluded"]
                            if f >= non_overlap_cutoff
                        ]
                        track["trajectory"] = trimmed_traj
                        track["frames_visible"] = trimmed_visible
                        track["frames_occluded"] = trimmed_occluded
                        track["first_seen"] = (
                            min(trimmed_visible) if trimmed_visible else None
                        )
                        track["last_seen"] = (
                            max(trimmed_visible) if trimmed_visible else None
                        )

                        # Only create a global track if there are frames left
                        if trimmed_traj:
                            gtid = f"{track['label']}_{global_id_counter}"
                            global_id_counter += 1
                            global_tracks[gtid] = track
                        else:
                            # Track only existed in the overlap region —
                            # it was already covered by the previous window.
                            gtid = f"_dropped_{local_tid}"
                    new_tid_map[local_tid] = gtid

                prev_tid_map = new_tid_map

            # Save overlap bboxes for next window matching.
            # Use the last frame of the current window's overlap region
            # (the frame just before the non-overlap portion of the next
            # window starts).
            next_overlap_start = w_start + stride  # next window's w_start
            prev_overlap_bboxes = {}
            for local_tid, track in w_tracks.items():
                for tpt in reversed(track["trajectory"]):
                    if tpt["frame"] == next_overlap_start and tpt.get("visible", False):
                        # Use the previous window's tid_map to get the
                        # global tid, but store under the local_tid key
                        # for matching.
                        prev_overlap_bboxes[local_tid] = tpt["bbox"]
                        break

            del w_tracks
            logger.info(
                "  Window %d/%d complete: %d global track(s) so far.",
                wi + 1, len(windows), len(global_tracks),
            )

        del all_pil_frames

        # Set defaults for tracks never seen
        for tid, track in global_tracks.items():
            if track["first_seen"] is None:
                track["first_seen"] = 0
            if track["last_seen"] is None:
                track["last_seen"] = 0

        # Build occlusion events
        occlusion_events = []
        for tid, track in global_tracks.items():
            occ_frames = sorted(track["frames_occluded"])
            if not occ_frames:
                continue
            start = occ_frames[0]
            for i in range(1, len(occ_frames)):
                if occ_frames[i] != occ_frames[i - 1] + 1:
                    occlusion_events.append({
                        "track_id": tid,
                        "start_frame": start,
                        "end_frame": occ_frames[i - 1],
                    })
                    start = occ_frames[i]
            occlusion_events.append({
                "track_id": tid,
                "start_frame": start,
                "end_frame": occ_frames[-1],
            })

        dt = time.perf_counter() - t0
        logger.info(
            "Windowed tracking complete for '%s': %d frame(s), "
            "%d track(s), %d occlusion event(s) in %.2fs",
            os.path.basename(video_path), total_frames,
            len(global_tracks), len(occlusion_events), dt,
        )
        return {
            "num_frames": total_frames,
            "tracks": global_tracks,
            "occlusion_events": occlusion_events,
        }

    def _track_video_internal(
        self,
        video_path: str,
        text_prompts: List[str],
        frame_interval: int,
        max_long_edge: int,
    ) -> Dict[str, Any]:
        assert self._video_model is not None, "Call load() first."
        logger.info(
            "track_video (video mode): video='%s', prompts=%s, interval=%d, max_long_edge=%d",
            video_path, text_prompts, frame_interval, max_long_edge,
        )
        t0_total = time.perf_counter()

        # We will wrap the core parts in a try...except to ensure we free big variables on exception.
        pil_frames = None
        inference_session = None
        outputs_per_frame = None

        try:
            # ── Load frames via decord ──────────────────────────────────────
            import cv2
            cap = cv2.VideoCapture(video_path)
            total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if total_raw == 0:
                raise RuntimeError("Video '%s' has 0 frames." % video_path)

            frame_indices = list(range(0, total_raw, frame_interval))
            num_frames = len(frame_indices)
            logger.info("  Loading %d frames (interval=%d) …", num_frames, frame_interval)

            # Read frames as PIL for the video processor, downscaling if needed
            # to prevent CUDA OOM on high-resolution videos.
            inv_scale_x = 1.0  # inverse scale to map bboxes back to original res
            inv_scale_y = 1.0
            pil_frames = []
            cap = cv2.VideoCapture(video_path)
            for raw_idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, raw_idx)
                ret, bgr = cap.read()
                if ret:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(rgb)
                    orig_w, orig_h = img.size
                    # Downscale if the long edge exceeds max_long_edge
                    long_edge = max(orig_w, orig_h)
                    if long_edge > max_long_edge:
                        scale = max_long_edge / long_edge
                        new_w, new_h = int(orig_w * scale), int(orig_h * scale)
                        img = img.resize((new_w, new_h), Image.LANCZOS)
                        # Compute inverse scale (only once, from first frame)
                        if not pil_frames:
                            inv_scale_x = orig_w / new_w
                            inv_scale_y = orig_h / new_h
                    pil_frames.append(img)
            cap.release()
            if pil_frames:
                pw, ph = pil_frames[0].size
                logger.info("  Loaded %d PIL frames (%dx%d, inv_scale=%.2fx%.2f).",
                            len(pil_frames), pw, ph, inv_scale_x, inv_scale_y)
            else:
                logger.warning("  No frames loaded from %s", video_path)

            # ── Initialise video session ────────────────────────────────────
            inference_session = self._video_processor.init_video_session(
                video=pil_frames,
                inference_device=self.device,
                processing_device="cpu",
                video_storage_device="cpu",
            )

            # Add all text prompts at once — detected in a single pass
            self._video_processor.add_text_prompt(
                inference_session=inference_session,
                text=text_prompts,
            )
            logger.info("  Video session initialised with %d prompt(s).", len(text_prompts))

            # ── Propagate through video ─────────────────────────────────────
            # Collect per-frame outputs
            outputs_per_frame = {}
            with torch.no_grad():
                for model_outputs in self._video_model.propagate_in_video_iterator(
                    inference_session=inference_session,
                    show_progress_bar=True,
                ):
                    processed = self._video_processor.postprocess_outputs(
                        inference_session, model_outputs,
                    )
                    outputs_per_frame[model_outputs.frame_idx] = processed

            logger.info("  Propagation complete: %d frames processed.", len(outputs_per_frame))

            # Free video frames from memory
            del pil_frames
            pil_frames = None

        except Exception:
            if pil_frames is not None:
                del pil_frames
            if inference_session is not None:
                del inference_session
            if outputs_per_frame is not None:
                del outputs_per_frame
            raise

        # ── Build tracks from per-frame outputs ─────────────────────────
        # First pass: collect all unique object IDs across frames.
        # Move tensors to CPU immediately to free GPU memory.
        all_obj_ids: set = set()
        prompt_to_obj_ids: Dict[str, List[int]] = {}
        for fi, out in outputs_per_frame.items():
            if "object_ids" in out:
                for oid in out["object_ids"].tolist():
                    all_obj_ids.add(oid)
            if "prompt_to_obj_ids" in out and not prompt_to_obj_ids:
                # Capture from first frame that has it
                for prompt, oids in out["prompt_to_obj_ids"].items():
                    prompt_to_obj_ids[prompt] = (
                        oids if isinstance(oids, list) else oids.tolist()
                    )

        # Build reverse map: obj_id → prompt label
        obj_id_to_label: Dict[int, str] = {}
        for prompt, oids in prompt_to_obj_ids.items():
            for idx, oid in enumerate(oids):
                obj_id_to_label[oid] = f"{prompt}_{idx}" if len(oids) > 1 else prompt

        # Build tracks
        tracks: Dict[str, Dict[str, Any]] = {}
        for oid in sorted(all_obj_ids):
            label = obj_id_to_label.get(oid, f"object_{oid}")
            track_id = f"{label}_{oid}"
            tracks[track_id] = {
                "label": label.rsplit("_", 1)[0] if "_" in label else label,
                "trajectory": [],
                "frames_visible": [],
                "frames_occluded": [],
                "first_seen": None,
                "last_seen": None,
            }

        sorted_frame_keys = sorted(outputs_per_frame.keys())
        first_fi = sorted_frame_keys[0] if sorted_frame_keys else None

        for fi in sorted_frame_keys:
            out = outputs_per_frame[fi]

            # Log output keys and shapes on first frame for diagnostics
            if fi == first_fi:
                logger.info("  First frame output keys: %s", sorted(out.keys()))
                for k, v in out.items():
                    if hasattr(v, 'shape'):
                        logger.info("    %s: shape=%s dtype=%s", k, v.shape, v.dtype)
                    elif hasattr(v, '__len__'):
                        logger.info("    %s: len=%d type=%s", k, len(v), type(v).__name__)
                    else:
                        logger.info("    %s: %s", k, type(v).__name__)

            frame_obj_ids = (
                out["object_ids"].tolist() if "object_ids" in out else []
            )
            try:
                frame_boxes = (
                    out["boxes"].cpu().numpy() if "boxes" in out else None
                )
            except Exception as e:
                logger.warning("  Frame %d: failed to extract boxes: %s", fi, e)
                frame_boxes = None
            try:
                frame_masks = (
                    out["masks"].cpu().numpy() if "masks" in out else None
                )
            except Exception as e:
                logger.warning("  Frame %d: failed to extract masks: %s", fi, e)
                frame_masks = None

            visible_oids = set()
            for det_idx, oid in enumerate(frame_obj_ids):
                label = obj_id_to_label.get(oid, f"object_{oid}")
                track_id = f"{label}_{oid}"
                if track_id not in tracks:
                    continue

                try:
                    # ── Extract or derive bbox ──────────────────────────
                    mask_np = None
                    if frame_masks is not None and det_idx < len(frame_masks):
                        m = frame_masks[det_idx]
                        # SAM3 masks can be (1, H, W) or (H, W); squeeze to 2D
                        while m.ndim > 2:
                            m = m[0]
                        mask_np = m.astype(bool)

                    if frame_boxes is not None and det_idx < len(frame_boxes):
                        bbox_raw = frame_boxes[det_idx].tolist()
                    elif mask_np is not None:
                        # Derive bbox from mask if boxes not returned
                        ys, xs = np.where(mask_np)
                        if len(ys) > 0:
                            bbox_raw = [
                                float(xs.min()), float(ys.min()),
                                float(xs.max()), float(ys.max()),
                            ]
                        else:
                            bbox_raw = [0, 0, 0, 0]
                    else:
                        bbox_raw = [0, 0, 0, 0]

                    # Scale bbox back to original resolution
                    bbox = [
                        int(bbox_raw[0] * inv_scale_x),
                        int(bbox_raw[1] * inv_scale_y),
                        int(bbox_raw[2] * inv_scale_x),
                        int(bbox_raw[3] * inv_scale_y),
                    ]
                    cx = (bbox[0] + bbox[2]) / 2.0
                    cy = (bbox[1] + bbox[3]) / 2.0

                    # ── Resize mask to original resolution and encode ───
                    mask_rle = None
                    mask_area = 0
                    if mask_np is not None:
                        try:
                            if inv_scale_x != 1.0 or inv_scale_y != 1.0:
                                h_ds, w_ds = mask_np.shape[:2]
                                orig_w = int(w_ds * inv_scale_x)
                                orig_h = int(h_ds * inv_scale_y)
                                mask_pil = Image.fromarray(
                                    mask_np.astype(np.uint8) * 255
                                ).resize((orig_w, orig_h), Image.NEAREST)
                                mask_np = np.array(mask_pil) > 127
                            mask_area = int(mask_np.sum())
                            mask_rle = _mask_to_rle(mask_np)
                        except Exception as e:
                            logger.warning(
                                "  Frame %d obj %d: mask encoding failed: %s",
                                fi, oid, e,
                            )
                            mask_rle = None
                            mask_area = 0

                    traj_entry = {
                        "frame": fi,
                        "bbox": bbox,
                        "center": [cx, cy],
                        "visible": True,
                    }
                    if mask_rle is not None:
                        traj_entry["mask_rle"] = mask_rle
                        traj_entry["mask_area_px"] = mask_area

                except Exception as e:
                    logger.warning(
                        "  Frame %d obj %d: detection extraction failed: %s",
                        fi, oid, e,
                    )
                    traj_entry = {
                        "frame": fi,
                        "bbox": [0, 0, 0, 0],
                        "center": [0.0, 0.0],
                        "visible": True,
                    }

                tracks[track_id]["trajectory"].append(traj_entry)
                tracks[track_id]["frames_visible"].append(fi)
                if tracks[track_id]["first_seen"] is None:
                    tracks[track_id]["first_seen"] = fi
                tracks[track_id]["last_seen"] = fi
                visible_oids.add(oid)

            # Mark occluded objects
            for oid in all_obj_ids:
                if oid in visible_oids:
                    continue
                label = obj_id_to_label.get(oid, f"object_{oid}")
                track_id = f"{label}_{oid}"
                if track_id not in tracks:
                    continue
                prev = tracks[track_id]["trajectory"]
                last_bbox = prev[-1]["bbox"] if prev else [0, 0, 0, 0]
                last_center = prev[-1]["center"] if prev else [0, 0]
                tracks[track_id]["trajectory"].append({
                    "frame": fi,
                    "bbox": last_bbox,
                    "center": last_center,
                    "visible": False,
                })
                tracks[track_id]["frames_occluded"].append(fi)

        # Set defaults for tracks never seen
        for tid, track in tracks.items():
            if track["first_seen"] is None:
                track["first_seen"] = 0
            if track["last_seen"] is None:
                track["last_seen"] = 0

        # ── Occlusion summary ────────────────────────────────────────────
        occlusion_events = []
        for tid, track in tracks.items():
            occ_frames = track["frames_occluded"]
            if not occ_frames:
                continue
            start = occ_frames[0]
            for i in range(1, len(occ_frames)):
                if occ_frames[i] != occ_frames[i - 1] + 1:
                    occlusion_events.append({
                        "track_id": tid,
                        "start_frame": start,
                        "end_frame": occ_frames[i - 1],
                    })
                    start = occ_frames[i]
            occlusion_events.append({
                "track_id": tid,
                "start_frame": start,
                "end_frame": occ_frames[-1],
            })

        # ── Free GPU-heavy objects before returning ──────────────────────
        del outputs_per_frame
        del inference_session
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

        dt_total = time.perf_counter() - t0_total
        logger.info(
            "track_video finished: %d frame(s), %d track(s), %d occlusion event(s) in %.2fs",
            num_frames, len(tracks), len(occlusion_events), dt_total,
        )
        for tid, track in tracks.items():
            vis = len(track["frames_visible"])
            occ = len(track["frames_occluded"])
            logger.info(
                "  Track '%s' (%s): visible=%d, occluded=%d, last_seen=%d",
                tid, track["label"], vis, occ, track["last_seen"],
            )

        return {
            "num_frames": num_frames,
            "tracks": tracks,
            "occlusion_events": occlusion_events,
        }

    # -- crop extraction --------------------------------------------------

    @staticmethod
    def extract_crops(
        frame: np.ndarray, detections: List[Dict[str, Any]]
    ) -> List[Tuple[Image.Image, str]]:
        """Extract object crops from a frame using bounding boxes."""
        logger.info(
            "extract_crops: %d detection(s), frame %dx%d",
            len(detections), frame.shape[1], frame.shape[0],
        )
        crops = []
        h, w = frame.shape[:2]
        for c_idx, det in enumerate(detections):
            x1, y1, x2, y2 = det["bbox_2d"]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                crop = Image.fromarray(frame[y1:y2, x1:x2])
                crops.append((crop, det["label"]))
                logger.info(
                    "  Crop %d/%d: '%s' — %dx%d px from bbox=%s",
                    c_idx + 1, len(detections), det["label"],
                    x2 - x1, y2 - y1, det["bbox_2d"],
                )
            else:
                logger.warning(
                    "  Crop %d/%d: '%s' — skipped (degenerate bbox=%s)",
                    c_idx + 1, len(detections), det["label"], det["bbox_2d"],
                )
        logger.info("  Extracted %d valid crop(s).", len(crops))
        return crops


# ---- multi-GPU parallel processing -------------------------------------


def _gpu_worker_fn(
    gpu_id: int,
    model_path: str,
    work_items: List[Tuple[str, List[str]]],
    result_dict: dict,
) -> None:
    """Worker function executed in a child process on a specific GPU.

    Parameters
    ----------
    gpu_id : int
        CUDA device ordinal to run on.
    model_path : str
        Path to SAM3 model weights.
    work_items : list of (video_path, text_prompts) tuples
        Videos assigned to this GPU.
    result_dict : multiprocessing.Manager dict
        Shared dict for collecting results keyed by video path.
    """
    worker_logger = logging.getLogger(f"{__name__}.gpu{gpu_id}")
    device = f"cuda:{gpu_id}"
    worker_logger.info(
        "GPU-%d worker starting: %d video(s) on %s", gpu_id, len(work_items), device,
    )

    backend = SAM3Backend(model_path=model_path, device=device)
    backend.load()

    try:
        for idx, (video_path, prompts) in enumerate(work_items):
            t0 = time.perf_counter()
            worker_logger.info(
                "GPU-%d: [%d/%d] Processing '%s' with %d prompt(s) …",
                gpu_id, idx + 1, len(work_items), video_path, len(prompts),
            )
            try:
                result = backend.track_video(video_path, prompts)
                result_dict[video_path] = result
                dt = time.perf_counter() - t0
                worker_logger.info(
                    "GPU-%d: [%d/%d] '%s' done — %d track(s) in %.2fs",
                    gpu_id, idx + 1, len(work_items), video_path,
                    len(result.get("tracks", {})), dt,
                )
            except Exception:
                worker_logger.exception(
                    "GPU-%d: [%d/%d] FAILED on '%s'",
                    gpu_id, idx + 1, len(work_items), video_path,
                )
                result_dict[video_path] = None
                # Reclaim GPU memory after OOM so next video can proceed
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
    finally:
        backend.unload()
        worker_logger.info("GPU-%d worker finished.", gpu_id)


def track_videos_parallel(
    work_items: List[Tuple[str, List[str]]],
    model_path: str | None = None,
    num_gpus: int | None = None,
) -> Dict[str, Any]:
    """Distribute video tracking across all available GPUs.

    Parameters
    ----------
    work_items : list of (video_path, text_prompts)
        Each entry is a video to process with its object prompts.
    model_path : str or None
        Path to SAM3 weights (resolved from config if None).
    num_gpus : int or None
        Number of GPUs to use; defaults to ``torch.cuda.device_count()``.

    Returns
    -------
    dict
        Mapping from video_path to track_video result (or None on failure).
    """
    if model_path is None:
        model_path = str(get_model_dir() / SAM3Backend.LOCAL_DIR)

    available = torch.cuda.device_count()
    if num_gpus is None:
        num_gpus = available
    num_gpus = min(num_gpus, available, len(work_items))

    if num_gpus <= 1:
        # Fall back to single-GPU sequential processing
        logger.info(
            "track_videos_parallel: single-GPU mode (%d available), "
            "processing %d video(s) sequentially.",
            available, len(work_items),
        )
        backend = SAM3Backend(model_path=model_path, device="cuda:0")
        backend.load()
        results: Dict[str, Any] = {}
        try:
            for idx, (vpath, prompts) in enumerate(work_items):
                logger.info(
                    "  [%d/%d] Processing '%s' …", idx + 1, len(work_items), vpath,
                )
                try:
                    results[vpath] = backend.track_video(vpath, prompts)
                except Exception:
                    logger.exception("  FAILED on '%s'", vpath)
                    results[vpath] = None
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
        finally:
            backend.unload()
        return results

    # --- Multi-GPU dispatch ---
    logger.info(
        "track_videos_parallel: distributing %d video(s) across %d GPU(s).",
        len(work_items), num_gpus,
    )

    # Round-robin shard assignment
    shards: List[List[Tuple[str, List[str]]]] = [[] for _ in range(num_gpus)]
    for i, item in enumerate(work_items):
        shards[i % num_gpus].append(item)

    for g in range(num_gpus):
        logger.info("  GPU-%d: %d video(s)", g, len(shards[g]))

    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    result_dict = manager.dict()

    processes: list = []
    t0 = time.perf_counter()
    for gpu_id in range(num_gpus):
        if not shards[gpu_id]:
            continue
        p = mp.Process(
            target=_gpu_worker_fn,
            args=(gpu_id, model_path, shards[gpu_id], result_dict),
        )
        p.start()
        processes.append(p)
        logger.info("  Spawned worker for GPU-%d (pid=%d)", gpu_id, p.pid)

    for p in processes:
        p.join()

    dt = time.perf_counter() - t0
    successes = sum(1 for v in result_dict.values() if v is not None)
    logger.info(
        "track_videos_parallel finished: %d/%d succeeded in %.2fs",
        successes, len(work_items), dt,
    )
    return dict(result_dict)


# ---- utility functions --------------------------------------------------


def _mask_to_rle(mask: np.ndarray) -> Dict[str, Any]:
    """Encode a boolean mask as run-length encoding (RLE).

    Uses vectorised numpy operations (``np.diff``) instead of a
    pixel-by-pixel Python loop.  On a 576×1024 mask the speedup is
    typically 100–500×.
    """
    flat = mask.flatten(order="F").astype(np.uint8)
    n = len(flat)
    if n == 0:
        return {"counts": [], "size": list(mask.shape)}

    # Find positions where the value changes
    diff = np.diff(flat)
    change_idx = np.where(diff != 0)[0] + 1  # +1: index after the change

    # Build run boundaries: [0, change1, change2, ..., n]
    boundaries = np.concatenate(([0], change_idx, [n]))
    runs = np.diff(boundaries).tolist()

    return {"counts": runs, "size": list(mask.shape)}


def _rle_to_mask(rle: Dict[str, Any]) -> np.ndarray:
    """Decode an RLE-encoded mask back to a boolean array."""
    h, w = rle["size"]
    flat = np.zeros(h * w, dtype=bool)
    pos = 0
    val = False
    for run_len in rle["counts"]:
        flat[pos : pos + run_len] = val
        pos += run_len
        val = not val
    return flat.reshape((h, w), order="F")
