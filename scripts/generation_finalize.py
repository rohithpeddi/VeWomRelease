"""
Media finalization + completion-sidecar contract — TORCH-FREE.

Extracted from run_generation_v2v.py (review round 4) so the
completion/validation logic is testable without the model stack:
this module imports only stdlib + PIL (+ imageio/numpy lazily inside
the functions that encode/decode media).

Completion contract for LOSSLESS_ASSEMBLY_MODELS
------------------------------------------------
1. ``mark_output_in_progress`` runs BEFORE generation: it atomically
   replaces any stale ``.run.json`` with an in-progress record (and
   removes a stale ``.align.json``), so a forced rerun can never pair
   new media with an old completion sidecar, and a crash mid-run
   leaves an output that ``output_is_complete`` rejects.
2. ``finalize_output_video`` runs AFTER generation: single encode of
   [context + generated] at the input resolution → media validation →
   atomic mp4 replace → alignment sidecar → completion sidecar
   (``final_output_complete`` written LAST, atomically). Any failure
   leaves the in-progress record in place — skip_existing regenerates.
3. Every artifact of one run (run sidecar, align sidecar, validation
   record) carries the same ``run_id``, so mixed-provenance outputs
   are detectable.
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from PIL import Image

from scripts.generation_alignment import sidecar_path as align_sidecar_path

# Models routed through the LOSSLESS assembly path (raw in-memory
# frames -> resize -> prepend -> ONE final encode -> validate ->
# atomic replace). wan22_vace/cosmos3_super also declare
# raw_frame_return and can opt in after a regression pass — kept on
# the legacy path for now so paper-era wan outputs stay byte-stable.
LOSSLESS_ASSEMBLY_MODELS = {"ltx25"}

# Models whose outputs carry a `.run.json` completion sidecar — for
# these, skip_existing requires the sidecar's complete marker, so a
# crashed/mislabeled leftover MP4 is regenerated instead of accepted.
# (Models without sidecars keep plain existence checks — demanding
# sidecars from wan/ltx23 would force-regenerate every prior result.)
SIDECAR_MODELS = {"ltx25"}

# In-memory frame budget for FrameSpool before spilling to lossless
# PNGs on disk. 256 frames at 768x512 RGB ≈ 300 MB — the point where
# RAM growth starts to matter on shared nodes.
SPOOL_MEMORY_FRAMES = 256


def new_run_id() -> str:
    """Unique id threading one run's media/align/run metadata together."""
    return uuid.uuid4().hex[:16]


def _atomic_write_json(path: str, obj: dict) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    Path(tmp).write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def mark_output_in_progress(output_path: str, run_id: str,
                            extra: Optional[dict] = None) -> None:
    """Invalidate stale completion state BEFORE generation starts.

    Atomically replaces ``{output}.run.json`` with an in-progress
    record and removes a stale ``.align.json`` — a rerun that crashes
    at any point can then never present old sidecars as describing the
    new media.

    ``extra`` follows the finalizer's protected-key policy: it may
    annotate (model, variant, ...) but never set ``run_id``,
    completion flags, or the other authoritative fields.
    """
    if extra:
        clash = PROTECTED_SIDECAR_KEYS.intersection(extra)
        if clash:
            raise ValueError(
                f"mark_output_in_progress: extra may not override "
                f"authoritative sidecar fields {sorted(clash)}")
    record = {}
    if extra:
        record.update(extra)
    record.update(CONTINUATION_TASK_META)
    record.update({
        "generation_complete": False,
        "final_output_complete": False,
        "in_progress": True,
        "run_id": run_id,
    })
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    _atomic_write_json(str(output_path) + ".run.json", record)
    try:
        os.remove(align_sidecar_path(output_path))
    except OSError:
        pass


# Precise experiment terminology recorded in every completion sidecar
# (the ``v2v/`` directory name and ``mode`` key remain for path/tool
# compatibility — these fields are the authoritative description).
CONTINUATION_TASK_META = {
    "task": "video_continuation",
    "conditioning": "multi_frame_prefix",
    "output_layout": "context_plus_generated_future",
}

# Sidecar fields only finalize_output_video may set — extra_meta that
# tries to override any of them is a caller bug and is REJECTED (a
# clobbered run_id or completion flag would corrupt the audit trail).
PROTECTED_SIDECAR_KEYS = frozenset({
    "run_id",
    "generation_complete",
    "final_output_complete",
    "in_progress",
    "validation",
    "n_generated",
    "n_context_prepended",
    "task",
    "conditioning",
    "output_layout",
})


def output_is_complete(output_path: str, model_name: str) -> bool:
    """skip_existing predicate — FULLY fail-closed for sidecar models.

    Non-sidecar (legacy) models keep plain existence checks. For
    SIDECAR_MODELS an output counts as complete only when EVERY
    condition holds:

    * mp4 exists and is nonempty
    * ``.run.json`` parses, with ``generation_complete`` AND
      ``final_output_complete`` true, ``in_progress`` false/absent,
      and a validation record present
    * ``.align.json`` exists and parses (future-only scoring is
      impossible without it)
    * run and align sidecars carry the SAME nonempty ``run_id``

    Anything less is regenerated — a missing alignment sidecar or a
    mixed-provenance pair must never be silently accepted.
    """
    try:
        if not os.path.exists(output_path) \
                or os.path.getsize(output_path) == 0:
            return False
    except OSError:
        return False
    if model_name not in SIDECAR_MODELS:
        return True
    try:
        run_rec = json.loads(
            Path(str(output_path) + ".run.json").read_text())
        align_rec = json.loads(
            Path(align_sidecar_path(output_path)).read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return False
    if not isinstance(run_rec, dict) or not isinstance(align_rec, dict):
        return False
    run_id = run_rec.get("run_id")
    return bool(
        run_rec.get("generation_complete")
        and run_rec.get("final_output_complete")
        and not run_rec.get("in_progress")
        and isinstance(run_rec.get("validation"), dict)
        and isinstance(run_id, str) and run_id
        and align_rec.get("run_id") == run_id
    )


def validate_final_video(path: str, expected_total: int, fps: int,
                         width: int, height: int) -> dict:
    """Inspect the final media before it may be marked complete.

    Returns the measured facts; raises on any mismatch (frame count,
    fps, dimensions, unreadable first/last frame, zero duration).
    """
    import imageio

    reader = imageio.get_reader(path)
    try:
        meta = reader.get_meta_data()
        actual_fps = float(meta.get("fps", 0.0))
        n = 0
        first = last = None
        for frame in reader:
            if n == 0:
                first = frame
            last = frame
            n += 1
    finally:
        reader.close()

    problems = []
    if n != expected_total:
        problems.append(f"frame count {n} != expected {expected_total}")
    if abs(actual_fps - float(fps)) > 0.51:
        problems.append(f"fps {actual_fps} != expected {fps}")
    if first is None or last is None or n == 0:
        problems.append("no readable frames / zero duration")
    else:
        h, w = first.shape[0], first.shape[1]
        if (w, h) != (width, height):
            problems.append(f"dims {w}x{h} != expected {width}x{height}")
    if problems:
        raise RuntimeError(
            f"final media validation FAILED for {path}: "
            + "; ".join(problems))
    return {"frames": n, "fps": actual_fps,
            "width": width, "height": height}


class FrameSpool:
    """Ordered frame store with a RAM cap and lossless disk spill.

    The first ``max_memory_frames`` frames stay in memory; everything
    beyond spills to PNGs (lossless) under ``spill_dir``. Iteration
    yields PIL images in append order.

    Recovery guarantee (HONEST scope): within a live process, a failed
    finalize can be retried — the spool still holds everything. Across
    a process crash only the SPILLED tail survives on disk; the
    in-memory head is gone, so crashed samples are RERUN (which
    ``output_is_complete`` forces anyway), not resumed. The on-disk
    artifacts exist for forensics, not for byte-exact recovery.
    ``cleanup()`` (with the optional ``cleanup_root``, e.g. the whole
    chunk directory) is explicit, called only after finalize succeeds.
    """

    def __init__(self, spill_dir, max_memory_frames: int =
                 SPOOL_MEMORY_FRAMES):
        self._mem: List[Image.Image] = []
        self._spill_dir = Path(spill_dir)
        self._max_mem = int(max_memory_frames)
        self._n_spilled = 0
        # Optional wider directory (chunk dir) removed by cleanup().
        self.cleanup_root: Optional[Path] = None

    def _spill_path(self, idx: int) -> Path:
        return self._spill_dir / f"frame_{idx:06d}.png"

    def append(self, frame: Image.Image) -> None:
        if len(self._mem) < self._max_mem:
            self._mem.append(frame)
            return
        self._spill_dir.mkdir(parents=True, exist_ok=True)
        idx = self._max_mem + self._n_spilled
        frame.save(self._spill_path(idx), format="PNG")
        self._n_spilled += 1

    def extend(self, frames: Iterable[Image.Image]) -> None:
        for f in frames:
            self.append(f)

    def __len__(self) -> int:
        return len(self._mem) + self._n_spilled

    def __iter__(self):
        for f in self._mem:
            yield f
        for i in range(self._n_spilled):
            with Image.open(self._spill_path(self._max_mem + i)) as im:
                yield im.convert("RGB")

    def trim(self, n: int) -> "FrameSpool":
        """Keep only the first *n* frames (drops spilled files beyond)."""
        if n < 0:
            raise ValueError(f"trim({n})")
        if n <= len(self._mem):
            for i in range(self._n_spilled):
                try:
                    os.remove(self._spill_path(self._max_mem + i))
                except OSError:
                    pass
            self._n_spilled = 0
            self._mem = self._mem[:n]
        else:
            keep_spilled = n - len(self._mem)
            for i in range(keep_spilled, self._n_spilled):
                try:
                    os.remove(self._spill_path(self._max_mem + i))
                except OSError:
                    pass
            self._n_spilled = min(self._n_spilled, keep_spilled)
        return self

    def cleanup(self) -> None:
        self._mem = []
        self._n_spilled = 0
        shutil.rmtree(self._spill_dir, ignore_errors=True)
        if self.cleanup_root is not None:
            shutil.rmtree(self.cleanup_root, ignore_errors=True)


def finalize_output_video(
    gen_frames,
    context_frames: List[Image.Image],
    output_path: str,
    fps: int,
    input_width: int,
    input_height: int,
    chunk_meta: Optional[list] = None,
    extra_meta: Optional[dict] = None,
    align_meta: Optional[dict] = None,
    run_id: Optional[str] = None,
) -> int:
    """SINGLE final encode with atomic replacement.

    Resize generated frames to the input resolution, prepend the real
    context, encode ONCE (``macro_block_size=1`` — the imageio default
    of 16 silently pads 1920x1080 to 1920x1088 and would fail the
    exact-dimension validation) to a unique temp file, validate the
    media, atomically replace the mp4, write the alignment sidecar,
    and LAST atomically write the completion sidecar with
    ``final_output_complete``. Returns gen_start (= number of
    prepended context frames). Any failure removes the temp encode and
    leaves no final flag — skip_existing regenerates.

    ``align_meta`` and ``run_id`` are MANDATORY: a completed output
    without an alignment sidecar cannot be scored (future-only
    evaluation needs gen_start), and without a run id its artifacts
    cannot be proven to belong together.

    ``gen_frames`` may be a list of PIL images or a FrameSpool; it is
    iterated exactly once and never materialized as a second copy.
    """
    import imageio
    import numpy as np

    if align_meta is None:
        raise ValueError(
            "finalize_output_video: align_meta is mandatory — a "
            "completed output without .align.json cannot be scored")
    if not (isinstance(run_id, str) and run_id):
        raise ValueError(
            "finalize_output_video: a nonempty run_id is mandatory "
            "(use new_run_id() + mark_output_in_progress())")
    if extra_meta:
        clash = PROTECTED_SIDECAR_KEYS.intersection(extra_meta)
        if clash:
            raise ValueError(
                f"finalize_output_video: extra_meta may not override "
                f"authoritative sidecar fields {sorted(clash)}")
    if input_width % 2 or input_height % 2:
        # libx264/yuv420p cannot encode odd dimensions even with
        # macro_block_size=1 — fail before wasting an encode.
        raise ValueError(
            f"final output dims {input_width}x{input_height} must be "
            f"even for H.264 (yuv420p)")

    size = (input_width, input_height)
    tmp = f"{output_path}.final.{os.getpid()}.tmp.mp4"
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    try:
        # Writer lifecycle is its own try/finally: a mid-encode
        # failure must still close the FFmpeg subprocess, or the temp
        # file stays locked (Windows) / the process leaks (POSIX) and
        # the cleanup below silently fails.
        writer = imageio.get_writer(tmp, fps=fps, macro_block_size=1)
        try:
            for frame in itertools.chain(context_frames, gen_frames):
                if frame.size != size:
                    frame = frame.resize(size, Image.LANCZOS)
                writer.append_data(np.asarray(frame))
        finally:
            writer.close()

        expected_total = len(context_frames) + len(gen_frames)
        measured = validate_final_video(
            tmp, expected_total, fps, input_width, input_height)

        # Optional metadata first, authoritative fields LAST — extra
        # keys can annotate but never clobber the audit trail (the
        # protected-key check above already rejected collisions).
        sidecar = {}
        if extra_meta:
            sidecar.update(extra_meta)
        if chunk_meta:
            sidecar["chunks"] = chunk_meta
        sidecar.update(CONTINUATION_TASK_META)
        sidecar.update({
            "generation_complete": True,
            "final_output_complete": True,
            "in_progress": False,
            "run_id": run_id,
            "validation": measured,
            "n_context_prepended": len(context_frames),
            "n_generated": len(gen_frames),
            "assembly": "in-memory single encode (lossless handoff)",
        })

        # Completion transaction, in order:
        #   1. media replace (atomic)
        #   2. alignment sidecar (scoring requires it)
        #   3. completion flag (atomic, LAST)
        # A crash at any point leaves final_output_complete unset (the
        # in-progress record from mark_output_in_progress survives), so
        # skip_existing regenerates instead of accepting a partial set.
        os.replace(tmp, output_path)
        record = dict(align_meta)
        record["run_id"] = run_id
        _atomic_write_json(str(align_sidecar_path(output_path)), record)
        _atomic_write_json(str(output_path) + ".run.json", sidecar)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return len(context_frames)
