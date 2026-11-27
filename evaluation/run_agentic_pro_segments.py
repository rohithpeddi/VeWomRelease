#!/usr/bin/env python3
"""
The PRO campaign worker (r0.8): one long-lived process per GPU, segment by segment.

    python -m evaluation.run_agentic_pro_segments --tasks tasks.tsv --run-dir RUN \
        --worker-id 0 --config configs/evaluation/evaluation_pragya.yaml \
        --original-root  $V/VideoWorldOODCache \
        --gen-cache-root $V/ClosedVideoWorldOODCache_fs3 \
        --overlay-root   $V/VideoWorldOODContextCache \
        --video-root     ~/DATASETS/VideoWorldOOD/segments \
        --gen-video-root $V/VideoGeneration/ClosedVideoExtend \
        --backend vllm --batch-size 32 --parallel-videos 4 --n-bank 4

What it changes against ``run_agentic_pro`` (one process per CELL):

* **The judge is loaded once** per worker, not once per cell (vLLM: ~5 min per load).
* **The calibration bank is global** (``calibration.bank_scope: global``): one bank of
  ``--n-bank`` held-out originals per dataset, annotated once under each bank video's own
  participants, then inherited by every segment.  The first worker to reach a dataset builds it
  under a ``mkdir`` lock; the others wait for the file.  Bank videos are drawn from originals that
  are NOT being evaluated, so no segment calibrates its own floor.
* **The four generated videos of a segment run concurrently** (``--parallel-videos``) on threads
  that share the judge through :class:`CoalescingBackend`, so their calls ride one engine batch.
* The segment's ORIGINAL is processed once and shared by its four cells, as before.

Tasks come from ``tasks.tsv`` (``tid ds orig_fps bases cell0..cell3``, cells in the order of
``CELLS``); a task is claimed with an atomic ``mkdir`` and marked ``done`` when every video in it
has a report.  Everything is resumable: a video whose ``report.json`` exists is skipped, and
the original's records are reused through ``reuse_records``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger("agentic_pro.segments")

CELLS: Tuple[Tuple[str, str], ...] = (("detection", "pixverse"), ("detection", "wan2.7"),
                                      ("zero_shot", "pixverse"), ("zero_shot", "wan2.7"))
GEN_FPS = {"pixverse": 24.0, "wan2.7": 30.0}
DS_DIR = {"oops": "OOPS", "captaincook": "CaptainCook"}
BANK_REQUIRED = ("object_tracker", "depth_estimator", "contact_detector", "spatial_relation")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PRO campaign worker: segments x cells, global bank")
    p.add_argument("--tasks", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True,
                   help="claims/, done/, summaries/, logs and (default) the record cache root")
    p.add_argument("--cache-root", type=Path, default=None,
                   help="records root (default <run-dir>/records); SHARED by all workers")
    p.add_argument("--worker-id", type=str, default="0")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--model-dir", type=str, default=None)
    p.add_argument("--model-key", type=str, default="qwen38_27b")
    p.add_argument("--original-root", type=Path, required=True)
    p.add_argument("--gen-cache-root", type=Path, default=None,
                   help="closed tree only: <root>/<setting>/<model>/<ds> (ignored with --cells)")
    p.add_argument("--overlay-root", type=Path, default=None)
    p.add_argument("--video-root", type=Path, required=True)
    p.add_argument("--gen-video-root", type=Path, default=None,
                   help="closed tree only: <root>/<setting>/<model>/<DS>")
    p.add_argument("--cells", type=Path, default=None,
                   help="JSON list of CellSpec (id, model, cache{ds}, videos{ds}, fps, align); "
                        "tasks then carry a JSON {cell_id: [gen ids]} column")
    p.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--parallel-videos", type=int, default=4)
    p.add_argument("--n-bank", type=int, default=4)
    p.add_argument("--max-model-len", type=int, default=32768)
    p.add_argument("--max-skeletons", type=int, default=32,
                   help="caps.l2.max_skeletons: tool skeletons per window prompt after dedup")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--bank-exclude-tasks", type=Path, nargs="*", default=None,
                   help="further task files whose segments must never be bank videos; runs that "
                        "share a records root must exclude the SAME universe or they pick "
                        "different banks and calibrate differently")
    p.add_argument("--max-tasks", type=int, default=0, help="stop after this many tasks (0 = all)")
    p.add_argument("--max-attempts", type=int, default=2,
                   help="retire a task after this many failed attempts by any worker (0 = never)")
    p.add_argument("--only", nargs="*", default=None, help="restrict to these task ids")
    p.add_argument("--set", action="append", default=[], metavar="PATH=VALUE")
    p.add_argument("--log-level", type=str, default="INFO")
    return p


ALIGN_FULL = "full_video"      # generated frame g <-> original frame g (closed extend videos)
ALIGN_SIDECAR = "sidecar"      # `<video>.align.json` decides (open models: future_only)


@dataclass
class CellSpec:
    """One experimental cell: where its caches and videos live, its fps, how it aligns.

    ``cache`` / ``videos`` map a dataset to a directory; a video is ``<videos>/<stem>.mp4``
    (resolved through ``run_agentic_pro._video_for``), and with ``align == "sidecar"`` its
    ``<stem>.align.json`` sits beside it.
    """

    id: str
    model: str
    cache: Dict[str, str]
    videos: Dict[str, str]
    fps: float
    align: str = ALIGN_FULL
    family: str = ""

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CellSpec":
        return cls(str(d["id"]), str(d.get("model", "")), dict(d["cache"]), dict(d["videos"]),
                   float(d["fps"]), str(d.get("align", ALIGN_FULL)), str(d.get("family", "")))


def closed_cells(gen_cache_root: Path, gen_video_root: Path) -> List[CellSpec]:
    """The four closed cells, in the legacy task-column order."""
    return [CellSpec(f"{s}/{m}", m,
                     {ds: str(Path(gen_cache_root) / s / m / ds) for ds in DS_DIR},
                     {ds: str(Path(gen_video_root) / s / m / DS_DIR[ds]) for ds in DS_DIR},
                     GEN_FPS[m], ALIGN_FULL, "closed") for s, m in CELLS]


def load_cells(path: Path) -> List[CellSpec]:
    return [CellSpec.from_dict(d) for d in json.loads(Path(path).read_text(encoding="utf-8"))]


def read_tasks(path: Path, legacy_ids: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """``tid ds orig_fps bases CELLS`` where CELLS is either a JSON ``{cell_id: [gen ids]}``
    (any cells) or, legacy, four comma lists in ``CELLS`` order (the closed tree)."""
    legacy_ids = list(legacy_ids or [f"{s}/{m}" for s, m in CELLS])
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        f = line.rstrip("\n").split("\t")
        if len(f) < 4 or not f[0]:
            continue
        if len(f) >= 5 and f[4].lstrip().startswith("{"):
            cells = {k: [g for g in v if g] for k, v in json.loads(f[4]).items()}
        else:
            cols = (f[4:8] + ["-"] * 4)[:4]
            cells = {legacy_ids[i]: ([] if c in ("", "-") else [g for g in c.split(",") if g])
                     for i, c in enumerate(cols)}
        out.append({"tid": f[0], "ds": f[1],
                    "orig_fps": float(f[2]) if f[2] not in ("", "None") else 30.0,
                    "bases": [b for b in f[3].split(",") if b], "cells": cells})
    return out


def read_sidecar(video: Optional[Path]) -> Optional[Dict[str, Any]]:
    """``<video without .mp4>.align.json`` (resolving a symlinked view to the sidecar BESIDE the
    link, which is where the view directories keep it), or ``None``."""
    if video is None:
        return None
    p = Path(str(video)[:-4] + ".align.json") if str(video).endswith(".mp4") else None
    if p is None or not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def alignment_for(cell: "CellSpec", video: Optional[Path]) -> Tuple[int, int, Optional[str]]:
    """``(orig_pnr_frame, gen_pnr_frame, skip_reason)`` for one generated video.

    ``full_video`` (closed extend): both clocks start together, the whole clip is compared, so
    both PNR frames are 0 — what every closed run so far used.  ``future_only`` (open models): the
    generated mp4 is ``[gen_start copied context frames] + [generated future]`` and generated frame
    ``g`` is original frame ``pnr + (g - gen_start) * orig_fps / gen_fps``
    (`evaluation/scoring/alignment.py`), so the ORIGINAL is annotated from its PNR and the
    GENERATION from ``gen_start``.  Scoring such a video from frame 0 on both sides would compare
    the original's context against the copied context and its future against nothing.
    """
    if cell.align == ALIGN_FULL:
        return 0, 0, None
    side = read_sidecar(video)
    if side is None:
        return 0, 0, "no alignment sidecar (.align.json) beside the generated video"
    mode = str(side.get("comparison_mode") or "")
    if mode == ALIGN_FULL:
        return 0, 0, None
    if mode != "future_only":
        return 0, 0, f"unknown comparison_mode {mode!r}"
    try:
        return int(side["pnr_frame_relative"]), int(side.get("gen_start") or 0), None
    except (KeyError, TypeError, ValueError):
        return 0, 0, "alignment sidecar lacks pnr_frame_relative"


def mp4_fps(path: Optional[Path], default: float = 30.0) -> float:
    """The container frame rate; the bank originals mix 23.98 / 25 / 29.97 / 30."""
    if path is None:
        return default
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        cap.release()
        return round(fps, 3) if fps > 0 else default
    except Exception:                               # noqa: BLE001
        return default


def pick_bank(original_root: Path, ds: str, video_root: Path, exclude_bases: set,
              n: int) -> List[Path]:
    """``n`` held-out originals: all four bank tools present, an mp4 to render grids from, and
    NOT a segment under evaluation (a segment must never calibrate its own floor)."""
    from evaluation.scoring import cache_io
    root = Path(original_root) / ds
    chosen: List[Path] = []
    for d in sorted(root.glob("*_original")):
        base = cache_io.seg_base_of(d.name)
        if base in exclude_bases:
            continue
        if not all((d / f"{t}.json").exists() and (d / f"{t}.json").stat().st_size > 0
                   for t in BANK_REQUIRED):
            continue
        if not list(Path(video_root, ds).glob(f"{base}_*.mp4")):
            continue
        chosen.append(d)
        if len(chosen) >= n:
            break
    return chosen


class Worker:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.run_dir = Path(args.run_dir)
        self.cache_root = Path(args.cache_root or self.run_dir / "records")
        for sub in ("claims", "done", "summaries", "locks"):
            (self.run_dir / sub).mkdir(parents=True, exist_ok=True)
        if args.cells:
            cells = load_cells(args.cells)
        elif args.gen_cache_root and args.gen_video_root:
            cells = closed_cells(args.gen_cache_root, args.gen_video_root)
        else:
            raise SystemExit("pass --cells, or --gen-cache-root and --gen-video-root (closed tree)")
        self.cells: Dict[str, CellSpec] = {c.id: c for c in cells}
        all_tasks = read_tasks(args.tasks)
        self.tasks = all_tasks
        if args.only:
            want = set(args.only)
            self.tasks = [t for t in self.tasks if t["tid"] in want]
        unknown = sorted({cid for t in self.tasks for cid in t["cells"]} - set(self.cells))
        if unknown:
            raise SystemExit(f"tasks name cells with no spec: {unknown[:5]}")
        # every generated segment base under evaluation, per dataset — excluded from the bank
        self.evaluated: Dict[str, set] = {}
        extra: List[Dict[str, Any]] = []
        for p in (getattr(args, "bank_exclude_tasks", None) or []):
            extra.extend(read_tasks(p))
        for t in all_tasks + extra:
            self.evaluated.setdefault(t["ds"], set()).update(t["bases"])
        self._pairs: Dict[Tuple[str, str], Dict[str, str]] = {}
        self._global: Dict[str, Any] = {}
        self.runner = None
        self.coalescer = None
        self._overlay_lock = threading.Lock()      # `overlays_for` memoises its index lazily
        self._failed: set = set()

    # -- setup -----------------------------------------------------------------------------------
    def setup(self) -> None:
        from evaluation.agentic_pro.execution import ExecutionProfile
        from evaluation.agentic_pro.runner import ProConfig, ProRunner, evaluator_version, versions
        from evaluation.run_agentic_pro import _overrides, _root_tag, resolve_model_dir

        a = self.args
        overrides = _overrides(a.set)
        overrides.update({
            "model.batch_size": int(a.batch_size), "model.backend": a.backend,
            "calibration.bank_scope": "global", "calibration.n_bank": int(a.n_bank),
            "runner.parallel_videos": int(a.parallel_videos),
            "caps.l2.max_skeletons": int(a.max_skeletons),
            "inputs.original_root": _root_tag(a.original_root),
            # the TREE the generated caches come from (`_root_tag` of the first cell); an open run
            # and the closed run therefore never share a profile, bank or records directory
            "inputs.generated_root": _root_tag(Path(next(iter(
                next(iter(self.cells.values())).cache.values())))),
            "inputs.cache_overlays": [_root_tag(a.overlay_root)] if a.overlay_root else [],
            "proposers.l1_scan": True})
        profile = ExecutionProfile.load(None, None, overrides)
        model_dir = resolve_model_dir(a.model_dir, a.config)
        self.header = {"evaluator_version": evaluator_version(a.model_key, str(model_dir) if model_dir else None),
                       "execution_profile": profile.profile_hash, "profile_fields": profile.fields(),
                       "versions": versions(a.model_key, str(model_dir) if model_dir else None),
                       "worker": a.worker_id, "host": socket.gethostname(),
                       "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
        logger.info("header %s", json.dumps(self.header, default=str))

        t0 = time.time()
        model = self._load_model(model_dir)
        logger.info("judge loaded in %.1fs (backend=%s)", time.time() - t0, a.backend)
        if a.parallel_videos > 1 and a.backend == "vllm":
            from evaluation.agentic_pro.concurrency import CoalescingBackend
            self.coalescer = CoalescingBackend(model, max_rows=max(a.batch_size * a.parallel_videos, 32))
            model = self.coalescer
        elif a.parallel_videos > 1:
            logger.warning("--parallel-videos > 1 needs per-row seeding (vllm); running videos "
                           "one at a time on the %s backend", a.backend)
            self.args.parallel_videos = 1

        # one overlay root per dataset; `overlays_for` joins on `stem_of`, so a segment is only
        # ever found in its own dataset's root
        overlay_roots = tuple(Path(a.overlay_root) / ds for ds in sorted({t["ds"] for t in self.tasks})
                              if a.overlay_root and (Path(a.overlay_root) / ds).is_dir())
        cfg = ProConfig(cache_root=self.cache_root, model_key=a.model_key,
                        model_dir=str(model_dir) if model_dir else None,
                        video_root=a.video_root, generated_videos=None,
                        cache_overlays=overlay_roots, reuse_records=True)
        self.runner = ProRunner(cfg, profile, model)
        self.settings = self.runner.settings

    def _load_model(self, model_dir: Optional[Path]) -> Any:
        a = self.args
        if model_dir is None:
            raise SystemExit("no model directory: pass --model-dir or --config")
        path = str(Path(model_dir) / a.model_key)
        if a.backend == "vllm":
            from models.vlms.qwen36_vllm import Qwen36VLLMModel
            return Qwen36VLLMModel(path, max_model_len=a.max_model_len,
                                   gpu_memory_utilization=a.gpu_memory_utilization,
                                   max_num_seqs=max(32, a.batch_size))
        from evaluation.run_agentic_pro import _load_model
        return _load_model(a.model_key, Path(model_dir))

    # -- views -----------------------------------------------------------------------------------
    def _view(self, stem: str, vid: str, cache_dir: Path, kind: str, fps: float,
              video_path: Optional[Path], pnr_frame: int = 0) -> Any:
        """`runner.build_view` with an explicit fps and PNR: one worker serves cells at 16-30 fps,
        originals at 23.98-30, and full-video as well as future-only alignment, while
        `ProConfig` holds one of each."""
        from evaluation.agentic_pro.video import VideoView
        seam_s = float((self.settings.get("regions") or {}).get("seam_s", 0.5))
        with self._overlay_lock:
            overlays = self.runner.cfg.overlays_for(Path(cache_dir))
        return VideoView.build(stem, vid, Path(cache_dir), kind=kind, fps=float(fps),
                               pnr_frame=int(pnr_frame), seam_s=seam_s, video_path=video_path,
                               timeline_records=self.runner.cfg.timelines, overlay_dirs=overlays)

    def _pairs_for(self, ds: str, cell: CellSpec) -> Dict[str, str]:
        """generated id -> original dir name, through the repo's own `match_pairs`."""
        key = (ds, cell.id)
        if key not in self._pairs:
            from evaluation.scoring import cache_io
            o_ids = cache_io.discover_videos(Path(self.args.original_root) / ds)
            g_ids = cache_io.discover_videos(Path(cell.cache.get(ds, "/nonexistent")))
            self._pairs[key] = {g: o for o, g in cache_io.match_pairs(o_ids, g_ids)}
        return self._pairs[key]

    # -- the global bank ---------------------------------------------------------------------------
    def global_bank(self, ds: str, wait: bool = True) -> Any:
        """The dataset's frozen global calibration; builds it under a lock if nobody has.

        ``wait=False`` returns ``None`` instead of blocking when ANOTHER worker holds the lock, so
        the caller can score a different dataset meanwhile (first GPU run: six of eight GPUs sat
        idle for 12 min waiting on the CaptainCook bank while Oops tasks were queued)."""
        if ds in self._global:
            return self._global[ds]
        from evaluation.run_agentic_pro import _video_for
        a = self.args
        dirs = pick_bank(a.original_root, ds, a.video_root, self.evaluated.get(ds, set()), a.n_bank)
        if len(dirs) < a.n_bank:
            logger.warning("dataset %s: only %d held-out bank originals found (wanted %d)",
                           ds, len(dirs), a.n_bank)
        views = []
        for d in dirs:
            mp4 = _video_for(d, Path(a.video_root) / ds)
            views.append(self._view(f"bank:{d.name}", d.name, d, "original", mp4_fps(mp4), mp4))
        key = self.runner.global_bank_key(ds, views)
        thr = self.runner.load_global_bank(key)
        lock = self.run_dir / "locks" / f"bank_{key}"
        while thr is None:
            try:
                lock.mkdir()
            except FileExistsError:
                if not wait:
                    return None
                logger.info("global bank %s is being built by another worker; waiting", key)
                time.sleep(30)
                thr = self.runner.load_global_bank(key)
                continue
            try:
                (lock / "owner").write_text(f"{a.worker_id} {socket.gethostname()} {time.ctime()}")
                t0 = time.time()
                logger.info("building global bank %s from %s", key, [d.name for d in dirs])
                thr = self.runner.global_bank(key, views)
                logger.info("global bank %s built in %.1fs", key, time.time() - t0)
            except BaseException:
                # release so another worker can retry; a half-built bank is never written
                import shutil
                shutil.rmtree(lock, ignore_errors=True)
                raise
        self._global[ds] = thr
        return thr

    # -- one segment -------------------------------------------------------------------------------
    def run_segment(self, task: Dict[str, Any], base: str) -> Dict[str, Any]:
        from evaluation.run_agentic_pro import _video_for
        from evaluation.scoring import cache_io
        a, ds, runner = self.args, task["ds"], self.runner
        gthr = self.global_bank(ds)
        min_future = float((self.settings.get("regions") or {}).get("min_future_s", 1.0))
        seg: Dict[str, Any] = {"base": base, "ds": ds, "task": task["tid"], "videos": [],
                               "worker": a.worker_id, "started": time.time(), "originals": {}}
        # every (cell, generated id) of this segment, with its alignment resolved BEFORE any GPU
        # work, so a video that cannot be aligned is listed rather than scored on the wrong clock
        jobs: List[Dict[str, Any]] = []
        for cid, ids in task["cells"].items():
            cell = self.cells[cid]
            pairs = self._pairs_for(ds, cell)
            for gid in ids:
                if cache_io.seg_base_of(gid) != base:
                    continue
                row: Dict[str, Any] = {"video_id": gid, "cell": cid, "model": cell.model,
                                       "setting": cid.rsplit("/", 1)[0] if "/" in cid else cid}
                if gid not in pairs:
                    seg["videos"].append({**row, "skipped": "no original paired"})
                    continue
                gdir = Path(cell.cache[ds]) / gid
                gvid = _video_for(gdir, Path(cell.videos[ds]))
                pnr_o, pnr_g, why = alignment_for(cell, gvid)
                if why:
                    seg["videos"].append({**row, "skipped": why})
                    continue
                jobs.append({**row, "_cell": cell, "_gdir": gdir, "_gvid": gvid,
                             "_orig": pairs[gid], "pnr_orig": pnr_o, "pnr_gen": pnr_g,
                             "_stem": cache_io.stem_of(gid)})
        if not jobs:
            seg["error"] = seg.get("error") or ("no pairs" if not seg["videos"] else None)
            seg["wall_s"] = 0.0
            return seg

        # one ORIGINAL per (stem, original PNR): closed (`__ext`) and open stems differ, and the
        # original's annotatable span depends on its PNR, so its records are keyed by both
        groups: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
        for j in jobs:
            groups.setdefault((j["_stem"], j["pnr_orig"]), []).append(j)
        stems = {}
        for (stem, pnr_o) in groups:
            if stem in stems and stems[stem] != pnr_o:
                logger.warning("%s: cells disagree on the original's PNR (%d vs %d); the second "
                               "group reuses the first's records", stem, stems[stem], pnr_o)
            stems.setdefault(stem, pnr_o)

        t0 = time.time()
        width = max(1, int(a.parallel_videos))
        for (stem, pnr_o), members in groups.items():
            orig_dir = Path(a.original_root) / ds / members[0]["_orig"]
            t1 = time.time()
            orig_view = self._view(stem, "original", orig_dir, "original", task["orig_fps"],
                                   _video_for(orig_dir, Path(a.video_root) / ds), pnr_frame=pnr_o)
            orig_future = (orig_view.n_frames - pnr_o) / max(orig_view.fps, 1e-6)
            if orig_future < min_future:
                for m in members:
                    seg["videos"].append({k: v for k, v in m.items() if not k.startswith("_")}
                                         | {"skipped": f"original future {orig_future:.2f}s < {min_future}s"})
                continue
            pset, thr = runner.bootstrap(stem, orig_view, [], global_thr=gthr)
            orig_rec = runner.process_video(stem, orig_view, pset, thr)
            runner.write_video(stem, orig_rec)
            seg["originals"][f"{stem}@{pnr_o}"] = round(time.time() - t1, 1)
            logger.info("%s: original done in %.1fs (pnr %d)", stem, time.time() - t1, pnr_o)

            def one(job: Dict[str, Any], stem=stem, orig_rec=orig_rec, pset=pset, thr=thr) -> Dict[str, Any]:
                cell = job["_cell"]
                row = {k: v for k, v in job.items() if not k.startswith("_")}
                t2 = time.time()
                if runner.layout.report_path(stem, job["video_id"]).exists():
                    return {**row, "skipped": "report exists"}
                try:
                    gview = self._view(stem, job["video_id"], job["_gdir"], "generated", cell.fps,
                                       job["_gvid"], pnr_frame=job["pnr_gen"])
                    gen_future = (gview.n_frames - job["pnr_gen"]) / max(gview.fps, 1e-6)
                    row["gen_future_s"] = round(gen_future, 3)
                    if gen_future < min_future:
                        return {**row, "skipped": f"generated future {gen_future:.2f}s < {min_future}s"}
                    rep = runner.run_pair(stem, orig_rec, gview, pset, thr, generator=cell.model)
                    pv, pp = rep.get("per_video") or {}, rep.get("per_pair") or {}
                    row.update(
                        anomaly_quality=pv.get("anomaly_quality"),
                        semantic_fidelity=pp.get("semantic_fidelity"),
                        verdict=(pp.get("verdict") or {}).get("outcome"),
                        coverage=rep.get("coverage"), has_video=job["_gvid"] is not None)
                except Exception as e:              # noqa: BLE001 — one bad video is not a segment
                    logger.exception("%s failed", job["video_id"])
                    row["error"] = f"{type(e).__name__}: {e}"
                row["wall_s"] = round(time.time() - t2, 1)
                logger.info("%s [%s] done in %.1fs", job["video_id"], cell.id, row["wall_s"])
                return row

            if width == 1:
                seg["videos"].extend(one(j) for j in members)
            else:
                with ThreadPoolExecutor(max_workers=width, thread_name_prefix="video") as pool:
                    seg["videos"].extend(pool.map(one, members))
        seg["original_s"] = round(sum(seg["originals"].values()), 1)
        seg["wall_s"] = round(time.time() - t0, 1)
        seg["mllm"] = (runner.model.usage() if runner.model is not None else {})
        if self.coalescer is not None:
            seg["engine"] = self.coalescer.stats()
        return seg

    # -- the loop ----------------------------------------------------------------------------------
    def _attempts(self, tid: str) -> int:
        """Failed attempts at ``tid`` recorded by any worker, in any job."""
        fdir = self.run_dir / "failed" / tid
        return sum(1 for _ in fdir.iterdir()) if fdir.is_dir() else 0

    def _next_task(self) -> Optional[Dict[str, Any]]:
        """The first unclaimed task whose dataset has a bank (building one if none is being
        built).  Blocks on a bank only when every remaining task needs one someone else is
        building; ``None`` when nothing is left."""
        max_attempts = int(getattr(getattr(self, "args", None), "max_attempts", 2) or 0)
        while True:
            open_tasks = [t for t in self.tasks
                          if t["tid"] not in self._failed
                          and not (self.run_dir / "done" / t["tid"]).exists()
                          and not (self.run_dir / "claims" / t["tid"]).exists()
                          and not (max_attempts and self._attempts(t["tid"]) >= max_attempts)]
            if not open_tasks:
                return None
            # one bank probe per dataset per pass: a probe rebuilds the bank views (~7 s), and
            # probing once per TASK kept 14 GPUs cycling through 66 CaptainCook tasks for ~8 min
            # before they reached a dataset they could score (open t1, 2026-09-24)
            blocked: Set[str] = set()
            for task in open_tasks:
                if task["ds"] in blocked:
                    continue
                # the bank OUTSIDE any try: if it cannot be built, nothing this worker would score
                # is calibrated, and failing task after task would only burn through the queue
                if self.global_bank(task["ds"], wait=False) is None:
                    blocked.add(task["ds"])
                    continue
                try:
                    (self.run_dir / "claims" / task["tid"]).mkdir()
                except FileExistsError:
                    continue
                return task
            logger.info("every open task needs a bank another worker is building; waiting")
            time.sleep(30)

    def run(self) -> int:
        self.setup()
        n_done = 0
        while True:
            task = self._next_task()
            if task is None:
                break
            tid = task["tid"]
            (self.run_dir / "claims" / tid / "owner").write_text(
                f"{self.args.worker_id} {socket.gethostname()} {os.environ.get('CUDA_VISIBLE_DEVICES')} {time.ctime()}")
            logger.info("=== task %s (%s, %d segments)", tid, task["ds"], len(task["bases"]))
            ok = True
            for base in task["bases"]:
                try:
                    seg = self.run_segment(task, base)
                except Exception as e:              # noqa: BLE001
                    logger.exception("segment %s failed", base)
                    seg = {"base": base, "task": tid, "error": f"{type(e).__name__}: {e}"}
                    ok = False
                ok = ok and not any(v.get("error") for v in seg.get("videos", []))
                (self.run_dir / "summaries" / f"{base}.json").write_text(
                    json.dumps({**self.header, **seg}, indent=1, default=str), encoding="utf-8")
            if ok:
                (self.run_dir / "done" / tid).write_text(time.ctime())
            else:
                # released for ANOTHER worker to retry; this one does not take it again.  The
                # attempt is recorded on disk, so a deterministic failure is retired after
                # --max-attempts workers instead of being re-run by every worker of every job
                # (one CaptainCook video cost 47 GPU-min per retry, 2026-09-24)
                import shutil
                self._failed.add(tid)
                fdir = self.run_dir / "failed" / tid
                fdir.mkdir(parents=True, exist_ok=True)
                (fdir / f"{self.args.worker_id}.{int(time.time())}").write_text(time.ctime())
                shutil.rmtree(self.run_dir / "claims" / tid, ignore_errors=True)
            n_done += 1
            if self.args.max_tasks and n_done >= self.args.max_tasks:
                break
        if self.coalescer is not None:
            self.coalescer.close()
        logger.info("worker %s finished: %d tasks", self.args.worker_id, n_done)
        return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, str(args.log_level).upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(threadName)s %(name)s: %(message)s")
    return Worker(args).run()


if __name__ == "__main__":
    sys.exit(main())
