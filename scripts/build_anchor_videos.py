#!/usr/bin/env python3
"""
Build the anchor videos that calibrate every scoring metric per segment.

For each original segment two reference "continuations" are written in
exactly the layout a generation run produces (``future_only`` mode:
prepended context frames + future, at the generation fps/resolution, with
a ``{stem}.align.json`` sidecar), so the perception pipeline
(``evaluation.run_tools``) and the scorer (``evaluation.run_scoring
--anchor-role``) treat them like any other cell:

- ``ceiling``      — the original's own future, re-encoded at the
                     generation cadence and size. Scoring it against the
                     original measures the best any continuation could do
                     under the pipeline's own noise.
- ``floor_frozen`` — the last context frame held for the whole future.
                     Scoring it measures what "generate nothing" earns,
                     which several raw metrics reward (min/max ratios,
                     permanence, SSIM).

The third anchor, ``floor_mismatch`` (another segment's generation), needs
no video: ``run_scoring --anchor-role floor_mismatch`` re-pairs existing
generated caches. See ``evaluation/scoring/anchors.py``.

Context/future resampling mirrors the generation runners
(``scripts/generation_alignment.expected_context_frames``): frames are
resampled only when the generation fps is below the segment fps, keeping
the first and last frame.

Usage::

    python scripts/build_anchor_videos.py \\
        --segments-root /path/to/VideoWorldOOD/VideoOOD_segments/oops \\
        --frames-root   /path/to/VideoWorldOOD/VideoOOD/frames/oops \\
        --output-root   /path/to/VideoWorldOOD/anchors \\
        --dataset oops --gen-fps 24 --width 1280 --height 704

then on the GPU host::

    python -m evaluation.run_tools --video-dir <output-root>/ceiling/oops ...
    python -m evaluation.run_tools --video-dir <output-root>/floor_frozen/oops ...
    python -m evaluation.run_scoring --anchor-role ceiling ... --output scores_oops_anchor_ceiling.json
    python -m evaluation.run_scoring --anchor-role floor_frozen ... --output scores_oops_anchor_frozen.json
    python -m evaluation.run_scoring --anchor-role floor_mismatch ... --output scores_oops_anchor_mismatch.json
    python scripts/build_anchors.py --ceiling ... --floor ... --output anchors_oops.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.generation_alignment import (  # noqa: E402
    MODE_FUTURE_ONLY,
    build_align_meta,
    expected_context_frames,
    write_align_sidecar,
)

ROLES = ("ceiling", "floor_frozen")


def resample_indices(n: int, src_fps: float, dst_fps: float) -> List[int]:
    """Frame indices kept when resampling ``n`` frames from src to dst
    fps (identity when dst >= src). Same rule as the generation runners."""
    if n <= 0:
        return []
    if src_fps <= 0 or dst_fps >= src_fps:
        return list(range(n))
    k = expected_context_frames(n, src_fps, dst_fps)
    if k >= n:
        return list(range(n))
    return [int(round(x)) for x in np.linspace(0, n - 1, k)]


def read_frames(path: Path) -> Tuple[List[np.ndarray], float]:
    import cv2  # noqa: PLC0415

    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames: List[np.ndarray] = []
    # grab/retrieve rather than read(): VFR originals hang decord-style
    # seeks but stream fine this way.
    while True:
        ok = cap.grab()
        if not ok:
            break
        ok, frame = cap.retrieve()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


def write_video(path: Path, frames: Sequence[np.ndarray], fps: float,
                size: Optional[Tuple[int, int]]) -> None:
    import cv2  # noqa: PLC0415

    if not frames:
        raise ValueError("no frames to write")
    h, w = frames[0].shape[:2]
    if size:
        w, h = size
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h)
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot open VideoWriter for {path}")
    try:
        for f in frames:
            if f.shape[1] != w or f.shape[0] != h:
                f = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
            writer.write(f)
    finally:
        writer.release()


def find_segment_file(segments_root: Path, stem: str) -> Optional[Path]:
    """``{stem}_{start}p{ms}_{end}p{ms}.mp4`` for a segment stem."""
    direct = segments_root / f"{stem}.mp4"
    if direct.exists():
        return direct
    cands = sorted(segments_root.glob(f"{stem}_*p*_*p*.mp4"))
    return cands[0] if cands else None


def build_one(
    seg_file: Path, meta: dict, out_root: Path, dataset: str,
    gen_fps: float, size: Optional[Tuple[int, int]], roles: Sequence[str],
    overwrite: bool, max_future_frames: Optional[int] = None,
) -> dict:
    frames, probed_fps = read_frames(seg_file)
    seg_fps = float(meta.get("fps") or probed_fps or 0.0)
    if seg_fps <= 0 or not frames:
        raise RuntimeError(f"{seg_file.name}: unreadable (fps={seg_fps}, "
                           f"frames={len(frames)})")
    pnr = int(meta.get("pnr_frame_relative", 0))
    pnr = max(0, min(pnr, len(frames) - 1))
    context = frames[:pnr] if pnr > 0 else frames[:1]
    future = frames[pnr:]
    fps_out = min(gen_fps, seg_fps) if gen_fps > 0 else seg_fps

    ctx_idx = resample_indices(len(context), seg_fps, fps_out)
    fut_idx = resample_indices(len(future), seg_fps, fps_out)
    ctx_rs = [context[i] for i in ctx_idx]
    fut_rs = [future[i] for i in fut_idx]
    # An anchor must span the SAME compared window as the cells it
    # calibrates: a metric averaged over 30 s of future is not the same
    # reference as one over the 10 s the generator actually produced.
    if max_future_frames is not None and max_future_frames > 0:
        fut_rs = fut_rs[: int(max_future_frames)]
    gen_start = len(ctx_rs)
    stem = seg_file.stem
    written = {}
    for role in roles:
        out_path = out_root / role / dataset / seg_file.name
        if out_path.exists() and not overwrite:
            written[role] = "exists"
            continue
        if role == "ceiling":
            clip = ctx_rs + fut_rs
        elif role == "floor_frozen":
            clip = ctx_rs + [ctx_rs[-1]] * len(fut_rs)
        else:
            raise ValueError(role)
        write_video(out_path, clip, fps_out, size)
        align = build_align_meta(
            stem=stem, comparison_mode=MODE_FUTURE_ONLY, gen_start=gen_start,
            gen_fps=fps_out, orig_fps=seg_fps, pnr_frame_relative=pnr,
            source=f"anchor:{role}", exact=True,
        )
        write_align_sidecar(out_path, align)
        written[role] = str(out_path)
    return {
        "stem": stem, "seg_fps": seg_fps, "gen_fps": fps_out,
        "pnr_frame_relative": pnr, "context_frames": gen_start,
        "future_frames": len(fut_rs), "written": written,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segments-root", type=Path, required=True,
                    help="Dir with the original segment mp4s "
                         "(VideoOOD_segments/<dataset>).")
    ap.add_argument("--frames-root", type=Path, required=True,
                    help="Dir with <stem>/metadata.json (pnr_frame_relative, fps).")
    ap.add_argument("--output-root", type=Path, required=True,
                    help="Writes <output-root>/<role>/<dataset>/<seg_file>.mp4 + .align.json")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--gen-fps", type=float, required=True,
                    help="Generation fps of the cells being anchored (Wan 16, Cosmos 24).")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None,
                    help="Generation resolution; omit both to keep the original size.")
    ap.add_argument("--roles", nargs="+", default=list(ROLES), choices=ROLES)
    ap.add_argument("--stems", nargs="*", default=None,
                    help="Only these stems (substring match).")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--future-frames-json", type=Path, default=None,
                    help="JSON {\"future_frames\": {stem: N}} — truncate each "
                         "anchor's future to N frames at the generation fps "
                         "(the cells' compared window; see "
                         "alignment.num_aligned_frames in their reports).")
    ap.add_argument("--only-listed", action="store_true",
                    help="With --future-frames-json: skip stems absent from it.")
    ap.add_argument("--shard", type=str, default=None,
                    help="K/N: process only segment dirs with index %% N == K "
                         "(sorted order) — run N processes in parallel.")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--manifest", type=Path, default=None,
                    help="Write a JSON manifest of what was built.")
    args = ap.parse_args(argv)

    if (args.width is None) != (args.height is None):
        ap.error("--width and --height go together")
    size = (args.width, args.height) if args.width else None

    seg_dirs = sorted(d for d in args.frames_root.iterdir() if d.is_dir()) \
        if args.frames_root.exists() else []
    if not seg_dirs:
        print(f"no segment dirs under {args.frames_root}", file=sys.stderr)
        return 1
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        if not (0 <= k < n):
            ap.error("--shard K/N needs 0 <= K < N")
        seg_dirs = [d for i, d in enumerate(seg_dirs) if i % n == k]
    future_map: Optional[dict] = None
    if args.future_frames_json:
        with open(args.future_frames_json, "r", encoding="utf-8") as f:
            future_map = json.load(f).get("future_frames", {})
    records, failures, skipped = [], [], 0
    done = 0
    for seg_dir in seg_dirs:
        stem = seg_dir.name
        max_fut = None
        if future_map is not None:
            max_fut = future_map.get(stem)
            if max_fut is None and args.only_listed:
                skipped += 1
                continue
        if args.stems and not any(s in stem for s in args.stems):
            continue
        meta_path = seg_dir / "metadata.json"
        if not meta_path.exists():
            failures.append((stem, "no metadata.json"))
            continue
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        seg_file = find_segment_file(args.segments_root, stem)
        if seg_file is None:
            failures.append((stem, "no segment mp4"))
            continue
        try:
            rec = build_one(seg_file, meta, args.output_root, args.dataset,
                            args.gen_fps, size, args.roles, args.overwrite,
                            max_future_frames=max_fut)
        except Exception as e:  # noqa: BLE001
            failures.append((stem, str(e)))
            continue
        records.append(rec)
        done += 1
        if done % 25 == 0:
            print(f"  built {done} segments", file=sys.stderr)
        if args.limit and done >= args.limit:
            break

    print(f"built {len(records)} segments x {len(args.roles)} roles; "
          f"{len(failures)} failures; {skipped} skipped (not listed)")
    for stem, why in failures[:10]:
        print(f"  FAIL {stem}: {why}")
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with open(args.manifest, "w", encoding="utf-8") as f:
            json.dump({"dataset": args.dataset, "gen_fps": args.gen_fps,
                       "size": size, "roles": list(args.roles),
                       "records": records, "failures": failures}, f, indent=2)
    return 0 if records else 1


if __name__ == "__main__":
    sys.exit(main())
