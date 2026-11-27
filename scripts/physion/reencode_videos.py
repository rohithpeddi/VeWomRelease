#!/usr/bin/env python
"""Re-encode Physion clips once to the training resolution and frame rate (§2.7).

Training samples every clip at ``f_s = 8`` fps (all Physion clips are <= 8 s) at <= 448x256
pixels.  Decoding the 1080p/720p originals for every step of every epoch spends CPU the node
does not have (one of the two allocations has 4 cores for 8 GPUs), so this writes each clip ONCE
with frame ``k`` sampled at source time ``k / 8`` and stamped at exactly ``k / 8`` s.  The
trainer's sampler (``decode_video``) then lands on stored frames exactly, so the re-encoded
clip gives the same frames and the same clock as decoding the original.

Aspect ratio is kept (``target_size``); every generator is written at the same fps, so the
re-encode does not introduce a per-generator frame-rate signal (§2.1).

    python scripts/physion/reencode_videos.py --src ~/DATASETS/Physion-Eval/videos \
        --dst ~/OUTPUTS/PhysionFT/videos_448x256_8fps --workers 96
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path
from typing import Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.physics.sft_qwen3vl import target_size  # noqa: E402

FPS = 8
MAX_PIXELS = 114688


def reencode(job: Tuple[str, str]) -> Tuple[str, str, int, float]:
    src, dst = job
    import av                                               # noqa: PLC0415
    out = Path(dst)
    if out.exists() and out.stat().st_size > 0:
        return src, "exists", 0, 0.0
    tmp = out.with_suffix(".tmp.mp4")
    try:
        with av.open(src) as container:
            stream = container.streams.video[0]
            frames = [(float(f.time), f) for f in container.decode(stream) if f.time is not None]
        if not frames:
            return src, "no_frames", 0, 0.0
        t0 = frames[0][0]
        times = [t - t0 for t, _ in frames]
        duration = times[-1] + (times[-1] - times[-2] if len(times) > 1 else 1.0 / 30)
        n = max(2, int(duration * FPS))
        w, h = target_size(frames[0][1].width, frames[0][1].height, MAX_PIXELS)
        with av.open(str(tmp), mode="w") as oc:
            vs = oc.add_stream("libx264", rate=FPS)
            vs.width, vs.height, vs.pix_fmt = w, h, "yuv420p"
            vs.time_base = Fraction(1, FPS)
            vs.options = {"crf": "18", "preset": "veryfast", "g": str(FPS)}
            j = 0
            for k in range(n):
                t = k / float(FPS)
                while j + 1 < len(times) and abs(times[j + 1] - t) <= abs(times[j] - t):
                    j += 1
                img = frames[j][1].reformat(width=w, height=h, format="yuv420p")
                img.pts = k
                img.time_base = Fraction(1, FPS)
                for pkt in vs.encode(img):
                    oc.mux(pkt)
            for pkt in vs.encode():
                oc.mux(pkt)
        tmp.rename(out)
        return src, "ok", n, duration
    except Exception as exc:                                 # reported, not raised
        if tmp.exists():
            tmp.unlink()
        return src, "error: %s" % exc, 0, 0.0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args(argv)
    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    jobs = [(str(p), str(dst / p.name)) for p in sorted(src.glob("*.mp4"))]
    t = time.time()
    stats = {"ok": 0, "exists": 0, "failed": []}
    durations = {}
    with Pool(args.workers) as pool:
        for i, (s, status, n, dur) in enumerate(pool.imap_unordered(reencode, jobs, chunksize=4)):
            if status in ("ok", "exists"):
                stats[status] += 1
                if dur:
                    durations[Path(s).stem] = round(dur, 3)
            else:
                stats["failed"].append((s, status))
            if (i + 1) % 500 == 0:
                print("%d/%d  %.0fs" % (i + 1, len(jobs), time.time() - t), flush=True)
    with open(dst / "reencode_report.json", "w", encoding="utf-8") as f:
        json.dump({"fps": FPS, "max_pixels": MAX_PIXELS, "stats": stats,
                   "seconds": round(time.time() - t, 1)}, f, indent=2)
    with open(dst / "durations.json", "w", encoding="utf-8") as f:
        json.dump(durations, f)
    print("DONE ok=%d exists=%d failed=%d in %.0fs" % (stats["ok"], stats["exists"],
                                                        len(stats["failed"]), time.time() - t))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
