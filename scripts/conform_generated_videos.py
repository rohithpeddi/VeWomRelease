"""Conform generated videos to their paired original segment's shape.

The paper_ablation generation left outputs at the model's native 832x480
while the original segments vary (oops: mostly 1280x720 with odd widths,
captaincook: 640x360).  Scoring compares pixel-space quantities between
the two sides, so the generated videos must be stretch-resized back to
each segment's native W x H — the exact inverse of the stretch applied to
the context frames at generation time (``_prepend_input_frames``).

Same-folder staged workflow (safe against the recursive ``**/*.mp4``
video discovery in evaluation.run_tools — staged/quarantined files use
non-video extensions so they are never picked up):

  1. ``--mode stage``    write ``<stem>.mp4.staging`` next to each video
  2. ``--mode verify``   check every staged file (shape, frames, decode)
  3. ``--mode swap``     ``<stem>.mp4`` -> ``<stem>.mp4.old832`` and
                         ``<stem>.mp4.staging`` -> ``<stem>.mp4``
  4. ``--mode cleanup``  delete ``*.mp4.old832`` quarantines (run only
                         after scoring has been validated)

``.chunks_*`` generation intermediates are skipped entirely: their stems
never pair with an original segment, so they are not scored and there is
no reason to spend GPU time re-evaluating them.

Sidecars (``{stem}_prompts.json``, ``{stem}.align.json``) never move —
the resized video keeps the exact original path, so cache keys
(md5 of the resolved path) and sidecar lookups are unchanged.

Example (Cluster):
  python scripts/conform_generated_videos.py \
      --generation-root ~/OUTPUTS/VideoGeneration/paper_ablation \
      --originals-root ~/DATASETS/VideoWorldOOD/segments \
      --mode stage --workers 16
"""

from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from os import close as os_close
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configs.setting_aliases import normalize_setting  # noqa: E402

DATASETS = ("oops", "captaincook")


# ---------------------------------------------------------------------------
# Original-segment lookup
# ---------------------------------------------------------------------------

def _segment_base(stem: str) -> str:
    """Strip the ``_<start>p<ms>_<end>p<ms>`` time-window suffix if present.

    ``ood_oops_10002_seg0_1p680_4p210`` -> ``ood_oops_10002_seg0``
    """
    parts = stem.split("_")
    if (
        len(parts) >= 2
        and "p" in parts[-1]
        and "p" in parts[-2]
        and parts[-1].replace("p", "").isdigit()
        and parts[-2].replace("p", "").isdigit()
    ):
        return "_".join(parts[:-2])
    return stem


def find_original(originals_dir: Path, stem: str) -> Optional[Path]:
    """Locate the original segment for a generated stem.

    Mirrors run_tools' pixel-metrics lookup: exact stem first, then the
    segment base with any time window, then the bare base.
    """
    direct = originals_dir / f"{stem}.mp4"
    if direct.exists():
        return direct
    base = _segment_base(stem)
    matches = sorted(originals_dir.glob(f"{base}_*.mp4"))
    if len(matches) == 1:
        return matches[0]
    exact_base = originals_dir / f"{base}.mp4"
    if exact_base.exists():
        return exact_base
    if matches:
        # Ambiguous — prefer the exact-stem prefix if one exists.
        for m in matches:
            if m.stem == stem:
                return m
        return matches[0]
    return None


# ---------------------------------------------------------------------------
# Probing / resize workers
# ---------------------------------------------------------------------------

def probe(path: Path) -> Tuple[int, int, float, int]:
    """(width, height, fps, num_frames) of a video."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    return w, h, fps, n


def _stage_one(job: Tuple[str, str, int, int, int]) -> Dict:
    """Resize one video to (target_w, target_h) -> ``<src>.staging``.

    The encode goes to a ``.mp4``-suffixed temp file OUTSIDE the video
    tree (imageio selects its writer by extension, and a temp .mp4 inside
    the tree would be picked up by run_tools' recursive discovery), then
    is moved to the ``.staging`` name.
    """
    src_s, dst_s, target_w, target_h, quality = job
    src, dst = Path(src_s), Path(dst_s)
    import shutil
    import tempfile

    import cv2
    import imageio
    import numpy as np
    from PIL import Image

    tmp_path: Optional[str] = None
    try:
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            return {"src": src_s, "status": "error", "detail": "cannot open"}
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 16.0)
        frames: List[np.ndarray] = []
        try:
            while True:
                ok = cap.grab()
                if not ok:
                    break
                ok, bgr = cap.retrieve()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if rgb.shape[1] != target_w or rgb.shape[0] != target_h:
                    pil = Image.fromarray(rgb).resize(
                        (target_w, target_h), Image.LANCZOS,
                    )
                    rgb = np.asarray(pil)
                frames.append(rgb)
        finally:
            cap.release()
        if not frames:
            return {"src": src_s, "status": "error", "detail": "0 frames"}

        # macro_block_size=1 keeps the exact target dimensions (the default
        # of 16 silently pads/resizes to multiples of 16, e.g. 404 -> 416).
        fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
        os_close(fd)
        writer = imageio.get_writer(
            tmp_path, fps=int(round(fps)) or 16,
            macro_block_size=1, quality=quality,
        )
        try:
            for f in frames:
                writer.append_data(f)
        finally:
            writer.close()
        shutil.move(tmp_path, str(dst))
        tmp_path = None
        return {
            "src": src_s, "status": "ok",
            "n_frames": len(frames), "shape": [target_w, target_h],
        }
    except Exception as e:  # keep the pool alive on any per-video failure
        for leftover in (tmp_path, str(dst)):
            try:
                if leftover and Path(leftover).exists():
                    Path(leftover).unlink()
            except OSError:
                pass
        return {"src": src_s, "status": "error", "detail": repr(e)}


# ---------------------------------------------------------------------------
# Cell / video discovery
# ---------------------------------------------------------------------------

def iter_cell_videos(
    generation_root: Path, datasets: List[str], cells: Optional[List[str]],
) -> List[Tuple[Path, str, str]]:
    """``cell`` layout: ``<cond>/<variant>/1/<dataset>/<segment_stem>.mp4``.

    Returns ``[(video_path, dataset, original_stem)]``; here the generated
    filename IS the segment stem. ``.chunks_*`` intermediates are skipped
    (non-recursive glob).
    """
    out: List[Tuple[Path, str, str]] = []
    for cell_dir in sorted(generation_root.glob("*/*/1/*")):
        if not cell_dir.is_dir():
            continue
        ds = cell_dir.name
        if ds not in datasets:
            continue
        rel = "/".join(cell_dir.parts[-4:-2])  # cond/variant
        # pre-rename trees spell the baseline arm "cinematic"
        if cells and normalize_setting(rel) not in {normalize_setting(c) for c in cells}:
            continue
        for mp4 in sorted(cell_dir.glob("*.mp4")):
            out.append((mp4, ds, mp4.stem))
    return out


def iter_segment_videos(
    generation_root: Path, datasets: List[str], cells: Optional[List[str]],
) -> List[Tuple[Path, str, str]]:
    """``segment`` layout: ``<dataset>/<segment_stem>/<variant>.mp4``.

    Used by the plugin-ablation trees, where each segment directory holds
    one clip per plugin variant. The generated filename is the VARIANT
    (``baseline.mp4`` …), so the segment stem — and therefore the paired
    original — comes from the parent directory name instead.
    ``--cells`` filters on variant name here.
    """
    out: List[Tuple[Path, str, str]] = []
    for ds in sorted(datasets):
        ds_dir = generation_root / ds
        if not ds_dir.is_dir():
            continue
        for seg_dir in sorted(ds_dir.iterdir()):
            if not seg_dir.is_dir() or seg_dir.name.startswith("."):
                continue
            for mp4 in sorted(seg_dir.glob("*.mp4")):
                if cells and mp4.stem not in cells:
                    continue
                out.append((mp4, ds, seg_dir.name))
    return out


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def mode_stage(args, videos: List[Tuple[Path, str, str]]) -> int:
    jobs: List[Tuple[str, str, int, int, int]] = []
    skipped_done = skipped_conformed = missing_orig = 0
    skipped_inflight = skipped_unreadable = 0
    orig_shape_cache: Dict[str, Tuple[int, int]] = {}
    now = time.time()
    min_age_s = max(0.0, args.min_age_minutes * 60.0)

    for mp4, ds, orig_stem in videos:
        staging = mp4.with_name(mp4.name + ".staging")
        # In-flight guard: generation may still be writing into this tree.
        # A clip whose mtime is younger than --min-age-minutes may be a
        # partially written file; conforming it would bake in a truncation.
        try:
            if min_age_s and (now - mp4.stat().st_mtime) < min_age_s:
                skipped_inflight += 1
                continue
        except OSError:
            skipped_unreadable += 1
            continue
        orig = find_original(args.originals_root / ds, orig_stem)
        if orig is None:
            missing_orig += 1
            print(f"  MISSING-ORIGINAL {ds}/{orig_stem} ({mp4.name})")
            continue
        key = str(orig)
        if key not in orig_shape_cache:
            ow, oh, _, _ = probe(orig)
            orig_shape_cache[key] = (ow, oh)
        ow, oh = orig_shape_cache[key]
        if ow <= 0 or oh <= 0:
            missing_orig += 1
            print(f"  BAD-ORIGINAL-PROBE {ds}/{mp4.name} ({orig.name})")
            continue
        gw, gh, _, gn = probe(mp4)
        if gw <= 0 or gh <= 0 or gn <= 0:
            # Undecodable / zero-frame: almost always a half-written file
            # from an in-progress generation run. Leave it alone.
            skipped_unreadable += 1
            continue
        if (gw, gh) == (ow, oh):
            # Already at the original shape — this is also how a clip
            # swapped by an earlier run is recognised, which is why the
            # shape check is authoritative rather than the presence of a
            # quarantine file: generation is still running, and a clip
            # REgenerated after being swapped is padded again even though
            # its <name>.padded still exists. Keying off the quarantine
            # would silently leave those unconformed.
            skipped_conformed += 1
            continue
        if staging.exists() and not args.restage:
            skipped_done += 1
            continue
        jobs.append((str(mp4), str(staging), ow, oh, args.quality))

    print(
        f"stage: {len(jobs)} to resize, {skipped_done} already staged/"
        f"swapped, {skipped_conformed} already conformed, "
        f"{missing_orig} missing originals, "
        f"{skipped_inflight} in-flight (<{args.min_age_minutes}min), "
        f"{skipped_unreadable} unreadable/0-frame"
    )
    if args.dry_run or not jobs:
        return 0 if missing_orig == 0 else 1

    errors = 0
    with Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_stage_one, jobs), 1):
            if res["status"] != "ok":
                errors += 1
                print(f"  ERROR {res['src']}: {res.get('detail')}")
            if i % 200 == 0 or i == len(jobs):
                print(f"  staged {i}/{len(jobs)} ({errors} errors)", flush=True)
    return 1 if (errors or missing_orig) else 0


def mode_verify(args, videos: List[Tuple[Path, str, str]]) -> int:
    checked = ok = 0
    problems: List[str] = []
    for mp4, ds, orig_stem in videos:
        staging = mp4.with_name(mp4.name + ".staging")
        old = mp4.with_name(mp4.name + args.quarantine_suffix)
        if not staging.exists():
            continue  # not staged (already swapped, conformed, or missing)
        checked += 1
        orig = find_original(args.originals_root / ds, orig_stem)
        if orig is None:
            problems.append(f"{ds}/{orig_stem}: no original to verify against")
            continue
        ow, oh, _, _ = probe(orig)
        sw, sh, _, sn = probe(staging)
        # Source frame count: the not-yet-swapped mp4 (or the quarantined one)
        src = mp4 if not old.exists() else old
        _, _, _, gn = probe(src)
        if (sw, sh) != (ow, oh):
            problems.append(
                f"{ds}/{orig_stem}/{mp4.name}: staged {sw}x{sh} "
                f"!= original {ow}x{oh}"
            )
        elif sn != gn:
            problems.append(
                f"{ds}/{orig_stem}/{mp4.name}: staged {sn} frames "
                f"!= source {gn}"
            )
        else:
            ok += 1
    print(f"verify: {ok}/{checked} staged files OK, {len(problems)} problems")
    for p in problems[:50]:
        print(f"  PROBLEM {p}")
    return 1 if problems else 0


def mode_swap(args, videos: List[Tuple[Path, str, str]]) -> int:
    swapped = skipped = 0
    for mp4, _ds, _stem in videos:
        staging = mp4.with_name(mp4.name + ".staging")
        old = mp4.with_name(mp4.name + args.quarantine_suffix)
        if not staging.exists():
            skipped += 1
            continue
        if args.dry_run:
            swapped += 1
            continue
        if not old.exists():
            mp4.rename(old)
        staging.rename(mp4)
        swapped += 1
    print(f"swap: {swapped} swapped, {skipped} without staged file")
    return 0


def mode_cleanup(args, videos: List[Tuple[Path, str, str]]) -> int:
    removed = 0
    for mp4, _ds, _stem in videos:
        for suffix in (args.quarantine_suffix, ".staging"):
            leftover = mp4.with_name(mp4.name + suffix)
            if leftover.exists():
                if not args.dry_run:
                    leftover.unlink()
                removed += 1
    print(f"cleanup: {removed} quarantine/staging files removed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--generation-root", type=Path, required=True)
    ap.add_argument("--originals-root", type=Path, required=True,
                    help="Root containing <dataset>/<segment>.mp4 originals")
    ap.add_argument("--mode", required=True,
                    choices=["stage", "verify", "swap", "cleanup"])
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--layout", default="cell", choices=["cell", "segment"],
                    help="cell: <cond>/<variant>/1/<ds>/<stem>.mp4 "
                         "(anticipation_guided, paper_ablation). "
                         "segment: <ds>/<stem>/<variant>.mp4 "
                         "(plugin_ablation trees).")
    ap.add_argument("--cells", nargs="*", default=None,
                    help="cell layout: restrict to cond/variant, e.g. "
                         "anticipation_text/baseline. segment layout: "
                         "restrict to variant names, e.g. baseline tedio.")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quality", type=int, default=8,
                    help="imageio/ffmpeg quality 0-10 (default 8)")
    ap.add_argument("--min-age-minutes", type=float, default=10.0,
                    help="Skip clips modified more recently than this — "
                         "guards against conforming half-written files "
                         "while generation is still running. 0 disables.")
    ap.add_argument("--quarantine-suffix", default=".old832",
                    help="Suffix for the pre-conform originals kept beside "
                         "each swapped clip (e.g. .padded for cosmos3).")
    ap.add_argument("--restage", action="store_true",
                    help="Overwrite existing .staging files")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    args.generation_root = args.generation_root.expanduser()
    args.originals_root = args.originals_root.expanduser()

    discover = (
        iter_cell_videos if args.layout == "cell" else iter_segment_videos
    )
    videos = discover(args.generation_root, args.datasets, args.cells)
    print(f"{args.mode}: {len(videos)} videos discovered "
          f"(layout={args.layout}, datasets={args.datasets})")

    fn = {
        "stage": mode_stage, "verify": mode_verify,
        "swap": mode_swap, "cleanup": mode_cleanup,
    }[args.mode]
    return fn(args, videos)


if __name__ == "__main__":
    sys.exit(main())
