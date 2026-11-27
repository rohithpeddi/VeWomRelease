"""
Backfill alignment sidecars for generated videos produced before the
sidecar contract existed (see ``scripts/generation_alignment.py``).

Three kinds of outputs are supported:

- ``v2v`` — reads ``v2v_generation_manifest.json``; the manifest already
  records ``context_frames`` (post-resample prepend count), so
  ``gen_start`` is exact.
- ``i2v`` — reads ``generation_manifest.json``; the prepend count was not
  recorded, but I2V generates at the segment fps and prepends frames
  ``0..pnr`` inclusive, so ``gen_start = pnr_frame_relative + 1`` from the
  segment ``metadata.json``. When cv2 is available the mp4 frame count is
  cross-checked; mismatches are recorded with ``exact: false``.
- ``runninghub`` — walks a closed-model outputs directory; closed models
  are scored in ``full_video`` mode so ``gen_start`` is 0 and only fps /
  PNR metadata is joined from the segment metadata.

For every record the script (a) writes the canonical ``{stem}.align.json``
next to the output mp4 when it exists, and (b) injects ``alignment.json``
into every matching per-video cache directory under ``--cache-root``.

Usage::

    python scripts/backfill_alignment_metadata.py --kind v2v \
        --manifest <run>/v2v_generation_manifest.json \
        --segments-root /path/to/VideoWorldOOD/segments/oops \
        --cache-root ~/VideoWorldOODCache/oops --dry-run

    python scripts/backfill_alignment_metadata.py --kind runninghub \
        --outputs-dir .../ClosedVideoExtend/zero_shot/wan2.7 \
        --segments-root /path/to/VideoWorldOOD/segments \
        --cache-root ~/VideoWorldOODCache/zero_shot/wan2.7 --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.generation_alignment import (  # noqa: E402
    MODE_FULL_VIDEO,
    MODE_FUTURE_ONLY,
    build_align_meta,
    expected_context_frames,
    probe_video_fps,
    sidecar_path,
    write_align_sidecar,
)

# Same semantics as evaluation.scoring.cache_io (kept dependency-free so
# this script runs on machines without numpy).
_SUFFIX_RE = re.compile(r"(_original|_gen_\d+)$")
_HASH_RE = re.compile(r"_[0-9a-f]{8}$")
_EXT_RE = re.compile(r"__ext\d+p?\d*s$")
_MARKER_FILES = (
    "object_detector.json",
    "vlm_discovery.json",
    "clip_extractor.json",
    "vbench.json",
)


def _stem_of(video_id: str) -> str:
    vid = _SUFFIX_RE.sub("", video_id)
    vid = _HASH_RE.sub("", vid)
    return _EXT_RE.sub("", vid)


def _is_generated_cache_dir(d: Path) -> bool:
    if not any((d / m).exists() for m in _MARKER_FILES):
        return False
    return not d.name.endswith("_original")


def _load_segment_metadata(
    segments_root: Optional[Path], stem: str, dataset: Optional[str]
) -> Dict[str, Any]:
    if segments_root is None:
        return {}
    candidates = []
    if dataset:
        candidates.append(segments_root / dataset / stem / "metadata.json")
    candidates.append(segments_root / stem / "metadata.json")
    if dataset:
        candidates += sorted(
            (segments_root / dataset).glob(f"{stem}*/metadata.json")
        )
    candidates += sorted(segments_root.glob(f"{stem}*/metadata.json"))
    for cand in candidates:
        if cand.exists():
            try:
                with open(cand, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                continue
    return {}


def _probe_frame_count(video_path: Path) -> Optional[int]:
    try:
        import cv2  # noqa: PLC0415
    except ImportError:
        return None
    cap = cv2.VideoCapture(str(video_path))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    return n if n > 0 else None


def _probe_geometry(video_path: Path) -> Dict[str, Any]:
    try:
        import cv2  # noqa: PLC0415
    except ImportError:
        return {}
    cap = cv2.VideoCapture(str(video_path))
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    return {"width": w, "height": h} if w > 0 and h > 0 else {}


def _read_manifest(manifest: Path) -> List[Dict[str, Any]]:
    with open(manifest, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, list):
        raise SystemExit(f"Manifest {manifest} is not a JSON array")
    return [e for e in payload if isinstance(e, dict)]


# ---------------------------------------------------------------------------
# Per-kind backfill
# ---------------------------------------------------------------------------


def backfill_v2v(
    manifest: Path, segments_root: Optional[Path], geometry: bool
) -> List[Dict[str, Any]]:
    records = []
    for entry in _read_manifest(manifest):
        output_path = Path(entry.get("output_path", ""))
        stem = output_path.stem
        if not stem:
            continue
        seg_meta = _load_segment_metadata(
            segments_root, stem, entry.get("dataset")
        )
        gen_start = entry.get("gen_start", entry.get("context_frames"))
        pnr = entry.get(
            "pnr_frame_relative", seg_meta.get("pnr_frame_relative")
        )
        orig_fps = entry.get("fps", seg_meta.get("fps"))
        meta = build_align_meta(
            stem=stem,
            comparison_mode=MODE_FUTURE_ONLY,
            gen_start=int(gen_start) if gen_start is not None else 0,
            gen_fps=entry.get("generation_fps"),
            orig_fps=orig_fps,
            pnr_frame_relative=pnr,
            source="backfill:v2v",
            exact=gen_start is not None,
        )
        if geometry and output_path.exists():
            meta.update(_probe_geometry(output_path))
        records.append({"meta": meta, "output_path": output_path})
    return records


def backfill_i2v(
    manifest: Path, segments_root: Optional[Path], geometry: bool
) -> List[Dict[str, Any]]:
    records = []
    for entry in _read_manifest(manifest):
        output_path = Path(entry.get("output_path", ""))
        stem = output_path.stem
        if not stem:
            continue
        seg_meta = _load_segment_metadata(
            segments_root, stem, entry.get("dataset")
        )
        pnr = entry.get(
            "pnr_frame_relative", seg_meta.get("pnr_frame_relative")
        )
        gen_start = entry.get("gen_start")
        exact = gen_start is not None
        if gen_start is None and pnr is not None:
            # I2V prepends frames 0..pnr inclusive at the segment fps.
            gen_start = int(pnr) + 1
            exact = True
            total_expected = entry.get("total_num_frames")
            actual = (
                _probe_frame_count(output_path)
                if output_path.exists()
                else None
            )
            if actual is not None and total_expected is not None:
                if actual != int(gen_start) + int(total_expected):
                    exact = False
        orig_fps = entry.get("fps", seg_meta.get("fps"))
        meta = build_align_meta(
            stem=stem,
            comparison_mode=MODE_FUTURE_ONLY,
            gen_start=int(gen_start) if gen_start is not None else 0,
            gen_fps=entry.get("generation_fps", orig_fps),
            orig_fps=orig_fps,
            pnr_frame_relative=pnr,
            source="backfill:i2v",
            exact=exact and gen_start is not None,
        )
        if geometry and output_path.exists():
            meta.update(_probe_geometry(output_path))
        records.append({"meta": meta, "output_path": output_path})
    return records


def backfill_guided(
    outputs_dir: Path,
    segments_root: Optional[Path],
    geometry: bool,
    gen_fps: float = 16.0,
) -> List[Dict[str, Any]]:
    """Anticipation-guided / paper_ablation outputs (no per-segment manifest).

    The guided runner prepends the pre-PNR context resampled to the
    generation fps (Wan: 16), exactly like v2v, but only writes a
    run-level summary — so ``gen_start`` is recomputed deterministically
    via the shared resample arithmetic: frames 0..pnr inclusive at the
    segment fps, resampled to ``gen_fps``.
    """
    records = []
    for mp4 in sorted(outputs_dir.rglob("*.mp4")):
        stem = mp4.stem
        dataset = None
        for part in mp4.relative_to(outputs_dir).parts[:-1]:
            dataset = part  # deepest directory level wins
        seg_meta = _load_segment_metadata(segments_root, stem, dataset)
        pnr = seg_meta.get("pnr_frame_relative")
        seg_fps = seg_meta.get("fps")
        exact = pnr is not None and seg_fps is not None
        gen_start = (
            expected_context_frames(int(pnr) + 1, float(seg_fps), gen_fps)
            if exact else 0
        )
        meta = build_align_meta(
            stem=stem,
            comparison_mode=MODE_FUTURE_ONLY,
            gen_start=gen_start,
            gen_fps=gen_fps,
            orig_fps=seg_fps,
            pnr_frame_relative=pnr,
            source="backfill:guided",
            exact=exact,
        )
        if geometry:
            meta.update(_probe_geometry(mp4))
        records.append({"meta": meta, "output_path": mp4})
    return records


def backfill_runninghub(
    outputs_dir: Path, segments_root: Optional[Path], geometry: bool
) -> List[Dict[str, Any]]:
    records = []
    for mp4 in sorted(outputs_dir.rglob("*.mp4")):
        stem = _EXT_RE.sub("", mp4.stem)
        dataset = None
        for part in mp4.relative_to(outputs_dir).parts[:-1]:
            dataset = part  # deepest directory level wins
        seg_meta = _load_segment_metadata(segments_root, stem, dataset)
        meta = build_align_meta(
            stem=stem,
            comparison_mode=MODE_FULL_VIDEO,
            gen_start=0,
            gen_fps=probe_video_fps(mp4),
            orig_fps=seg_meta.get("fps"),
            pnr_frame_relative=seg_meta.get("pnr_frame_relative"),
            source="backfill:runninghub",
        )
        if geometry:
            meta.update(_probe_geometry(mp4))
        records.append({"meta": meta, "output_path": mp4})
    return records


# ---------------------------------------------------------------------------
# Cache injection
# ---------------------------------------------------------------------------


def _discover_cache_dirs(cache_root: Path) -> List[Path]:
    """All generated per-video cache dirs under the root (recursive)."""
    out = []
    if not cache_root.exists():
        return out
    for d in sorted(cache_root.rglob("*")):
        if d.is_dir() and _is_generated_cache_dir(d):
            out.append(d)
    return out


def inject_into_caches(
    records: List[Dict[str, Any]], cache_root: Path, dry_run: bool
) -> int:
    by_stem = {r["meta"]["stem"]: r["meta"] for r in records}
    written = 0
    for cache_dir in _discover_cache_dirs(cache_root):
        stem = _stem_of(cache_dir.name)
        meta = by_stem.get(stem)
        if meta is None:
            continue
        target = cache_dir / "alignment.json"
        if not dry_run:
            with open(target, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
        written += 1
    return written


def write_sidecars(records: List[Dict[str, Any]], dry_run: bool) -> int:
    written = 0
    for rec in records:
        output_path = rec["output_path"]
        if not output_path.exists():
            continue
        if not dry_run:
            write_align_sidecar(output_path, rec["meta"])
        written += 1
    return written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kind", required=True,
                    choices=["v2v", "i2v", "guided", "runninghub"])
    ap.add_argument("--manifest", type=Path, default=None,
                    help="Generation manifest JSON (v2v / i2v kinds)")
    ap.add_argument("--outputs-dir", type=Path, default=None,
                    help="Outputs directory (guided / runninghub kinds)")
    ap.add_argument("--gen-fps", type=float, default=16.0,
                    help="Generation fps for the guided kind (Wan: 16)")
    ap.add_argument("--segments-root", type=Path, default=None,
                    help="Segments root containing {stem}/metadata.json "
                         "(optionally with a {dataset} level)")
    ap.add_argument("--cache-root", type=Path, default=None,
                    help="Evaluation cache root to inject alignment.json "
                         "into (searched recursively)")
    ap.add_argument("--geometry", action="store_true",
                    help="Also probe width/height from the mp4s (cv2)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.kind in ("v2v", "i2v"):
        if args.manifest is None or not args.manifest.exists():
            raise SystemExit("--manifest is required (and must exist) "
                             f"for kind={args.kind}")
        fn = backfill_v2v if args.kind == "v2v" else backfill_i2v
        records = fn(args.manifest, args.segments_root, args.geometry)
    else:
        if args.outputs_dir is None or not args.outputs_dir.exists():
            raise SystemExit("--outputs-dir is required (and must exist) "
                             f"for kind={args.kind}")
        if args.kind == "guided":
            records = backfill_guided(
                args.outputs_dir, args.segments_root, args.geometry,
                gen_fps=args.gen_fps,
            )
        else:
            records = backfill_runninghub(
                args.outputs_dir, args.segments_root, args.geometry,
            )

    print(f"{'stem':<50} {'mode':<12} {'gen_start':>9} "
          f"{'gen_fps':>8} {'orig_fps':>8} {'pnr':>5} exact")
    for rec in records:
        m = rec["meta"]
        print(f"{m['stem']:<50} {m['comparison_mode']:<12} "
              f"{m['gen_start']:>9} "
              f"{str(m['gen_fps']):>8} {str(m['orig_fps']):>8} "
              f"{str(m['pnr_frame_relative']):>5} {m['exact']}")

    n_side = write_sidecars(records, args.dry_run)
    n_cache = 0
    if args.cache_root is not None:
        n_cache = inject_into_caches(records, args.cache_root, args.dry_run)

    verb = "would write" if args.dry_run else "wrote"
    print(f"\n{len(records)} records | {verb} {n_side} sidecars, "
          f"{n_cache} cache alignment.json files")
    inexact = sum(1 for r in records if not r["meta"]["exact"])
    if inexact:
        print(f"WARNING: {inexact} records are inexact "
              f"(gen_start inferred or missing)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
