"""
Build the persistent COMPRESSED tool cache (VideoWorldOODContextCompressedCache).

The compressed sibling of ``create_context_tool_cache.py``'s output: for every
segment, reads the PNR-truncated context tool cache
(``paths.context_tool_cache_root``), summarizes ALL perception tools at the
decision-point frames, compresses each tool's evidence to compact text
(``anticipation/api_based/cache_compressor.py``), and stores it under
``paths.compressed_tool_cache_root``:

    <compressed_root>/<dataset>/<segment_dir_name>/<tool>.txt     one per tool
    <compressed_root>/<dataset>/<segment_dir_name>/evidence.json  combined + meta

``segment_dir_name`` mirrors the source tool-cache directory name, so
``tools_io.resolve_tool_dir`` locates entries with the exact same logic.

Built **once**, model-independent. At run time the API driver
(``run_api_anticipation.py --mode agent``) loads each segment's compressed
evidence from this cache directly into the ``tool_evidence`` ThinkingCache
slot — no compression happens during API runs. Segments missing from the
compressed cache fall back to runtime (uncompressed, distilled) evidence.

See ``setup/API_CACHE_COMPRESSION.md``.

Usage::

    # Build for all configured datasets
    python scripts/create_compressed_tool_cache.py --config configs/anticipation/config_api_utd.yaml

    # Inspect the first segment's compressed text without writing
    python scripts/create_compressed_tool_cache.py --config configs/anticipation/config_api_utd.yaml \
        --datasets oops --max-segments 3 --print --dry-run

    # Rebuild after tool-cache updates
    python scripts/create_compressed_tool_cache.py --config configs/anticipation/config_api_utd.yaml --overwrite
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

# Compressed evidence uses unicode glyphs (↔); keep --print working on
# legacy Windows consoles (cp1252) too.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from anticipation.api_based.api_config import compressed_tool_cache_root   # noqa: E402
from anticipation.api_based.cache_compressor import (                      # noqa: E402
    compress_tool_evidence,
    evidence_chars,
    is_complete_evidence_dir,
    write_compressed_evidence,
)
from anticipation.api_based import tool_summaries                           # noqa: E402
from anticipation.common import frames as F                                # noqa: E402
from anticipation.common import tools_io                                   # noqa: E402
from anticipation.common.dataset_iter import collect_segments               # noqa: E402
from anticipation.common.log_setup import setup_logging                     # noqa: E402
from anticipation.config import AnticipationConfig                          # noqa: E402

logger = logging.getLogger("anticipation.api_based.create_compressed_tool_cache")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Build the persistent compressed tool cache "
                    "(VideoWorldOODContextCompressedCache).")
    p.add_argument("--config", required=True, help="API anticipation config YAML.")
    p.add_argument("--datasets", default=None,
                   help="Comma-separated datasets (default: from config).")
    p.add_argument("--max-segments", type=int, default=None,
                   help="Limit segments per dataset.")
    p.add_argument("--frames-back", type=int, default=None,
                   help="Decision-point window size (default: "
                        "forecast.tool_frames_back).")
    p.add_argument("--overwrite", action="store_true",
                   help="Rebuild segments that already have evidence.json.")
    p.add_argument("--print", dest="print_first", action="store_true",
                   help="Print the first segment's compressed evidence.")
    p.add_argument("--dry-run", action="store_true",
                   help="Compress and report sizes; write nothing.")
    args = p.parse_args()

    # CLI semantics must match the help text exactly (0 / negatives are
    # user errors, not silent no-ops or tail-drops).
    if args.max_segments is not None and args.max_segments <= 0:
        p.error("--max-segments must be a positive integer")
    if args.frames_back is not None and args.frames_back < 1:
        p.error("--frames-back must be >= 1")

    from configs import set_config_path
    set_config_path(args.config)
    cfg = AnticipationConfig.load()

    datasets = args.datasets.split(",") if args.datasets else cfg.datasets
    frames_back = (args.frames_back if args.frames_back is not None
                   else cfg.forecast.tool_frames_back)
    source_root = cfg.context_tool_cache_root()   # raises if unset
    if not source_root.is_dir():
        raise RuntimeError(
            f"context_tool_cache_root does not exist: {source_root}\n"
            "Nothing to compress — build the PNR-truncated tool cache first "
            "(scripts/create_context_tool_cache.py) or fix the path in the "
            "config."
        )
    out_root = compressed_tool_cache_root(cfg)
    if out_root is None:
        raise RuntimeError(
            "scripts.anticipation.paths.compressed_tool_cache_root is not set. "
            "Point it at your VideoWorldOODContextCompressedCache directory "
            "(see configs/anticipation/config_api_utd.yaml)."
        )

    log_file = setup_logging(cfg.output_root(),
                             run_name="api_create_compressed_tool_cache")
    logger.info("Building compressed tool cache")
    logger.info("  source (tool cache) = %s", source_root)
    logger.info("  output (compressed) = %s", out_root)
    logger.info("  datasets=%s  frames_back=%d  overwrite=%s  log=%s",
                datasets, frames_back, args.overwrite, log_file)

    stats = {"segments": 0, "written": 0, "skipped": 0, "no_tool_dir": 0,
             "bad_clip": 0, "errors": 0, "raw_chars": 0, "compressed_chars": 0}
    printed = False

    for dataset in datasets:
        segments = collect_segments(cfg, dataset)
        if args.max_segments is not None:
            segments = segments[: args.max_segments]
        logger.info("[%s] %d segments", dataset, len(segments))

        for i, seg in enumerate(segments):
            stats["segments"] += 1
            # One corrupt clip or tool JSON must never abort the batch —
            # isolate every segment (same policy as create_context_tool_cache).
            try:
                src_dir = tools_io.resolve_tool_dir(
                    source_root, seg.video_id,
                    dataset=dataset, segment_id=seg.segment_id,
                )
                if src_dir is None:
                    stats["no_tool_dir"] += 1
                    logger.warning("  [%d/%d] %s seg%d: no tool cache dir — skipped.",
                                   i + 1, len(segments), seg.video_id,
                                   seg.segment_id)
                    continue

                # Mirror the source directory name so resolve_tool_dir finds
                # the compressed entry with identical logic (hashed names too).
                out_dir = out_root / dataset / src_dir.name
                # Completeness = a VALID evidence.json (a corrupt one must be
                # rebuilt, not skipped forever). Dry runs inspect everything.
                if (not args.overwrite and not args.dry_run
                        and is_complete_evidence_dir(out_dir)):
                    stats["skipped"] += 1
                    continue

                _dur, clip_fps, clip_nframes = F.probe_video(seg.video_path)
                if clip_nframes <= 0:
                    # end_target_frames(0, …) would yield frame 0 of a clip
                    # with no frames — reject instead of caching a completed
                    # entry for nonexistent evidence.
                    stats["bad_clip"] += 1
                    logger.warning("  [%d/%d] %s seg%d: unreadable/empty clip "
                                   "(%d frames) — skipped, NOT cached.",
                                   i + 1, len(segments), seg.video_id,
                                   seg.segment_id, clip_nframes)
                    continue
                target_frames = tools_io.end_target_frames(
                    clip_nframes, clip_fps, frames_back,
                )
                # Corrected summarizers (api_based/tool_summaries.py) — the
                # frozen tools_io mis-reads the tracker / scene-graph /
                # motion cache shapes.
                raw = tool_summaries.summarize_tools_for_frames(
                    src_dir, tools_io.ALL_TOOLS, target_frames,
                )
                compressed = compress_tool_evidence(raw)
                raw_chars = evidence_chars(tools_io.distill_evidence(dict(raw)))
                comp_chars = evidence_chars(compressed)
                stats["raw_chars"] += raw_chars
                stats["compressed_chars"] += comp_chars
                logger.info("  [%d/%d] %s seg%d: %d -> %d chars (%.0f%%)  -> %s",
                            i + 1, len(segments), seg.video_id, seg.segment_id,
                            raw_chars, comp_chars,
                            100.0 * comp_chars / max(raw_chars, 1),
                            out_dir.name)

                if args.print_first and not printed:
                    printed = True
                    print(f"\n----- compressed tool evidence "
                          f"({seg.video_id} seg{seg.segment_id}) -----")
                    print(json.dumps(
                        {k: v for k, v in compressed.items()
                         if k != tools_io.DISTILLED_MARK},
                        indent=2, ensure_ascii=False))
                    print("----- end -----\n")

                if args.dry_run:
                    continue

                write_compressed_evidence(out_dir, compressed, meta={
                    "video_id": seg.video_id,
                    "segment_id": seg.segment_id,
                    "dataset": dataset,
                    "target_frames": target_frames,
                    "frames_back": frames_back,
                    "source_tool_dir": str(src_dir),
                })
                stats["written"] += 1
            except Exception as exc:
                stats["errors"] += 1
                logger.error("  [%d/%d] %s seg%d: FAILED (%s) — continuing.",
                             i + 1, len(segments), seg.video_id,
                             seg.segment_id, exc, exc_info=True)

    total_raw = max(stats["raw_chars"], 1)
    logger.info("DONE  segments=%d written=%d skipped=%d no_tool_dir=%d "
                "bad_clip=%d errors=%d",
                stats["segments"], stats["written"], stats["skipped"],
                stats["no_tool_dir"], stats["bad_clip"], stats["errors"])
    logger.info("      evidence size: %d -> %d chars overall (%.0f%% of distilled)",
                stats["raw_chars"], stats["compressed_chars"],
                100.0 * stats["compressed_chars"] / total_raw)
    # A "successful" run that accomplished nothing is a misconfiguration
    # (wrong roots / empty datasets), not a success — fail loudly.
    if stats["segments"] == 0:
        logger.error("No segments found for datasets %s — check context_root "
                     "and PNR annotations.", datasets)
        sys.exit(1)
    if (not args.dry_run and stats["written"] == 0 and stats["skipped"] == 0):
        logger.error("No evidence written and nothing already complete — "
                     "check context_tool_cache_root (all %d segment(s) lacked "
                     "usable caches/clips).", stats["segments"])
        sys.exit(1)


if __name__ == "__main__":
    main()
