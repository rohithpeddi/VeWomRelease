#!/usr/bin/env python3
"""
Run the RunningHub Wan-2.7 video-extend pipeline over a directory of input
clips.

Per-clip flow (strict sequential by default):
    1. POST /media/upload/binary    -- upload the local mp4
    2. POST /alibaba/wan-2.7/video-extend  -- submit the extend task
    3. POST /query (every poll_interval s) until SUCCESS / FAILED / timeout
    4. GET  results[0].url          -- stream the generated mp4 to disk
    5. Write a sidecar .json with the full request + response payloads.

Resume-safe: clips whose output .mp4 already exists (with non-zero size)
are skipped.

Defaults come from a closed-generation YAML config.  Pass ``--config``
to select a config file (e.g. ``configs/closed/closed_generation.yaml`` for the
local PC, ``configs/closed/closed_generation_utd.yaml`` for UTD).  CLI args
override config values.

Usage:
    # Set the API key first
    #   PowerShell:  $env:RUNNINGHUB_API_KEY = "<your_api_key>"
    #   bash:        export RUNNINGHUB_API_KEY=<your_api_key>

    # Dry run -- just plan, don't call the API
    python runninghub/run_wan27_extend.py --config configs/closed/closed_generation.yaml --list-only

    # Test on a single clip end-to-end
    python runninghub/run_wan27_extend.py --config configs/closed/closed_generation.yaml --limit 1

    # Full batch
    python runninghub/run_wan27_extend.py --config configs/closed/closed_generation.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Optional

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.generation_alignment import (  # noqa: E402
    MODE_FULL_VIDEO,
    build_align_meta,
    probe_video_fps,
    write_align_sidecar,
)

# ---------- Pre-parse --config before any import touches paths.py ---------- #
# paths.py lazily loads config on first attribute access, so we must call
# set_closed_config_path() before importing DEFAULT_INPUT_DIR etc.
for _i, _arg in enumerate(sys.argv[1:], 1):
    if _arg == "--config" and _i < len(sys.argv) - 1:
        from paths import set_closed_config_path  # noqa: E402
        set_closed_config_path(sys.argv[_i + 1])
        break

from api import (  # noqa: E402
    RunningHubError,
    download,
    extract_video_url,
    first_output_url,
    poll_task,
    submit_wan27_extend,
    upload_video,
)
from paths import DEFAULT_INPUT_DIR, DEFAULT_OUTPUT_DIR, load_closed_config  # noqa: E402
from prompts import (  # noqa: E402
    DEFAULT_PROMPT as PROMPTS_FALLBACK,
    NEGATIVE_PROMPT_ANTICIPATION,
    PROMPTS,
    detect_dataset,
    enrich_prompt,
    get_prompts,
)
from prompt_context import PromptContext  # noqa: E402

PROMPT_SOURCES = ("static", "detection", "anticipation")

# Canonical output layout: <output_dir>/{setting}/{model}/{dataset}/…
# (mirrors ClosedVideoExtend/{setting}/{model}/{dataset} on Box and UTD).
MODEL_DIR_NAME = "wan2.7"
SETTING_BY_SOURCE = {
    "static": "zero_shot",
    "detection": "detection",
    "anticipation": "textual_anticipation",
}

# ---------- defaults from config ------------------------------------------- #
# Prompts default to per-dataset selection (see runninghub/prompts.py).
# Passing --prompt / --negative-prompt overrides for ALL clips.
_gen_cfg = load_closed_config().get("generation", {})

DEFAULT_PROMPT          = None  # sentinel -> per-dataset
DEFAULT_NEGATIVE_PROMPT = None  # sentinel -> per-dataset
DEFAULT_RESOLUTION      = _gen_cfg.get("resolution", "720P")
DEFAULT_DURATION        = _gen_cfg.get("duration", "match")
DEFAULT_PROMPT_EXTEND   = _gen_cfg.get("prompt_extend", False)
DEFAULT_SEED            = _gen_cfg.get("seed", 42)
DEFAULT_POLL_INTERVAL   = _gen_cfg.get("poll_interval", 10.0)
DEFAULT_MAX_WAIT_MIN    = _gen_cfg.get("max_wait_min", 15.0)
DEFAULT_MIN_INPUT_DUR   = _gen_cfg.get("min_input_duration", 2.0)
DEFAULT_MAX_INPUT_DUR   = _gen_cfg.get("max_input_duration", 10.0)
DEFAULT_PROMPT_SOURCE   = _gen_cfg.get("prompt_source", "static")
DEFAULT_PROMPT_CTX_DIR  = _gen_cfg.get("prompt_context_dir", None)
MAX_UPLOAD_BYTES        = 30 * 1024 * 1024  # 30 MB per RunningHub upload limit
API_MIN_DURATION        = 2
API_MAX_DURATION        = 15


# --------------------------------------------------------------------------- #
_DUR_RE  = re.compile(r"_seg\d+_(\d+p?\d*)_(\d+p?\d*)\.mp4$")
_SEG_RE  = re.compile(
    r"^(?P<video_id>.+)_seg(?P<seg>\d+)_"
    r"(?P<start>\d+p?\d*)_(?P<end>\d+p?\d*)\.mp4$"
)


def parse_clip_duration_s(name: str) -> Optional[float]:
    """Return end-start (seconds) parsed from the encoded filename, or None
    if the name doesn't match the <id>_segN_<start>_<end>.mp4 pattern."""
    m = _DUR_RE.search(name)
    if not m:
        return None
    s = float(m.group(1).replace("p", "."))
    e = float(m.group(2).replace("p", "."))
    return e - s if e >= s else None


def _parse_id_seg(name: str) -> Optional[tuple[str, int]]:
    """Pull (video_id, seg_index) from a <id>_segN_<start>_<end>.mp4 filename."""
    m = _SEG_RE.match(name)
    if not m:
        return None
    return m["video_id"], int(m["seg"])


def index_segment_lengths(seg_dir: Path) -> dict:
    """
    Walk a folder of source segment files (same `<id>_segN_<start>_<end>.mp4`
    naming convention, where end is the full segment end, e.g. pnr_end) and
    return {(video_id, seg_index): segment_length_s}.
    """
    out: dict = {}
    if not seg_dir.is_dir():
        return out
    for p in seg_dir.rglob("*.mp4"):
        m = _SEG_RE.match(p.name)
        if not m:
            continue
        s = float(m.group("start").replace("p", "."))
        e = float(m.group("end").replace("p", "."))
        out[(m["video_id"], int(m["seg"]))] = e - s
    return out


def _default_segments_dir(input_dir: Path) -> Optional[Path]:
    """Heuristic: if --input-dir is .../video_context, look for a sibling
    .../segmented_videos folder. Returns None if not found."""
    if input_dir.name.lower() == "video_context":
        sibling = input_dir.parent / "segmented_videos"
        if sibling.is_dir():
            return sibling
    return None


def discover_clips(input_dir: Path, pattern: str,
                   min_input_duration: float,
                   max_input_duration: float) -> tuple[list[Path], int, int]:
    """
    Recursively find input clips matching `pattern`, sorted for determinism.
    Drops clips whose filename-encoded duration is outside
    [min_input_duration, max_input_duration]. Clips whose duration can't
    be parsed are kept (let the API decide).

    Returns (kept_clips, n_skipped_too_short, n_skipped_too_long).
    """
    all_clips = sorted(input_dir.rglob(pattern))
    kept, n_short, n_long = [], 0, 0
    for p in all_clips:
        dur = parse_clip_duration_s(p.name)
        if dur is not None:
            if min_input_duration > 0 and dur < min_input_duration:
                n_short += 1
                continue
            if max_input_duration > 0 and dur > max_input_duration:
                n_long += 1
                continue
        kept.append(p)
    return kept, n_short, n_long


def output_paths(clip: Path, input_dir: Path, output_dir: Path,
                 duration: str) -> tuple[Path, Path]:
    """Mirror the input directory structure under output_dir."""
    rel = clip.relative_to(input_dir)
    suffix = f"__ext{duration}s.mp4"
    dst_mp4  = (output_dir / rel).with_suffix("").with_name(rel.stem + suffix)
    dst_json = dst_mp4.with_suffix(".json")
    return dst_mp4, dst_json


def resolve_duration(clip: Path, args: argparse.Namespace,
                     seg_lengths: Optional[dict] = None) -> str:
    """
    Return the `duration` string to send for this clip.
      * args.duration == "match"  -> ceil(segment length, i.e. pnr_end - pnr_start)
                                     looked up from `seg_lengths` keyed by
                                     (video_id, seg_index). Clamped to
                                     [API_MIN_DURATION, API_MAX_DURATION] -- so
                                     a 10.40s segment -> 11s, and anything
                                     above 15s is capped at 15.
                                     Falls back to ceil(input clip length) if
                                     the segment can't be found, then "5" if
                                     the filename can't be parsed either.
      * args.duration == "<int>"  -> use as-is.
    """
    if args.duration != "match":
        return args.duration

    seg_len = None
    if seg_lengths:
        key = _parse_id_seg(clip.name)
        if key is not None:
            seg_len = seg_lengths.get(key)

    src = seg_len if seg_len is not None else parse_clip_duration_s(clip.name)
    if src is None:
        return "5"
    return str(max(API_MIN_DURATION, min(API_MAX_DURATION, math.ceil(src))))


def resolve_prompts_enriched(
    clip: Path, args: argparse.Namespace,
) -> tuple[str, str, Optional[str], dict]:
    """
    Return (prompt, negative_prompt, dataset_key, prompt_meta) for a clip.

    Base prompt: per-dataset static prompt (runninghub.prompts.get_prompts).
    When ``args.prompt_source`` is ``detection`` / ``anticipation`` and a
    compiled prompt exists for this clip's (dataset, video_id, segment), the
    static subject/action content is replaced by the compiled core wrapped in
    the shared baseline scaffolding (prompts.enrich_prompt). A clip with no
    compiled entry FALLS BACK to the static prompt.

    CLI ``--prompt`` / ``--negative-prompt`` always win when set.
    """
    p, n, ds = get_prompts(clip)
    meta = {
        "prompt_source": getattr(args, "prompt_source", "static"),
        "prompt_enriched": False,
        "prompt_key": None,
    }

    ctx = getattr(args, "_prompt_context", None)
    if args.prompt is None and ctx is not None and ds is not None:
        key_parts = _parse_id_seg(clip.name)
        if key_parts is not None:
            video_id, seg = key_parts
            text, key = ctx.lookup(ds, video_id, seg)
            meta["prompt_key"] = key
            if text:
                p = enrich_prompt(
                    text, dataset=ds,
                    include_environment=getattr(
                        args, "prompt_include_env", True),
                )
                meta["prompt_enriched"] = True

    if args.prompt is not None:
        p = args.prompt
        meta["prompt_source"] = "cli"
    if args.negative_prompt is not None:
        n = args.negative_prompt
    return p, n, ds, meta


def resolve_prompts(clip: Path,
                    args: argparse.Namespace) -> tuple[str, str, Optional[str]]:
    """(prompt, negative_prompt, dataset_key) — thin wrapper for summaries."""
    p, n, ds, _ = resolve_prompts_enriched(clip, args)
    return p, n, ds


def build_payload(video_url: str, duration: str, prompt: str,
                  negative_prompt: str, args: argparse.Namespace) -> dict:
    payload = {
        "videoUrl":       video_url,
        "prompt":         prompt,
        "negativePrompt": negative_prompt,
        "resolution":     args.resolution,
        "duration":       duration,
        "promptExtend":   args.prompt_extend,
    }
    if args.seed is not None:
        payload["seed"] = args.seed
    return payload


def process_one(clip: Path, args: argparse.Namespace,
                seg_lengths: Optional[dict] = None) -> dict:
    """Run upload -> submit -> poll -> download for a single clip."""
    duration = resolve_duration(clip, args, seg_lengths)
    prompt, negative_prompt, dataset, prompt_meta = resolve_prompts_enriched(
        clip, args)
    dst_mp4, dst_json = output_paths(clip, args.input_dir, args.output_dir,
                                     duration)
    seg_key = _parse_id_seg(clip.name)
    seg_len = seg_lengths.get(seg_key) if (seg_lengths and seg_key) else None
    record: dict = {
        "clip":               str(clip),
        "dst_mp4":            str(dst_mp4),
        "dst_json":           str(dst_json),
        "size_bytes":         clip.stat().st_size,
        "input_duration_s":   parse_clip_duration_s(clip.name),
        "segment_duration_s": seg_len,
        "duration_resolved":  duration,
        "dataset":            dataset,
        "prompt_source":      prompt_meta["prompt_source"],
        "prompt_enriched":    prompt_meta["prompt_enriched"],
        "prompt_key":         prompt_meta["prompt_key"],
        "status":            None,
        "task_id":           None,
        "request":           None,
        "upload_data":       None,
        "result_data":       None,
        "error":             None,
        "started_at":        time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_s":         None,
    }

    if dst_mp4.exists() and dst_mp4.stat().st_size > 0:
        record["status"] = "skip_exists"
        return record

    if record["size_bytes"] > MAX_UPLOAD_BYTES:
        record["status"] = "skip_too_large"
        record["error"] = (f"file {record['size_bytes']} bytes exceeds "
                           f"{MAX_UPLOAD_BYTES} byte upload limit")
        return record

    t0 = time.time()
    try:
        # 1. upload
        upload_data = upload_video(clip)
        record["upload_data"] = upload_data
        remote_url = extract_video_url(upload_data)

        # 2. submit
        payload = build_payload(remote_url, duration, prompt, negative_prompt, args)
        record["request"] = payload
        task_id = submit_wan27_extend(payload)
        record["task_id"] = task_id

        # 3. poll
        result_data = poll_task(
            task_id,
            interval=args.poll_interval,
            max_wait_s=args.max_wait_min * 60.0,
            on_status=lambda s, e, d: tqdm.write(
                f"    [{task_id[:8]}] {s:<8}  t+{e:5.0f}s"
            ) if args.verbose else None,
        )
        record["result_data"] = result_data

        # 4. download
        out_url = first_output_url(result_data)
        n = download(out_url, dst_mp4)
        record["status"] = "ok"
        record["output_url"] = out_url
        record["output_bytes"] = n

        # 5. alignment sidecar — closed models are scored in full_video
        # mode: the entire returned mp4 is compared against the entire
        # original segment (no context-offset bookkeeping needed).
        # orig_fps / pnr_frame_relative are unknown here; scoring fills
        # them from the segment metadata.json.
        align_meta = build_align_meta(
            stem=dst_mp4.stem,
            comparison_mode=MODE_FULL_VIDEO,
            gen_start=0,
            gen_fps=probe_video_fps(dst_mp4),
            orig_fps=None,
            pnr_frame_relative=None,
            source="runninghub:wan2.7",
        )
        record["comparison_mode"] = MODE_FULL_VIDEO
        record["gen_start"] = 0
        record["align_sidecar"] = str(write_align_sidecar(dst_mp4, align_meta))
    except (RunningHubError, Exception) as e:
        record["status"] = "error"
        record["error"] = f"{type(e).__name__}: {e}"
    finally:
        record["elapsed_s"] = round(time.time() - t0, 1)

    # always write a sidecar so failures are debuggable
    dst_json.parent.mkdir(parents=True, exist_ok=True)
    dst_json.write_text(json.dumps(record, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    return record


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run RunningHub Wan-2.7 video-extend over a directory.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--config",       type=str, default=None,
                    help="Path to a closed-generation YAML config file "
                         "(e.g. configs/closed/closed_generation.yaml). "
                         "CLI flags override config values.")
    ap.add_argument("--input-dir",    type=Path, default=DEFAULT_INPUT_DIR)
    ap.add_argument("--output-dir",   type=Path, default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--segments-dir", type=Path, default=None,
                    help="Folder of source segment files named "
                         "<id>_segN_<pnr_start>_<pnr_end>.mp4 used by "
                         "--duration match mode to look up true segment "
                         "lengths. Auto-derived from --input-dir when its "
                         "name is 'video_context'.")
    ap.add_argument("--pattern",      type=str,  default="*.mp4",
                    help="Recursive glob applied under --input-dir.")
    ap.add_argument("--limit",      type=int,  default=0,
                    help="Process only the first N matching clips (0 = all).")
    ap.add_argument("--list-only",  action="store_true",
                    help="Plan only; don't call the API.")
    ap.add_argument("--verbose",    action="store_true",
                    help="Log every poll status update.")
    ap.add_argument("--log-file",   type=str, default=None,
                    help="Also tee all stdout output to this file (appended, "
                         "line-buffered). Pass 'auto' for "
                         "runninghub_run_<YYYYMMDD-HHMMSS>.log in CWD.")

    # API parameters (all overridable)
    ap.add_argument("--prompt",          type=str, default=DEFAULT_PROMPT,
                    help="Override the per-dataset prompt for ALL clips. "
                         "Default: per-dataset selection (see runninghub/prompts.py).")
    ap.add_argument("--negative-prompt", type=str, default=DEFAULT_NEGATIVE_PROMPT,
                    help="Override the per-dataset negative prompt for ALL clips. "
                         "Default: per-dataset selection.")
    ap.add_argument("--prompt-source", type=str, default=DEFAULT_PROMPT_SOURCE,
                    choices=list(PROMPT_SOURCES),
                    help="static = per-dataset prompts only; "
                         "detection/anticipation = enrich each clip with the "
                         "compiled prompt from --prompt-context-dir (falls "
                         "back to static when a clip has no compiled entry). "
                         "Non-static sources nest outputs under "
                         "<output-dir>/<source>/.")
    ap.add_argument("--prompt-context-dir", type=str,
                    default=DEFAULT_PROMPT_CTX_DIR,
                    help="Root of the compiled prompts "
                         "(<dir>/<source>/<dataset>_prompts.json) written by "
                         "scripts/compile_closed_prompts.py. Required when "
                         "--prompt-source is not 'static'.")
    ap.add_argument("--prompt-include-env",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="Prepend the per-dataset environment framing to "
                         "enriched prompts.")
    ap.add_argument("--resolution",      type=str, default=DEFAULT_RESOLUTION,
                    choices=["720P", "1080P"])
    ap.add_argument("--duration",        type=str, default=DEFAULT_DURATION,
                    help=("Length of new footage in seconds. Either the special "
                          "value 'match' (per-clip = ceil(segment length) "
                          "clamped to [2,15]) or a fixed integer string "
                          "like '2'..'15'."))
    ap.add_argument("--prompt-extend",   action="store_true",
                    default=DEFAULT_PROMPT_EXTEND,
                    help="Enable RunningHub prompt rewriting.")
    ap.add_argument("--seed",            type=int, default=DEFAULT_SEED,
                    help="Use -1 to omit seed (random).")
    ap.add_argument("--poll-interval",   type=float, default=DEFAULT_POLL_INTERVAL)
    ap.add_argument("--max-wait-min",    type=float, default=DEFAULT_MAX_WAIT_MIN)
    ap.add_argument("--min-input-duration", type=float, default=DEFAULT_MIN_INPUT_DUR,
                    help="Drop clips shorter than this (parsed from filename). "
                         "Wan-2.7 requires >=2s; set 0 to disable filtering.")
    ap.add_argument("--max-input-duration", type=float, default=DEFAULT_MAX_INPUT_DUR,
                    help="Drop clips longer than this (parsed from filename). "
                         "Wan-2.7 rejects inputs >10s "
                         "(errorCode 1007 'video duration cannot exceed 10 seconds'); "
                         "set 0 to disable filtering.")

    args = ap.parse_args()
    if args.seed == -1:
        args.seed = None

    args.input_dir = args.input_dir.resolve()
    args.output_dir = args.output_dir.resolve()

    if not args.input_dir.is_dir():
        sys.exit(f"ERROR: --input-dir does not exist: {args.input_dir}")

    # --- Prompt conditioning source (static / detection / anticipation) --- #
    # Non-static sources load the compiled prompt mappings.  Outputs are
    # always nested under <output-dir>/{setting}/{model}/ so the local tree
    # mirrors ClosedVideoExtend/{setting}/{model}/{dataset} and the settings
    # never collide with the resume-skip check.
    args._prompt_context = None
    if args.prompt_source != "static":
        if not args.prompt_context_dir:
            sys.exit(f"ERROR: --prompt-source {args.prompt_source} requires "
                     f"--prompt-context-dir (or generation.prompt_context_dir "
                     f"in the config).")
        ctx_root = Path(args.prompt_context_dir).resolve()
        if not (ctx_root / args.prompt_source).is_dir():
            sys.exit(f"ERROR: no '{args.prompt_source}' subfolder under "
                     f"prompt context dir: {ctx_root}")
        args._prompt_context = PromptContext(ctx_root, args.prompt_source)
    args.output_dir = (args.output_dir
                       / SETTING_BY_SOURCE[args.prompt_source]
                       / MODEL_DIR_NAME)

    # --log-file: tee sys.stdout to a file. Leave sys.stderr untouched so
    # the tqdm progress bar stays on the terminal but doesn't pollute the
    # log with carriage-return updates.
    if args.log_file:
        log_path = (
            Path(f"runninghub_run_{time.strftime('%Y%m%d-%H%M%S')}.log")
            if args.log_file == "auto" else Path(args.log_file)
        )
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # line-buffered so partial writes show up if you `tail -f`
        log_fh = open(log_path, "a", encoding="utf-8", buffering=1)

        class _Tee:
            def __init__(self, *streams):
                self._streams = streams
            def write(self, data):
                for s in self._streams:
                    s.write(data)
            def flush(self):
                for s in self._streams:
                    s.flush()

        sys.stdout = _Tee(sys.stdout, log_fh)
        print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
              f"log opened -> {log_path}\n")

    # Resolve --segments-dir for "match" duration mode
    if args.segments_dir is None and args.duration == "match":
        args.segments_dir = _default_segments_dir(args.input_dir)
    seg_lengths: dict = {}
    if args.duration == "match" and args.segments_dir is not None:
        if args.segments_dir.is_dir():
            seg_lengths = index_segment_lengths(args.segments_dir)
        else:
            print(f"WARNING: --segments-dir does not exist: {args.segments_dir} "
                  f"-- 'match' will fall back to input clip length")

    # Validate --duration: "match" or an integer in [API_MIN..API_MAX]
    if args.duration != "match":
        try:
            d = int(args.duration)
        except ValueError:
            sys.exit(f"ERROR: --duration must be 'match' or an integer, "
                     f"got {args.duration!r}")
        if not API_MIN_DURATION <= d <= API_MAX_DURATION:
            sys.exit(f"ERROR: --duration {d} outside "
                     f"[{API_MIN_DURATION},{API_MAX_DURATION}]")
        args.duration = str(d)

    clips, n_too_short, n_too_long = discover_clips(
        args.input_dir, args.pattern,
        args.min_input_duration, args.max_input_duration,
    )
    if args.limit and args.limit > 0:
        clips = clips[: args.limit]

    # plan summary
    print("=" * 64)
    print("  RunningHub Wan-2.7 video-extend runner")
    print("=" * 64)
    print(f"  input_dir   : {args.input_dir}")
    print(f"  output_dir  : {args.output_dir}")
    print(f"  pattern     : {args.pattern}")
    print(f"  candidates  : {len(clips)}  "
          f"(skipped {n_too_short} below {args.min_input_duration}s, "
          f"{n_too_long} above {args.max_input_duration}s)")
    print(f"  resolution  : {args.resolution}")
    if args.duration == "match":
        src = ("segment length (pnr_end - pnr_start)"
               if seg_lengths else "input clip length (fallback)")
        print(f"  duration    : match  ->  ceil({src}), "
              f"clamped to [{API_MIN_DURATION},{API_MAX_DURATION}]")
        print(f"  segments    : "
              f"{args.segments_dir if seg_lengths else '(not used)'}"
              f"   ({len(seg_lengths)} indexed)")
    else:
        print(f"  duration    : {args.duration}s  (fixed)")
    print(f"  promptExtend: {args.prompt_extend}")
    print(f"  seed        : {args.seed if args.seed is not None else '(random)'}")
    print(f"  poll        : every {args.poll_interval:.0f}s, "
          f"max {args.max_wait_min:.0f} min/clip")
    if args._prompt_context is not None:
        print(f"  prompt src  : {args.prompt_source}  "
              f"(context: {Path(args.prompt_context_dir).resolve()}, "
              f"env_framing={args.prompt_include_env})")
    else:
        print(f"  prompt src  : static")
    if args.prompt is None or args.negative_prompt is None:
        print(f"  prompts     : per-dataset (runninghub/prompts.py); "
              f"CLI override -> "
              f"prompt={'set' if args.prompt else 'no'}, "
              f"negative={'set' if args.negative_prompt else 'no'}")
    else:
        print(f"  prompts     : CLI override (both prompt and negative)")
    if args.list_only or not clips:
        if not clips:
            print("  no clips matched.")
            return
        # Show the per-clip duration distribution that will be sent
        from collections import Counter
        resolved = [resolve_duration(c, args, seg_lengths) for c in clips]
        dist = Counter(resolved)
        print(f"\n  duration distribution that will be sent:")
        for d, n in sorted(dist.items(), key=lambda kv: int(kv[0])):
            print(f"    duration={d:>2}s : {n:>3} clips")

        # Dataset assignment + which prompts they'd get
        ds_dist = Counter(detect_dataset(c) or "unknown" for c in clips)
        print(f"\n  dataset assignment:")
        for ds, n in sorted(ds_dist.items()):
            print(f"    {ds:<12} : {n:>3} clips")

        # When enriching, report how many clips have a compiled prompt.
        if args._prompt_context is not None:
            n_enriched = sum(
                1 for c in clips
                if resolve_prompts_enriched(c, args)[3]["prompt_enriched"])
            print(f"\n  prompt enrichment: {n_enriched}/{len(clips)} clips "
                  f"matched a compiled '{args.prompt_source}' prompt "
                  f"({len(clips) - n_enriched} fall back to static)")

        print(f"\n  prompts that will be used:")
        for ds in sorted(ds_dist):
            sample_clip = next(c for c in clips
                               if (detect_dataset(c) or "unknown") == ds)
            p, n, _, m = resolve_prompts_enriched(sample_clip, args)
            tag = "enriched" if m["prompt_enriched"] else (
                "static" if m["prompt_source"] != "cli" else "cli")
            print(f"    [{ds}]  ({tag}, key={m['prompt_key']})")
            print(f"      prompt          ({len(p)} chars): {p[:120]}"
                  f"{'...' if len(p) > 120 else ''}")
            print(f"      negative_prompt ({len(n)} chars): {n[:120]}"
                  f"{'...' if len(n) > 120 else ''}")

        # Show the first few resolutions for quick sanity
        print(f"\n  first 5 clip -> (duration, dataset) mappings:")
        for c in clips[:5]:
            src   = parse_clip_duration_s(c.name)
            key   = _parse_id_seg(c.name)
            sgl   = seg_lengths.get(key) if (seg_lengths and key) else None
            d     = resolve_duration(c, args, seg_lengths)
            _, _, ds = resolve_prompts(c, args)
            src_s = f"{src:.2f}" if src is not None else "?"
            sgl_s = f"{sgl:.2f}" if sgl is not None else "?"
            print(f"    input={src_s:>5}s  segment={sgl_s:>5}s  -> {d}s"
                  f"  [{ds or 'unknown'}]  {c.name}")
        return

    # run
    print()
    summary = {"ok": 0, "skip_exists": 0, "skip_too_large": 0, "error": 0}
    with tqdm(total=len(clips), unit="clip") as pbar:
        for i, clip in enumerate(clips, 1):
            rec = process_one(clip, args, seg_lengths)
            summary[rec["status"]] = summary.get(rec["status"], 0) + 1
            # One structured line per clip -- captured by the log file.
            err_tail = f"  err={rec.get('error','')[:80]}" if rec["status"] == "error" else ""
            print(f"[{time.strftime('%H:%M:%S')}] "
                  f"[{i:>4}/{len(clips)}] "
                  f"{rec['status']:<12} "
                  f"dur={rec.get('duration_resolved','?')}s "
                  f"elapsed={rec.get('elapsed_s','?')}s "
                  f"task={rec.get('task_id') or '-'}  "
                  f"{clip.name}{err_tail}",
                  flush=True)
            pbar.set_postfix_str(
                f"{rec['status']}  {clip.name[:35]}"
                + (f"  ({rec['elapsed_s']}s)" if rec["elapsed_s"] else "")
            )
            pbar.update(1)

    print("\n--- result ---")
    for k, v in summary.items():
        print(f"  {k:<16}: {v}")


if __name__ == "__main__":
    main()
