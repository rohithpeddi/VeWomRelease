#!/usr/bin/env python3
"""
Sample PNR steps for downstream use.

A PNR step is eligible iff:
    duration = pnr_end      - pnr_start   <  15 s   (max_duration)
    context  = pnr_frame_ts - pnr_start   >   2 s   (min_context)

The context lower bound matches Wan-2.7 video-extend's hard minimum input
length, so every sampled step can be fed to the extension model as-is.

Sampling units differ per dataset:

captaincook
    50 PNR STEPS drawn uniformly at random, without replacement, from every
    eligible step across all videos (a video with multiple eligible steps
    contributes each step independently).

oops
    200 VIDEOS drawn via systematic random sampling, without replacement,
    using only the first PNR step (seg0):
      1. filter eligible videos (seg0 must satisfy both rules)
      2. sort eligible videos by `video_id` (lexicographic)
      3. split the sorted list into 200 equal strata
      4. pick one random video from each stratum

Output: paths.SAMPLED_FILE -- a single JSON with full annotation records
of the sampled units, keyed by dataset. Every entry carries a
`sampled_step_index` field that tells the downstream context extractor
which PNR step to trim (always 0 for oops, possibly >0 for captaincook).

Usage:
    python dataloader/preprocess/pnr_extraction/sample_pnr_videos.py
    python dataloader/preprocess/pnr_extraction/sample_pnr_videos.py --seed 7
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ANNOTATION_FILES, SAMPLED_FILE  # noqa: E402
from pnr_duration_stats import context_duration, load_pnr_steps, step_duration  # noqa: E402

MAX_DURATION = 15.0  # seconds; upper bound on pnr_end - pnr_start
MIN_CONTEXT  = 2.0   # seconds; lower bound on pnr_frame_ts - pnr_start
                     # (Wan-2.7 video-extend rejects inputs shorter than 2s)
MAX_CONTEXT  = 10.0  # seconds; upper bound on pnr_frame_ts - pnr_start
                     # (Wan-2.7 video-extend rejects inputs longer than 10s,
                     # errorCode 1007 "video duration cannot exceed 10 seconds")
N_CAPTAINCOOK = 50
N_OOPS = 200


def _step_passes(step: dict, max_duration: float,
                 min_context: float, max_context: float) -> bool:
    dur, _ = step_duration(step)
    ctx, _ = context_duration(step)
    if dur is None or ctx is None:
        return False
    return dur < max_duration and min_context <= ctx <= max_context


def eligible_units(records: list,
                   max_duration: float = MAX_DURATION,
                   min_context: float = MIN_CONTEXT,
                   max_context: float = MAX_CONTEXT,
                   all_steps: bool = False) -> list:
    """
    Return a list of (record, step_index) sampling units.

    If ``all_steps`` is False, only seg0 is considered (one unit per
    qualifying video). If True, every PNR step is evaluated independently
    so a multi-step video can contribute multiple units.

    A step qualifies iff it satisfies ALL THREE:
        duration  =  pnr_end       - pnr_start   <   max_duration
        context   =  pnr_frame_ts  - pnr_start   >=  min_context
        context                                  <=  max_context
    """
    out = []
    for rec in records:
        steps = rec.get("pnr_annotations", []) or []
        if not steps:
            continue
        candidates = enumerate(steps) if all_steps else [(0, steps[0])]
        for idx, step in candidates:
            if _step_passes(step, max_duration, min_context, max_context):
                out.append((rec, idx))
    return out


def units_to_records(units: list) -> list:
    """Attach `sampled_step_index` to each record so a unit becomes a single
    JSON-serialisable dict. The same underlying video can appear multiple
    times if more than one of its steps was sampled."""
    out = []
    for rec, idx in units:
        out.append({**rec, "sampled_step_index": idx})
    return out


def sample_random(records: list, n: int, rng: random.Random) -> list:
    """
    Without-replacement uniform random sample. If `n` exceeds the pool size,
    returns the entire pool (no error). Caller logs the shortfall.
    """
    n = min(n, len(records))
    return rng.sample(records, n) if n else []


def sample_systematic(records: list, n: int, rng: random.Random,
                      sort_key=lambda r: r.get("video_id", "")) -> list:
    """
    Sort `records` by `sort_key`, split into n equal-sized strata, pick one
    record at random from each stratum. No replacement. If `n` exceeds the
    pool size, returns the entire pool sorted (no error).
    """
    if not records:
        return []
    n = min(n, len(records))
    sorted_recs = sorted(records, key=sort_key)
    total = len(sorted_recs)
    out = []
    for i in range(n):
        lo = i * total // n
        hi = (i + 1) * total // n
        if hi <= lo:
            hi = lo + 1
        out.append(sorted_recs[rng.randrange(lo, hi)])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42, help="RNG seed (default 42)")
    ap.add_argument("--mode", choices=["sample", "all"], default="sample",
                    help="'sample' (default): random sample of N_CAPTAINCOOK + "
                         "N_OOPS using the existing per-dataset rules. "
                         "'all': include every eligible PNR step from both "
                         "datasets (no random selection, no caps, multi-step "
                         "videos contribute every qualifying step).")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    # captaincook -- step-level pool (one unit per qualifying PNR step)
    cc_records, cc_all_steps = load_pnr_steps(ANNOTATION_FILES["captaincook"])
    cc_units = eligible_units(cc_records, all_steps=True)

    # oops -- seg0 only in sample mode, every step in 'all' mode
    oops_records, _ = load_pnr_steps(ANNOTATION_FILES["oops"])
    oops_units = eligible_units(oops_records, all_steps=(args.mode == "all"))

    if args.mode == "all":
        cc_sampled_units   = cc_units
        oops_sampled_units = sorted(oops_units,
                                    key=lambda u: u[0].get("video_id", ""))
    else:
        cc_sampled_units = sample_random(cc_units, N_CAPTAINCOOK, rng)
        oops_sampled_units = sample_systematic(
            oops_units, N_OOPS, rng,
            sort_key=lambda u: u[0].get("video_id", ""),
        )

    cc_sample   = units_to_records(cc_sampled_units)
    oops_sample = units_to_records(oops_sampled_units)

    payload = {
        "_meta": {
            "seed": args.seed,
            "mode": args.mode,
            "max_duration_seconds": MAX_DURATION,
            "min_context_seconds":  MIN_CONTEXT,
            "max_context_seconds":  MAX_CONTEXT,
            "eligibility": (
                "PNR step satisfies "
                "duration (pnr_end - pnr_start) < max_duration_seconds "
                "AND min_context_seconds <= context (pnr_frame_ts - pnr_start) "
                "<= max_context_seconds"
            ),
            "captaincook": {
                "unit": "PNR step",
                "method": ("take every eligible step" if args.mode == "all"
                           else "uniform random over all eligible steps, "
                                "without replacement"),
                "n_videos_total":   len(cc_records),
                "n_steps_total":    len(cc_all_steps),
                "n_eligible_steps": len(cc_units),
                "n_sampled":        len(cc_sample),
            },
            "oops": {
                "unit": "PNR step" if args.mode == "all"
                        else "video (seg0 only)",
                "method": ("take every eligible step, sorted by video_id"
                           if args.mode == "all"
                           else "systematic random without replacement: sort "
                                "eligible videos by video_id, split into 200 "
                                "equal strata, pick one random video per stratum"),
                "sort_key": "video_id",
                "n_videos_total":    len(oops_records),
                "n_eligible_units":  len(oops_units),
                "n_sampled":         len(oops_sample),
            },
        },
        "captaincook": cc_sample,
        "oops": oops_sample,
    }

    SAMPLED_FILE.parent.mkdir(parents=True, exist_ok=True)
    SAMPLED_FILE.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=" * 64)
    print("  Sampled PNR units")
    print("=" * 64)
    print(f"  Mode              : {args.mode}"
          + ("  (every eligible step)" if args.mode == "all" else "  (random)"))
    print(f"  Seed              : {args.seed}")
    print(f"  step eligibility  : duration < {MAX_DURATION}s "
          f"AND {MIN_CONTEXT}s <= context <= {MAX_CONTEXT}s")
    print()
    print(f"  captaincook  (unit = PNR step)")
    print(f"    videos / steps  : {len(cc_records)} / {len(cc_all_steps)}")
    print(f"    eligible steps  : {len(cc_units)}")
    print(f"    selected        : {len(cc_sample)}")
    print()
    print(f"  oops  "
          + ("(unit = PNR step)" if args.mode == "all"
             else "(unit = video, seg0)"))
    print(f"    videos          : {len(oops_records)}")
    print(f"    eligible units  : {len(oops_units)}")
    print(f"    selected        : {len(oops_sample)}")
    print()
    print(f"  TOTAL selected    : {len(cc_sample) + len(oops_sample)}")
    print(f"  Output: {SAMPLED_FILE}")


if __name__ == "__main__":
    main()
