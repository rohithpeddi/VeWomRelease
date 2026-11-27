"""
Analyze PNR segment lengths for OOPS and CaptainCook datasets.

Computes the "context" duration (pnr_start → pnr_frame_ts) and full segment
duration (pnr_start → pnr_end) for each PNR annotation, then reports which
segments have context < 2 seconds (the minimum for most video generation models).
"""

import json
import sys
from pathlib import Path
from collections import defaultdict

ANNOTATIONS_DIR = Path(__file__).resolve().parent.parent / "dataloader" / "annotations"


def analyze_dataset(json_path: Path, dataset_name: str):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = []
    for video in data:
        video_id = video.get("video_id", "")
        orig_video_id = video.get("orig_video_id", "")
        pnr_list = video.get("pnr_annotations", [])

        for seg_idx, pnr in enumerate(pnr_list):
            start_time = float(pnr.get("start", 0))
            end_time = float(pnr.get("end", -1))
            pnr_frame_ts = float(pnr.get("pnr_frame_ts", 0))
            pnr_start = float(pnr.get("pnr_start", -1))
            pnr_end = float(pnr.get("pnr_end", -1))

            # Context = pnr_start → pnr_frame_ts
            if pnr_start >= 0:
                context_duration = pnr_frame_ts - pnr_start
            else:
                # No pnr_start, fallback to start → pnr_frame_ts
                context_duration = pnr_frame_ts - start_time

            # Full PNR window = pnr_start → pnr_end
            if pnr_start >= 0 and pnr_end > 0:
                pnr_window_duration = pnr_end - pnr_start
            else:
                pnr_window_duration = None

            # Full segment = start → end
            if end_time > 0:
                segment_duration = end_time - start_time
            else:
                segment_duration = None  # end=-1 means end of video

            # Pre-PNR context from segment start
            pre_pnr_from_segment_start = pnr_frame_ts - start_time

            results.append({
                "video_id": video_id,
                "orig_video_id": orig_video_id,
                "seg_idx": seg_idx,
                "start_time": start_time,
                "end_time": end_time,
                "pnr_start": pnr_start,
                "pnr_end": pnr_end,
                "pnr_frame_ts": pnr_frame_ts,
                "context_duration": context_duration,  # pnr_start → pnr_frame_ts
                "pnr_window_duration": pnr_window_duration,  # pnr_start → pnr_end
                "segment_duration": segment_duration,  # start → end
                "pre_pnr_from_segment_start": pre_pnr_from_segment_start,  # start → pnr_frame_ts
            })

    return results


def print_report(results, dataset_name, threshold=2.0):
    print(f"\n{'='*80}")
    print(f"  DATASET: {dataset_name.upper()}")
    print(f"{'='*80}")
    print(f"  Total segments: {len(results)}")

    # --- Check which have pnr_start/pnr_end ---
    has_pnr_window = [r for r in results if r["pnr_start"] >= 0 and r["pnr_end"] > 0]
    no_pnr_window = [r for r in results if r["pnr_start"] < 0 or r["pnr_end"] <= 0]
    print(f"  Segments with pnr_start/pnr_end: {len(has_pnr_window)}")
    print(f"  Segments WITHOUT pnr_start/pnr_end: {len(no_pnr_window)}")

    # --- Context duration stats (pnr_start → pnr_frame_ts) ---
    context_durations = [r["context_duration"] for r in results]
    print(f"\n  --- Context Duration (pnr_start → pnr_frame_ts) ---")
    print(f"  Min:    {min(context_durations):.3f}s")
    print(f"  Max:    {max(context_durations):.3f}s")
    print(f"  Mean:   {sum(context_durations)/len(context_durations):.3f}s")
    sorted_ctx = sorted(context_durations)
    print(f"  Median: {sorted_ctx[len(sorted_ctx)//2]:.3f}s")

    # --- Pre-PNR from segment start (start → pnr_frame_ts) ---
    pre_pnr_durations = [r["pre_pnr_from_segment_start"] for r in results]
    print(f"\n  --- Pre-PNR from Segment Start (start → pnr_frame_ts) ---")
    print(f"  Min:    {min(pre_pnr_durations):.3f}s")
    print(f"  Max:    {max(pre_pnr_durations):.3f}s")
    print(f"  Mean:   {sum(pre_pnr_durations)/len(pre_pnr_durations):.3f}s")
    sorted_pre = sorted(pre_pnr_durations)
    print(f"  Median: {sorted_pre[len(sorted_pre)//2]:.3f}s")

    # --- Segments below threshold ---
    below_threshold = [r for r in results if r["context_duration"] < threshold]
    above_threshold = [r for r in results if r["context_duration"] >= threshold]

    print(f"\n  --- Segments with context < {threshold}s ---")
    print(f"  Count: {len(below_threshold)} / {len(results)} ({100*len(below_threshold)/len(results):.1f}%)")

    if below_threshold:
        bt_durations = [r["context_duration"] for r in below_threshold]
        print(f"  Duration distribution of short-context segments:")
        buckets = [(0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0)]
        for lo, hi in buckets:
            count = sum(1 for d in bt_durations if lo <= d < hi)
            print(f"    [{lo:.1f}s, {hi:.1f}s): {count}")

    print(f"\n  --- Segments with context >= {threshold}s ---")
    print(f"  Count: {len(above_threshold)} / {len(results)} ({100*len(above_threshold)/len(results):.1f}%)")

    # --- PNR window duration stats ---
    pnr_windows = [r["pnr_window_duration"] for r in results if r["pnr_window_duration"] is not None]
    if pnr_windows:
        print(f"\n  --- PNR Window Duration (pnr_start → pnr_end) ---")
        print(f"  Min:    {min(pnr_windows):.3f}s")
        print(f"  Max:    {max(pnr_windows):.3f}s")
        print(f"  Mean:   {sum(pnr_windows)/len(pnr_windows):.3f}s")
        sorted_pnr = sorted(pnr_windows)
        print(f"  Median: {sorted_pnr[len(sorted_pnr)//2]:.3f}s")

    # --- Full segment duration stats ---
    seg_durations = [r["segment_duration"] for r in results if r["segment_duration"] is not None]
    if seg_durations:
        print(f"\n  --- Full Segment Duration (start → end) ---")
        print(f"  Min:    {min(seg_durations):.3f}s")
        print(f"  Max:    {max(seg_durations):.3f}s")
        print(f"  Mean:   {sum(seg_durations)/len(seg_durations):.3f}s")
        sorted_seg = sorted(seg_durations)
        print(f"  Median: {sorted_seg[len(sorted_seg)//2]:.3f}s")

    # --- Exact segment lengths for segments below threshold ---
    if below_threshold:
        print(f"\n  --- Exact segment lengths for context < {threshold}s ---")
        below_threshold_sorted = sorted(below_threshold, key=lambda x: x["context_duration"])
        for r in below_threshold_sorted[:50]:  # Print first 50
            print(f"    {r['video_id']} seg{r['seg_idx']}: "
                  f"context={r['context_duration']:.3f}s, "
                  f"pnr_start={r['pnr_start']:.3f}, "
                  f"pnr_frame_ts={r['pnr_frame_ts']:.3f}, "
                  f"pnr_end={r['pnr_end']:.3f}, "
                  f"start={r['start_time']:.3f}, "
                  f"end={r['end_time']:.3f}, "
                  f"pre_pnr_from_start={r['pre_pnr_from_segment_start']:.3f}s")
        if len(below_threshold_sorted) > 50:
            print(f"    ... and {len(below_threshold_sorted) - 50} more")

    # --- Extension analysis for short-context segments ---
    print(f"\n  --- Extension Options for Segments with context < {threshold}s ---")
    if below_threshold:
        extendable_from_start = 0
        still_short = 0
        for r in below_threshold:
            if r["pre_pnr_from_segment_start"] >= threshold:
                extendable_from_start += 1
            else:
                still_short += 1

        print(f"  Can reach >= {threshold}s by extending pnr_start back to segment start: {extendable_from_start}")
        print(f"  Still < {threshold}s even using full start→pnr_frame_ts: {still_short}")

        if still_short > 0:
            print(f"\n  Segments that are still short even from segment start:")
            for r in sorted(below_threshold, key=lambda x: x["pre_pnr_from_segment_start"]):
                if r["pre_pnr_from_segment_start"] < threshold:
                    print(f"    {r['video_id']} seg{r['seg_idx']}: "
                          f"start→pnr={r['pre_pnr_from_segment_start']:.3f}s, "
                          f"context(pnr_start→pnr)={r['context_duration']:.3f}s")
    else:
        print(f"  No segments need extension!")

    return results, below_threshold


def main():
    threshold = 2.0

    all_results = {}
    for dataset_name, json_name in [("OOPS", "oops_pnr.json"), ("CaptainCook", "captaincook_pnr.json")]:
        json_path = ANNOTATIONS_DIR / json_name
        if not json_path.exists():
            print(f"WARNING: {json_path} not found, skipping {dataset_name}")
            continue
        results = analyze_dataset(json_path, dataset_name)
        _, below = print_report(results, dataset_name, threshold)
        all_results[dataset_name] = (results, below)

    # --- Cross-dataset summary ---
    print(f"\n{'='*80}")
    print(f"  CROSS-DATASET SUMMARY (threshold = {threshold}s)")
    print(f"{'='*80}")
    for name, (results, below) in all_results.items():
        total = len(results)
        short = len(below)
        ok = total - short
        print(f"  {name}: {ok}/{total} segments OK (>= {threshold}s), {short}/{total} too short (< {threshold}s)")


if __name__ == "__main__":
    main()
