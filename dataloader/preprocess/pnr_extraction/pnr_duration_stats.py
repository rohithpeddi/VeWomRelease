#!/usr/bin/env python3
"""
Stats + duration / context distribution for PNR (point-of-no-return) steps.

Each PNR step is kept only if it has the `pnr_start` / `pnr_end` fields
(the dedicated point-of-no-return step span). The `start` / `end` pair is a
separate placeholder (start=0, end=-1) and is NOT used.

PNR step fields used:
    pnr_start      -- PNR step start time (seconds)
    pnr_end        -- PNR step end time (seconds)
    pnr_frame      -- point-of-no-return frame index
    pnr_frame_ts   -- point-of-no-return timestamp (seconds)

Two metrics, both binned in 5-second buckets (0-5, 5-10, 10-15, ...):
    duration = pnr_end      - pnr_start
    context  = pnr_frame_ts - pnr_start

For oops, the fallback rule for the duration metric is:
    if pnr_end == -1, use the video end time (the step's `end` field);
    if that is also missing or -1, ignore the step.

Outputs (under paths.OUTPUTS_DIR):
    1. Printed stats for each JSON file.
    2. duration histograms per dataset + a combined figure.
    3. context  histograms per dataset + a combined figure.

Usage:
    python dataloader/preprocess/pnr_extraction/pnr_duration_stats.py
"""

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# allow running as a plain script
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ANNOTATION_FILES, MALFORMED_FILE, OUTPUTS_DIR  # noqa: E402

BIN_WIDTH = 5  # seconds per histogram bin


# --------------------------------------------------------------------------- #
def load_pnr_steps(path: Path):
    """Return (records, steps) where steps is a flat list of pnr_annotation dicts."""
    records = json.loads(path.read_text(encoding="utf-8"))
    steps = []
    for rec in records:
        for s in rec.get("pnr_annotations", []) or []:
            steps.append(s)
    return records, steps


def step_duration(s):
    """
    Return (duration, status) for a PNR step.

    duration = pnr_end - pnr_start.

    Rules (erroneous / missing annotations are ignored, duration=None):
      * missing or -1 pnr_start          -> ignore  ("missing")
      * missing pnr_end                  -> ignore  ("missing")
      * pnr_end == -1                    -> fall back to the video end time
                                            (the step's `end` field);
                                            if that is also missing/-1 -> ignore
                                            ("sentinel_no_video_end")
      * negative span (end < start)      -> ignore  ("negative")

    status is one of: "ok", "ok_video_end", "missing",
    "sentinel_no_video_end", "negative".
    """
    ps, pe = s.get("pnr_start"), s.get("pnr_end")
    if ps is None or ps == -1 or pe is None:
        return None, "missing"

    used_video_end = False
    if pe == -1:
        ve = s.get("end")
        if ve is None or ve == -1:
            return None, "sentinel_no_video_end"
        pe = ve
        used_video_end = True

    dur = pe - ps
    if dur < 0:
        return None, "negative"
    return dur, "ok_video_end" if used_video_end else "ok"


def context_duration(s):
    """
    Return (context, status) for a PNR step.

    context = pnr_frame_ts - pnr_start.

    Ignored (context=None):
      * missing or -1 pnr_start / pnr_frame_ts  -> "missing"
      * negative span (pnr_frame_ts < pnr_start) -> "negative"
    """
    ps, ts = s.get("pnr_start"), s.get("pnr_frame_ts")
    if ps is None or ps == -1 or ts is None or ts == -1:
        return None, "missing"
    ctx = ts - ps
    if ctx < 0:
        return None, "negative"
    return ctx, "ok"


def print_stats(name: str, records: list, steps: list, src: Path) -> None:
    n_videos = len(records)
    n_with_pnr = sum(1 for r in records if r.get("pnr_annotations"))
    n_steps = len(steps)

    steps_per_video = [len(r.get("pnr_annotations", []) or []) for r in records]

    results = [step_duration(s) for s in steps]
    by_status = {}
    for _, status in results:
        by_status[status] = by_status.get(status, 0) + 1
    durations = [d for d, _ in results if d is not None]

    print(f"\n{'=' * 64}")
    print(f"  {name}   ({src.name})")
    print(f"{'=' * 64}")
    print(f"  Videos in file              : {n_videos}")
    print(f"  Videos with >=1 PNR step    : {n_with_pnr}")
    print(f"  Total PNR steps             : {n_steps}")
    if steps_per_video:
        print(f"  PNR steps per video         : "
              f"min {min(steps_per_video)}, max {max(steps_per_video)}, "
              f"mean {statistics.mean(steps_per_video):.2f}")
    print(f"  -- step classification ({n_steps} steps) --")
    print(f"    ok (pnr_end annotated)    : {by_status.get('ok', 0)}")
    print(f"    ok (via video end time)   : {by_status.get('ok_video_end', 0)}")
    print(f"    ignored: missing fields   : {by_status.get('missing', 0)}")
    print(f"    ignored: pnr_end -1, no   : {by_status.get('sentinel_no_video_end', 0)}")
    print(f"             video end time")
    print(f"    ignored: negative span    : {by_status.get('negative', 0)}")

    print(f"  -- duration = pnr_end - pnr_start --")
    print(f"    usable steps              : {len(durations)}")
    if durations:
        print(f"    min / max  : {min(durations):.2f}s / {max(durations):.2f}s")
        print(f"    mean / med : {statistics.mean(durations):.2f}s / "
              f"{statistics.median(durations):.2f}s")

    ctx = [c for c, _ in (context_duration(s) for s in steps) if c is not None]
    print(f"  -- context = pnr_frame_ts - pnr_start --")
    print(f"    usable steps              : {len(ctx)}")
    if ctx:
        print(f"    min / max  : {min(ctx):.2f}s / {max(ctx):.2f}s")
        print(f"    mean / med : {statistics.mean(ctx):.2f}s / "
              f"{statistics.median(ctx):.2f}s")


def get_durations(steps: list):
    durations = [d for d, _ in (step_duration(s) for s in steps) if d is not None]
    return durations, "duration = pnr_end - pnr_start"


def get_contexts(steps: list):
    contexts = [c for c, _ in (context_duration(s) for s in steps) if c is not None]
    return contexts, "context = pnr_frame_ts - pnr_start"


def plot_distribution(name: str, values: list, label: str, ax) -> None:
    if not values:
        ax.set_title(f"{name}: no data")
        return

    max_v = max(values)
    n_bins = int(max_v // BIN_WIDTH) + 1
    edges = [i * BIN_WIDTH for i in range(n_bins + 1)]
    counts = [0] * n_bins
    for v in values:
        idx = min(int(v // BIN_WIDTH), n_bins - 1)
        counts[idx] += 1

    tick_labels = [f"{edges[i]:g}-{edges[i + 1]:g}" for i in range(n_bins)]
    bars = ax.bar(range(n_bins), counts, width=0.85,
                  color="#4C72B0", edgecolor="black")
    ax.bar_label(bars, padding=2, fontsize=8)
    ax.set_xticks(range(n_bins))
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("Duration bin (seconds)")
    ax.set_ylabel("Number of PNR steps")
    ax.set_title(f"{name}  ({len(values)} PNR steps)\n{label}", fontsize=9)
    ax.grid(axis="y", alpha=0.3)


def render_metric(loaded: dict, get_fn, slug: str, suptitle: str) -> None:
    fig, axes = plt.subplots(1, len(loaded), figsize=(7 * len(loaded), 5))
    if len(loaded) == 1:
        axes = [axes]

    print(f"\n  [{slug}]")
    for ax, (name, (records, steps)) in zip(axes, loaded.items()):
        values, label = get_fn(steps)
        plot_distribution(name, values, label, ax)

        fig_i, ax_i = plt.subplots(figsize=(8, 5))
        plot_distribution(name, values, label, ax_i)
        fig_i.tight_layout()
        single = OUTPUTS_DIR / f"pnr_{slug}_{name}.png"
        fig_i.savefig(single, dpi=150)
        plt.close(fig_i)
        print(f"    saved: {single}")

    fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout()
    combined = OUTPUTS_DIR / f"pnr_{slug}_combined.png"
    fig.savefig(combined, dpi=150)
    plt.close(fig)
    print(f"    saved: {combined}")


# --------------------------------------------------------------------------- #
def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    loaded = {}

    print("\n" + "#" * 64)
    print("#  PNR STEP STATISTICS")
    print("#" * 64)

    for name, path in ANNOTATION_FILES.items():
        if not path.is_file():
            print(f"\nWARNING: {path} not found -- skipping")
            continue
        records, steps = load_pnr_steps(path)
        loaded[name] = (records, steps)
        print_stats(name, records, steps, path)

    render_metric(loaded, get_durations, "duration",
                  "PNR step duration distribution  (pnr_end - pnr_start)")
    render_metric(loaded, get_contexts, "context",
                  "PNR context distribution  (pnr_frame_ts - pnr_start)")

    write_malformed(loaded)
    print()


def write_malformed(loaded: dict) -> None:
    """Dump every PNR step that fails step_duration validation, with the
    issue type and surrounding video metadata, to paths.MALFORMED_FILE."""
    out = {
        "description": (
            "PNR steps whose duration (pnr_end - pnr_start) is not usable, "
            "and the reason. Excluded from the duration distribution. "
            "Issue codes: missing | sentinel_no_video_end | negative."
        ),
    }
    for name, (records, _) in loaded.items():
        bad = []
        for rec in records:
            for i, step in enumerate(rec.get("pnr_annotations", []) or []):
                dur, status = step_duration(step)
                if dur is not None:
                    continue
                bad.append({
                    "video_id":      rec.get("video_id"),
                    "orig_video_id": rec.get("orig_video_id"),
                    "step_index":    i,
                    "issue":         status,
                    "pnr_start":     step.get("pnr_start"),
                    "pnr_end":       step.get("pnr_end"),
                })
        out[name] = bad

    MALFORMED_FILE.parent.mkdir(parents=True, exist_ok=True)
    MALFORMED_FILE.write_text(
        json.dumps(out, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    counts = ", ".join(f"{k}={len(v)}" for k, v in out.items() if isinstance(v, list))
    print(f"\n  malformed steps ({counts}) -> {MALFORMED_FILE}")


if __name__ == "__main__":
    main()
