#!/usr/bin/env python3
"""
Generation Pipeline Status — progress estimate for running generation jobs.

Scans generation logs (nohup logs from ``run_plugin_ablation.py`` /
``run_generation_v2v.py`` and PBS ``gen_testing.o*`` files) and reports,
per run:

- run state: RUNNING / DONE / FAILED / STALLED (no log growth recently)
- which variant is in flight (m of n planned) and on which
  dataset/segment
- chunk progress within the segment and denoising-step progress within
  the chunk (parsed from the tqdm lines), with s/it
- rough ETA for the current variant and for the whole run

Everything is estimated from the log text alone — pure stdlib, no torch;
run it on the cluster (or anywhere the logs are):

    python scripts/generation_pipeline_status.py                # gen_*.log + gen_testing.o*
    python scripts/generation_pipeline_status.py mylog.log ...  # explicit globs
    watch -n 60 python scripts/generation_pipeline_status.py    # live view

ETAs assume the remaining denoising steps dominate; VAE decode/save adds
~1 min per chunk which is folded in as a constant.
"""

import argparse
import glob
import math
import re
import sys
import time
from pathlib import Path

# Denoising steps per chunk (Wan default) — read from tqdm totals anyway;
# this is only the fallback before the first tqdm line appears.
DEFAULT_STEPS = 30
# Non-denoising overhead per chunk (VAE decode, save, prep), seconds.
CHUNK_OVERHEAD_S = 60.0
# Log silent for this long while unfinished => STALLED.
STALL_AFTER_S = 15 * 60

_VARIANTS_RE = re.compile(r"Variants:\s+\[(?P<names>[^\]]*)\]")
_SEGMENTS_RE = re.compile(r"Segments:\s+(?P<n>\d+) per dataset")
_DATASETS_RE = re.compile(r"Datasets:\s+\[(?P<names>[^\]]*)\]")
_SEG_HDR_RE = re.compile(
    r"──\s+(?P<dataset>\S+)/(?P<segment>\S+)\s+──\s+ctx=(?P<ctx>\d+)f\s+"
    r"gen=(?P<gen>\d+)f")
_CHUNK_RE = re.compile(
    r"Chunk\s+(?P<idx>\d+)\s+\(V2V\):\s+(?P<gen>\d+)\s+gen frames.*?"
    r"\((?P<remaining>\d+)\s+remaining\)")
_TQDM_RE = re.compile(
    r"(?P<step>\d+)/(?P<total>\d+)\s+\[[\d:]+<[\d:?]+,\s*"
    r"(?P<rate>[\d.]+)s/it\]")
_TIMING_RE = re.compile(r"^TIMING \| variant=(?P<variant>\S+)")
_BRACKET_OK_RE = re.compile(r"^\s*\[[\w+]+\s*\]\s+[\d.]+s\s+→")
_FAILED_RE = re.compile(r"FAILED after|Traceback \(most recent call last\)|"
                        r"CUDA out of memory|torch.OutOfMemoryError")
_DONE_RE = re.compile(r"SUMMARY \(overhead vs baseline")


def _fmt_dur(seconds):
    if seconds is None:
        return "?"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else (f"{m}m{s:02d}s" if m else f"{s}s")


def analyze_log(path):
    """Parse one log into a status dict."""
    p = Path(path)
    try:
        # tqdm progress uses \r updates on one line — normalize to \n.
        text = p.read_text(encoding="utf-8", errors="replace") \
                .replace("\r", "\n")
    except OSError as e:
        return {"path": str(p), "state": f"UNREADABLE ({e})"}

    lines = text.splitlines()
    st = {
        "path": str(p),
        "age_s": None, "silent_s": None,
        "variants": [], "datasets": [], "segments_per_dataset": 1,
        "done_variants": 0, "failed": 0,
        "segment": None, "gen_frames": None,
        "chunk_idx": None, "chunks_total": None, "frames_remaining": None,
        "step": None, "steps_total": DEFAULT_STEPS, "rate": None,
        "loading_shards": None,
        "state": "RUNNING", "eta_variant_s": None, "eta_run_s": None,
        "variant_times": [],
    }
    try:
        stat = p.stat()
        st["age_s"] = time.time() - stat.st_ctime
        st["silent_s"] = time.time() - stat.st_mtime
    except OSError:
        pass

    timing_count = 0
    bracket_count = 0
    for line in lines:
        m = _VARIANTS_RE.search(line)
        if m:
            st["variants"] = [v.strip(" '\"")
                              for v in m.group("names").split(",") if v.strip()]
        m = _DATASETS_RE.search(line)
        if m:
            st["datasets"] = [v.strip(" '\"")
                              for v in m.group("names").split(",") if v.strip()]
        m = _SEGMENTS_RE.search(line)
        if m:
            st["segments_per_dataset"] = int(m.group("n"))
        m = _SEG_HDR_RE.search(line)
        if m:
            st["segment"] = f"{m.group('dataset')}/{m.group('segment')}"
            st["gen_frames"] = int(m.group("gen"))
            st["chunk_idx"] = None          # new segment resets chunk state
            st["frames_remaining"] = None
        m = _CHUNK_RE.search(line)
        if m:
            st["chunk_idx"] = int(m.group("idx"))
            chunk_gen = int(m.group("gen"))
            st["frames_remaining"] = int(m.group("remaining"))
            if chunk_gen > 0:
                st["chunks_total"] = st["chunk_idx"] + \
                    math.ceil(st["frames_remaining"] / chunk_gen)
        m = _TQDM_RE.search(line)
        if m:
            if "checkpoint shards" in line:
                st["loading_shards"] = (f"{m.group('step')}/"
                                        f"{m.group('total')}")
            else:
                st["loading_shards"] = None
                st["step"] = int(m.group("step"))
                st["steps_total"] = int(m.group("total"))
                st["rate"] = float(m.group("rate"))
        if _TIMING_RE.match(line):
            timing_count += 1
        if _BRACKET_OK_RE.match(line):
            bracket_count += 1
            bm = re.search(r"\]\s+([\d.]+)s", line)
            if bm:
                st["variant_times"].append(float(bm.group(1)))
        if _FAILED_RE.search(line):
            st["failed"] += 1

    st["done_variants"] = max(timing_count, bracket_count)
    planned = (len(st["variants"]) * max(1, len(st["datasets"]))
               * st["segments_per_dataset"]) or None
    st["planned_variants"] = planned

    if _DONE_RE.search(text):
        st["state"] = "FAILED" if st["failed"] else "DONE"
    elif st["failed"]:
        st["state"] = "ERRORS (still running)"
    elif st["silent_s"] is not None and st["silent_s"] > STALL_AFTER_S:
        st["state"] = "STALLED?"

    # ---- ETA ----
    if st["state"].startswith(("RUNNING", "ERRORS")) and st["rate"]:
        steps_left_chunk = max(0, st["steps_total"] - (st["step"] or 0))
        eta = steps_left_chunk * st["rate"] + CHUNK_OVERHEAD_S
        if st["chunk_idx"] and st["chunks_total"]:
            chunks_left = max(0, st["chunks_total"] - st["chunk_idx"])
            eta += chunks_left * (st["steps_total"] * st["rate"]
                                  + CHUNK_OVERHEAD_S)
        st["eta_variant_s"] = eta
        if planned:
            per_variant = (sum(st["variant_times"]) / len(st["variant_times"])
                           if st["variant_times"] else
                           (st["chunks_total"] or 1)
                           * (st["steps_total"] * st["rate"]
                              + CHUNK_OVERHEAD_S))
            remaining_variants = max(
                0, planned - st["done_variants"] - 1)
            st["eta_run_s"] = eta + remaining_variants * per_variant
    return st


def print_status(st):
    print(f"\n  {st['path']}")
    if "variants" not in st:
        print(f"    {st['state']}")
        return
    planned = st["planned_variants"]
    head = f"    [{st['state']}]"
    if st["age_s"] is not None:
        head += (f"  running {_fmt_dur(st['age_s'])}, "
                 f"last output {_fmt_dur(st['silent_s'])} ago")
    print(head)
    if st["variants"]:
        cur = ""
        if st["state"].startswith(("RUNNING", "ERRORS", "STALLED")) \
                and planned and st["done_variants"] < planned:
            nxt = min(st["done_variants"], len(st["variants"]) - 1)
            cur = f" | current: {st['variants'][nxt]}"
        print(f"    variants done: {st['done_variants']}"
              f"/{planned or '?'}{cur}"
              + (f" | failed: {st['failed']}" if st["failed"] else ""))
    if st.get("loading_shards"):
        print(f"    loading model: checkpoint shard {st['loading_shards']}")
    if st["segment"]:
        chunk = ""
        if st["chunk_idx"]:
            chunk = (f" | chunk {st['chunk_idx']}"
                     f"/{st['chunks_total'] or '?'}")
        step = ""
        if st["step"] is not None:
            step = (f" | step {st['step']}/{st['steps_total']}"
                    f" ({st['rate']}s/it)" if st["rate"] else "")
        print(f"    segment: {st['segment']}{chunk}{step}")
    if st["eta_variant_s"] is not None:
        print(f"    ETA: ~{_fmt_dur(st['eta_variant_s'])} (current variant)"
              + (f", ~{_fmt_dur(st['eta_run_s'])} (whole run)"
                 if st["eta_run_s"] is not None else ""))


def main():
    parser = argparse.ArgumentParser(
        description="Estimate progress of generation runs from their logs.")
    parser.add_argument("globs", nargs="*",
                        default=["gen_*.log", "gen_testing.o*"],
                        help="Log files/globs (default: gen_*.log and "
                             "gen_testing.o* in the current directory)")
    args = parser.parse_args()

    paths = []
    for g in args.globs:
        paths.extend(sorted(glob.glob(g)))
    paths = list(dict.fromkeys(paths))
    if not paths:
        print("No logs matched. Run from the directory holding the "
              "gen_*.log files, or pass globs explicitly.")
        sys.exit(1)

    print("=" * 76)
    print("  GENERATION PIPELINE STATUS")
    print("=" * 76)
    states = []
    for path in paths:
        st = analyze_log(path)
        states.append(st)
        print_status(st)
    running = sum(1 for s in states
                  if s.get("state", "").startswith(("RUNNING", "ERRORS")))
    done = sum(1 for s in states if s.get("state") == "DONE")
    print(f"\n  {len(states)} logs: {running} running, {done} done, "
          f"{len(states) - running - done} other")
    print("=" * 76)


if __name__ == "__main__":
    main()
