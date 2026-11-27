"""Generate dataset statistics (intermediate files + paper figures) for the benchmark.

Computes OOPS-Figure-3-style statistics restricted to the finalized paper
allowlists (oops: 1439 segments, captaincook: 120 segments), plus semantic and
label-space distributions sourced from:

  - dataloader/annotations/{oops,captaincook}_pnr.json      (temporal PNR labels)
  - /path/to/VideoWorldOOD/VideoOOD/{ds}/               (parent videos, ffprobe)
  - /path/to/VideoWorldOOD/VideoOOD_segments/{ds}/      (segment clips, ffprobe)
  - /path/to/VideoWorldOOD/TextualAnticipation/GroundTruth/  (GT textual anticipations)
  - assets/dataset_stats/raw/pragya_cache/                  (vlm_discovery.json, pulled from the cluster)
  - assets/dataset_stats/raw/predictions/                   (cascaded/qwen3vl_30b_a3b predictions)
  - annotations/captaincook/             (error tags, rectifiability)

Outputs land in assets/dataset_stats/{intermediate,figures} plus stats_macros.tex.

Usage:
    python scripts/generate_dataset_stats.py --stage all
    python scripts/generate_dataset_stats.py --stage probe|temporal|semantic|ccerrors|counts|figures|macros
"""

import argparse
import csv
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/path/to/VideoWorldOOD")
ANNOT_REPO = Path("/path/to/annotations_root")
OUT = REPO / "assets" / "dataset_stats"
RAW = OUT / "raw"
INTER = OUT / "intermediate"
FIGS = OUT / "figures"

DATASETS = ("oops", "captaincook")
ALLOWLISTS = {
    "oops": REPO / "dataloader" / "datasets" / "oops_video_ids.txt",
    "captaincook": REPO / "dataloader" / "datasets" / "captaincook_video_ids.txt",
}
PNR_FILES = {
    "oops": REPO / "dataloader" / "annotations" / "oops_pnr.json",
    "captaincook": REPO / "dataloader" / "annotations" / "captaincook_pnr.json",
}
GT_ROOT = DATA_ROOT / "TextualAnticipation" / "GroundTruth"
GT_MODELS = ("gemini31pro", "qwen3vl")  # primary, fallback

SEG_KEY_RE = re.compile(r"^(?P<key>.+_seg\d+)(?:_|$)")


def load_allowlist(ds):
    return [ln.strip() for ln in ALLOWLISTS[ds].read_text().splitlines() if ln.strip()]


def load_pnr_by_key(ds):
    """Return {segment_key: (record, pnr_annotation)} for a dataset."""
    records = json.loads(PNR_FILES[ds].read_text())
    out = {}
    for rec in records:
        for i, ann in enumerate(rec.get("pnr_annotations") or []):
            out[f"{rec['video_id']}_seg{i}"] = (rec, ann)
    return out


def key_to_video_id(key):
    return key.rsplit("_seg", 1)[0]


def ffprobe(path):
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
        "-show_entries", "format=duration",
        "-of", "json", str(path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        info = json.loads(res.stdout)
        st = (info.get("streams") or [{}])[0]
        num, _, den = (st.get("r_frame_rate") or "0/1").partition("/")
        fps = float(num) / float(den) if float(den or 1) else None
        return {
            "duration": float(info.get("format", {}).get("duration", 0)) or None,
            "fps": round(fps, 3) if fps else None,
            "width": st.get("width"),
            "height": st.get("height"),
            "nb_frames": int(st["nb_frames"]) if st.get("nb_frames", "").isdigit() else None,
        }
    except Exception:
        return {"duration": None, "fps": None, "width": None, "height": None, "nb_frames": None}


# --------------------------------------------------------------------------- #
# Stage: probe                                                                #
# --------------------------------------------------------------------------- #

def stage_probe():
    rows = []
    for ds in DATASETS:
        keys = load_allowlist(ds)
        vids = sorted({key_to_video_id(k) for k in keys})
        seg_dir = DATA_ROOT / "VideoOOD_segments" / ds
        seg_files = {}
        for f in seg_dir.iterdir():
            m = SEG_KEY_RE.match(f.stem)
            if m:
                seg_files[m.group("key")] = f

        parent_paths = {v: DATA_ROOT / "VideoOOD" / ds / f"{v}.mp4" for v in vids}
        with ThreadPoolExecutor(max_workers=16) as ex:
            parent_meta = dict(zip(vids, ex.map(lambda v: ffprobe(parent_paths[v]), vids)))
            seg_meta = dict(zip(keys, ex.map(
                lambda k: ffprobe(seg_files[k]) if k in seg_files else {"duration": None}, keys)))

        missing_parent = [v for v in vids if parent_meta[v]["duration"] is None]
        missing_seg = [k for k in keys if seg_meta[k].get("duration") is None]
        print(f"[probe] {ds}: {len(keys)} segments, {len(vids)} parents; "
              f"missing parent probes: {len(missing_parent)}, missing segment clips: {len(missing_seg)}")

        for k in keys:
            v = key_to_video_id(k)
            pm, sm = parent_meta[v], seg_meta[k]
            rows.append({
                "segment_key": k, "dataset": ds, "video_id": v,
                "parent_duration": pm["duration"], "fps": pm["fps"],
                "width": pm["width"], "height": pm["height"],
                "segfile_duration": sm.get("duration"),
            })

    INTER.mkdir(parents=True, exist_ok=True)
    with open(INTER / "video_metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[probe] wrote {INTER / 'video_metadata.csv'} ({len(rows)} rows)")


# --------------------------------------------------------------------------- #
# Stage: temporal                                                             #
# --------------------------------------------------------------------------- #

def stage_temporal():
    meta = {r["segment_key"]: r for r in csv.DictReader(open(INTER / "video_metadata.csv"))}
    rows = []
    for ds in DATASETS:
        pnr = load_pnr_by_key(ds)
        for k in load_allowlist(ds):
            rec, ann = pnr[k]
            m = meta.get(k, {})
            pnr_ts = ann.get("pnr_frame_ts")
            pnr_start, pnr_end = ann.get("pnr_start"), ann.get("pnr_end")
            clip_len = (pnr_end - pnr_start) if (pnr_start is not None and pnr_end is not None) else None
            context = (pnr_ts - pnr_start) if (pnr_ts is not None and pnr_start is not None) else None
            onset_frac = ((pnr_ts - pnr_start) / clip_len) if (pnr_ts is not None and clip_len and clip_len > 0) else None
            rows.append({
                "segment_key": k, "dataset": ds,
                "clip_len": round(clip_len, 3) if clip_len is not None else None,
                "context": round(context, 3) if context is not None else None,
                "onset_frac": round(onset_frac, 4) if onset_frac is not None else None,
                "fps": m.get("fps"), "width": m.get("width"), "height": m.get("height"),
            })

    with open(INTER / "temporal_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def summarize(vals):
        vals = sorted(v for v in vals if v is not None)
        if not vals:
            return None
        n = len(vals)
        return {"n": n, "mean": round(sum(vals) / n, 3),
                "median": round(vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2, 3),
                "min": round(vals[0], 3), "max": round(vals[-1], 3)}

    summary = {}
    for ds in DATASETS:
        sub = [r for r in rows if r["dataset"] == ds]
        summary[ds] = {
            col: summarize([r[col] for r in sub])
            for col in ("clip_len", "context", "onset_frac")
        }
        res = Counter(f"{r['width']}x{r['height']}" for r in sub if r["width"])
        fps = Counter(r["fps"] for r in sub if r["fps"])
        summary[ds]["resolutions"] = dict(res.most_common(8))
        summary[ds]["fps_top"] = {str(k): v for k, v in fps.most_common(8)}
    (INTER / "temporal_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[temporal] wrote temporal_stats.csv ({len(rows)} rows) + temporal_summary.json")
    for ds in DATASETS:
        print(f"  {ds}: clip_len {summary[ds]['clip_len']}, onset_frac {summary[ds]['onset_frac']}")


# --------------------------------------------------------------------------- #
# Stage: semantic                                                             #
# --------------------------------------------------------------------------- #

def load_gt(ds, key):
    for m in GT_MODELS:
        p = GT_ROOT / m / ds / f"{key}.json"
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8")), m
            except Exception:
                continue
    return None, None


def stage_semantic():
    out = {}
    for ds in DATASETS:
        keys = load_allowlist(ds)
        verbs, sctypes, predicates = Counter(), Counter(), Counter()
        objects, node_labels = Counter(), Counter()
        nodes_per_frame, edges_per_frame, event_words = [], [], []
        n_gt, gt_src = 0, Counter()
        for k in keys:
            gt, src = load_gt(ds, k)
            if gt is None:
                continue
            n_gt += 1
            gt_src[src] += 1
            ev = (gt.get("event_prediction") or {}).get("event") or ""
            if ev.strip():
                event_words.append(len(ev.split()))
            ia = gt.get("interaction_anticipation") or {}
            for fr in ia.get("frames") or []:
                for it in fr.get("interactions") or []:
                    if it.get("verb"):
                        verbs[it["verb"].strip().lower()] += 1
                    if it.get("state_change_type"):
                        sctypes[it["state_change_type"].strip().lower()] += 1
                    for ok in ("primary_object", "tool_object", "destination"):
                        v = (it.get(ok) or "").strip().lower()
                        if v:
                            objects[v] += 1
            sg = gt.get("scene_graph_anticipation") or {}
            for nd in sg.get("nodes") or []:
                lbl = (nd.get("label") or "").strip().lower()
                if lbl:
                    node_labels[lbl] += 1
            for fr in sg.get("frames") or []:
                nodes_per_frame.append(len(fr.get("nodes") or []))
                edges_per_frame.append(len(fr.get("edges") or []))
                for e in fr.get("edges") or []:
                    if e.get("predicate"):
                        predicates[e["predicate"].strip().lower()] += 1
        out[ds] = {
            "n_segments_with_gt": n_gt, "gt_source": dict(gt_src),
            "verbs": dict(verbs.most_common()), "state_change_types": dict(sctypes.most_common()),
            "predicates": dict(predicates.most_common()),
            "interaction_objects": dict(objects.most_common()),
            "sg_node_labels": dict(node_labels.most_common()),
            "nodes_per_frame": nodes_per_frame, "edges_per_frame": edges_per_frame,
            "event_word_counts": event_words,
        }
        print(f"[semantic:gt] {ds}: {n_gt}/{len(keys)} GT files ({dict(gt_src)}); "
              f"{len(verbs)} verbs, {len(predicates)} predicates, {len(sctypes)} state-change types")
    (INTER / "semantic_gt.json").write_text(json.dumps(out, indent=2))

    # Mishap types from best-coverage model predictions (cascaded/qwen3vl_30b_a3b).
    pred_root = RAW / "predictions"
    mishap = {}
    for ds in DATASETS:
        keys = set(load_allowlist(ds))
        types, wf = Counter(), Counter()
        n = 0
        for f in (pred_root / ds).glob("*.json"):
            if f.stem not in keys:
                continue
            try:
                p = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            m = p.get("mishap") or {}
            n += 1
            t = (m.get("mishap_type") or "").strip().lower().replace("_", " ")
            if t:
                types[t] += 1
            wf[str(m.get("will_fail"))] += 1
        mishap[ds] = {"n_predictions": n, "mishap_types": dict(types.most_common()),
                      "will_fail": dict(wf)}
        print(f"[semantic:mishap] {ds}: {n} predictions, {len(types)} mishap types, "
              f"top: {list(types.most_common(5))}")
    (INTER / "mishap_types.json").write_text(json.dumps(mishap, indent=2))

    # Object vocabulary from vlm_discovery perception caches.
    vlm = {}
    for ds in DATASETS:
        keys = set(load_allowlist(ds))
        objs, per_seg = Counter(), []
        n = 0
        for d in (RAW / "pragya_cache" / ds).iterdir():
            m = SEG_KEY_RE.match(d.name)
            if not m or m.group("key") not in keys:
                continue
            f = d / "vlm_discovery.json"
            if not f.exists():
                continue
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            n += 1
            seg_objs = data.get("objects") or []
            per_seg.append(len(seg_objs))
            for o in seg_objs:
                objs[o.strip().lower()] += 1
        vlm[ds] = {"n_segments": n, "objects": dict(objs.most_common()),
                   "objects_per_segment": per_seg}
        print(f"[semantic:vlm] {ds}: {n} segments, {len(objs)} unique objects")
    (INTER / "vlm_objects.json").write_text(json.dumps(vlm, indent=2))


# --------------------------------------------------------------------------- #
# Stage: ccerrors                                                             #
# --------------------------------------------------------------------------- #

def stage_ccerrors():
    err = json.loads((ANNOT_REPO / "annotations/captaincook/error_annotations.json").read_text())
    rect = json.loads((ANNOT_REPO / "annotations/captaincook/qwen_rectifiable_results.json").read_text())
    act_names = {}
    with open(RAW / "cc_activity_step_description.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            act_names[int(r["activity_idx"])] = r["activity_name"]

    err_by_vid = {r["video_id"]: r for r in err}
    rect_by = {(r["recording_id"], r["step_id"], r["error_index"]): r for r in rect
               if r.get("parse_success")}

    pnr = load_pnr_by_key("captaincook")
    keys = load_allowlist("captaincook")

    seg_tags, seg_rows = Counter(), []
    activities = Counter()
    tag_rect = defaultdict(lambda: {"rectifiable": 0, "irreversible": 0, "unknown": 0})
    recordings = set()
    for k in keys:
        rec, ann = pnr[k]
        vid = rec["video_id"]
        recordings.add(rec.get("orig_video_id"))
        activities[act_names.get(rec.get("activity_id"), f"activity_{rec.get('activity_id')}")] += 1
        e = err_by_vid.get(vid)
        if not e:
            continue
        s0, s1 = float(ann.get("start", 0) or 0), float(ann.get("end", -1))
        tags_here = []
        for step in e.get("step_annotations") or []:
            if not step.get("errors"):
                continue
            t0, t1 = step.get("start_time"), step.get("end_time")
            if t0 is None or t1 is None:
                continue
            hi = s1 if s1 > 0 else float("inf")
            if max(s0, t0) < min(hi, t1):  # temporal overlap with the segment
                for ei, er in enumerate(step["errors"]):
                    tag = er["tag"].replace(" Error", "")
                    tags_here.append(tag)
                    seg_tags[tag] += 1
                    rr = rect_by.get((e["recording_id"] if "recording_id" in e else rec["orig_video_id"],
                                      step["step_id"], ei))
                    if rr is None:
                        tag_rect[tag]["unknown"] += 1
                    elif rr.get("is_rectifiable"):
                        tag_rect[tag]["rectifiable"] += 1
                    else:
                        tag_rect[tag]["irreversible"] += 1
        seg_rows.append({"segment_key": k, "tags": tags_here})

    # Recording-level tag distribution over the finalized recordings.
    rec_tags = Counter()
    for r in err:
        if r.get("orig_video_id") in recordings:
            for step in r.get("step_annotations") or []:
                for er in step.get("errors") or []:
                    rec_tags[er["tag"].replace(" Error", "")] += 1

    out = {
        "n_segments": len(keys), "n_recordings": len(recordings),
        "n_segments_with_overlap_error": sum(1 for r in seg_rows if r["tags"]),
        "segment_error_tags": dict(seg_tags.most_common()),
        "recording_error_tags": dict(rec_tags.most_common()),
        "tag_rectifiability": {t: v for t, v in tag_rect.items()},
        "activities": dict(activities.most_common()),
        "per_segment": seg_rows,
    }
    (INTER / "cc_error_stats.json").write_text(json.dumps(out, indent=2))
    print(f"[ccerrors] {len(keys)} segments / {len(recordings)} recordings; "
          f"segment-overlap tags: {dict(seg_tags)}; activities: {len(activities)}")


# --------------------------------------------------------------------------- #
# Stage: counts                                                               #
# --------------------------------------------------------------------------- #

def stage_counts():
    oops_pool = len(json.loads((ANNOT_REPO / "annotations/oops/oops_videos.json").read_text()))
    cc_pool = len(json.loads((ANNOT_REPO / "annotations/captaincook/error_annotations.json").read_text()))
    pnr_counts = {}
    for ds in DATASETS:
        recs = json.loads(PNR_FILES[ds].read_text())
        pnr_counts[ds] = {"videos": len(recs),
                          "segments": sum(len(r.get("pnr_annotations") or []) for r in recs)}
    manifest = json.loads((REPO / "dataloader/datasets/video_ids_manifest.json").read_text())
    final = {ds: len(load_allowlist(ds)) for ds in DATASETS}
    final_vids = {ds: len({key_to_video_id(k) for k in load_allowlist(ds)}) for ds in DATASETS}

    out = {
        "funnel": {
            "oops": [
                {"stage": "Candidate pool", "n": oops_pool},
                {"stage": "PNR-annotated segments", "n": pnr_counts["oops"]["segments"]},
                {"stage": "Complete perception cache", "n": manifest["counts"]["oops"]},
                {"stage": "Final benchmark", "n": final["oops"]},
            ],
            "captaincook": [
                {"stage": "Error recordings", "n": cc_pool},
                {"stage": "PNR-annotated segments", "n": pnr_counts["captaincook"]["segments"]},
                {"stage": "Complete perception cache", "n": manifest["counts"]["captaincook"]},
                {"stage": "Final benchmark", "n": final["captaincook"]},
            ],
        },
        "final_segments": final, "final_videos": final_vids,
        "total_segments": sum(final.values()),
        "tasks": ["Mishap Recognition", "Event Prediction", "Interaction Anticipation",
                  "Scene Graph Anticipation", "Future Video Generation"],
    }
    (INTER / "counts.json").write_text(json.dumps(out, indent=2))
    print(f"[counts] total {out['total_segments']} segments "
          f"({final['oops']} oops + {final['captaincook']} captaincook)")


# --------------------------------------------------------------------------- #
# Stage: figures                                                              #
# --------------------------------------------------------------------------- #

# Per-dataset identity colors (fixed assignment, CVD-safe blue/orange pair).
C_OOPS = "#3D65A5"
C_CC = "#E57A44"
C_OOPS_LT = "#9DB4D6"
C_CC_LT = "#F2BC9B"
GRAY = "#6b7280"

DS_LABEL = {"oops": "OOPS", "captaincook": "CaptainCook4D"}
DS_COLOR = {"oops": C_OOPS, "captaincook": C_CC}


def _style(ax, ylabel=None, xlabel=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c9ccd1")
    ax.tick_params(colors="#4b5563", labelsize=8)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.6)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color="#374151")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color="#374151")


def _save(fig, name, dirpath=None):
    dirpath = dirpath or FIGS
    dirpath.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(dirpath / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    print(f"[figures] wrote {dirpath.name}/{name}.png/.pdf")


def _pct_hist(ax, data, bins, ds_list, colors=None):
    import numpy as np
    c_map = colors or DS_COLOR
    for ds in ds_list:
        vals = np.asarray([v for v in data[ds] if v is not None])
        if not len(vals):
            continue
        weights = np.ones_like(vals) * 100.0 / len(vals)
        c = c_map.get(ds, DS_COLOR[ds])
        ax.hist(vals, bins=bins, weights=weights, color=c, alpha=0.65,
                label=DS_LABEL[ds], edgecolor="white", linewidth=0.4)
        med = float(np.median(vals))
        ax.axvline(med, color=c, linestyle="--", linewidth=1.1)
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0f}%"))


CONFIG_PATH = OUT / "figure_config.json"


def load_figure_config():
    """Load figure text/colors from JSON and push identity into module globals.

    Editing ``assets/dataset_stats/figure_config.json`` therefore changes legends,
    titles, axis labels and colors in every figure without touching this script.
    """
    global C_OOPS, C_CC, C_OOPS_LT, C_CC_LT, C_ALL, ALL_LABEL, GRAY, DS_LABEL, DS_COLOR
    global PALETTES, C_SAPPHIRE, C_ORANGE, C_KHAKI
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    o, c = cfg["datasets"]["oops"], cfg["datasets"]["captaincook"]
    C_OOPS, C_OOPS_LT = o["color"], o["color_light"]
    C_CC, C_CC_LT = c["color"], c["color_light"]
    C_ALL = cfg["combined"]["color"]
    ALL_LABEL = cfg["combined"]["label"]
    GRAY = cfg["style"].get("gray", GRAY)
    DS_LABEL = {"oops": o["label"], "captaincook": c["label"]}
    DS_COLOR = {"oops": C_OOPS, "captaincook": C_CC}
    PALETTES = cfg.get("palettes", {
        "sapphire": {"oops": "#1D5DA3", "captaincook": "#7BA7D7", "combined": "#2364B2", "median": "#0F3A70"},
        "orange": {"oops": "#E57A44", "captaincook": "#F2BC9B", "combined": "#E06D34", "median": "#963E10"},
        "khaki": {"oops": "#8F7E4B", "captaincook": "#C9BC8E", "combined": "#A6955D", "median": "#5C522E"},
    })
    C_SAPPHIRE = PALETTES["sapphire"]
    C_ORANGE = PALETTES["orange"]
    C_KHAKI = PALETTES["khaki"]
    return cfg


def stage_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    cfg = load_figure_config()
    plt.rcParams.update({"font.family": cfg["style"].get("font_family", "DejaVu Sans"),
                         "figure.facecolor": "white", "axes.facecolor": "white",
                         "savefig.facecolor": "white"})

    temporal = list(csv.DictReader(open(INTER / "temporal_stats.csv")))
    counts = json.loads((INTER / "counts.json").read_text())
    sem = json.loads((INTER / "semantic_gt.json").read_text())
    mishap = json.loads((INTER / "mishap_types.json").read_text())
    vlm = json.loads((INTER / "vlm_objects.json").read_text())
    cce = json.loads((INTER / "cc_error_stats.json").read_text())

    def col(ds, name, scale=1.0):
        return [float(r[name]) * scale for r in temporal
                if r["dataset"] == ds and r[name] not in ("", "None")]

    # ---------------- Figure A: composition wheel ---------------- #
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    tasks = counts["tasks"]
    n_o, n_c = counts["final_segments"]["oops"], counts["final_segments"]["captaincook"]
    total = counts["total_segments"]
    # Tasks wear a violet family (datasets keep the blue/orange pair); identity is
    # carried by the direct labels, shade only separates neighbors.
    task_colors = ["#4C3D8F", "#6656A8", "#7F6FBE", "#9788D0", "#AFA1DF"]
    outer_sizes, outer_colors = [], []
    for t, c in zip(tasks, task_colors):
        outer_sizes += [n_o, n_c]
        outer_colors += [c, c]
    wedges, _ = ax.pie(outer_sizes, radius=1.0, colors=outer_colors,
                       wedgeprops=dict(width=0.30, edgecolor="white", linewidth=1.5),
                       startangle=90)
    # Shade the captaincook sliver of each task wedge lighter.
    for i, w in enumerate(wedges):
        if i % 2 == 1:
            w.set_alpha(0.45)
    ax.pie([n_o, n_c], radius=0.68, colors=[C_OOPS_LT, C_CC_LT],
           wedgeprops=dict(width=0.16, edgecolor="white", linewidth=1.5),
           startangle=90)
    ax.text(0, 0.06, f"{total:,}", ha="center", va="center", fontsize=22,
            fontweight="bold", color="#1f2937")
    ax.text(0, -0.16, "segments", ha="center", va="center", fontsize=10, color=GRAY)
    # Task labels around the ring (pie draws counterclockwise from startangle).
    span = 360.0 / len(tasks)
    for i, (t, c) in enumerate(zip(tasks, task_colors)):
        mid = np.deg2rad(90.0 + span * (i + 0.5))
        r = 1.18
        ax.text(r * np.cos(mid), r * np.sin(mid), t.replace(" ", "\n"),
                ha="center", va="center", fontsize=8.5, color=c, fontweight="bold")
    import matplotlib.patches as mpatches
    ax.legend(handles=[
        mpatches.Patch(color=C_OOPS_LT, label=f"OOPS ({n_o:,})"),
        mpatches.Patch(color=C_CC_LT, label=f"CaptainCook4D ({n_c})"),
    ], loc="lower center", bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=False, fontsize=9)
    _save(fig, "fig_a_composition")
    plt.close(fig)

    # ---------------- Figure B: temporal panel (Sapphire) ---------------- #
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.7))
    data = {ds: col(ds, "clip_len") for ds in DATASETS}
    _pct_hist(axes[0], data, np.arange(0, 42, 2), DATASETS, colors=C_SAPPHIRE)
    axes[0].set_title("(a) Segment Durations", fontsize=10)
    _style(axes[0], "Frequency", "Length (seconds)")
    axes[0].set_xlim(0, 40)

    data = {ds: [v * 100 for v in col(ds, "onset_frac")] for ds in DATASETS}
    _pct_hist(axes[1], data, np.arange(0, 102.5, 2.5), DATASETS, colors=C_SAPPHIRE)
    axes[1].set_title("(b) Video Context Length Percentage", fontsize=10)
    _style(axes[1], None, "Context duration (% of segment)")
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))

    data = {ds: col(ds, "context") for ds in DATASETS}
    _pct_hist(axes[2], data, np.arange(0, 36, 1), DATASETS, colors=C_SAPPHIRE)
    axes[2].set_title("(c) Video Context Lengths", fontsize=10)
    _style(axes[2], None, "Context duration (seconds)")
    axes[2].set_xlim(0, 35)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.10),
               ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    _save(fig, "fig_b_temporal")
    plt.close(fig)

    # ---------------- Figure C: semantic categories (Orange) ---------------- #
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.2),
                             gridspec_kw={"height_ratios": [1, 1]})
    # (a) OOPS mishap types (top 20)
    ax = axes[0][0]
    mt = list(mishap["oops"]["mishap_types"].items())
    tot_mt = sum(v for _, v in mt)
    top = mt[:20]
    ax.bar(range(len(top)), [v * 100.0 / tot_mt for _, v in top], color=C_ORANGE["oops"],
           edgecolor="white", linewidth=0.4)
    ax.set_xticks(range(len(top)))
    ax.set_xticklabels([k for k, _ in top], rotation=45, ha="right", fontsize=7.5)
    ax.set_title(f"(a) OOPS Unintentional Actions (Top 20 of {len(mt)})", fontsize=10)
    _style(ax, "Share of segments")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))

    # (b) OOPS object long tail
    ax = axes[0][1]
    freqs = np.array(sorted(vlm["oops"]["objects"].values(), reverse=True), dtype=float)
    n_seg = vlm["oops"]["n_segments"]
    ax.fill_between(range(len(freqs)), freqs * 100.0 / n_seg, color=C_ORANGE["oops"], alpha=0.85)
    names = list(vlm["oops"]["objects"].keys())
    ax.text(0.98, 0.95, "most common:\n" + ", ".join(names[:5]),
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#374151")
    ax.text(0.98, 0.55, "least common:\n" + ", ".join(names[-3:]),
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color=GRAY)
    ax.set_title(f"(b) OOPS Object Vocabulary ({len(freqs):,} Objects)", fontsize=10)
    _style(ax, "Segments containing object", "Objects (frequency-ranked)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
    ax.set_xlim(0, len(freqs))

    # (c) CaptainCook error tags with rectifiability split
    ax = axes[1][0]
    tags = list(cce["segment_error_tags"].keys())
    rectif = cce["tag_rectifiability"]
    rec_v = [rectif.get(t, {}).get("rectifiable", 0) for t in tags]
    irr_v = [rectif.get(t, {}).get("irreversible", 0) for t in tags]
    unk_v = [rectif.get(t, {}).get("unknown", 0) for t in tags]
    x = range(len(tags))
    ax.bar(x, rec_v, color=C_ORANGE["captaincook"], label="Rectifiable", edgecolor="white", linewidth=0.5)
    ax.bar(x, irr_v, bottom=rec_v, color=C_ORANGE["oops"], label="Irreversible",
           edgecolor="white", linewidth=0.5)
    ax.bar(x, unk_v, bottom=[a + b for a, b in zip(rec_v, irr_v)], color="#d1d5db",
           label="Unlabeled", edgecolor="white", linewidth=0.5)
    ax.set_xticks(list(x))
    ax.set_xticklabels(tags, rotation=30, ha="right", fontsize=8)
    ax.set_title("(c) CaptainCook4D Error Categories (In-Segment)", fontsize=10)
    _style(ax, "Error instances")
    ax.legend(frameon=False, fontsize=8)

    # (d) CaptainCook activities
    ax = axes[1][1]
    acts = list(cce["activities"].items())
    ax.bar(range(len(acts)), [v for _, v in acts], color=C_ORANGE["oops"], edgecolor="white",
           linewidth=0.4)
    ax.set_xticks(range(len(acts)))
    ax.set_xticklabels([k for k, _ in acts], rotation=45, ha="right", fontsize=7.5)
    ax.set_title(f"(d) CaptainCook4D Recipes ({len(acts)})", fontsize=10)
    _style(ax, "Segments")
    fig.tight_layout()
    _save(fig, "fig_c_semantic")
    plt.close(fig)

    # ---------------- Figure D: label space (Khaki) ---------------- #
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.2))

    def merged(field):
        c = Counter()
        for ds in DATASETS:
            for k, v in sem[ds][field].items():
                c[k] += v
        return c

    # (a) state-change categories (grouped by category prefix)
    ax = axes[0][0]
    per_ds = {ds: Counter() for ds in DATASETS}
    for ds in DATASETS:
        for k, v in sem[ds]["state_change_types"].items():
            per_ds[ds][k.split("/")[0]] += v
    all_cats = (per_ds["oops"] + per_ds["captaincook"]).most_common()
    keep = [c for c, _ in all_cats[:8]]
    for ds in DATASETS:
        folded = Counter()
        for c, v in per_ds[ds].items():
            folded[c if c in keep else "other"] += v
        per_ds[ds] = folded
    cats = keep + ["other"]
    x = np.arange(len(cats))
    for off, ds in zip((-0.2, 0.2), DATASETS):
        tot = sum(per_ds[ds].values()) or 1
        ax.bar(x + off, [per_ds[ds].get(c, 0) * 100.0 / tot for c in cats], width=0.38,
               color=C_KHAKI[ds], label=DS_LABEL[ds], edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=30, ha="right", fontsize=8)
    ax.set_title("(a) Object State Change Categories (GT)", fontsize=10)
    _style(ax, "Share of interactions")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
    ax.legend(frameon=False, fontsize=8)

    # (b) verbs (top 20 combined)
    ax = axes[0][1]
    verbs = merged("verbs").most_common(20)
    x = np.arange(len(verbs))
    for off, ds in zip((-0.2, 0.2), DATASETS):
        tot = sum(sem[ds]["verbs"].values()) or 1
        ax.bar(x + off, [sem[ds]["verbs"].get(k, 0) * 100.0 / tot for k, _ in verbs],
               width=0.38, color=C_KHAKI[ds], label=DS_LABEL[ds],
               edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([k for k, _ in verbs], rotation=45, ha="right", fontsize=7.5)
    ax.set_title(f"(b) Interaction Verbs (Top 20 of {len(merged('verbs'))})", fontsize=10)
    _style(ax, "Share of interactions")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))

    # (c) scene-graph predicates
    ax = axes[1][0]
    preds = merged("predicates").most_common(20)
    x = np.arange(len(preds))
    for off, ds in zip((-0.2, 0.2), DATASETS):
        tot = sum(sem[ds]["predicates"].values()) or 1
        ax.bar(x + off, [sem[ds]["predicates"].get(k, 0) * 100.0 / tot for k, _ in preds],
               width=0.38, color=C_KHAKI[ds], label=DS_LABEL[ds],
               edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([k for k, _ in preds], rotation=45, ha="right", fontsize=7.5)
    ax.set_title(f"(c) Scene Graph Predicates (Top 20 of {len(merged('predicates'))})",
                 fontsize=10)
    _style(ax, "Share of edges")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))

    # (d) scene-graph density
    ax = axes[1][1]
    data = {ds: sem[ds]["edges_per_frame"] for ds in DATASETS}
    _pct_hist(ax, data, np.arange(0, 16, 1), DATASETS, colors=C_KHAKI)
    ax.set_title("(d) Scene Graph Edges (GT)", fontsize=10)
    _style(ax, "Frequency", "Edges per frame")
    fig.tight_layout()
    _save(fig, "fig_d_labelspace")
    plt.close(fig)

    # ---------------- Figure E: curation funnel ---------------- #
    fig, axes = plt.subplots(1, 2, figsize=(11, 2.9))
    for ax, ds in zip(axes, DATASETS):
        stages = counts["funnel"][ds]
        n = len(stages)
        maxn = stages[0]["n"]
        for i, st in enumerate(stages):
            h = 0.28 + 0.62 * (np.log10(st["n"]) / np.log10(maxn)) if maxn > 1 else 0.9
            ax.barh(0, 0.8, left=i, height=h, color=DS_COLOR[ds],
                    alpha=0.35 + 0.65 * i / (n - 1), edgecolor="white")
            ax.text(i + 0.4, h / 2 + 0.06, f"{st['n']:,}", ha="center", va="bottom",
                    fontsize=10, fontweight="bold", color="#1f2937")
            ax.text(i + 0.4, -h / 2 - 0.10, st["stage"].replace(" ", "\n"), ha="center",
                    va="top", fontsize=7.5, color="#4b5563")
            if i < n - 1:
                ax.annotate("", xy=(i + 1.0, 0), xytext=(i + 0.82, 0),
                            arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.2))
        ax.set_xlim(-0.15, n - 0.05)
        ax.set_ylim(-1.05, 0.85)
        ax.axis("off")
        ax.set_title(DS_LABEL[ds], fontsize=11, color=DS_COLOR[ds], fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig_e_funnel")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Stage: combined (pooled OOPS + CaptainCook charts; additive to the per-      #
# dataset figures, which stay untouched)                                       #
# --------------------------------------------------------------------------- #

C_ALL = "#2F847C"  # pooled-set identity color, distinct from both dataset hues
ALL_LABEL = "All videos"


def stage_combined():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    cfg = load_figure_config()
    plt.rcParams.update({"font.family": cfg["style"].get("font_family", "DejaVu Sans"),
                         "figure.facecolor": "white", "axes.facecolor": "white",
                         "savefig.facecolor": "white"})

    temporal = list(csv.DictReader(open(INTER / "temporal_stats.csv")))
    sem = json.loads((INTER / "semantic_gt.json").read_text())
    mishap = json.loads((INTER / "mishap_types.json").read_text())
    vlm = json.loads((INTER / "vlm_objects.json").read_text())

    def pooled(name, scale=1.0):
        return [float(r[name]) * scale for r in temporal if r[name] not in ("", "None")]

    # ---- combined temporal summary (intermediate) ---- #
    def summarize(vals):
        vals = sorted(vals)
        if not vals:
            return None
        n = len(vals)
        return {"n": n, "mean": round(sum(vals) / n, 3),
                "median": round(vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2, 3),
                "min": round(vals[0], 3), "max": round(vals[-1], 3)}

    summary = {c: summarize(pooled(c)) for c in
               ("clip_len", "context", "onset_frac")}
    res = Counter(f"{r['width']}x{r['height']}" for r in temporal if r["width"] not in ("", "None"))
    fps = Counter(r["fps"] for r in temporal if r["fps"] not in ("", "None"))
    summary["resolutions"] = dict(res.most_common(8))
    summary["fps_top"] = {str(k): v for k, v in fps.most_common(8)}
    (INTER / "temporal_summary_combined.json").write_text(json.dumps(summary, indent=2))
    print(f"[combined] clip_len {summary['clip_len']}, onset_frac {summary['onset_frac']}")

    def hist(ax, vals, bins, color=C_ALL, median_color=None):
        vals = np.asarray(vals)
        weights = np.ones_like(vals) * 100.0 / len(vals)
        ax.hist(vals, bins=bins, weights=weights, color=color, alpha=0.85,
                edgecolor="white", linewidth=0.4)
        med_col = median_color or ("#1f5a54" if color == C_ALL else color)
        ax.axvline(float(np.median(vals)), color=med_col, linestyle="--", linewidth=1.1)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))

    # ---- Figure B-all: pooled temporal panel (Sapphire) ---- #
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.7))
    hist(axes[0], pooled("clip_len"), np.arange(0, 42, 2), color=C_SAPPHIRE["combined"], median_color=C_SAPPHIRE["median"])
    axes[0].set_title("(a) Segment Durations", fontsize=10)
    _style(axes[0], "Frequency", "Length (seconds)")
    axes[0].set_xlim(0, 40)

    hist(axes[1], pooled("onset_frac", 100), np.arange(0, 102.5, 2.5), color=C_SAPPHIRE["combined"], median_color=C_SAPPHIRE["median"])
    axes[1].set_title("(b) Video Context Length Percentage", fontsize=10)
    _style(axes[1], None, "Context duration (% of segment)")
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))

    hist(axes[2], pooled("context"), np.arange(0, 36, 1), color=C_SAPPHIRE["combined"], median_color=C_SAPPHIRE["median"])
    axes[2].set_title("(c) Video Context Lengths", fontsize=10)
    _style(axes[2], None, "Context duration (seconds)")
    axes[2].set_xlim(0, 35)
    fig.tight_layout()
    _save(fig, "fig_b_temporal_all")
    plt.close(fig)

    # ---- Figure C-all: pooled semantic categories (Orange) ---- #
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.1))
    ax = axes[0]
    mt = Counter()
    for ds in DATASETS:
        mt.update(mishap[ds]["mishap_types"])
    tot_mt = sum(mt.values())
    top = mt.most_common(20)
    ax.bar(range(len(top)), [v * 100.0 / tot_mt for _, v in top], color=C_ORANGE["combined"],
           edgecolor="white", linewidth=0.4)
    ax.set_xticks(range(len(top)))
    ax.set_xticklabels([k for k, _ in top], rotation=45, ha="right", fontsize=7.5)
    ax.set_title(f"(a) Unintentional Actions (Top 20 of {len(mt)})", fontsize=10)
    _style(ax, "Share of segments")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))

    ax = axes[1]
    objs = Counter()
    n_seg_all = 0
    for ds in DATASETS:
        objs.update(vlm[ds]["objects"])
        n_seg_all += vlm[ds]["n_segments"]
    freqs = np.array(sorted(objs.values(), reverse=True), dtype=float)
    names = [k for k, _ in objs.most_common()]
    ax.fill_between(range(len(freqs)), freqs * 100.0 / n_seg_all, color=C_ORANGE["combined"], alpha=0.85)
    trunc = lambda s: s if len(s) <= 18 else s[:17] + "…"
    ax.text(0.98, 0.95, "most common:\n" + ", ".join(trunc(n) for n in names[:5]),
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#374151")
    ax.text(0.98, 0.55, "least common:\n" + ", ".join(trunc(n) for n in names[-3:]),
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color=GRAY)
    ax.set_title(f"(b) Object Vocabulary ({len(freqs):,} Objects)", fontsize=10)
    _style(ax, "Segments containing object", "Objects (frequency-ranked)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))
    ax.set_xlim(0, len(freqs))
    fig.tight_layout()
    _save(fig, "fig_c_semantic_all")
    plt.close(fig)

    # ---- Figure D-all: pooled label space (Khaki) ---- #
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.2))

    def merged(field):
        c = Counter()
        for ds in DATASETS:
            for k, v in sem[ds][field].items():
                c[k] += v
        return c

    ax = axes[0][0]
    cats = Counter()
    for k, v in merged("state_change_types").items():
        cats[k.split("/")[0]] += v
    top_c = cats.most_common(8)
    keep = [c for c, _ in top_c]
    folded = Counter()
    for c, v in cats.items():
        folded[c if c in keep else "other"] += v
    order = keep + (["other"] if folded.get("other") else [])
    tot = sum(folded.values())
    ax.bar(range(len(order)), [folded[c] * 100.0 / tot for c in order], color=C_KHAKI["combined"],
           edgecolor="white", linewidth=0.4)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=30, ha="right", fontsize=8)
    ax.set_title("(a) Object State Change Categories (GT)", fontsize=10)
    _style(ax, "Share of interactions")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))

    ax = axes[0][1]
    verbs = merged("verbs")
    tot = sum(verbs.values())
    top = verbs.most_common(20)
    ax.bar(range(len(top)), [v * 100.0 / tot for _, v in top], color=C_KHAKI["combined"],
           edgecolor="white", linewidth=0.4)
    ax.set_xticks(range(len(top)))
    ax.set_xticklabels([k for k, _ in top], rotation=45, ha="right", fontsize=7.5)
    ax.set_title(f"(b) Interaction Verbs (Top 20 of {len(verbs)})", fontsize=10)
    _style(ax, "Share of interactions")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))

    ax = axes[1][0]
    preds = merged("predicates")
    tot = sum(preds.values())
    top = preds.most_common(20)
    ax.bar(range(len(top)), [v * 100.0 / tot for _, v in top], color=C_KHAKI["combined"],
           edgecolor="white", linewidth=0.4)
    ax.set_xticks(range(len(top)))
    ax.set_xticklabels([k for k, _ in top], rotation=45, ha="right", fontsize=7.5)
    ax.set_title(f"(c) Scene Graph Predicates (Top 20 of {len(preds)})", fontsize=10)
    _style(ax, "Share of edges")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}%"))

    ax = axes[1][1]
    edges_all = sem["oops"]["edges_per_frame"] + sem["captaincook"]["edges_per_frame"]
    hist(ax, edges_all, np.arange(0, 16, 1), color=C_KHAKI["combined"], median_color=C_KHAKI["median"])
    ax.set_title("(d) Scene Graph Edges (GT)", fontsize=10)
    _style(ax, "Frequency", "Edges per frame")
    fig.tight_layout()
    _save(fig, "fig_d_labelspace_all")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Stage: singles (one standalone figure per chart; text/colors come from       #
# assets/dataset_stats/figure_config.json so legends can be edited without     #
# touching this script). Output is split into singles/separate (per-dataset)   #
# and singles/combined (pooled all-videos).                                    #
# --------------------------------------------------------------------------- #

def stage_singles():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    cfg = load_figure_config()
    plt.rcParams.update({"font.family": cfg["style"].get("font_family", "DejaVu Sans"),
                         "figure.facecolor": "white", "axes.facecolor": "white",
                         "savefig.facecolor": "white"})
    sep_dir = FIGS / "singles" / "separate"
    comb_dir = FIGS / "singles" / "combined"
    F = cfg["figures"]
    TOP_N = cfg["style"].get("top_n", 20)
    TRUNC = cfg["style"].get("label_truncate_chars", 18)
    med_color = cfg["combined"].get("median_color", "#1F5A54")

    temporal = list(csv.DictReader(open(INTER / "temporal_stats.csv")))
    counts = json.loads((INTER / "counts.json").read_text())
    sem = json.loads((INTER / "semantic_gt.json").read_text())
    mishap = json.loads((INTER / "mishap_types.json").read_text())
    vlm = json.loads((INTER / "vlm_objects.json").read_text())
    cce = json.loads((INTER / "cc_error_stats.json").read_text())

    def col(ds, name, scale=1.0):
        return [float(r[name]) * scale for r in temporal
                if r["dataset"] == ds and r[name] not in ("", "None")]

    def pooled(name, scale=1.0):
        return [float(r[name]) * scale for r in temporal if r[name] not in ("", "None")]

    def mk(name):
        return plt.subplots(figsize=tuple(F[name].get("figsize", [4.4, 3.0])))

    def bins_of(name):
        b = F[name]["bins"]
        return np.arange(b["start"], b["stop"], b["step"])

    def pct_axis(ax, which="y"):
        fmt = plt.FuncFormatter(lambda v, _: f"{v:.0f}%")
        (ax.yaxis if which == "y" else ax.xaxis).set_major_formatter(fmt)

    def finish(ax, name, n=None, top=None, legend=False):
        c = F[name]
        title = c.get("title", "")
        if "{n}" in title or "{top}" in title:
            title = title.format(n=n, top=top)
        ax.set_title(title, fontsize=10)
        _style(ax, c.get("ylabel"), c.get("xlabel"))
        if c.get("xlim"):
            ax.set_xlim(*c["xlim"])
        if c.get("percent_x"):
            pct_axis(ax, "x")
        if legend:
            ax.legend(frameon=False, fontsize=8)

    def pooled_hist(ax, vals, bins, color=None, median_color=None):
        vals = np.asarray(vals)
        weights = np.ones_like(vals) * 100.0 / len(vals)
        c = color or C_ALL
        mc = median_color or med_color
        ax.hist(vals, bins=bins, weights=weights, color=c, alpha=0.85,
                edgecolor="white", linewidth=0.4)
        ax.axvline(float(np.median(vals)), color=mc, linestyle="--", linewidth=1.1)
        pct_axis(ax)

    # ---- temporal histograms: per-dataset overlay (separate) + pooled (combined) (Sapphire) ---- #
    for base, column, scale in (("temporal_clip_lengths", "clip_len", 1.0),
                                ("temporal_onset_times", "onset_frac", 100.0),
                                ("temporal_context", "context", 1.0)):
        fig, ax = mk(base)
        _pct_hist(ax, {ds: col(ds, column, scale) for ds in DATASETS}, bins_of(base), DATASETS, colors=C_SAPPHIRE)
        finish(ax, base, legend=True)
        _save(fig, base, sep_dir)
        plt.close(fig)

        name = f"{base}_all"
        fig, ax = mk(name)
        pooled_hist(ax, pooled(column, scale), bins_of(name), color=C_SAPPHIRE["combined"], median_color=C_SAPPHIRE["median"])
        finish(ax, name)
        _save(fig, name, comb_dir)
        plt.close(fig)

    # ---- unintentional action types (Orange) ---- #
    def mishap_bar(counter, color, name, dirpath):
        fig, ax = mk(name)
        tot = sum(counter.values())
        top = counter.most_common(TOP_N)
        ax.bar(range(len(top)), [v * 100.0 / tot for _, v in top], color=color,
               edgecolor="white", linewidth=0.4)
        ax.set_xticks(range(len(top)))
        ax.set_xticklabels([k for k, _ in top], rotation=45, ha="right", fontsize=7.5)
        finish(ax, name, n=len(counter), top=len(top))
        pct_axis(ax)
        _save(fig, name, dirpath)
        plt.close(fig)

    mishap_bar(Counter(mishap["oops"]["mishap_types"]), C_ORANGE["oops"],
               "semantic_oops_unintentional_action_types", sep_dir)
    all_mt = Counter()
    for ds in DATASETS:
        all_mt.update(mishap[ds]["mishap_types"])
    mishap_bar(all_mt, C_ORANGE["combined"], "semantic_unintentional_action_types_all", comb_dir)

    # ---- object vocabulary long tails (Orange) ---- #
    def trunc(s):
        return s if len(s) <= TRUNC else s[: TRUNC - 1] + "\u2026"

    def objects_tail(objs, n_seg, color, name, dirpath):
        c = F[name]
        fig, ax = mk(name)
        freqs = np.array(sorted(objs.values(), reverse=True), dtype=float)
        names = [k for k, _ in objs.most_common()]
        ax.fill_between(range(len(freqs)), freqs * 100.0 / n_seg, color=color, alpha=0.85)
        ax.text(0.98, 0.95, c.get("most_common_prefix", "most common:") + "\n"
                + ", ".join(trunc(n) for n in names[:5]),
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#374151")
        ax.text(0.98, 0.55, c.get("least_common_prefix", "least common:") + "\n"
                + ", ".join(trunc(n) for n in names[-3:]),
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color=GRAY)
        finish(ax, name, n=f"{len(freqs):,}")
        pct_axis(ax)
        ax.set_xlim(0, len(freqs))
        _save(fig, name, dirpath)
        plt.close(fig)

    objects_tail(Counter(vlm["oops"]["objects"]), vlm["oops"]["n_segments"],
                 C_ORANGE["oops"], "semantic_oops_objects", sep_dir)
    objects_tail(Counter(vlm["captaincook"]["objects"]), vlm["captaincook"]["n_segments"],
                 C_ORANGE["captaincook"], "semantic_cc_objects", sep_dir)
    all_objs = Counter()
    n_all = 0
    for ds in DATASETS:
        all_objs.update(vlm[ds]["objects"])
        n_all += vlm[ds]["n_segments"]
    objects_tail(all_objs, n_all, C_ORANGE["combined"], "semantic_objects_all", comb_dir)

    # ---- CaptainCook error categories (stacked rectifiability) ---- #
    name = "semantic_cc_error_categories"
    c = F[name]
    leg = c.get("legend", {})
    fig, ax = mk(name)
    tags = list(cce["segment_error_tags"].keys())
    rectif = cce["tag_rectifiability"]
    rec_v = [rectif.get(t, {}).get("rectifiable", 0) for t in tags]
    irr_v = [rectif.get(t, {}).get("irreversible", 0) for t in tags]
    unk_v = [rectif.get(t, {}).get("unknown", 0) for t in tags]
    x = range(len(tags))
    ax.bar(x, rec_v, color=C_ORANGE["captaincook"], label=leg.get("rectifiable", "Rectifiable"),
           edgecolor="white", linewidth=0.5)
    ax.bar(x, irr_v, bottom=rec_v, color=C_ORANGE["oops"], label=leg.get("irreversible", "Irreversible"),
           edgecolor="white", linewidth=0.5)
    ax.bar(x, unk_v, bottom=[a + b for a, b in zip(rec_v, irr_v)],
           color=c.get("unknown_color", "#d1d5db"), label=leg.get("unknown", "Unlabeled"),
           edgecolor="white", linewidth=0.5)
    ax.set_xticks(list(x))
    ax.set_xticklabels(tags, rotation=30, ha="right", fontsize=8)
    finish(ax, name, legend=True)
    _save(fig, name, sep_dir)
    plt.close(fig)

    # ---- CaptainCook recipes ---- #
    name = "semantic_cc_recipes"
    fig, ax = mk(name)
    acts = list(cce["activities"].items())
    ax.bar(range(len(acts)), [v for _, v in acts], color=C_ORANGE["oops"],
           edgecolor="white", linewidth=0.4)
    ax.set_xticks(range(len(acts)))
    ax.set_xticklabels([k for k, _ in acts], rotation=45, ha="right", fontsize=7.5)
    finish(ax, name, n=len(acts))
    _save(fig, name, sep_dir)
    plt.close(fig)

    # ---- label space (Khaki) ---- #
    def merged(field):
        c = Counter()
        for ds in DATASETS:
            for k, v in sem[ds][field].items():
                c[k] += v
        return c

    per_ds = {ds: Counter() for ds in DATASETS}
    for ds in DATASETS:
        for k, v in sem[ds]["state_change_types"].items():
            per_ds[ds][k.split("/")[0]] += v
    all_cats = per_ds["oops"] + per_ds["captaincook"]

    name = "labelspace_state_change_categories"
    other = F[name].get("other_label", "other")
    keep = [c for c, _ in all_cats.most_common(F[name].get("keep_top", 8))]
    order = keep + [other]
    fig, ax = mk(name)
    xs = np.arange(len(order))
    for off, ds in zip((-0.2, 0.2), DATASETS):
        folded = Counter()
        for cat, v in per_ds[ds].items():
            folded[cat if cat in keep else other] += v
        tot = sum(folded.values()) or 1
        ax.bar(xs + off, [folded.get(cat, 0) * 100.0 / tot for cat in order], width=0.38,
               color=C_KHAKI[ds], label=DS_LABEL[ds], edgecolor="white", linewidth=0.4)
    ax.set_xticks(xs)
    ax.set_xticklabels(order, rotation=30, ha="right", fontsize=8)
    finish(ax, name, legend=True)
    pct_axis(ax)
    _save(fig, name, sep_dir)
    plt.close(fig)

    name = "labelspace_state_change_categories_all"
    other = F[name].get("other_label", "other")
    keep = [c for c, _ in all_cats.most_common(F[name].get("keep_top", 8))]
    order = keep + [other]
    folded = Counter()
    for cat, v in all_cats.items():
        folded[cat if cat in keep else other] += v
    tot = sum(folded.values())
    fig, ax = mk(name)
    ax.bar(range(len(order)), [folded.get(cat, 0) * 100.0 / tot for cat in order],
           color=C_KHAKI["combined"], edgecolor="white", linewidth=0.4)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=30, ha="right", fontsize=8)
    finish(ax, name)
    pct_axis(ax)
    _save(fig, name, comb_dir)
    plt.close(fig)

    def ranked(field, base):
        m = merged(field)
        top = m.most_common(TOP_N)
        fig, ax = mk(base)
        xs = np.arange(len(top))
        for off, ds in zip((-0.2, 0.2), DATASETS):
            tot = sum(sem[ds][field].values()) or 1
            ax.bar(xs + off, [sem[ds][field].get(k, 0) * 100.0 / tot for k, _ in top],
                   width=0.38, color=C_KHAKI[ds], label=DS_LABEL[ds],
                   edgecolor="white", linewidth=0.4)
        ax.set_xticks(xs)
        ax.set_xticklabels([k for k, _ in top], rotation=45, ha="right", fontsize=7.5)
        finish(ax, base, n=len(m), top=len(top), legend=True)
        pct_axis(ax)
        _save(fig, base, sep_dir)
        plt.close(fig)

        name = f"{base}_all"
        tot = sum(m.values())
        fig, ax = mk(name)
        ax.bar(range(len(top)), [v * 100.0 / tot for _, v in top], color=C_KHAKI["combined"],
               edgecolor="white", linewidth=0.4)
        ax.set_xticks(range(len(top)))
        ax.set_xticklabels([k for k, _ in top], rotation=45, ha="right", fontsize=7.5)
        finish(ax, name, n=len(m), top=len(top))
        pct_axis(ax)
        _save(fig, name, comb_dir)
        plt.close(fig)

    ranked("verbs", "labelspace_verbs")
    ranked("predicates", "labelspace_predicates")

    name = "labelspace_sg_edges"
    fig, ax = mk(name)
    _pct_hist(ax, {ds: sem[ds]["edges_per_frame"] for ds in DATASETS},
              bins_of(name), DATASETS, colors=C_KHAKI)
    finish(ax, name, legend=True)
    _save(fig, name, sep_dir)
    plt.close(fig)

    name = "labelspace_sg_edges_all"
    fig, ax = mk(name)
    pooled_hist(ax, sem["oops"]["edges_per_frame"] + sem["captaincook"]["edges_per_frame"],
                bins_of(name), color=C_KHAKI["combined"], median_color=C_KHAKI["median"])
    finish(ax, name)
    _save(fig, name, comb_dir)
    plt.close(fig)

    # ---- curation funnels, one per dataset ---- #
    for ds in DATASETS:
        name = f"funnel_{ds}"
        c = F[name]
        relabel = c.get("stage_labels", {})
        fig, ax = mk(name)
        stages = counts["funnel"][ds]
        n = len(stages)
        maxn = stages[0]["n"]
        for i, st in enumerate(stages):
            h = 0.28 + 0.62 * (np.log10(st["n"]) / np.log10(maxn)) if maxn > 1 else 0.9
            ax.barh(0, 0.8, left=i, height=h, color=DS_COLOR[ds],
                    alpha=0.35 + 0.65 * i / (n - 1), edgecolor="white")
            ax.text(i + 0.4, h / 2 + 0.06, f"{st['n']:,}", ha="center", va="bottom",
                    fontsize=10, fontweight="bold", color="#1f2937")
            label = relabel.get(st["stage"], st["stage"])
            ax.text(i + 0.4, -h / 2 - 0.10, label.replace(" ", "\n"), ha="center",
                    va="top", fontsize=7.5, color="#4b5563")
            if i < n - 1:
                ax.annotate("", xy=(i + 1.0, 0), xytext=(i + 0.82, 0),
                            arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.2))
        ax.set_xlim(-0.15, n - 0.05)
        ax.set_ylim(-1.05, 0.85)
        ax.axis("off")
        ax.set_title(c.get("title", DS_LABEL[ds]), fontsize=11, color=DS_COLOR[ds],
                     fontweight="bold")
        fig.tight_layout()
        _save(fig, name, sep_dir)
        plt.close(fig)


# --------------------------------------------------------------------------- #
# Stage: macros                                                               #
# --------------------------------------------------------------------------- #

def _fmt(x):
    if x is None:
        return "--"
    if isinstance(x, float):
        return f"{x:,.1f}" if abs(x) >= 10 else f"{x:.2f}"
    return f"{x:,}"


def stage_macros():
    counts = json.loads((INTER / "counts.json").read_text())
    ts = json.loads((INTER / "temporal_summary.json").read_text())
    cce = json.loads((INTER / "cc_error_stats.json").read_text())
    mishap = json.loads((INTER / "mishap_types.json").read_text())
    vlm = json.loads((INTER / "vlm_objects.json").read_text())

    lines = ["% Auto-generated by scripts/generate_dataset_stats.py -- do not edit by hand."]

    def emit(name, val):
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    emit("numtotalsegments", _fmt(counts["total_segments"]))
    for ds, tag in (("oops", "oops"), ("captaincook", "cc")):
        emit(f"num{tag}segments", _fmt(counts["final_segments"][ds]))
        emit(f"num{tag}videos", _fmt(counts["final_videos"][ds]))
        s = ts[ds]
        emit(f"{tag}medcliplen", _fmt(s["clip_len"]["median"]) if s["clip_len"] else "--")
        emit(f"{tag}meancliplen", _fmt(s["clip_len"]["mean"]) if s["clip_len"] else "--")
        emit(f"{tag}medcontext", _fmt(s["context"]["median"]) if s["context"] else "--")
        if s["onset_frac"]:
            emit(f"{tag}medonsetpct", f"{s['onset_frac']['median'] * 100:.0f}\\%")
    emit("oopspool", _fmt(counts["funnel"]["oops"][0]["n"]))
    emit("numccrecordings", _fmt(cce["n_recordings"]))
    emit("numccrecipes", _fmt(len(cce["activities"])))
    emit("numccerrortags", _fmt(len(cce["segment_error_tags"])))
    emit("numoopsmishaptypes", _fmt(len(mishap["oops"]["mishap_types"])))
    emit("numoopsobjects", _fmt(len(vlm["oops"]["objects"])))
    emit("numccobjects", _fmt(len(vlm["captaincook"]["objects"])))

    combined_path = INTER / "temporal_summary_combined.json"
    if combined_path.exists():
        s = json.loads(combined_path.read_text())
        emit("allmedcliplen", _fmt(s["clip_len"]["median"]))
        emit("allmeancliplen", _fmt(s["clip_len"]["mean"]))
        emit("allmedcontext", _fmt(s["context"]["median"]))
        emit("allmedonsetpct", f"{s['onset_frac']['median'] * 100:.0f}\\%")
        all_objects = set(vlm["oops"]["objects"]) | set(vlm["captaincook"]["objects"])
        emit("numallobjects", _fmt(len(all_objects)))
        all_mishaps = set(mishap["oops"]["mishap_types"]) | set(mishap["captaincook"]["mishap_types"])
        emit("numallmishaptypes", _fmt(len(all_mishaps)))

    (OUT / "stats_macros.tex").write_text("\n".join(lines) + "\n")
    print(f"[macros] wrote {OUT / 'stats_macros.tex'} ({len(lines) - 1} macros)")


def stage_overview():
    """Produce the 2x4 comprehensive dataset overview figures (overlay & pooled).
    Row 1: (a) Segment Durations, (b) Video Context Lengths, (c) Video Context Length Percentage, (d) Unintentional Actions
    Row 2: (e) Object State Change Categories, (f) Interaction Verbs, (g) Scene Graph Predicates, (h) Scene Graph Edges
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    cfg = load_figure_config()
    plt.rcParams.update({
        "font.family": cfg["style"].get("font_family", "DejaVu Sans"),
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white"
    })

    temporal = list(csv.DictReader(open(INTER / "temporal_stats.csv")))
    def col(ds, c, scale=1.0):
        return [float(r[c]) * scale for r in temporal if r["dataset"] == ds and r[c] not in ("", "None")]

    def pooled(c, scale=1.0):
        return [float(r[c]) * scale for r in temporal if r[c] not in ("", "None")]

    sem = json.loads((INTER / "semantic_gt.json").read_text(encoding="utf-8"))
    mishap = json.loads((INTER / "mishap_types.json").read_text(encoding="utf-8"))

    def merged(field):
        c = Counter()
        for ds in DATASETS:
            for k, v in sem[ds][field].items():
                c[k] += v
        return c

    def trim_label(s, max_len=11):
        s = s.replace("_", " ")
        if len(s) > max_len:
            s = (s.replace("falling", "fall")
                  .replace("equipment", "equip.")
                  .replace("collapse", "collap.")
                  .replace("adjacent", "adj.")
                  .replace("standing", "stand")
                  .replace("resting", "rest")
                  .replace("structural", "struct.")
                  .replace("supported", "supp."))
        if len(s) > max_len:
            s = s[:max_len - 1] + "."
        return s

    def style_ax(ax, ylabel=None, xlabel=None):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#c9ccd1")
        ax.tick_params(colors="#4b5563", labelsize=7.5, pad=1)
        ax.grid(axis="y", color="#e5e7eb", linewidth=0.5)
        ax.set_axisbelow(True)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=8, color="#374151", labelpad=2)
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=8, color="#374151", labelpad=2)
        from matplotlib.ticker import FuncFormatter
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0f}%"))

    def hist(ax, vals, bins, color=C_ALL, median_color=None):
        vals = np.asarray(vals)
        weights = np.ones_like(vals) * 100.0 / len(vals)
        ax.hist(vals, bins=bins, weights=weights, color=color, alpha=0.85,
                edgecolor="white", linewidth=0.3)
        med_col = median_color or ("#1f5a54" if color == C_ALL else color)
        ax.axvline(float(np.median(vals)), color=med_col, linestyle="--", linewidth=1.0)
        from matplotlib.ticker import FuncFormatter
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0f}%"))

    # ==================== 1. OVERLAY (OOPS vs CaptainCook4D) ==================== #
    fig, axes = plt.subplots(2, 4, figsize=(15.0, 3.8), gridspec_kw={"hspace": 0.45, "wspace": 0.22, "top": 0.90, "bottom": 0.16, "left": 0.05, "right": 0.98})

    # (a) Segment Durations
    ax = axes[0, 0]
    data = {ds: col(ds, "clip_len") for ds in DATASETS}
    _pct_hist(ax, data, np.arange(0, 42, 2), DATASETS, colors=C_SAPPHIRE)
    ax.set_title("(a) Segment Durations", fontsize=8.5, pad=3)
    style_ax(ax, "Frequency", "Length (s)")
    ax.set_xlim(0, 40)

    # (b) Video Context Lengths
    ax = axes[0, 1]
    data = {ds: col(ds, "context") for ds in DATASETS}
    _pct_hist(ax, data, np.arange(0, 36, 1), DATASETS, colors=C_SAPPHIRE)
    ax.set_title("(b) Video Context Lengths", fontsize=8.5, pad=3)
    style_ax(ax, None, "Context (s)")
    ax.set_xlim(0, 35)

    # (c) Video Context Length Percentage
    ax = axes[0, 2]
    data = {ds: [v * 100 for v in col(ds, "onset_frac")] for ds in DATASETS}
    _pct_hist(ax, data, np.arange(0, 102.5, 2.5), DATASETS, colors=C_SAPPHIRE)
    ax.set_title("(c) Video Context Length Percentage", fontsize=8.5, pad=3)
    style_ax(ax, None, "Context (% of segment)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))

    # (d) Unintentional Actions
    ax = axes[0, 3]
    all_mt = Counter()
    for ds in DATASETS:
        all_mt.update(mishap[ds]["mishap_types"])
    tot_mt = sum(all_mt.values())
    top = all_mt.most_common(12)
    labels_d = [trim_label(k, 10) for k, _ in top]
    ax.bar(range(len(top)), [v * 100.0 / tot_mt for _, v in top], color=C_ORANGE["oops"],
           edgecolor="white", linewidth=0.3)
    ax.set_xticks(range(len(top)))
    ax.set_xticklabels(labels_d, rotation=35, ha="right", fontsize=7.0)
    ax.set_title("(d) Unintentional Actions", fontsize=8.5, pad=3)
    style_ax(ax, "Share")

    # (e) Object State Change Categories
    ax = axes[1, 0]
    per_ds = {ds: Counter() for ds in DATASETS}
    for ds in DATASETS:
        for k, v in sem[ds]["state_change_types"].items():
            per_ds[ds][k.split("/")[0]] += v
    all_cats = (per_ds["oops"] + per_ds["captaincook"]).most_common()
    keep = [c for c, _ in all_cats[:7]]
    for ds in DATASETS:
        folded = Counter()
        for c, v in per_ds[ds].items():
            folded[c if c in keep else "other"] += v
        per_ds[ds] = folded
    cats = keep + ["other"]
    labels_e = [trim_label(c, 9) for c in cats]
    x = np.arange(len(cats))
    for off, ds in zip((-0.2, 0.2), DATASETS):
        tot = sum(per_ds[ds].values()) or 1
        ax.bar(x + off, [per_ds[ds].get(c, 0) * 100.0 / tot for c in cats], width=0.38,
               color=C_KHAKI[ds], label=DS_LABEL[ds], edgecolor="white", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_e, rotation=30, ha="right", fontsize=7.0)
    ax.set_title("(e) Object State Change Categories", fontsize=8.5, pad=3)
    style_ax(ax, "Share")

    # (f) Interaction Verbs
    ax = axes[1, 1]
    verbs = merged("verbs").most_common(14)
    labels_f = [trim_label(k, 9) for k, _ in verbs]
    x = np.arange(len(verbs))
    for off, ds in zip((-0.2, 0.2), DATASETS):
        tot = sum(sem[ds]["verbs"].values()) or 1
        ax.bar(x + off, [sem[ds]["verbs"].get(k, 0) * 100.0 / tot for k, _ in verbs],
               width=0.38, color=C_KHAKI[ds], label=DS_LABEL[ds],
               edgecolor="white", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_f, rotation=35, ha="right", fontsize=7.0)
    ax.set_title("(f) Interaction Verbs", fontsize=8.5, pad=3)
    style_ax(ax, "Share")

    # (g) Scene Graph Predicates
    ax = axes[1, 2]
    preds = merged("predicates").most_common(14)
    labels_g = [trim_label(k, 10) for k, _ in preds]
    x = np.arange(len(preds))
    for off, ds in zip((-0.2, 0.2), DATASETS):
        tot = sum(sem[ds]["predicates"].values()) or 1
        ax.bar(x + off, [sem[ds]["predicates"].get(k, 0) * 100.0 / tot for k, _ in preds],
               width=0.38, color=C_KHAKI[ds], label=DS_LABEL[ds],
               edgecolor="white", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_g, rotation=35, ha="right", fontsize=7.0)
    ax.set_title("(g) Scene Graph Predicates", fontsize=8.5, pad=3)
    style_ax(ax, "Share")

    # (h) Scene Graph Edges
    ax = axes[1, 3]
    data = {ds: sem[ds]["edges_per_frame"] for ds in DATASETS}
    _pct_hist(ax, data, np.arange(0, 16, 1), DATASETS, colors=C_KHAKI)
    ax.set_title("(h) Scene Graph Edges", fontsize=8.5, pad=3)
    style_ax(ax, "Frequency", "Edges / frame")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=2, frameon=False, fontsize=8.5)
    _save(fig, "fig_dataset_overview")
    plt.close(fig)

    # ==================== 2. POOLED / ALL VIDEOS ==================== #
    fig, axes = plt.subplots(2, 4, figsize=(15.0, 3.8), gridspec_kw={"hspace": 0.45, "wspace": 0.22, "top": 0.92, "bottom": 0.16, "left": 0.05, "right": 0.98})

    # (a) Segment Durations
    ax = axes[0, 0]
    hist(ax, pooled("clip_len"), np.arange(0, 42, 2), color=C_SAPPHIRE["combined"], median_color=C_SAPPHIRE["median"])
    ax.set_title("(a) Segment Durations", fontsize=8.5, pad=3)
    style_ax(ax, "Frequency", "Length (s)")
    ax.set_xlim(0, 40)

    # (b) Video Context Lengths
    ax = axes[0, 1]
    hist(ax, pooled("context"), np.arange(0, 36, 1), color=C_SAPPHIRE["combined"], median_color=C_SAPPHIRE["median"])
    ax.set_title("(b) Video Context Lengths", fontsize=8.5, pad=3)
    style_ax(ax, None, "Context (s)")
    ax.set_xlim(0, 35)

    # (c) Video Context Length Percentage
    ax = axes[0, 2]
    hist(ax, pooled("onset_frac", 100), np.arange(0, 102.5, 2.5), color=C_SAPPHIRE["combined"], median_color=C_SAPPHIRE["median"])
    ax.set_title("(c) Video Context Length Percentage", fontsize=8.5, pad=3)
    style_ax(ax, None, "Context (% of segment)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))

    # (d) Unintentional Actions
    ax = axes[0, 3]
    ax.bar(range(len(top)), [v * 100.0 / tot_mt for _, v in top], color=C_ORANGE["combined"],
           edgecolor="white", linewidth=0.3)
    ax.set_xticks(range(len(top)))
    ax.set_xticklabels(labels_d, rotation=35, ha="right", fontsize=7.0)
    ax.set_title("(d) Unintentional Actions", fontsize=8.5, pad=3)
    style_ax(ax, "Share")

    # (e) Object State Change Categories
    ax = axes[1, 0]
    cats = Counter()
    for k, v in merged("state_change_types").items():
        cats[k.split("/")[0]] += v
    top_c = cats.most_common(7)
    keep = [c for c, _ in top_c]
    folded = Counter()
    for c, v in cats.items():
        folded[c if c in keep else "other"] += v
    order = keep + (["other"] if folded.get("other") else [])
    tot = sum(folded.values())
    labels_e = [trim_label(c, 9) for c in order]
    ax.bar(range(len(order)), [folded[c] * 100.0 / tot for c in order], color=C_KHAKI["combined"],
           edgecolor="white", linewidth=0.3)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels_e, rotation=30, ha="right", fontsize=7.0)
    ax.set_title("(e) Object State Change Categories", fontsize=8.5, pad=3)
    style_ax(ax, "Share")

    # (f) Interaction Verbs
    ax = axes[1, 1]
    verbs = merged("verbs")
    tot = sum(verbs.values())
    top_v = verbs.most_common(14)
    labels_f = [trim_label(k, 9) for k, _ in top_v]
    ax.bar(range(len(top_v)), [v * 100.0 / tot for _, v in top_v], color=C_KHAKI["combined"],
           edgecolor="white", linewidth=0.3)
    ax.set_xticks(range(len(top_v)))
    ax.set_xticklabels(labels_f, rotation=35, ha="right", fontsize=7.0)
    ax.set_title("(f) Interaction Verbs", fontsize=8.5, pad=3)
    style_ax(ax, "Share")

    # (g) Scene Graph Predicates
    ax = axes[1, 2]
    preds = merged("predicates")
    tot = sum(preds.values())
    top_p = preds.most_common(14)
    labels_g = [trim_label(k, 10) for k, _ in top_p]
    ax.bar(range(len(top_p)), [v * 100.0 / tot for _, v in top_p], color=C_KHAKI["combined"],
           edgecolor="white", linewidth=0.3)
    ax.set_xticks(range(len(top_p)))
    ax.set_xticklabels(labels_g, rotation=35, ha="right", fontsize=7.0)
    ax.set_title("(g) Scene Graph Predicates", fontsize=8.5, pad=3)
    style_ax(ax, "Share")

    # (h) Scene Graph Edges
    ax = axes[1, 3]
    edges_all = sem["oops"]["edges_per_frame"] + sem["captaincook"]["edges_per_frame"]
    hist(ax, edges_all, np.arange(0, 16, 1), color=C_KHAKI["combined"], median_color=C_KHAKI["median"])
    ax.set_title("(h) Scene Graph Edges", fontsize=8.5, pad=3)
    style_ax(ax, "Frequency", "Edges / frame")

    _save(fig, "fig_dataset_overview_all")
    plt.close(fig)

    # Automatically generate VewomOODDataset.pdf/.png if DatasetSamplesC.pdf exists
    samples_pdf = FIGS / "DatasetSamplesC.pdf"
    if samples_pdf.exists():
        try:
            import pymupdf
            doc1 = pymupdf.open(samples_pdf)
            doc2 = pymupdf.open(FIGS / "fig_dataset_overview_all.pdf")
            r1, r2 = doc1[0].rect, doc2[0].rect
            target_w = r1.width
            h1 = r1.height * (target_w / r1.width)
            h2 = r2.height * (target_w / r2.width)
            gap = 18.0
            total_h = h1 + gap + h2

            out_doc = pymupdf.open()
            page = out_doc.new_page(width=target_w, height=total_h)
            page.show_pdf_page(pymupdf.Rect(0, 0, target_w, h1), doc1, 0)
            page.show_pdf_page(pymupdf.Rect(0, h1 + gap, target_w, h1 + gap + h2), doc2, 0)

            out_pdf = FIGS / "VewomOODDataset.pdf"
            out_png = FIGS / "VewomOODDataset.png"
            out_doc.save(out_pdf)
            pix = page.get_pixmap(dpi=200)
            pix.save(out_png)
            print(f"[figures] wrote figures/VewomOODDataset.png/.pdf")
        except Exception as e:
            print(f"[overview] Could not generate VewomOODDataset.pdf/.png: {e}")


STAGES = {
    "probe": stage_probe, "temporal": stage_temporal, "semantic": stage_semantic,
    "ccerrors": stage_ccerrors, "counts": stage_counts, "figures": stage_figures,
    "combined": stage_combined, "singles": stage_singles, "overview": stage_overview,
    "macros": stage_macros,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all"] + list(STAGES))
    args = ap.parse_args()
    INTER.mkdir(parents=True, exist_ok=True)
    stages = list(STAGES) if args.stage == "all" else [args.stage]
    for s in stages:
        STAGES[s]()


if __name__ == "__main__":
    main()
