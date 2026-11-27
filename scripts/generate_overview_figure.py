"""Generate the 2x4 Dataset Overview figure in PDF and PNG formats.

Layout:
Row 1: (a) Segment Durations, (b) Video Context Lengths, (c) Video Context Length Percentage, (d) Unintentional Actions
Row 2: (e) Object State Change Categories, (f) Interaction Verbs, (g) Scene Graph Predicates, (h) Scene Graph Edges

Outputs:
- assets/dataset_stats/figures/fig_dataset_overview.pdf
- assets/dataset_stats/figures/fig_dataset_overview.png
- assets/dataset_stats/figures/fig_dataset_overview_all.pdf
- assets/dataset_stats/figures/fig_dataset_overview_all.png
"""

import csv
import json
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STATS = ROOT / "assets" / "dataset_stats"
INTER = STATS / "intermediate"
FIGS = STATS / "figures"
CONFIG_PATH = STATS / "figure_config.json"
DATASETS = ["oops", "captaincook"]


def style_axis(ax, ylabel=None, xlabel=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c9ccd1")
    ax.tick_params(colors="#4b5563", labelsize=7.5, pad=1)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.5)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color="#374151", labelpad=2)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8, color="#374151", labelpad=2)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0f}%"))


def pct_hist(ax, data, bins, ds_list, colors, labels):
    for ds in ds_list:
        vals = np.asarray([v for v in data[ds] if v is not None])
        if not len(vals):
            continue
        weights = np.ones_like(vals) * 100.0 / len(vals)
        c = colors.get(ds, "#1D5DA3")
        lbl = labels.get(ds, ds)
        ax.hist(vals, bins=bins, weights=weights, color=c, alpha=0.65,
                label=lbl, edgecolor="white", linewidth=0.3)
        med = float(np.median(vals))
        ax.axvline(med, color=c, linestyle="--", linewidth=1.0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0f}%"))


def pooled_hist(ax, vals, bins, color, median_color):
    vals = np.asarray(vals)
    weights = np.ones_like(vals) * 100.0 / len(vals)
    ax.hist(vals, bins=bins, weights=weights, color=color, alpha=0.85,
            edgecolor="white", linewidth=0.3)
    ax.axvline(float(np.median(vals)), color=median_color, linestyle="--", linewidth=1.0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0f}%"))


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


def save_fig(fig, name, dirpath=FIGS):
    dirpath.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(dirpath / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    print(f"Saved: {dirpath / name}.pdf / .png")


def main():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    plt.rcParams.update({
        "font.family": cfg.get("style", {}).get("font_family", "DejaVu Sans"),
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })

    palettes = cfg.get("palettes", {})
    c_sapphire = palettes.get("sapphire", {"oops": "#1D5DA3", "captaincook": "#7BA7D7", "combined": "#2364B2", "median": "#0F3A70"})
    c_orange = palettes.get("orange", {"oops": "#E57A44", "captaincook": "#F2BC9B", "combined": "#E06D34", "median": "#963E10"})
    c_khaki = palettes.get("khaki", {"oops": "#8F7E4B", "captaincook": "#C9BC8E", "combined": "#A6955D", "median": "#5C522E"})
    ds_labels = {"oops": cfg["datasets"]["oops"]["label"], "captaincook": cfg["datasets"]["captaincook"]["label"]}

    temporal = list(csv.DictReader(open(INTER / "temporal_stats.csv", encoding="utf-8")))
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

    # ==================== 1. OVERLAY (OOPS vs CaptainCook4D) ==================== #
    fig, axes = plt.subplots(2, 4, figsize=(15.0, 3.8), gridspec_kw={"hspace": 0.45, "wspace": 0.22, "top": 0.90, "bottom": 0.16, "left": 0.05, "right": 0.98})

    # (a) Segment Durations
    ax = axes[0, 0]
    data = {ds: col(ds, "clip_len") for ds in DATASETS}
    pct_hist(ax, data, np.arange(0, 42, 2), DATASETS, c_sapphire, ds_labels)
    ax.set_title("(a) Segment Durations", fontsize=8.5, pad=3)
    style_axis(ax, "Frequency", "Length (s)")
    ax.set_xlim(0, 40)

    # (b) Video Context Lengths
    ax = axes[0, 1]
    data = {ds: col(ds, "context") for ds in DATASETS}
    pct_hist(ax, data, np.arange(0, 36, 1), DATASETS, c_sapphire, ds_labels)
    ax.set_title("(b) Video Context Lengths", fontsize=8.5, pad=3)
    style_axis(ax, None, "Context (s)")
    ax.set_xlim(0, 35)

    # (c) Video Context Length Percentage
    ax = axes[0, 2]
    data = {ds: [v * 100 for v in col(ds, "onset_frac")] for ds in DATASETS}
    pct_hist(ax, data, np.arange(0, 102.5, 2.5), DATASETS, c_sapphire, ds_labels)
    ax.set_title("(c) Video Context Length Percentage", fontsize=8.5, pad=3)
    style_axis(ax, None, "Context (% of segment)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))

    # (d) Unintentional Actions
    ax = axes[0, 3]
    all_mt = Counter()
    for ds in DATASETS:
        all_mt.update(mishap[ds]["mishap_types"])
    tot_mt = sum(all_mt.values())
    top = all_mt.most_common(12)
    labels_d = [trim_label(k, 10) for k, _ in top]
    ax.bar(range(len(top)), [v * 100.0 / tot_mt for _, v in top], color=c_orange["oops"],
           edgecolor="white", linewidth=0.3)
    ax.set_xticks(range(len(top)))
    ax.set_xticklabels(labels_d, rotation=35, ha="right", fontsize=7.0)
    ax.set_title("(d) Unintentional Actions", fontsize=8.5, pad=3)
    style_axis(ax, "Share")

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
               color=c_khaki[ds], label=ds_labels[ds], edgecolor="white", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_e, rotation=30, ha="right", fontsize=7.0)
    ax.set_title("(e) Object State Change Categories", fontsize=8.5, pad=3)
    style_axis(ax, "Share")

    # (f) Interaction Verbs
    ax = axes[1, 1]
    verbs = merged("verbs").most_common(14)
    labels_f = [trim_label(k, 9) for k, _ in verbs]
    x = np.arange(len(verbs))
    for off, ds in zip((-0.2, 0.2), DATASETS):
        tot = sum(sem[ds]["verbs"].values()) or 1
        ax.bar(x + off, [sem[ds]["verbs"].get(k, 0) * 100.0 / tot for k, _ in verbs],
               width=0.38, color=c_khaki[ds], label=ds_labels[ds],
               edgecolor="white", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_f, rotation=35, ha="right", fontsize=7.0)
    ax.set_title("(f) Interaction Verbs", fontsize=8.5, pad=3)
    style_axis(ax, "Share")

    # (g) Scene Graph Predicates
    ax = axes[1, 2]
    preds = merged("predicates").most_common(14)
    labels_g = [trim_label(k, 10) for k, _ in preds]
    x = np.arange(len(preds))
    for off, ds in zip((-0.2, 0.2), DATASETS):
        tot = sum(sem[ds]["predicates"].values()) or 1
        ax.bar(x + off, [sem[ds]["predicates"].get(k, 0) * 100.0 / tot for k, _ in preds],
               width=0.38, color=c_khaki[ds], label=ds_labels[ds],
               edgecolor="white", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_g, rotation=35, ha="right", fontsize=7.0)
    ax.set_title("(g) Scene Graph Predicates", fontsize=8.5, pad=3)
    style_axis(ax, "Share")

    # (h) Scene Graph Edges
    ax = axes[1, 3]
    data = {ds: sem[ds]["edges_per_frame"] for ds in DATASETS}
    pct_hist(ax, data, np.arange(0, 16, 1), DATASETS, c_khaki, ds_labels)
    ax.set_title("(h) Scene Graph Edges", fontsize=8.5, pad=3)
    style_axis(ax, "Frequency", "Edges / frame")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=2, frameon=False, fontsize=8.5)
    save_fig(fig, "fig_dataset_overview")
    plt.close(fig)

    # ==================== 2. POOLED / ALL VIDEOS ==================== #
    fig, axes = plt.subplots(2, 4, figsize=(15.0, 3.8), gridspec_kw={"hspace": 0.45, "wspace": 0.22, "top": 0.92, "bottom": 0.16, "left": 0.05, "right": 0.98})

    # (a) Segment Durations
    ax = axes[0, 0]
    pooled_hist(ax, pooled("clip_len"), np.arange(0, 42, 2), color=c_sapphire["combined"], median_color=c_sapphire["median"])
    ax.set_title("(a) Segment Durations", fontsize=8.5, pad=3)
    style_axis(ax, "Frequency", "Length (s)")
    ax.set_xlim(0, 40)

    # (b) Video Context Lengths
    ax = axes[0, 1]
    pooled_hist(ax, pooled("context"), np.arange(0, 36, 1), color=c_sapphire["combined"], median_color=c_sapphire["median"])
    ax.set_title("(b) Video Context Lengths", fontsize=8.5, pad=3)
    style_axis(ax, None, "Context (s)")
    ax.set_xlim(0, 35)

    # (c) Video Context Length Percentage
    ax = axes[0, 2]
    pooled_hist(ax, pooled("onset_frac", 100), np.arange(0, 102.5, 2.5), color=c_sapphire["combined"], median_color=c_sapphire["median"])
    ax.set_title("(c) Video Context Length Percentage", fontsize=8.5, pad=3)
    style_axis(ax, None, "Context (% of segment)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))

    # (d) Unintentional Actions
    ax = axes[0, 3]
    ax.bar(range(len(top)), [v * 100.0 / tot_mt for _, v in top], color=c_orange["combined"],
           edgecolor="white", linewidth=0.3)
    ax.set_xticks(range(len(top)))
    ax.set_xticklabels(labels_d, rotation=35, ha="right", fontsize=7.0)
    ax.set_title("(d) Unintentional Actions", fontsize=8.5, pad=3)
    style_axis(ax, "Share")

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
    ax.bar(range(len(order)), [folded[c] * 100.0 / tot for c in order], color=c_khaki["combined"],
           edgecolor="white", linewidth=0.3)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels_e, rotation=30, ha="right", fontsize=7.0)
    ax.set_title("(e) Object State Change Categories", fontsize=8.5, pad=3)
    style_axis(ax, "Share")

    # (f) Interaction Verbs
    ax = axes[1, 1]
    verbs = merged("verbs")
    tot = sum(verbs.values())
    top_v = verbs.most_common(14)
    labels_f = [trim_label(k, 9) for k, _ in top_v]
    ax.bar(range(len(top_v)), [v * 100.0 / tot for _, v in top_v], color=c_khaki["combined"],
           edgecolor="white", linewidth=0.3)
    ax.set_xticks(range(len(top_v)))
    ax.set_xticklabels(labels_f, rotation=35, ha="right", fontsize=7.0)
    ax.set_title("(f) Interaction Verbs", fontsize=8.5, pad=3)
    style_axis(ax, "Share")

    # (g) Scene Graph Predicates
    ax = axes[1, 2]
    preds = merged("predicates")
    tot = sum(preds.values())
    top_p = preds.most_common(14)
    labels_g = [trim_label(k, 10) for k, _ in top_p]
    ax.bar(range(len(top_p)), [v * 100.0 / tot for _, v in top_p], color=c_khaki["combined"],
           edgecolor="white", linewidth=0.3)
    ax.set_xticks(range(len(top_p)))
    ax.set_xticklabels(labels_g, rotation=35, ha="right", fontsize=7.0)
    ax.set_title("(g) Scene Graph Predicates", fontsize=8.5, pad=3)
    style_axis(ax, "Share")

    # (h) Scene Graph Edges
    ax = axes[1, 3]
    edges_all = sem["oops"]["edges_per_frame"] + sem["captaincook"]["edges_per_frame"]
    pooled_hist(ax, edges_all, np.arange(0, 16, 1), color=c_khaki["combined"], median_color=c_khaki["median"])
    ax.set_title("(h) Scene Graph Edges", fontsize=8.5, pad=3)
    style_axis(ax, "Frequency", "Edges / frame")

    save_fig(fig, "fig_dataset_overview_all")
    plt.close(fig)


if __name__ == "__main__":
    main()
