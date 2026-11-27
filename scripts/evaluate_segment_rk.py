#!/usr/bin/env python3
"""Segment-level @K evaluation of textual-anticipation predictions.

Computes pooled, generation-order-ranked R@K / P@K / F1@K per channel
(delta / trip / node / intr) for every (method, model, dataset) against every
GT source — the machinery behind the Transition-Anticipation F1@K metric
(Case 1 of setup/RESTAR_LADDER_METRICS.md).

Layout expectations (same as evaluate_textual_anticipation.py)::

    <pred-root>/{method}/{model}/{dataset}/{stem}.json
    <gt-root>/{gt_source}/{dataset}/{stem}.json

Typical run (Cluster, cached embeddings, CPU)::

    python scripts/evaluate_segment_rk.py \
        --pred-root  ~/OUTPUTS/VideoWorldOODAnticipation/anticipation \
        --gt-root    ~/DATASETS/VideoWorldOOD/TextualAnticipation/GroundTruth \
        --embedding-cache ~/DATASETS/VideoWorldOOD/TextualAnticipation/_embeddings \
        --methods zero_shot,ReZeroShot,cascaded,ReCascaded,agent,ReAgent \
        --channels delta --ks 5,10 --gate 0.3 --threshold 0.4 \
        --out ~/DATASETS/VideoWorldOOD/TextualAnticipation/SegmentRK/results.json

With ``--paired`` (default) every (model, dataset) cell is restricted to stems
present and parseable in ALL requested methods, so methods are compared on
identical segments.  ``--no-paired`` scores each method's full produced set.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

from anticipation.evaluation.segment_rk import (          # noqa: E402
    CHANNELS, channel_sims, metrics_at, segment_items,
)
from anticipation.evaluation.textual_scoring import TextSimilarity  # noqa: E402


def _split(val):
    return [v.strip() for v in val.split(",") if v.strip()] if val else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def load_cache(cache_dir: Path, strict: bool) -> TextSimilarity:
    shards = sorted(cache_dir.glob("pred/*.npz")) + sorted(cache_dir.glob("gt/*.npz"))
    if not shards:
        print(f"ERROR: no npz shards under {cache_dir}/pred or /gt.")
        sys.exit(1)
    ts = TextSimilarity(backend="cached", strict_cache=strict)
    for sh in shards:
        ts.load_shard(str(sh))
    print(f"Embedding cache: {len(shards)} shard(s).")
    return ts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--pred-root", required=True)
    ap.add_argument("--gt-root", required=True)
    ap.add_argument("--gt-source", default=None,
                    help="Comma-separated GT sources (default: all subdirs).")
    ap.add_argument("--methods", default=None,
                    help="Comma-separated; default: all method dirs found.")
    ap.add_argument("--models", default=None)
    ap.add_argument("--datasets", default=None)
    ap.add_argument("--channels", default="delta",
                    help=f"Comma-separated subset of {','.join(CHANNELS)} "
                         f"(default: delta).")
    ap.add_argument("--ks", default="5,10",
                    help="Comma-separated K budgets (default: 5,10).")
    ap.add_argument("--gate", type=float, default=0.3)
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--embedding-cache", default=None)
    ap.add_argument("--strict-cache", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="Fail on embedding-cache miss instead of lexical "
                         "fallback (default off: Re* trees may be newer than "
                         "the cache snapshot).")
    ap.add_argument("--paired", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="Restrict each (model,dataset) to stems present in "
                         "ALL methods (default on).")
    ap.add_argument("--limit-per-cell", type=int, default=None)
    ap.add_argument("--out", default=None,
                    help="Results JSON path (default: <pred-root>/../SegmentRK/"
                         "results.json). A flat CSV is written alongside.")
    args = ap.parse_args()

    pred_root, gt_root = Path(args.pred_root), Path(args.gt_root)
    channels = _split(args.channels)
    bad = set(channels) - set(CHANNELS)
    if bad:
        print(f"ERROR: unknown channels {sorted(bad)}; available {CHANNELS}")
        sys.exit(1)
    ks = [int(k) for k in _split(args.ks)]

    methods = _split(args.methods) or sorted(
        d.name for d in pred_root.iterdir() if d.is_dir())
    sources = _split(args.gt_source) or sorted(
        d.name for d in gt_root.iterdir() if d.is_dir())
    f_models, f_datasets = _split(args.models), _split(args.datasets)

    # discover (model, dataset) cells present for at least one method
    cells = sorted({(mo.name, ds.name)
                    for m in methods if (pred_root / m).is_dir()
                    for mo in (pred_root / m).iterdir() if mo.is_dir()
                    for ds in mo.iterdir() if ds.is_dir()
                    if (not f_models or mo.name in f_models)
                    and (not f_datasets or ds.name in f_datasets)})

    if args.embedding_cache:
        ts = load_cache(Path(args.embedding_cache), args.strict_cache)
    else:
        ts = TextSimilarity(backend="auto", strict_cache=args.strict_cache)
        if ts.backend != "sbert":
            print("WARNING: lexical similarity backend — pass "
                  "--embedding-cache for embedding-based scoring.")

    print(f"methods={methods}\nsources={sources}\ncells={len(cells)}  "
          f"channels={channels}  K={ks}  gate={args.gate}  "
          f"threshold={args.threshold}  paired={args.paired}")

    results = {src: defaultdict(dict) for src in sources}
    for model, dataset in cells:
        data = {}
        for m in methods:
            d = {}
            for f in sorted((pred_root / m / model / dataset).glob("*.json")):
                try:
                    with open(f, encoding="utf-8") as fh:
                        d[f.stem] = segment_items(json.load(fh))
                except Exception:
                    pass
            data[m] = d
        if args.paired:
            stems = sorted(set.intersection(*(set(data[m]) for m in methods))
                           if all(data[m] for m in methods) else set())
        else:
            stems = sorted({s for m in methods for s in data[m]})
        if args.limit_per_cell:
            stems = stems[: args.limit_per_cell]
        if not stems:
            print(f"  {model}/{dataset}: no scoreable stems "
                  f"(per-method: {', '.join(f'{m}={len(data[m])}' for m in methods)})")
            continue

        memo: dict = {}
        sims = channel_sims(ts, gate=args.gate, memo=memo)
        for src in sources:
            acc = defaultdict(lambda: defaultdict(list))
            n_used = 0
            for stem in stems:
                gp = gt_root / src / dataset / f"{stem}.json"
                if not gp.is_file() and "_seg" not in stem:
                    gp = gt_root / src / dataset / f"{stem}_seg0.json"
                if not gp.is_file():
                    continue
                try:
                    with open(gp, encoding="utf-8") as fh:
                        gt_items = segment_items(json.load(fh))
                except Exception:
                    continue
                n_used += 1
                for m in methods:
                    pi = data[m].get(stem)
                    if pi is None:
                        continue
                    for ch in channels:
                        per_k = metrics_at(pi[ch], gt_items[ch], sims[ch],
                                           args.threshold, ks)
                        for k, vals in per_k.items():
                            if vals is not None:
                                acc[m][(ch, k)].append(vals)
            for m in methods:
                entry = {"n_seg": len(acc[m][(channels[0], ks[0])]),
                         "uniq": {ch: _mean([len(data[m][s][ch])
                                             for s in stems if s in data[m]])
                                  for ch in channels}}
                for ch in channels:
                    entry[ch] = {str(k): (
                        {stat: _mean([v[stat] for v in acc[m][(ch, k)]])
                         for stat in ("recall", "precision", "f1")}
                        if acc[m][(ch, k)] else None) for k in ks}
                results[src][model].setdefault(dataset, {})[m] = entry
            print(f"  {model}/{dataset} x {src}: {n_used} segments "
                  f"({len(stems)} paired stems)")
        memo.clear()

    out_path = Path(args.out) if args.out else \
        pred_root.parent / "SegmentRK" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "spec": {"methods": methods, "gt_sources": sources,
                 "channels": channels, "ks": ks, "gate": args.gate,
                 "threshold": args.threshold, "paired": args.paired,
                 "ranking": "generation-order (first appearance, deduped)",
                 "unit": "segment-level pooled"},
        "results": {src: dict(results[src]) for src in sources},
        "cache_misses": getattr(ts, "cache_misses", 0),
        "missed_strings": len(getattr(ts, "missed_texts", []) or []),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)

    csv_path = out_path.with_suffix(".csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gt_source", "model", "dataset", "method", "channel", "k",
                    "recall", "precision", "f1", "n_seg", "uniq_per_seg"])
        for src in sources:
            for model, per_ds in sorted(results[src].items()):
                for dataset, per_m in sorted(per_ds.items()):
                    for m, entry in per_m.items():
                        for ch in channels:
                            for k in ks:
                                v = entry[ch][str(k)]
                                w.writerow([
                                    src, model, dataset, m, ch, k,
                                    *(round(v[s], 4) if v else None
                                      for s in ("recall", "precision", "f1")),
                                    entry["n_seg"],
                                    round(entry["uniq"][ch], 2)
                                    if entry["uniq"][ch] is not None else None])
    print(f"\nResults  → {out_path}\nFlat CSV → {csv_path}")
    if payload["cache_misses"]:
        print(f"⚠ cache misses: {payload['cache_misses']} "
              f"({payload['missed_strings']} distinct strings, lexical fallback)"
              f" — rebuild the embedding cache for final numbers.")

    # console summary: first channel at first K
    ch0, k0 = channels[0], str(ks[0])
    for src in sources:
        print(f"\n== {src}: {ch0} F1@{k0} ==")
        print(f"{'model':<18}{'dataset':<13}" + "".join(f"{m:>12}" for m in methods))
        for model, per_ds in sorted(results[src].items()):
            for dataset, per_m in sorted(per_ds.items()):
                row = f"{model:<18}{dataset:<13}"
                for m in methods:
                    v = (per_m.get(m) or {}).get(ch0, {}).get(k0)
                    row += f"{v['f1']:>12.3f}" if v else f"{'—':>12}"
                print(row)


if __name__ == "__main__":
    main()
