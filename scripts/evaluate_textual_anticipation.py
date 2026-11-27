#!/usr/bin/env python3
"""
Evaluate Textual-Anticipation predictions against ground truth.

Matches every prediction JSON with its ground-truth JSON by
``(dataset, video_id[_segN])`` and scores the three textual tasks
(anticipation/evaluation/textual_scoring.py) over the full grid of
``{eval_setting} × {gt_source}``:

    eval_setting : direct (index-aligned) | dtw (time-warped)
    gt_source    : qwen3vl | gemini31pro   (each GroundTruth/{source}/ subdir)

Expected layout::

    Predictions/{setting}/{model}/{dataset}/{video_id}.json     # zero_shot | agent
    GroundTruth/{gt_source}/{dataset}/{video_id}.json

Outputs (one tree + summary per combo)::

    Scores/{eval_setting}/{gt_source}/{setting}/{model}/{dataset}/{video_id}.json
    Scores/{eval_setting}/{gt_source}/summary.json / summary.csv   # both methods

Usage::

    # All combos, cached embeddings (recommended — build_embedding_cache.py first)
    python scripts/evaluate_textual_anticipation.py \
        --pred-root .../Predictions --gt-root .../GroundTruth \
        --out-root .../Scores --embedding-cache .../_embeddings \
        --eval-setting both --clean

    # One slice on the fly (no cache) with a live model
    python scripts/evaluate_textual_anticipation.py \
        --pred-root .../Predictions --gt-root .../GroundTruth \
        --eval-setting dtw --gt-source qwen3vl --methods agent --datasets oops \
        --backend sbert --st-model .../WEIGHTS/qwen3-embedding-4b --device cuda:0

``--embedding-cache`` needs no model/GPU. Without it, requires
``sentence-transformers`` (else lexical fallback); ``scipy`` optional for the
Hungarian assignment (greedy fallback otherwise).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Project root setup
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

from anticipation.evaluation.textual_scoring import (   # noqa: E402
    EVAL_SETTINGS, TASKS, TextSimilarity, score_pair,
)

BASE_SUBDIR = "TextualAnticipations"

#: Horizon suffixes tolerated when a prediction stem has one and GT doesn't.
_HORIZON_SUFFIXES = ("_early", "_mid", "_late")


# ──────────────────────────────────────────────────────────────────────
# Discovery
# ──────────────────────────────────────────────────────────────────────


def discover_predictions(pred_root: Path) -> List[Tuple[str, str, str, str, Path]]:
    """All prediction files as (method, model, dataset, stem, path)."""
    out = []
    for p in sorted(pred_root.glob("*/*/*/*.json")):
        method, model, dataset = p.relative_to(pred_root).parts[:3]
        out.append((method, model, dataset, p.stem, p))
    return out


def discover_groundtruth(
    gt_root: Path, gt_model: Optional[str],
) -> Dict[Tuple[str, str], Path]:
    """Index GT files as {(dataset, stem): path}.

    Supports both ``{gt_model}/{dataset}/{stem}.json`` (run_groundtruth.py
    layout) and a flat ``{dataset}/{stem}.json``.  With several GT models
    present, pass ``--gt-model`` to pick one; otherwise the alphabetically
    first model wins per (dataset, stem) and a note is printed.
    """
    index: Dict[Tuple[str, str], Path] = {}
    duplicates = 0

    deep = sorted(gt_root.glob("*/*/*.json"))
    if gt_model:
        deep = [p for p in deep if p.relative_to(gt_root).parts[0] == gt_model]
        if not deep:
            models = sorted({q.relative_to(gt_root).parts[0]
                             for q in gt_root.glob("*/*/*.json")})
            print(f"ERROR: no GT files under gt-model '{gt_model}'. "
                  f"Available: {models}")
            sys.exit(1)
    for p in deep:
        _, dataset = p.relative_to(gt_root).parts[:2]
        key = (dataset, p.stem)
        if key in index:
            duplicates += 1
        else:
            index[key] = p

    # Flat layout ({dataset}/{stem}.json) — only fills gaps.
    for p in sorted(gt_root.glob("*/*.json")):
        key = (p.relative_to(gt_root).parts[0], p.stem)
        index.setdefault(key, p)

    if duplicates:
        print(f"NOTE: {duplicates} (dataset, video) keys exist under several "
              f"GT models — using the alphabetically first; pass --gt-model "
              f"to choose explicitly.")
    return index


def lookup_gt(index: Dict[Tuple[str, str], Path],
              dataset: str, stem: str) -> Optional[Path]:
    hit = index.get((dataset, stem))
    if hit:
        return hit
    # GT files always carry the _segN suffix; the anticipation driver's
    # out_stem() drops _seg0 for segment 0, so a prediction stem without any
    # _seg suffix must be matched against the GT's _seg0 file.
    if "_seg" not in stem:
        hit = index.get((dataset, stem + "_seg0"))
        if hit:
            return hit
    for suf in _HORIZON_SUFFIXES:   # pred ran with a horizon suffix, GT didn't
        if stem.endswith(suf):
            base = stem[: -len(suf)]
            return (index.get((dataset, base))
                    or index.get((dataset, base + "_seg0")))
    return None


def horizon_of(stem: str) -> str:
    """Horizon tag (early/mid/late) carried by a prediction stem, else ''.

    Multi-horizon predictions (``_early``/``_mid``/``_late``) all resolve to the
    same GT stem, so they must aggregate as **separate groups** — otherwise
    summing their scores over a single-stem denominator can exceed 1.0.
    """
    for suf in _HORIZON_SUFFIXES:
        if stem.endswith(suf):
            return suf[1:]
    return ""


# ──────────────────────────────────────────────────────────────────────
# Aggregation
# ──────────────────────────────────────────────────────────────────────

#: Per-setting summary fields — (csv column, path into the per-pair score dict).
SUMMARY_FIELDS = {
    "direct": [
        ("event_similarity", ("event", "similarity")),
        ("interaction_f1", ("interaction", "tuple_f1")),
        ("interaction_precision", ("interaction", "tuple_precision")),
        ("interaction_recall", ("interaction", "tuple_recall")),
        ("interaction_matched_sim", ("interaction", "mean_matched_similarity")),
        ("interaction_coverage", ("interaction", "coverage")),
        ("scenegraph_node_f1", ("scene_graph", "node_f1")),
        ("scenegraph_node_precision", ("scene_graph", "node_precision")),
        ("scenegraph_node_recall", ("scene_graph", "node_recall")),
        ("scenegraph_triplet_f1", ("scene_graph", "triplet_f1")),
        ("scenegraph_triplet_precision", ("scene_graph", "triplet_precision")),
        ("scenegraph_triplet_recall", ("scene_graph", "triplet_recall")),
        ("scenegraph_delta_f1", ("scene_graph", "delta_f1")),
        ("scenegraph_delta_recall", ("scene_graph", "delta_recall")),
        ("scenegraph_coverage", ("scene_graph", "coverage")),
        ("overall", ("overall",)),
    ],
    "dtw": [
        ("event_similarity", ("event", "similarity")),
        ("interaction_dtw_sim", ("interaction", "dtw_similarity")),
        ("interaction_aligned_f1", ("interaction", "aligned_f1")),
        ("interaction_warp", ("interaction", "warp_amount")),
        ("scenegraph_node_dtw_sim", ("scene_graph", "node", "dtw_similarity")),
        ("scenegraph_node_aligned_f1", ("scene_graph", "node", "aligned_f1")),
        ("scenegraph_triplet_dtw_sim", ("scene_graph", "triplet", "dtw_similarity")),
        ("scenegraph_triplet_aligned_f1", ("scene_graph", "triplet", "aligned_f1")),
        ("scenegraph_delta_dtw_sim", ("scene_graph", "delta", "dtw_similarity")),
        ("scenegraph_delta_aligned_f1", ("scene_graph", "delta", "aligned_f1")),
        ("overall", ("overall",)),
    ],
}
#: Console-table columns per setting.
TABLE_COLS = {
    "direct": ["method", "model", "dataset", "horizon", "n_segments", "completion",
               "event_similarity", "interaction_f1", "scenegraph_node_f1",
               "scenegraph_triplet_f1", "overall"],
    "dtw": ["method", "model", "dataset", "horizon", "n_segments", "completion",
            "event_similarity", "interaction_dtw_sim", "scenegraph_node_dtw_sim",
            "scenegraph_triplet_dtw_sim", "overall"],
}


def _dig(d: Dict[str, Any], path: Tuple[str, ...]) -> Optional[float]:
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d if isinstance(d, (int, float)) else None


def aggregate(rows: List[Tuple[str, str, str, str, Dict[str, Any]]],
              fields: List[Tuple[str, Tuple[str, ...]]],
              universe: Optional[Dict[str, int]] = None,
              penalize: bool = False,
              expected_groups: Optional[set] = None) -> List[Dict[str, Any]]:
    """Mean of every summary metric per (method, model, dataset) group.

    Reports ``n_universe`` (GT stems for the dataset) and ``completion``
    (scored / universe), plus a per-metric ``{col}_n`` valid count (bug #5).
    With ``penalize`` the mean denominator is the full universe so missing
    predictions and None metrics count as 0 (bug #6).

    ``expected_groups`` (all (method, model, dataset) that produced *any*
    prediction) forces zero-output groups to appear too — a model whose every
    prediction errored no longer silently vanishes (bug #6b).
    """
    groups: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for method, model, dataset, horizon, scores in rows:
        groups[(method, model, dataset, horizon)].append(scores)

    keys = set(groups)
    for g in (expected_groups or ()):      # g = (method, model, dataset, horizon)
        if (universe or {}).get(g[2]):     # only where GT exists for the dataset
            keys.add(g)

    out = []
    for (method, model, dataset, horizon) in sorted(keys):
        items = groups.get((method, model, dataset, horizon), [])
        n_scored = len(items)
        n_univ = (universe or {}).get(dataset)
        row: Dict[str, Any] = {
            "method": method, "model": model, "dataset": dataset,
            "horizon": horizon,
            "n_segments": n_scored,
            "n_universe": n_univ,
            "completion": round(min(n_scored / n_univ, 1.0), 4) if n_univ else None,
        }
        for col, path in fields:
            vals = [v for v in (_dig(s, path) for s in items) if v is not None]
            # Delta is sparse (a frame may legitimately have no transition), so
            # it is averaged over segments that HAVE deltas, never universe-
            # penalized — otherwise a delta-free dataset reads as 0.
            sparse = "delta" in col
            denom = (n_univ if (penalize and n_univ and not sparse) else len(vals))
            row[col] = round(sum(vals) / denom, 4) if denom else None
            row[col + "_n"] = len(vals)
        out.append(row)
    return out


def print_table(summary: List[Dict[str, Any]], cols: List[str]) -> None:
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in summary))
              for c in cols} if summary else {c: len(c) for c in cols}
    line = "  ".join(c.ljust(widths[c]) for c in cols)
    print("\n" + line)
    print("-" * len(line))
    for r in summary:
        print("  ".join(str(r.get(c, "") if r.get(c) is not None else "—")
                        .ljust(widths[c]) for c in cols))


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────


def _split(val: Optional[str]) -> Optional[set]:
    return {v.strip() for v in val.split(",") if v.strip()} if val else None


def _load_embedding_cache(cache_dir: Path, strict: bool = False) -> TextSimilarity:
    """Load all pred/ + gt/ npz shards into one cached-backend similarity."""
    shards = sorted(cache_dir.glob("pred/*.npz")) + sorted(cache_dir.glob("gt/*.npz"))
    if not shards:
        print(f"ERROR: no .npz shards under {cache_dir}/pred or /gt. "
              f"Run build_embedding_cache.py first.")
        sys.exit(1)
    ts = TextSimilarity(backend="cached", strict_cache=strict)
    for sh in shards:
        ts.load_shard(str(sh))
    print(f"Embedding cache: {len(shards)} shard(s) → {len(ts._emb)} unique vectors"
          f"{' (strict)' if strict else ''}.")
    return ts


def discover_gt_sources(gt_root: Path) -> List[str]:
    """Top-level GroundTruth subdirs that hold dataset folders (= GT sources)."""
    out = []
    for d in sorted(gt_root.iterdir()):
        if d.is_dir() and any(c.is_dir() for c in d.iterdir()):
            out.append(d.name)
    return out


def score_combo(preds, gt_source_root: Path, setting: str, out_dir: Path,
                ts: TextSimilarity, threshold: float, tasks, skip_existing: bool,
                gate: float = 0.0):
    """Score every prediction for one (eval_setting, gt_source) combo.

    Returns ``(rows, missing_gt, errors, universe)`` where ``universe`` maps
    dataset → number of distinct GT stems (the fixed denominator for
    completion / --penalize-missing, bug #6).
    """
    gt_index = discover_groundtruth(gt_source_root, None)
    universe: Dict[str, int] = defaultdict(int)
    for (ds, _stem) in gt_index:
        universe[ds] += 1
    rows, missing_gt, errors = [], [], []
    for k, (method, model, dataset, stem, path) in enumerate(preds, 1):
        gt_path = lookup_gt(gt_index, dataset, stem)
        rel = f"{method}/{model}/{dataset}/{stem}.json"
        if gt_path is None:
            missing_gt.append(rel)
            continue
        horizon = horizon_of(stem)
        score_file = out_dir / method / model / dataset / f"{stem}.json"
        if skip_existing and score_file.exists():
            with open(score_file, encoding="utf-8") as f:
                rows.append((method, model, dataset, horizon, json.load(f)))
            continue
        try:
            with open(path, encoding="utf-8") as f:
                pred_dict = json.load(f)
            with open(gt_path, encoding="utf-8") as f:
                gt_dict = json.load(f)
            scores = score_pair(pred_dict, gt_dict, ts, threshold=threshold,
                                tasks=tasks, eval_setting=setting, gate=gate)
        except Exception as exc:
            errors.append((rel, str(exc)))
            continue
        score_file.parent.mkdir(parents=True, exist_ok=True)
        with open(score_file, "w", encoding="utf-8") as f:
            json.dump(scores, f, indent=2, ensure_ascii=False)
        rows.append((method, model, dataset, horizon, scores))
        if k % 500 == 0 or k == len(preds):
            print(f"    [{k}/{len(preds)}] {rel}")
    return rows, missing_gt, errors, dict(universe)


def main():
    parser = argparse.ArgumentParser(
        description="Score textual-anticipation predictions against ground "
                    "truth over {direct,dtw} × {qwen3vl,gemini31pro}.")
    parser.add_argument("--config", default=None,
                        help="Anticipation config YAML — derives roots from output_dir.")
    parser.add_argument("--pred-root", default=None,
                        help=f"Predictions root (default: <output_dir>/{BASE_SUBDIR}/Predictions)")
    parser.add_argument("--gt-root", default=None,
                        help=f"GroundTruth root (default: <output_dir>/{BASE_SUBDIR}/GroundTruth)")
    parser.add_argument("--out-root", default=None,
                        help=f"Scores root (default: <output_dir>/{BASE_SUBDIR}/Scores). "
                             f"Per-combo output goes to <root>/{{setting}}/{{gt_source}}/.")
    parser.add_argument("--gt-source", default=None,
                        help="Comma-separated GT sources to score against "
                             "(default: all subdirs of GroundTruth, e.g. qwen3vl,gemini31pro).")
    parser.add_argument("--eval-setting", default="both",
                        help="direct | dtw | both (default: both).")
    parser.add_argument("--embedding-cache", default=None,
                        help="Embedding-shard dir (…/_embeddings) → cached backend, "
                             "no model load. Recommended; build with build_embedding_cache.py.")
    parser.add_argument("--methods", default=None,
                        help="Comma-separated method_type filter (zero_shot,agent).")
    parser.add_argument("--models", default=None, help="Comma-separated model filter.")
    parser.add_argument("--datasets", default=None, help="Comma-separated dataset filter.")
    parser.add_argument("--tasks", default=",".join(TASKS),
                        help=f"Comma-separated task subset (default: {','.join(TASKS)}).")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="TP similarity threshold (default: 0.5).")
    parser.add_argument("--gate", type=float, default=0.5,
                        help="Per-field gate: every GT-specified interaction slot "
                             "and triplet subject/predicate/object must reach this "
                             "similarity or the match is void. Default 0.5 (safe); "
                             "pass 0 to disable.")
    parser.add_argument("--penalize-missing", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Score against the full GT universe per "
                             "(method,model,dataset): missing predictions count as 0 "
                             "(default on; --no-penalize-missing to divide by |produced|).")
    parser.add_argument("--strict-cache", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Make embedding-cache misses fatal (no silent lexical "
                             "fallback). Default on for trustworthy scoring; "
                             "--no-strict-cache to allow the fallback.")
    parser.add_argument("--backend", default="auto",
                        choices=["auto", "sbert", "lexical"],
                        help="Similarity backend when --embedding-cache is not used.")
    parser.add_argument("--st-model",
                        default="sentence-transformers/all-MiniLM-L6-v2",
                        help="sentence-transformers model for the sbert backend.")
    parser.add_argument("--device", default=None, help="Embedding device (e.g. cuda:0).")
    parser.add_argument("--clean", action="store_true",
                        help="Remove the entire Scores root before scoring.")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip predictions whose score file already exists.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Score at most N predictions (debugging).")
    args = parser.parse_args()

    # ---- Resolve roots ----
    base = None
    if args.config or not (args.pred_root and args.gt_root):
        from configs import load_base_config, set_config_path
        if args.config:
            set_config_path(args.config)
        cfg = load_base_config()
        ant = cfg.get("scripts", {}).get("anticipation", {})
        output_dir = (ant.get("paths", {}) or {}).get("output_dir") or cfg.get("output_dir")
        if output_dir:
            base = Path(output_dir) / BASE_SUBDIR
    pred_root = Path(args.pred_root) if args.pred_root else (base / "Predictions" if base else None)
    gt_root = Path(args.gt_root) if args.gt_root else (base / "GroundTruth" if base else None)
    if not pred_root or not gt_root:
        print("ERROR: pass --pred-root/--gt-root or a --config whose output_dir is set.")
        sys.exit(1)
    out_root = Path(args.out_root) if args.out_root else (
        base / "Scores" if base else pred_root.parent / "Scores")

    for name, root in (("Predictions", pred_root), ("GroundTruth", gt_root)):
        if not root.is_dir():
            print(f"ERROR: {name} root does not exist: {root}")
            sys.exit(1)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = set(tasks) - set(TASKS)
    if unknown:
        print(f"ERROR: unknown tasks {sorted(unknown)}. Available: {list(TASKS)}")
        sys.exit(1)

    # ---- Settings & GT sources ----
    settings = list(EVAL_SETTINGS) if args.eval_setting == "both" else \
        [s.strip() for s in args.eval_setting.split(",") if s.strip()]
    bad = set(settings) - set(EVAL_SETTINGS)
    if bad:
        print(f"ERROR: unknown eval-setting {sorted(bad)}. Available: {list(EVAL_SETTINGS)} or 'both'.")
        sys.exit(1)

    available_sources = discover_gt_sources(gt_root)
    if not available_sources:
        print(f"ERROR: no GT source subdirs under {gt_root} "
              f"(expected e.g. qwen3vl/, gemini31pro/).")
        sys.exit(1)
    sources = ([s.strip() for s in args.gt_source.split(",") if s.strip()]
               if args.gt_source else available_sources)
    missing_src = set(sources) - set(available_sources)
    if missing_src:
        print(f"ERROR: GT source(s) {sorted(missing_src)} not found. "
              f"Available: {available_sources}")
        sys.exit(1)

    # ---- Discover predictions ----
    preds = discover_predictions(pred_root)
    f_methods, f_models, f_datasets = (_split(args.methods), _split(args.models),
                                       _split(args.datasets))
    preds = [x for x in preds
             if (not f_methods or x[0] in f_methods)
             and (not f_models or x[1] in f_models)
             and (not f_datasets or x[2] in f_datasets)]
    if args.limit:
        preds = preds[: args.limit]

    print(f"\n{'=' * 64}")
    print("  Textual Anticipation Evaluation")
    print(f"{'=' * 64}")
    print(f"  Predictions : {pred_root}  ({len(preds)} files after filters)")
    print(f"  GroundTruth : {gt_root}")
    print(f"  Scores root : {out_root}")
    print(f"  Settings    : {settings}")
    print(f"  GT sources  : {sources}")
    print(f"  Tasks       : {tasks}   Threshold: {args.threshold}")
    print(f"{'=' * 64}\n")

    if not preds:
        print("Nothing to score.")
        return

    # ---- Similarity backend ----
    if args.embedding_cache:
        ts = _load_embedding_cache(Path(args.embedding_cache), strict=args.strict_cache)
    else:
        ts = TextSimilarity(backend=args.backend, st_model=args.st_model,
                            device=args.device, strict_cache=args.strict_cache)
        if ts.backend != "sbert":
            print("WARNING: lexical fallback backend — install sentence-transformers "
                  "or pass --embedding-cache for embedding-based scoring.\n")

    from anticipation.evaluation.textual_scoring import SCORER_VERSION
    print(f"  Scorer      : v{SCORER_VERSION}   gate={args.gate}   "
          f"penalize_missing={args.penalize_missing}   strict_cache={args.strict_cache}")

    # ---- Clean old scores ----
    if args.clean and out_root.exists():
        print(f"--clean: removing {out_root}")
        shutil.rmtree(out_root)

    # Expected groups = every (method, model, dataset, horizon) that produced a
    # prediction, so zero-output groups still appear (bug #6b) and horizons
    # aggregate separately (bug #6c).
    expected_groups = {(m, mo, ds, horizon_of(stem))
                       for (m, mo, ds, stem, _p) in preds}

    # ---- Score every (setting, source) combo (shared embeddings) ----
    for setting in settings:
        for source in sources:
            out_dir = out_root / setting / source
            print(f"\n──── setting={setting}  gt_source={source}  →  {out_dir} ────")
            rows, missing_gt, errors, universe = score_combo(
                preds, gt_root / source, setting, out_dir, ts,
                args.threshold, tasks, args.skip_existing, gate=args.gate)

            fields = SUMMARY_FIELDS[setting]
            summary = aggregate(rows, fields, universe=universe,
                                penalize=args.penalize_missing,
                                expected_groups=expected_groups)
            out_dir.mkdir(parents=True, exist_ok=True)
            with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            if summary:
                cols = list(summary[0].keys())
                with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=cols)
                    w.writeheader()
                    w.writerows(summary)

            print_table(summary, TABLE_COLS[setting])
            print(f"\n  Scored     : {len(rows)}/{len(preds)}   GT universe: {universe}")
            if missing_gt:
                print(f"  Missing GT : {len(missing_gt)}"
                      + (f"  (e.g. {missing_gt[0]})" if missing_gt else ""))
            if errors:
                print(f"  Errors     : {len(errors)}")
                for rel, err in errors[:5]:
                    print(f"    ✗ {rel}: {err}")
            print(f"  Summary    : {out_dir / 'summary.json'} / summary.csv")

    # ---- Provenance + cache-miss report ----
    if ts.backend == "cached" and ts.cache_misses:
        print(f"\n⚠ Embedding-cache MISSES: {ts.cache_misses} comparisons fell "
              f"back to lexical ({len(ts.missed_texts)} distinct strings). "
              f"Rebuild the cache to cover them (or use --strict-cache to fail).")
    # Record the embedding model actually used: from the cache's own manifest
    # when scoring from a cache (args.st_model is the MiniLM default there and
    # would misreport the real model), plus a cache fingerprint (bug #6).
    embedding_model, cache_hash = args.st_model, None
    if args.embedding_cache:
        cdir = Path(args.embedding_cache)
        cman = cdir / "manifest.json"
        if cman.is_file():
            try:
                embedding_model = json.loads(cman.read_text(encoding="utf-8")).get(
                    "st_model", embedding_model)
            except Exception:
                pass
        import hashlib
        h = hashlib.sha256()
        for sh in sorted(cdir.glob("*/*.npz")):
            st = sh.stat()
            h.update(f"{sh.name}:{st.st_size}".encode())
        cache_hash = h.hexdigest()[:16]

    manifest = {
        "scorer_version": SCORER_VERSION,
        "threshold": args.threshold, "gate": args.gate,
        "penalize_missing": args.penalize_missing,
        "strict_cache": args.strict_cache,
        "settings": settings, "gt_sources": sources, "tasks": tasks,
        "backend": ts.backend,
        "embedding_model": embedding_model,       # true model (from cache manifest)
        "embedding_cache": str(args.embedding_cache) if args.embedding_cache else None,
        "embedding_cache_hash": cache_hash,
        "cache_misses": getattr(ts, "cache_misses", 0),
        "n_predictions": len(preds),
    }
    out_root.mkdir(parents=True, exist_ok=True)
    with open(out_root / "run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"\nRun manifest → {out_root / 'run_manifest.json'}")


if __name__ == "__main__":
    main()
