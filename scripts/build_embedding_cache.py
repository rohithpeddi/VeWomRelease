#!/usr/bin/env python3
"""
Build the sentence-embedding cache for textual-anticipation scoring.

Embeds every unique string the scorer will ever compare — once — on the GPU,
then writes **per-slice shards** so the (CPU-only) scoring step can run many
times (direct/dtw × qwen3vl/gemini31pro) without touching the model:

    <base>/TextualAnticipations/_embeddings/
        pred/{setting}__{model}.npz     # one per prediction slice (zero_shot/agent × model)
        gt/{gt_source}.npz              # one per ground-truth source

Each ``.npz`` holds ``texts`` (normalized strings) + ``vecs`` (float16).
Strings shared across slices (e.g. "glass") are embedded a single time and
sliced into every shard that uses them — so per-slice files cost no extra GPU.

Run on a **GPU compute node** (the model loads from WEIGHTS; no network):

    export HF_HUB_OFFLINE=1
    python scripts/build_embedding_cache.py --config configs/anticipation/config_pragya.yaml \
        --st-model /home/.../WEIGHTS/qwen3-embedding-4b --device cuda:0

Reads roots from the config's output_dir (``<output_dir>/TextualAnticipations``)
unless ``--pred-root`` / ``--gt-root`` / ``--out`` are given.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

from anticipation.common.schema import GlobalPrediction        # noqa: E402
from anticipation.evaluation.textual_scoring import (           # noqa: E402
    TextSimilarity, _gather_texts, _norm, save_embedding_shard,
)

BASE_SUBDIR = "TextualAnticipations"


def _slice_texts(files: List[Path]) -> Set[str]:
    """Union of normalized strings the scorer embeds across *files*."""
    out: Set[str] = set()
    for fp in files:
        try:
            with open(fp, encoding="utf-8") as f:
                gp = GlobalPrediction.from_dict(json.load(f))
        except Exception:
            continue
        out.update(_norm(t) for t in _gather_texts(gp))
    out.discard("")
    return out


def _pred_slices(pred_root: Path) -> Dict[str, List[Path]]:
    """{ '{setting}__{model}': [json files] } over Predictions/*/*/*/*.json."""
    slices: Dict[str, List[Path]] = defaultdict(list)
    for p in pred_root.glob("*/*/*/*.json"):
        setting, model = p.relative_to(pred_root).parts[:2]
        slices[f"{setting}__{model}"].append(p)
    return slices


def _gt_slices(gt_root: Path) -> Dict[str, List[Path]]:
    """{ gt_source: [json files] } over GroundTruth/{source}/{dataset}/*.json."""
    slices: Dict[str, List[Path]] = defaultdict(list)
    for p in gt_root.glob("*/*/*.json"):
        source = p.relative_to(gt_root).parts[0]
        slices[source].append(p)
    # Fallback: flat GroundTruth/{dataset}/*.json → single 'default' source.
    if not slices:
        for p in gt_root.glob("*/*.json"):
            slices["default"].append(p)
    return slices


def main():
    ap = argparse.ArgumentParser(description="Build per-slice embedding shards.")
    ap.add_argument("--config", default=None,
                    help="Anticipation config YAML (to derive output_dir).")
    ap.add_argument("--pred-root", default=None)
    ap.add_argument("--gt-root", default=None)
    ap.add_argument("--out", default=None,
                    help="Shard output dir (default: <base>/_embeddings).")
    ap.add_argument("--st-model",
                    default="sentence-transformers/all-MiniLM-L6-v2",
                    help="sentence-transformers model (local WEIGHTS path).")
    ap.add_argument("--device", default=None, help="e.g. cuda:0")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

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
    pred_root = Path(args.pred_root) if args.pred_root else (base / "Predictions")
    gt_root = Path(args.gt_root) if args.gt_root else (base / "GroundTruth")
    out_dir = Path(args.out) if args.out else (
        (base / "_embeddings") if base else pred_root.parent / "_embeddings")

    for name, root in (("Predictions", pred_root), ("GroundTruth", gt_root)):
        if not root.is_dir():
            print(f"ERROR: {name} root not found: {root}")
            sys.exit(1)

    pred_slices = _pred_slices(pred_root)
    gt_slices = _gt_slices(gt_root)

    print(f"\n{'=' * 60}")
    print("  Textual Anticipation — embedding cache build")
    print(f"{'=' * 60}")
    print(f"  Predictions : {pred_root}  ({len(pred_slices)} slices)")
    print(f"  GroundTruth : {gt_root}  ({len(gt_slices)} source(s): {sorted(gt_slices)})")
    print(f"  Shards out  : {out_dir}")
    print(f"  Model       : {args.st_model}  device={args.device}")
    print(f"{'=' * 60}\n")

    # 1) Collect the string set of each slice (cheap I/O).
    print("Scanning slices for unique strings…")
    slice_texts: Dict[str, Set[str]] = {}
    for name, files in sorted(pred_slices.items()):
        slice_texts[f"pred/{name}"] = _slice_texts(files)
    for source, files in sorted(gt_slices.items()):
        slice_texts[f"gt/{source}"] = _slice_texts(files)
    for k, s in slice_texts.items():
        print(f"  {k:40} {len(s):>7} unique")

    # 2) Global union → embed ONCE.
    all_texts = sorted(set().union(*slice_texts.values())) if slice_texts else []
    print(f"\nGlobal unique strings to embed: {len(all_texts)}")
    if not all_texts:
        print("Nothing to embed.")
        return

    ts = TextSimilarity(backend="sbert", st_model=args.st_model, device=args.device)
    # precompute() batches + normalizes + dedups into ts._emb.
    print("Embedding (one pass)…")
    ts.precompute(all_texts)

    # 3) Write per-slice shards by slicing the global table.
    print("\nWriting shards…")
    for key, texts in sorted(slice_texts.items()):
        shard = out_dir / f"{key}.npz"
        sub = {t: ts._emb[t] for t in texts if t in ts._emb}
        save_embedding_shard(str(shard), sub)
        print(f"  {shard.relative_to(out_dir)}  ({len(sub)} vecs)")

    # Manifest for bookkeeping.
    manifest = {
        "st_model": args.st_model,
        "n_unique_global": len(all_texts),
        "shards": {k: len(v) for k, v in sorted(slice_texts.items())},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2),
                                           encoding="utf-8")
    print(f"\nDone. Shards + manifest.json in {out_dir}")


if __name__ == "__main__":
    main()
