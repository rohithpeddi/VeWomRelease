#!/usr/bin/env python3
"""
Set up the unified TextualAnticipations directory (GT + predictions in one place).

The anticipation drivers write predictions to
``<output_dir>/anticipation/{zero_shot,agent}/<model>/<dataset>/<video_id>.json``,
and the Box GT sync (``sync_textual_groundtruth_from_box.py``) downloads ground
truth to ``<output_dir>/TextualAnticipations/GroundTruth``.  This script gathers
both under one folder so the scorer has a single root::

    <output_dir>/TextualAnticipations/
        Predictions/{method_type}/{model}/{dataset}/{video_id}.json
        GroundTruth/{gt_model}/{dataset}/{video_id}.json
        Scores/         (written later by evaluate_textual_anticipation.py)

Predictions are exposed by **symlinking** each method dir (``zero_shot``,
``agent``) from the existing ``anticipation/`` tree into ``Predictions/`` — no
data is copied (the trees are large), and new segments written by still-running
jobs appear automatically.  Use ``--copy`` for a real physical copy (snapshot)
instead, or ``--api`` to also include the ``api_anticipation`` trees.

This is idempotent: re-running refreshes links.  Nothing is downloaded or
scored here — it only arranges folders.

Usage::

    python scripts/setup_textual_anticipation_dir.py \
        --config configs/anticipation/config_pragya.yaml
    # snapshot copy instead of symlinks:
    python scripts/setup_textual_anticipation_dir.py \
        --config configs/anticipation/config_pragya.yaml --copy
"""

import argparse
import shutil
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from configs import load_base_config, set_config_path

BASE_SUBDIR = "TextualAnticipations"


def _resolve_output_dir(cfg: dict) -> str:
    ant = cfg.get("scripts", {}).get("anticipation", {})
    out = (ant.get("paths", {}) or {}).get("output_dir") or cfg.get("output_dir")
    if not out:
        print("ERROR: output_dir not found in config.")
        sys.exit(1)
    return str(out)


def _link_or_copy(src: Path, dst: Path, copy: bool, force: bool) -> str:
    """Expose *src* method dir at *dst*.  Returns a short status string."""
    if dst.is_symlink() or dst.exists():
        if not force and dst.is_symlink() and dst.resolve() == src.resolve():
            return "ok (already linked)"
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        elif dst.is_dir():
            if not force:
                return "skip (real dir exists — use --force to replace)"
            shutil.rmtree(dst)
    if copy:
        shutil.copytree(src, dst)
        return "copied"
    dst.symlink_to(src, target_is_directory=True)
    return f"linked → {src}"


def main():
    p = argparse.ArgumentParser(
        description="Arrange GT + predictions under one TextualAnticipations dir.")
    p.add_argument("--config", default=None,
                   help="Anticipation system config YAML (for output_dir).")
    p.add_argument("--output-dir", default=None,
                   help="Override output_dir (else resolved from --config).")
    p.add_argument("--pred-src", default=None,
                   help="Predictions source root (default: <output_dir>/anticipation).")
    p.add_argument("--methods",
                   default=("zero_shot,cascaded,agent,re_agent,"
                            "ReZeroShot,ReCascaded,ReAgent"),
                   help="Comma-separated method dirs to expose (default: "
                        "zero_shot,cascaded,agent,re_agent,ReZeroShot,"
                        "ReCascaded,ReAgent — the Re* trees are the "
                        "post-validation-overhaul reruns). Missing dirs are "
                        "skipped with a note.")
    p.add_argument("--api", action="store_true",
                   help="Also expose the api_anticipation/{zero_shot,agent} "
                        "trees (linked as api_zero_shot / api_agent).")
    p.add_argument("--copy", action="store_true",
                   help="Physically copy instead of symlinking.")
    p.add_argument("--force", action="store_true",
                   help="Replace existing real dirs / mismatched links.")
    args = p.parse_args()

    if args.output_dir:
        output_dir = args.output_dir
    else:
        if args.config:
            set_config_path(args.config)
        output_dir = _resolve_output_dir(load_base_config())

    output_dir = Path(output_dir)
    base = output_dir / BASE_SUBDIR
    pred_root = base / "Predictions"
    gt_root = base / "GroundTruth"
    scores_root = base / "Scores"
    pred_src = Path(args.pred_src) if args.pred_src else output_dir / "anticipation"

    for d in (pred_root, gt_root, scores_root):
        d.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 60}")
    print("  TextualAnticipations directory setup")
    print(f"{'=' * 60}")
    print(f"  Output dir      : {output_dir}")
    print(f"  Unified base    : {base}")
    print(f"  Predictions src : {pred_src}")
    print(f"  Mode            : {'copy' if args.copy else 'symlink'}")
    print(f"{'=' * 60}\n")

    # (source method dir, destination name under Predictions/)
    jobs = [(pred_src / m.strip(), m.strip())
            for m in args.methods.split(",") if m.strip()]
    if args.api:
        api_src = output_dir / "api_anticipation"
        jobs += [(api_src / "zero_shot", "api_zero_shot"),
                 (api_src / "agent", "api_agent")]

    linked = 0
    for src, name in jobs:
        dst = pred_root / name
        if not src.is_dir():
            print(f"  [skip] {name:14} — source not found: {src}")
            continue
        status = _link_or_copy(src, dst, args.copy, args.force)
        n = len(list(src.glob("*/*/*.json")))
        print(f"  [{name:14}] {status}   ({n} json under {name}/)")
        linked += 1

    n_gt = len(list(gt_root.glob("**/*.json")))
    print(f"\n  Predictions exposed : {linked} method dir(s)")
    print(f"  GroundTruth present : {n_gt} json "
          f"({'run the Box GT sync first' if n_gt == 0 else 'ok'})")
    print(f"\nNext:")
    print(f"  1. python scripts/sync_textual_groundtruth_from_box.py --config <cfg>")
    print(f"  2. python scripts/download_embedding_model.py --model-dir <WEIGHTS>")
    print(f"  3. python scripts/evaluate_textual_anticipation.py --config <cfg> "
          f"--backend sbert --st-model <WEIGHTS>/<key>")


if __name__ == "__main__":
    main()
