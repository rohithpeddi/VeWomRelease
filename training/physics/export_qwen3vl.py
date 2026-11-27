"""Merge a LoRA SFT checkpoint of Qwen3-VL-8B into a plain HF model directory.

    python -m training.physics.export_qwen3vl --checkpoint RUN/ckpt-latest \
        --model-path ~/WEIGHTS/qwen3vl_8b --out RUN/merged_model

RL runs on top of a MERGED SFT model (setup/MLLM_FT_PHYSICS.md §3, §5.7: the SFT patch merger is
baked into the weights before RL, and RL trains a fresh decoder LoRA).  The merged directory is
also what the evaluator loads, so "SFT-LoRA" and "SFT-full" are evaluated through the same code
path.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="a ckpt dir holding trainable.pt")
    ap.add_argument("--model-path", required=True, help="the base model the LoRA was trained on")
    ap.add_argument("--config", required=True, help="the SFT config (LoRA shape, merger policy)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import torch                                            # noqa: PLC0415
    from training.physics.sft_qwen3vl import build_model, load_trainable_state  # noqa: PLC0415

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg["recipe"] = dict(cfg.get("recipe") or {}, gradient_checkpointing=False)
    device = torch.device("cuda", 0)
    model, processor, counts = build_model(cfg, args.model_path, device)
    state = torch.load(Path(args.checkpoint) / "trainable.pt", map_location="cpu")
    n = load_trainable_state(model, state)
    if n != len(state):
        raise RuntimeError("loaded %d of %d tensors: the checkpoint does not match the model"
                           % (n, len(state)))
    merged = model.merge_and_unload()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out), safe_serialization=True)
    processor.save_pretrained(str(out))
    with open(out / "export.json", "w", encoding="utf-8") as f:
        json.dump({"checkpoint": str(args.checkpoint), "base": args.model_path,
                   "tensors_loaded": n, "counts": counts}, f, indent=2)
    print("EXPORTED %s (%d tensors merged)" % (out, n), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
