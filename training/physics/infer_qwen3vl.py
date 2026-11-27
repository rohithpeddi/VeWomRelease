"""Generate answers for Physion test rows with Qwen3-VL-8B (base or fine-tuned) and score them.

    torchrun --nnodes 2 --nproc_per_node 8 ... -m training.physics.infer_qwen3vl \
        --rows $OUT/eval/test.jsonl --video-root $VIDEOS --out $OUT/evals/base \
        [--checkpoint $OUT/runs/sft_qwen3vl8b/ckpt-latest]

Without ``--checkpoint`` this is the ZERO-SHOT base model with the same prompt, the same frames
and the same parser as every fine-tuned checkpoint — the E1 comparator of
setup/MLLM_FT_PHYSICS.md §4.4.  With it, the LoRA + patch-merger weights of that checkpoint are
loaded on top of the same base.

:func:`generate_rows` is also what the trainer calls for its in-loop test evaluation, so the
training curve and the standalone number are one computation.  Greedy decoding throughout.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.physics.contracts import load_contract  # noqa: E402
from training.physics.prompts import prompt_version  # noqa: E402
from training.physics.rows import Row, read_rows  # noqa: E402
from training.physics.sft import render  # noqa: E402
from training.physics.sft_qwen3vl import (_metadata, clip_window, decode_video,  # noqa: E402
                                          render_chat, resolve_video)

logger = logging.getLogger("physics.infer")

# Output budgets per task: long enough for a valid answer, short enough that a runaway
# generation does not stall an evaluation.
# 384 truncated 155 of 1,183 zero-shot answers (a full four-part explanation is long), and a
# truncated answer is invalid JSON -- a budget artefact that penalises the verbose base model
# and not the fine-tuned one.  1024 leaves room for the full explanation.
MAX_NEW_TOKENS = {"verdict": 64, "caption": 320, "salient_one": 1024, "region_one": 1024,
                  "contrast": 1024, "verify_window": 1024, "pairwise": 128, "anomaly_list": 1024,
                  "context_probe": 512, "full_audit": 1536}


def generate_rows(model, processor, rows: Sequence[Row], *, video_root: Path,
                  video_cfg: Dict[str, Any], contract: Dict[str, Any],
                  device, log_every: int = 25) -> List[Dict[str, Any]]:
    """Answer each row.  A clip that cannot be decoded yields an empty answer (scored as
    invalid), never an exception: one bad file must not stop an evaluation of 16 GPUs."""
    import torch                                            # noqa: PLC0415
    out: List[Dict[str, Any]] = []
    t0 = time.time()
    for i, row in enumerate(rows):
        rec: Dict[str, Any] = {"row_id": row.row_id, "schema_id": row.schema_id,
                               "cell": row.cell, "output": ""}
        try:
            ex = render(row, "", contract)
            videos, fpss = [], []
            for k, rel in enumerate(ex.video_paths):
                s, e = clip_window(row, k)
                frames, fps = decode_video(resolve_video(rel, video_root), start_s=s, end_s=e,
                                           fps_cap=int(video_cfg.get("fps_cap", 8)),
                                           frame_budget=int(video_cfg.get("frame_budget", 64)),
                                           max_pixels=int(video_cfg.get("max_pixels", 114688)))
                videos.append(frames)
                fpss.append(fps)
            content: List[Dict[str, Any]] = [{"type": "video"} for _ in videos]
            content.append({"type": "text", "text": ex.user})
            messages = [{"role": "system", "content": [{"type": "text", "text": ex.system}]},
                        {"role": "user", "content": content}]
            text = render_chat(processor, messages, add_generation_prompt=True)
            kwargs = dict(text=[text], videos=videos, return_tensors="pt")
            try:
                enc = processor(**kwargs, video_metadata=_metadata(videos, fpss),
                                do_sample_frames=False)
            except TypeError:
                enc = processor(**kwargs)
            enc = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in enc.items()}
            with torch.no_grad():
                # synced_gpus=False: generate() turns it ON for an FSDP-managed model and then
                # all-reduces a 'finished' flag every decoding step.  Ranks answer different numbers
                # of rows (356 test rows over 8 ranks = 45 or 44), so a rank that finished its
                # shard met those all-reduces with its own barrier -> NCCL timeout at the first
                # in-loop eval of SFT-full (2026-09-27 and 2026-09-29).  The shards are gathered
                # explicitly before generation (sft_qwen3vl.run_eval), so no collective is needed.
                gen = model.generate(**enc, do_sample=False, use_cache=True, synced_gpus=False,
                                     max_new_tokens=MAX_NEW_TOKENS.get(row.schema_id, 384))
            new = gen[0, enc["input_ids"].shape[1]:]
            rec["output"] = processor.decode(new, skip_special_tokens=True)
            rec["n_tokens"] = int(new.shape[0])
            rec["truncated"] = rec["n_tokens"] >= MAX_NEW_TOKENS.get(row.schema_id, 384)
        except Exception as exc:                            # scored as invalid
            rec["error"] = str(exc)[:300]
        out.append(rec)
        if log_every and (i + 1) % log_every == 0:
            logger.info("generated %d/%d (%.1fs/row)", i + 1, len(rows),
                        (time.time() - t0) / (i + 1))
    return out


def load_model(cfg: Dict[str, Any], model_path: str, device, checkpoint: Optional[Path]):
    """Base model, or base + the checkpoint's LoRA and patch merger."""
    import torch                                            # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

    recipe = cfg.get("recipe") or {}
    processor = AutoProcessor.from_pretrained(model_path)
    if checkpoint is None:
        from training.physics.sft_qwen3vl import load_pretrained  # noqa: PLC0415
        model = load_pretrained(model_path, device,
                                attn=recipe.get("attn_implementation", "sdpa"),
                                waves=int(recipe.get("load_waves", 4)))
    else:
        from training.physics.sft_qwen3vl import build_model, load_trainable_state  # noqa
        cfg = dict(cfg)
        cfg["recipe"] = dict(recipe, gradient_checkpointing=False)
        model, processor, _ = build_model(cfg, model_path, device)
        n = load_trainable_state(model, torch.load(Path(checkpoint) / "trainable.pt",
                                                   map_location="cpu"))
        logger.info("loaded %d trainable tensors from %s", n, checkpoint)
    model.eval()
    return model, processor


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/training/physics_sft_qwen3vl8b.yaml")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--video-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--model-path", default=None)
    args = ap.parse_args(argv)

    import torch                                            # noqa: PLC0415
    import torch.distributed as dist                        # noqa: PLC0415

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    # Bind the GPU BEFORE the process group and name it: without device_id, torch guesses the
    # device from the global rank and warns that this "can cause a hang" -- the likely cause of
    # the first multi-node launch sitting at 0 % GPU after "NCCL version".
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    device = torch.device("cuda", local)
    logging.basicConfig(level=logging.INFO if rank == 0 else logging.WARNING,
                        format="%(asctime)s r" + str(rank) + " %(levelname)s %(message)s")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    contract = load_contract()
    rows = read_rows(Path(args.rows))
    mine = rows[rank::world]
    model_path = args.model_path or (cfg.get("base_model") or {}).get("path")
    model, processor = load_model(cfg, model_path, device,
                                  Path(args.checkpoint) if args.checkpoint else None)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    recs = generate_rows(model, processor, mine, video_root=Path(args.video_root),
                         video_cfg=cfg.get("video") or {}, contract=contract, device=device)
    with open(out_dir / ("predictions.r%02d.jsonl" % rank), "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if world > 1:
        dist.barrier()
    if rank == 0:
        from scripts.physion.eval_tasks import score        # noqa: PLC0415
        preds: Dict[str, str] = {}
        merged = []
        for p in sorted(out_dir.glob("predictions.r*.jsonl")):
            for line in open(p, encoding="utf-8"):
                rec = json.loads(line)
                preds[rec["row_id"]] = rec.get("output", "")
                merged.append(rec)
        with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
            for rec in merged:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        res = score(rows, preds, contract)
        res["meta"] = {"checkpoint": args.checkpoint or "BASE (zero-shot)", "rows": len(rows),
                       "answered": len(preds), "prompt": prompt_version(),
                       "errors": sum(1 for r in merged if r.get("error")),
                       "truncated": sum(1 for r in merged if r.get("truncated")),
                       "seconds": round(time.time() - t0, 1)}
        with open(out_dir / "scores.json", "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        logger.info("HEADLINE %s", json.dumps(res["headline"]))
        print("EVAL_DONE " + json.dumps(res["headline"]), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
