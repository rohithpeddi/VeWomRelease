"""GRPO over a merged SFT model of Qwen3-VL-8B (setup/MLLM_FT_PHYSICS.md §5).

    torchrun --standalone --nproc_per_node 8 -m training.physics.grpo_qwen3vl \
        --config configs/training/physics_grpo_qwen3vl8b.yaml --model-path RUN_SFT/merged_model \
        --rows $DATA/mixture_v4/train.jsonl --video-root $VIDEOS --out RUN_RL \
        --eval-rows $DATA/eval/test_mini.jsonl

What it implements, and where it deliberately differs from the design:

* **policy** = the merged SFT model + a FRESH decoder LoRA (§5.7); the ViT and the (SFT-trained)
  patch merger stay frozen (§3).
* **reward** = :func:`training.physics.rewards.score` — the audited §5.2 reward, unchanged:
  invalid = -2, bounded terms, schema-gated.  Captioning has no verifiable reward term and is
  not in the RL pool (it would contribute a constant).
* **groups** = G samples of ONE video's prompt (§5.1); advantage = (r - mean) / (std + eps)
  within the group; groups with zero reward spread are skipped (dynamic sampling).
* **KL** to the SFT model with the k3 estimator per token.  The reference is the same weights with
  the adapter DISABLED, so no second 17 GB copy is needed.
* **one gradient step per batch** (fully on-policy): the PPO ratio is 1, so clipping is inert and
  the objective is the plain group-relative policy gradient.  The design's 600 steps with ratio
  clipping and a vLLM rollout engine (§5.7) are not implemented; this is the HF-generate version.
* **lr** 1e-5 instead of §5.7's 1e-6: the design's value is for its 600-step schedule; at ~100
  steps a LoRA at 1e-6 barely moves.  Logged, and a config value.

Gradients are averaged across ranks MANUALLY (one all-reduce of the LoRA grads per step), not
through DDP: a rank that skips a zero-spread group does fewer backward passes, and DDP would hang
on the mismatch.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.physics import rewards as R  # noqa: E402
from training.physics.contracts import contract_version, load_contract  # noqa: E402
from training.physics.prompts import prompt_version  # noqa: E402
from training.physics.rows import Row, read_rows  # noqa: E402
from training.physics.sft import render  # noqa: E402
from training.physics.sft_qwen3vl import (_metadata, clip_window, decode_video,  # noqa: E402
                                          load_trainable_state, lora_targets, part_of,
                                          render_chat, resolve_video, trainable_state,
                                          vision_parts)

logger = logging.getLogger("physics.grpo")


# =================================================================================================
# Inputs
# =================================================================================================

def encode_prompt(processor, row: Row, contract: Dict[str, Any], video_root: Path,
                  video_cfg: Dict[str, Any]):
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
        return processor(**kwargs, video_metadata=_metadata(videos, fpss), do_sample_frames=False)
    except TypeError:
        return processor(**kwargs)


def extend_inputs(enc: Dict[str, Any], completion) -> Dict[str, Any]:
    """Prompt inputs + one completion appended, for the scoring forward pass."""
    import torch                                            # noqa: PLC0415
    out = dict(enc)
    ids = torch.cat([enc["input_ids"], completion.unsqueeze(0)], dim=1)
    out["input_ids"] = ids
    out["attention_mask"] = torch.ones_like(ids)
    for key in ("mm_token_type_ids", "token_type_ids"):
        if key in enc and hasattr(enc[key], "shape") and enc[key].dim() == 2:
            pad = torch.zeros((1, completion.shape[0]), dtype=enc[key].dtype,
                              device=enc[key].device)
            out[key] = torch.cat([enc[key], pad], dim=1)
    return out


def completion_logprobs(model, enc: Dict[str, Any], completion) -> Any:
    """Per-token log-probs of ``completion`` given the prompt (grad flows if enabled)."""
    import torch                                            # noqa: PLC0415
    full = extend_inputs(enc, completion)
    L = int(completion.shape[0])
    try:
        out = model(**full, logits_to_keep=L + 1, use_cache=False)
        logits = out.logits[0, :-1, :]                       # predicts the L completion tokens
    except TypeError:
        out = model(**full, use_cache=False)
        logits = out.logits[0, -(L + 1):-1, :]
    logp = torch.log_softmax(logits.float(), dim=-1)
    return logp.gather(1, completion.unsqueeze(1)).squeeze(1)


def trim_completion(seq, eos_ids: Sequence[int], pad_id: Optional[int]):
    """Cut a generated sequence at the first EOS (kept) and drop padding."""
    toks = seq.tolist()
    for i, t in enumerate(toks):
        if t in eos_ids:
            return seq[: i + 1]
        if pad_id is not None and t == pad_id and i > 0:
            return seq[:i]
    return seq


# =================================================================================================
# Main
# =================================================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/training/physics_grpo_qwen3vl8b.yaml")
    ap.add_argument("--model-path", required=True, help="the MERGED SFT model directory")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--video-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-rows", default=None)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--stop-at", type=float, default=0.0,
                    help="unix time: checkpoint and exit before this (the allocation's walltime); "
                         "a rerun with the same --out resumes from ckpt-latest")
    args = ap.parse_args(argv)

    import torch                                            # noqa: PLC0415
    import torch.distributed as dist                        # noqa: PLC0415
    from peft import LoraConfig, get_peft_model             # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    if world > 1:
        # 2 h, not NCCL's 10 min: a 27B step takes 550-700 s and ranks drift apart by more than
        # 10 min (different prompts, completion lengths, skipped groups) -- the gradient all-reduce
        # of rl27_lora timed out at step 14 on 2026-09-29 with every rank healthy.
        import datetime                                     # noqa: PLC0415
        dist.init_process_group("nccl", device_id=torch.device("cuda", local),
                                timeout=datetime.timedelta(hours=2))
    device = torch.device("cuda", local)
    is_main = rank == 0
    logging.basicConfig(level=logging.INFO if is_main else logging.WARNING,
                        format="%(asctime)s r" + str(rank) + " %(levelname)s %(message)s")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    g = cfg.get("grpo") or {}
    contract = load_contract()
    # the §5.2 reward, plus any per-run overrides (e.g. the opt-in verdict `decision` weight, O1);
    # load_reward_config is cached, so it is copied before anything is changed
    reward_cfg = dict(R.load_reward_config())
    for key, val in (g.get("reward_overrides") or {}).items():
        if key == "weights":
            reward_cfg["weights"] = dict(reward_cfg.get("weights") or {}, **val)
        else:
            reward_cfg[key] = val
    out_dir = Path(args.out)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    # -- prompt pool ------------------------------------------------------------------------------
    weights = {str(k): float(v) for k, v in (g.get("schemas") or {}).items()}
    pool: Dict[str, List[Row]] = defaultdict(list)
    for r in read_rows(Path(args.rows)):
        if r.schema_id in weights:
            pool[r.schema_id].append(r)
    schemas = sorted(k for k in weights if pool.get(k))
    probs = [weights[k] for k in schemas]
    # Optional class balance: {schema: fraction of its prompts drawn from CLEAN clips}.  Without it
    # the verdict pool is mostly glitched clips and GRPO learns the prior ("always anomalous").
    balance = {str(k): float(v) for k, v in (g.get("balance_clean") or {}).items()}
    split_pool: Dict[str, Tuple[List[Row], List[Row]]] = {}
    for k, frac in balance.items():
        clean = [r for r in pool.get(k, []) if r.clip_severity == 0]   # the verdict label
        anom = [r for r in pool.get(k, []) if (r.clip_severity or 0) > 0]
        if not (0.0 < frac < 1.0) or not clean or not anom:
            raise ValueError("balance_clean[%s]=%s needs 0<frac<1 and both classes (clean %d, "
                             "anomalous %d)" % (k, frac, len(clean), len(anom)))
        split_pool[k] = (clean, anom)

    def draw(schema: str) -> Row:
        if schema in split_pool:
            clean, anom = split_pool[schema]
            return rng.choice(clean if rng.random() < balance[schema] else anom)
        return rng.choice(pool[schema])

    # -- model -----------------------------------------------------------------------------------
    processor = AutoProcessor.from_pretrained(args.model_path)
    from training.physics.sft_qwen3vl import load_pretrained  # noqa: PLC0415
    model = load_pretrained(args.model_path, device, attn="sdpa",
                            waves=int(g.get("load_waves", 4)))
    lc = cfg.get("lora") or {}
    model = get_peft_model(model, LoraConfig(
        r=int(lc.get("r", 64)), lora_alpha=int(lc.get("alpha", 128)),
        lora_dropout=float(lc.get("dropout", 0.0)),
        target_modules=lora_targets(lc), task_type="CAUSAL_LM"))
    tower, projector = vision_parts(cfg)
    for name, p in model.named_parameters():
        if part_of(name, tower, projector) != "lm":
            p.requires_grad = False                     # ViT and the baked-in SFT projector
            if "lora_" in name:
                raise RuntimeError("LoRA reached the vision side (%s)" % name)
    model.to(device)
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    if world > 1:                                       # identical adapter init on every rank
        for p in params:
            dist.broadcast(p.data, src=0)
    optim = torch.optim.AdamW(params, lr=float(g.get("lr", 1e-5)), weight_decay=0.0)
    steps = int(args.max_steps or g.get("steps", 80))
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lambda s: min(1.0, (s + 1) / warm))

    tok = processor.tokenizer
    # end-of-turn ids: the tokenizer's, the generation config's (Muse-Glimmer: <|eot|>, <|eom|>),
    # and the chat-format names that exist in THIS vocabulary (a missing one maps to unk)
    gen_eos = getattr(model.generation_config, "eos_token_id", None)
    gen_eos = list(gen_eos) if isinstance(gen_eos, (list, tuple)) else [gen_eos]
    named = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>", "<|eot|>",
                                                     "<|eom|>")]
    eos_ids = set(int(x) for x in [tok.eos_token_id] + gen_eos + named
                  if x is not None and x >= 0 and x != tok.unk_token_id)
    pad_id = tok.pad_token_id

    eval_rows = read_rows(Path(args.eval_rows)) if args.eval_rows else []
    test_log = out_dir / "test_log.jsonl"
    rl_log = out_dir / "rl_log.jsonl"
    stamp = {"config": args.config, "model_path": args.model_path, "world": world,
             "steps": steps, "grpo": g, "pool": {k: len(v) for k, v in pool.items()},
             "balance_pool": {k: {"clean": len(c), "anomalous": len(a)}
                              for k, (c, a) in split_pool.items()},
             "contract": contract_version(), "prompt": prompt_version(),
             "reward_overrides": g.get("reward_overrides") or {},
             "trainable": sum(p.numel() for p in params), "started": time.time()}
    if is_main:
        run_json = out_dir / "run.json"
        if run_json.exists():                               # a resumed leg: keep the history
            with open(run_json, "r", encoding="utf-8") as f:
                prev = json.load(f)
            stamp["legs"] = list(prev.get("legs") or [prev.get("started")]) + [stamp["started"]]
        with open(run_json, "w", encoding="utf-8") as f:
            json.dump(stamp, f, indent=2)
        logger.info("run: %s", json.dumps(stamp))

    def run_eval(step: int) -> None:
        if not eval_rows:
            return
        from scripts.physion.eval_tasks import score       # noqa: PLC0415
        from training.physics.infer_qwen3vl import generate_rows  # noqa: PLC0415
        model.eval()
        model.gradient_checkpointing_disable()
        recs = generate_rows(model, processor, eval_rows[rank::world],
                             video_root=Path(args.video_root), video_cfg=cfg.get("video") or {},
                             contract=contract, device=device, log_every=0)
        gathered = [None] * world
        if world > 1:
            dist.all_gather_object(gathered, recs)
        else:
            gathered = [recs]
        if is_main:
            preds = {r["row_id"]: r.get("output", "") for part in gathered for r in part}
            res = score(eval_rows, preds, contract)
            with open(test_log, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "headline": res["headline"],
                                    "all": res.get("all", {})}) + "\n")
            logger.info("TEST step %d: %s", step, json.dumps(res["headline"]))
        if world > 1:
            dist.barrier()

    def save(step: int, final: bool = False) -> None:
        if not is_main:
            return
        d = out_dir / ("ckpt-step%04d" % step)
        d.mkdir(parents=True, exist_ok=True)
        torch.save(trainable_state(model), d / "trainable.pt")
        torch.save({"optim": optim.state_dict(), "sched": sched.state_dict()}, d / "optim.pt")
        with open(d / "state.json", "w", encoding="utf-8") as f:
            json.dump({"step": step, "final": final}, f)
        latest = out_dir / "ckpt-latest"
        if latest.is_symlink() or latest.exists():
            latest.unlink() if latest.is_symlink() else None
        try:
            latest.symlink_to(d.name)
        except OSError:
            pass

    # -- resume (a run cut by the allocation's walltime continues from its last checkpoint) -------
    start_step = 1
    latest = out_dir / "ckpt-latest"
    if latest.exists() and (latest / "trainable.pt").exists():
        n = load_trainable_state(model, torch.load(latest / "trainable.pt", map_location="cpu"))
        if (latest / "optim.pt").exists():
            opt = torch.load(latest / "optim.pt", map_location="cpu")
            optim.load_state_dict(opt["optim"])
            sched.load_state_dict(opt["sched"])
        with open(latest / "state.json", "r", encoding="utf-8") as f:
            start_step = int(json.load(f)["step"]) + 1
        if is_main:
            logger.info("resumed from %s: %d tensors, continuing at step %d", latest.resolve(), n,
                        start_step)
    # the prompt stream depends on where the run (re)starts, so a resumed run draws new prompts
    rng = random.Random(int(g.get("seed", 20260927)) * 100 + rank + 1000003 * (start_step - 1))
    G = int(g.get("G", 8))
    gen_chunk = max(1, min(G, int(g.get("gen_chunk", G))))
    ppr = int(g.get("prompts_per_rank", 2))
    beta = float(g.get("kl_beta", 0.02))
    max_new = int(g.get("max_new_tokens", 512))
    eval_every = int(g.get("eval_every", 20))
    save_every = int(g.get("save_every", 20))
    t0 = time.time()

    if g.get("eval_at_start", True) and start_step == 1:
        run_eval(0)

    stopped_early = False
    for step in range(start_step, steps + 1):
        t_step = time.time()
        model.train()
        optim.zero_grad(set_to_none=True)
        stats: Dict[str, List[float]] = defaultdict(list)
        n_groups = n_skipped = 0
        pending: List[Tuple[Dict[str, Any], Any, List[Any], List[float]]] = []

        # -- rollouts (adapter ON, sampling) ------------------------------------------------------
        model.eval()
        model.gradient_checkpointing_disable()
        for _ in range(ppr):
            schema = rng.choices(schemas, weights=probs)[0]
            row = draw(schema)
            try:
                enc = encode_prompt(processor, row, contract, Path(args.video_root),
                                    cfg.get("video") or {})
            except Exception as exc:
                stats["encode_error"].append(1.0)
                logger.warning("encode failed for %s: %s", row.row_id, exc)
                continue
            enc = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in enc.items()}
            P = enc["input_ids"].shape[1]
            # the G samples in chunks of gen_chunk: prefilling G copies of a ~4.6k-token video
            # prompt at once took the 27B to 80 GB of 80 before any optimiser state existed
            comps = []
            with torch.no_grad():
                for n in [gen_chunk] * (G // gen_chunk) + ([G % gen_chunk] if G % gen_chunk else []):
                    gen = model.generate(**enc, do_sample=True,
                                         temperature=float(g.get("temperature", 1.0)),
                                         top_p=float(g.get("top_p", 0.95)), num_return_sequences=n,
                                         max_new_tokens=max_new, use_cache=True, synced_gpus=False)
                    comps.extend(trim_completion(gen[i, P:], eos_ids, pad_id) for i in range(n))
                    del gen
            texts = [processor.decode(c, skip_special_tokens=True) for c in comps]
            rewards = []
            for txt in texts:
                rw = R.score(txt, row, contract=contract, reward_cfg=reward_cfg)
                rewards.append(float(rw.total))
                stats["valid"].append(1.0 if rw.valid else 0.0)
                stats["reward/" + schema].append(float(rw.total))
                for term, val in rw.terms.items():
                    stats["term/" + term].append(float(val))
            stats["reward"].extend(rewards)
            stats["completion_len"].extend(float(c.shape[0]) for c in comps)
            n_groups += 1
            mean = sum(rewards) / len(rewards)
            std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
            if schema in split_pool:                # per-class reward and skip rate
                cls = schema + ("_clean" if row.clip_severity == 0 else "_anom")
                stats["reward/" + cls].extend(rewards)
                stats["skip/" + cls].append(1.0 if std < 1e-6 else 0.0)
            if std < 1e-6:
                n_skipped += 1                      # no signal in this group (dynamic sampling)
                continue
            adv = [(r - mean) / (std + 1e-4) for r in rewards]
            pending.append((enc, row, comps, adv))

        torch.cuda.empty_cache()                    # hand the rollout cache back before backward
        # -- policy gradient + KL (adapter ON for the policy, OFF for the reference) ------------
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        n_terms = sum(len(c) for _, _, c, _ in pending)
        for enc, row, comps, adv in pending:
            for comp, a in zip(comps, adv):
                if comp.shape[0] == 0:
                    continue
                with torch.no_grad(), model.disable_adapter():
                    ref = completion_logprobs(model, enc, comp)
                logp = completion_logprobs(model, enc, comp)
                diff = ref - logp
                kl = (torch.exp(diff) - diff - 1.0).mean()
                pg = -(a * logp).mean()
                loss = (pg + beta * kl) / max(1, n_terms)
                loss.backward()
                stats["kl"].append(float(kl.detach()))

        # -- average gradients across ranks and step ---------------------------------------------
        if world > 1:
            flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                              for p in params])
            dist.all_reduce(flat)
            # each rank's loss is already a mean over its own completions; the step is the mean
            # of the ranks (a rank that skipped every group contributes a zero gradient)
            scale = 1.0 / max(1.0, float(world))
            off = 0
            for p in params:
                n = p.numel()
                p.grad = flat[off:off + n].view_as(p).mul_(scale)
                off += n
        torch.nn.utils.clip_grad_norm_(params, float(g.get("max_grad_norm", 1.0)))
        optim.step()
        sched.step()

        # -- log -------------------------------------------------------------------------------------
        summary = {k: (sum(v) / len(v)) for k, v in stats.items() if v}
        summary.update(groups=n_groups, skipped=n_skipped)
        gathered = [None] * world
        if world > 1:
            dist.all_gather_object(gathered, summary)
        else:
            gathered = [summary]
        if is_main:
            keys = sorted({k for s in gathered for k in s})
            merged = {k: round(sum(s[k] for s in gathered if k in s) /
                               max(1, sum(1 for s in gathered if k in s)), 4) for k in keys}
            merged.update(step=step, lr=sched.get_last_lr()[0],
                          step_s=round(time.time() - t_step, 1),
                          elapsed_s=round(time.time() - t0, 1),
                          groups=sum(s.get("groups", 0) for s in gathered),
                          skipped=sum(s.get("skipped", 0) for s in gathered))
            with open(rl_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(merged) + "\n")
            logger.info("step %d/%d reward %.3f valid %.2f kl %.4f skipped %d/%d (%.0fs)",
                        step, steps, merged.get("reward", float("nan")),
                        merged.get("valid", float("nan")), merged.get("kl", float("nan")),
                        merged["skipped"], merged["groups"], merged["step_s"])
        deadline = bool(args.stop_at) and time.time() > args.stop_at
        if world > 1:
            flag = torch.tensor([1.0 if deadline else 0.0], device=device)
            dist.all_reduce(flag)                           # every rank stops at the same step
            deadline = bool(flag.item() > 0)
        if step % save_every == 0 or step == steps or deadline:
            save(step, final=(step == steps))
        if eval_every and (step % eval_every == 0 or step == steps) and not deadline:
            run_eval(step)
        if world > 1:
            dist.barrier()
        if deadline and step < steps:
            stopped_early = True
            if is_main:
                logger.info("stop-at reached: checkpointed step %d of %d", step, steps)
            break

    if is_main:
        with open(out_dir / "run.json", "r", encoding="utf-8") as f:
            stamp = json.load(f)
        stamp.update(finished=time.time(), final_step=steps, stopped_early=stopped_early)
        with open(out_dir / "run.json", "w", encoding="utf-8") as f:
            json.dump(stamp, f, indent=2)
        print("GRPO_STOPPED" if stopped_early else "GRPO_DONE", flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
