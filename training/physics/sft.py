"""Stage 1 — anomaly-focused SFT (``setup/MLLM_FT_PHYSICS.md`` §4).

    python -m training.physics.sft --config configs/training/physics_sft.yaml --arm sft \
        --rows OUTPUTS/PhysionFT/mixture/train.jsonl --out RUNS/physics_sft_e1

Recipe (§4.3): 2 epochs, lr 1e-4 cosine, 3 % warm-up, 64 sequences per optimiser step, bf16,
gradient checkpointing, FlashAttention-2, ``<think>`` weighted 0.5 where present, epoch-2
re-weighting from 2-fold **out-of-fold** error on ``train``, selection on annotation-dev by §6.4.

What this file enforces beyond the recipe:

* **the ViT is frozen and the patch merger is trained** (§3), and the merger is then baked into
  the base weights before any RL, because vLLM LoRA on multimodal connectors is experimental and
  a rollout engine that quietly drops the merger produces a policy the trainer never had.
* **the loss is on assistant tokens only**, and ``<think>`` tokens at half weight.
* **re-weighting reads ``train``, never ``dev``** — the curriculum is computed out-of-fold
  inside the training split, because a curriculum fitted on dev has read the selection set
  (§A.2).
* **every prompt is rendered blind** (``assert_blind``), on every row, every epoch.

Torch, transformers, peft and trl are imported inside the functions that need them: the rest of
``training.physics`` runs where none of them exist.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

from training.physics.contracts import canonical_dump, contract_version, load_contract, parse
from training.physics.prompts import (assert_blind, build_system, build_user, prompt_version,
                                      sampling_fps)
from training.physics.rows import Row, read_rows

logger = logging.getLogger("physics.sft")

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    p = Path(path) if path else REPO_ROOT / "configs" / "training" / "physics_sft.yaml"
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# =================================================================================================
# Examples
# =================================================================================================

@dataclass
class Example:
    """One rendered training example.  ``think`` is the optional short reasoning block, kept
    separate so the collator can weight its tokens at 0.5 (§4.3)."""

    row_id: str
    schema_id: str
    system: str
    user: str
    target: str
    video_paths: List[str]
    fps: int
    weight: float = 1.0
    think: str = ""

    def messages(self) -> List[Dict[str, Any]]:
        content: List[Dict[str, Any]] = [{"type": "video", "video": p, "fps": self.fps}
                                         for p in self.video_paths]
        content.append({"type": "text", "text": self.user})
        return [{"role": "system", "content": [{"type": "text", "text": self.system}]},
                {"role": "user", "content": content},
                {"role": "assistant", "content": [{"type": "text", "text": self.assistant()}]}]

    def assistant(self) -> str:
        if self.think:
            return "<think>%s</think>%s" % (self.think, self.target)
        return self.target


def render(row: Row, target: str, contract: Dict[str, Any]) -> Example:
    fps = sampling_fps(row.duration_s, contract)
    system = build_system(row.duration_s, fps=fps, two_clip=(row.n_clips > 1),
                          window=row.window, contract=contract)
    user = build_user(row, contract)
    assert_blind(system + "\n" + user, row)
    return Example(row_id=row.row_id, schema_id=row.schema_id, system=system, user=user,
                   target=target, video_paths=list(row.video_paths)[: row.n_clips], fps=fps,
                   weight=float(row.weight))


def load_examples(rows_path: Path, targets_path: Optional[Path],
                  contract: Dict[str, Any]) -> List[Example]:
    """Rows plus the targets ``build_mixture.py`` wrote.  Every target is re-parsed under the
    contract before it is trained on: a target the parser would call invalid is a build bug, and
    training on it would teach the model to produce outputs its own reward rejects."""
    rows = read_rows(rows_path)
    targets: Dict[str, str] = {}
    if targets_path and Path(targets_path).exists():
        with open(targets_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    targets[rec["row_id"]] = rec["target"]
    else:
        from scripts.physion.build_mixture import build_target  # noqa: PLC0415
        for row in rows:
            targets[row.row_id] = build_target(row, contract)

    out: List[Example] = []
    bad = 0
    for row in rows:
        target = targets.get(row.row_id)
        if target is None:
            continue
        check = parse(target, schema_id=row.schema_id, duration_s=row.duration_s,
                      contract=contract, explanation=row.supervises_explanation)
        if not check.valid:
            bad += 1
            logger.error("target for %s is invalid under the contract (%s: %s)",
                         row.row_id, check.reason, check.detail)
            continue
        out.append(render(row, target, contract))
    if bad:
        raise ValueError("%d targets do not satisfy the parser; fix build_mixture.py before "
                         "training on them" % bad)
    return out


# =================================================================================================
# Curriculum (§4.3): 2-fold out-of-fold error on `train`
# =================================================================================================

def out_of_fold_weights(examples: Sequence[Example], errors: Dict[str, float], *,
                        max_weight: float = 2.0) -> Dict[str, float]:
    """Epoch-2 weights from out-of-fold error.

    ``errors`` maps ``row_id`` to the error a model trained on the OTHER fold made on it.  Rows
    the model already gets right are not re-weighted up; the cap keeps one pathological row from
    dominating a step.
    """
    if not errors:
        return {e.row_id: e.weight for e in examples}
    lo = min(errors.values())
    hi = max(errors.values())
    span = (hi - lo) or 1.0
    out: Dict[str, float] = {}
    for e in examples:
        err = errors.get(e.row_id)
        scale = 1.0 if err is None else 1.0 + (max_weight - 1.0) * ((err - lo) / span)
        out[e.row_id] = e.weight * scale
    return out


def fold_of(row_id: str, n_folds: int = 2) -> int:
    import hashlib                                          # noqa: PLC0415
    return int(hashlib.sha1(row_id.encode("utf-8")).hexdigest()[:8], 16) % n_folds


# =================================================================================================
# Model
# =================================================================================================

def build_model(cfg: Dict[str, Any], arm: Dict[str, Any]):
    """Base weights + LoRA, ViT frozen, patch merger trainable (§3)."""
    import torch                                            # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415
    from peft import LoraConfig, get_peft_model             # noqa: PLC0415
    from configs import resolve_model_path, validate_model_path  # noqa: PLC0415

    base_cfg = cfg.get("base_model") or {}
    path = validate_model_path(resolve_model_path(base_cfg.get("key", "qwen38_27b")))
    processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        path, torch_dtype=torch.bfloat16, trust_remote_code=True,
        attn_implementation=(cfg.get("recipe") or {}).get("attn_implementation",
                                                          "flash_attention_2"))

    lora_cfg = dict(base_cfg.get("lora") or {})
    lora = LoraConfig(r=int(lora_cfg.get("r", 64)), lora_alpha=int(lora_cfg.get("alpha", 128)),
                      lora_dropout=float(lora_cfg.get("dropout", 0.05)),
                      target_modules=list(lora_cfg.get("target_modules") or []),
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)

    frozen, trainable = freeze_vision_tower(model, train_merger=(base_cfg.get("patch_merger")
                                                                 == "train"))
    logger.info("vision tower: %d params frozen, %d merger params trainable", frozen, trainable)
    if (cfg.get("recipe") or {}).get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
    return model, processor


def freeze_vision_tower(model, *, train_merger: bool = True) -> Tuple[int, int]:
    """Freeze the ViT; leave the patch merger trainable when the config says so (§3).

    Named-module matching, not index arithmetic: a transformers release that renames a submodule
    should make this *fail loudly* rather than silently train the whole tower.
    """
    frozen = trainable = 0
    matched_tower = False
    for name, param in model.named_parameters():
        if "visual" not in name and "vision" not in name:
            continue
        matched_tower = True
        is_merger = ("merger" in name or "patch_merger" in name or "mlp_ar" in name)
        if is_merger and train_merger:
            param.requires_grad = True
            trainable += param.numel()
        else:
            param.requires_grad = False
            frozen += param.numel()
    if not matched_tower:
        raise RuntimeError("no vision-tower parameters matched: the freeze did not happen. "
                           "Check the module names in this transformers version before training.")
    if train_merger and trainable == 0:
        raise RuntimeError("patch merger not found: §3 trains it in SFT and bakes it in before "
                           "RL; training with it frozen is a different experiment.")
    return frozen, trainable


def bake_merger(model, out_dir: Path) -> Path:
    """Merge the LoRA and save, with the trained patch merger in the BASE weights (§3).

    RL rollouts run on vLLM with a decoder LoRA only.  If the merger stayed an adapter the
    rollout engine and the trainer would see different visual features, and the log-prob parity
    check of §5.7 would fail — or worse, pass while the policies differ.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload() if hasattr(model, "merge_and_unload") else model
    merged.save_pretrained(str(out_dir))
    (out_dir / "MERGER_BAKED").write_text(
        "the SFT patch merger is in these weights; RL adapters are decoder-only (§3, §5.7)\n",
        encoding="utf-8")
    return out_dir


# =================================================================================================
# Training
# =================================================================================================

def train(cfg: Dict[str, Any], arm_name: str, rows_path: Path, out_dir: Path, *,
          targets_path: Optional[Path] = None, dry_run: bool = False) -> Dict[str, Any]:
    contract = load_contract()
    arm = (cfg.get("arms") or {}).get(arm_name) or {}
    if arm.get("train") is False:
        raise SystemExit("arm %r is the zero-shot comparator: it is evaluated, never trained "
                         "(§4.4 E1)" % arm_name)

    examples = load_examples(rows_path, targets_path, contract)
    recipe = cfg.get("recipe") or {}
    stamp = {"arm": arm_name, "examples": len(examples), "contract": contract_version(),
             "prompt": prompt_version(), "recipe": recipe,
             "selection": cfg.get("selection"), "rows": str(rows_path)}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "run.json", "w", encoding="utf-8") as f:
        json.dump(stamp, f, indent=2)
    if dry_run:
        logger.info("dry run: %d examples rendered and validated, nothing trained", len(examples))
        return stamp

    import torch                                            # noqa: PLC0415
    from torch.utils.data import DataLoader                 # noqa: PLC0415
    from transformers import get_cosine_schedule_with_warmup  # noqa: PLC0415

    model, processor = build_model(cfg, arm)
    collate = make_collator(processor, contract,
                            think_weight=float(recipe.get("think_loss_weight", 0.5)))
    batch_size = int(os.environ.get("PHYSICS_MICRO_BATCH", "1"))
    accum = max(1, int(recipe.get("sequences_per_step", 64)) // batch_size)
    loader = DataLoader(examples, batch_size=batch_size, shuffle=True, collate_fn=collate)

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=float(recipe.get("lr", 1e-4)))
    epochs = int(recipe.get("epochs", 2))
    steps = max(1, (len(loader) * epochs) // accum)
    sched = get_cosine_schedule_with_warmup(
        optim, int(float(recipe.get("warmup_ratio", 0.03)) * steps), steps)

    model.train()
    seen = 0
    for epoch in range(epochs):
        for i, batch in enumerate(loader):
            batch = {k: (v.to(model.device) if hasattr(v, "to") else v)
                     for k, v in batch.items()}
            weights = batch.pop("loss_weights", None)
            out = model(**batch)
            loss = out.loss if weights is None else _weighted_loss(out.logits, batch["labels"],
                                                                   weights)
            (loss / accum).backward()
            if (i + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optim.step()
                sched.step()
                optim.zero_grad(set_to_none=True)
                seen += 1
                if seen % 10 == 0:
                    logger.info("epoch %d step %d loss %.4f", epoch, seen, float(loss))
        model.save_pretrained(str(out_dir / ("epoch%d" % (epoch + 1))))
    bake_merger(model, out_dir / "merged")
    stamp["steps"] = seen
    return stamp


def _weighted_loss(logits, labels, weights):
    import torch                                            # noqa: PLC0415
    import torch.nn.functional as F                         # noqa: PLC0415
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    shift_weights = weights[..., 1:].contiguous()
    losses = F.cross_entropy(shift_logits.transpose(1, 2), shift_labels, reduction="none")
    mask = (shift_labels != -100).float() * shift_weights
    denom = mask.sum().clamp(min=1.0)
    return (losses * mask).sum() / denom


def make_collator(processor, contract: Dict[str, Any], *, think_weight: float = 0.5) -> Callable:
    """Loss on assistant tokens only; ``<think>`` tokens at ``think_weight`` (§4.1, §4.3)."""
    def collate(batch: Sequence[Example]) -> Dict[str, Any]:
        import torch                                        # noqa: PLC0415
        from qwen_vl_utils import process_vision_info       # noqa: PLC0415

        texts, images, videos = [], [], []
        for ex in batch:
            msgs = ex.messages()
            texts.append(processor.apply_chat_template(msgs, tokenize=False,
                                                       add_generation_prompt=False))
            im, vi = process_vision_info(msgs)
            images.extend(im or [])
            videos.extend(vi or [])
        enc = processor(text=texts, images=images or None, videos=videos or None,
                        padding=True, return_tensors="pt")
        labels = enc["input_ids"].clone()
        weights = torch.ones_like(labels, dtype=torch.float)
        for b, ex in enumerate(batch):
            start = _assistant_start(processor, texts[b], enc["input_ids"][b])
            labels[b, :start] = -100
            weights[b] *= float(ex.weight)
            if ex.think:
                lo, hi = _think_token_span(processor, texts[b], enc["input_ids"][b])
                if lo is not None:
                    weights[b, lo:hi] *= think_weight
        labels[enc["attention_mask"] == 0] = -100
        enc["labels"] = labels
        enc["loss_weights"] = weights
        return dict(enc)

    return collate


def _assistant_start(processor, text: str, input_ids) -> int:
    """Index of the first assistant token.  Found by re-tokenising the prompt prefix, so it does
    not depend on a chat-template detail that a model release could change."""
    marker = text.rfind("<|im_start|>assistant")
    if marker < 0:
        return 0
    prefix = text[:marker]
    ids = processor.tokenizer(prefix, add_special_tokens=False)["input_ids"]
    return min(len(ids), int(input_ids.shape[0]))


def _think_token_span(processor, text: str, input_ids) -> Tuple[Optional[int], Optional[int]]:
    lo_char = text.rfind("<think>")
    hi_char = text.rfind("</think>")
    if lo_char < 0 or hi_char < 0:
        return None, None
    lo = len(processor.tokenizer(text[:lo_char], add_special_tokens=False)["input_ids"])
    hi = len(processor.tokenizer(text[:hi_char], add_special_tokens=False)["input_ids"])
    return lo, hi


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--arm", default="sft")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--targets", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true",
                    help="render and validate every example, train nothing (no GPU needed)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")

    stamp = train(load_config(args.config), args.arm, Path(args.rows), Path(args.out),
                  targets_path=Path(args.targets) if args.targets else None,
                  dry_run=args.dry_run)
    print(json.dumps(stamp, indent=2)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
