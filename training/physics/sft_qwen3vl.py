"""Distributed SFT of Qwen3-VL-8B on Physion: captioning + anomaly detection.

    torchrun --nnodes 2 --nproc_per_node 8 --node_rank R --master_addr gpu-node --master_port 29531 \
        -m training.physics.sft_qwen3vl --config configs/training/physics_sft_qwen3vl8b.yaml \
        --rows  $OUT/mixture/train.jsonl --targets $OUT/mixture/train_targets.jsonl \
        --video-root ~/DATASETS/Physion-Eval/videos --out $OUT/runs/sft_qwen3vl8b

What this file adds to :mod:`training.physics.sft` (which it reuses for rendering and target
validation):

* **DDP across nodes** with a deterministic, *resumable* sampler: the index order depends only on
  ``(seed, epoch)``, so a run killed at an allocation's walltime restarts at the exact batch.
* **real video decoding** (PyAV) at the design's ``f_s = min(8, floor(64 / duration))``, honouring
  the row's window (``verify_window`` / ``context_probe``) and crop (§2.7), and two clips for
  ``contrast`` / ``pairwise``.
* **the loss mask from the token stream**, not from re-tokenising a prefix: the video
  placeholder expands to thousands of tokens inside the processor, so a text-only prefix length
  would be wrong by exactly that much.
* **checkpoints every N steps and a wall-clock stop** (``--stop-at``): the PBS allocations this
  runs in expire, and a run that dies without a checkpoint has trained nothing.

ViT frozen, patch mergers trained, LoRA on the language model (§3).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.physics.contracts import contract_version, load_contract  # noqa: E402
from training.physics.prompts import prompt_version  # noqa: E402
from training.physics.rows import Row, read_rows  # noqa: E402
from training.physics.sft import Example, load_examples  # noqa: E402

logger = logging.getLogger("physics.sft_qwen3vl")

#: The empty reasoning block a thinking-capable template (Qwen3.5 / Qwen3.8) puts in front of every
#: answer when thinking is OFF.  It is PROMPT, not target: the generation prompt ends with it too.
THINK_OFF = "<think>\n\n</think>\n\n"


def generation_suffix(processor) -> str:
    """Text appended to the generation prompt so the answer starts at once.  Muse-Glimmer's
    template ends the prompt at ``<|start|>assistant`` and lets the model pick a channel
    (``to=self`` = reasoning, ``to=user`` = the answer); a training answer renders as
    ``<|start|>assistant to=user<|message|>...``, so the prompt is closed the same way."""
    tpl = getattr(processor, "chat_template", None) or \
        getattr(getattr(processor, "tokenizer", None), "chat_template", None) or ""
    if "<|start|>assistant" in tpl and "' to=' + recipient" in tpl:
        return " to=user<|message|>"
    return ""


def render_chat(processor, messages: List[Dict[str, Any]], *, add_generation_prompt: bool) -> str:
    """The chat template with thinking OFF.  Qwen3-VL-8B-Instruct's template has no such switch
    and ignores the flag; Qwen3.8-27B's defaults to thinking, which would spend the answer budget
    (64 tokens for a verdict) on reasoning and never reach the JSON; Muse-Glimmer's answer
    channel is forced by :func:`generation_suffix`."""
    text = processor.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=add_generation_prompt,
                                         enable_thinking=False)
    return text + generation_suffix(processor) if add_generation_prompt else text


def assistant_header(processor) -> str:
    """Everything the template puts between the last user turn and the answer text: the
    generation prompt rendered on a dummy conversation, minus the same conversation without it.
    Qwen3-VL ``<|im_start|>assistant\\n``; Qwen3.8 adds the empty think block; Muse-Glimmer
    ``<|start|>assistant to=user<|message|>``."""
    msgs = [{"role": "system", "content": [{"type": "text", "text": "s"}]},
            {"role": "user", "content": [{"type": "text", "text": "u"}]}]
    without = render_chat(processor, msgs, add_generation_prompt=False)
    with_gen = render_chat(processor, msgs, add_generation_prompt=True)
    if with_gen.startswith(without) and len(with_gen) > len(without):
        return with_gen[len(without):]
    return "<|im_start|>assistant\n"


def vision_parts(cfg: Dict[str, Any]) -> Tuple[str, Tuple[str, ...]]:
    """(vision-tower name key, projector name keys).  Qwen: ``visual`` / ``merger`` (the merger
    lives inside ``visual``); Muse-Glimmer: ``vision_tower`` / ``vision_adapter`` +
    ``vision_projection`` (both outside the tower)."""
    b = cfg.get("base_model") or {}
    return str(b.get("vision_tower", "visual")), tuple(b.get("projector") or ["merger"])


def part_of(name: str, tower: str, projector: Sequence[str]) -> str:
    if any(k in name for k in projector):
        return "projector"
    return "tower" if tower in name else "lm"


def lora_targets(lora_cfg: Dict[str, Any]):
    """A list of module names, or a regex string (peft full-matches it against module paths):
    Muse-Glimmer's vision blocks reuse q_proj/k_proj/v_proj, so its list must be anchored to the
    language model."""
    tm = lora_cfg.get("target_modules")
    return tm if isinstance(tm, str) else list(tm or [])


# =================================================================================================
# Video
# =================================================================================================

def resolve_video(path: str, root: Path) -> Path:
    p = Path(path)
    if not p.suffix:
        p = p.with_suffix(".mp4")
    return p if p.is_absolute() else Path(root) / p


def target_size(w: int, h: int, max_pixels: int, factor: int = 32) -> Tuple[int, int]:
    """Largest (W, H), multiples of ``factor``, with the source aspect and W*H <= max_pixels."""
    scale = math.sqrt(max_pixels / float(max(1, w * h)))
    scale = min(1.0, scale)
    nw = max(factor, int(w * scale) // factor * factor)
    nh = max(factor, int(h * scale) // factor * factor)
    return nw, nh


def decode_video(path: Path, *, start_s: float = 0.0, end_s: Optional[float] = None,
                 fps_cap: int = 8, frame_budget: int = 64,
                 max_pixels: int = 114688) -> Tuple[Any, float]:
    """Frames of ``[start_s, end_s]`` sampled at ``f_s = min(fps_cap, floor(budget / length))``.

    Returns ``(uint8 array [T, H, W, 3], f_s)`` with an EVEN ``T`` (Qwen3-VL's temporal patch is
    2).  Sampling is by presentation time, never by frame index: Physion clips come from five
    generators at different native frame rates, and index sampling would give each generator
    its own effective fps — one more generator fingerprint (§2.1).
    """
    import av                                             # noqa: PLC0415
    import numpy as np                                    # noqa: PLC0415

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        frames: List[Tuple[float, Any]] = []
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            frames.append((float(frame.time), frame))
    if not frames:
        raise ValueError("no decodable frames in %s" % path)
    t0 = frames[0][0]
    times = [t - t0 for t, _ in frames]
    duration = times[-1] + (times[-1] - times[-2] if len(times) > 1 else 0.04)
    lo = max(0.0, float(start_s))
    hi = min(duration, float(end_s)) if end_s is not None else duration
    length = max(0.1, hi - lo)
    fps = max(1, min(fps_cap, int(frame_budget // length))) if length > 0 else fps_cap
    n = max(2, int(math.floor(length * fps)))
    if n % 2:
        n += 1
    wanted = [lo + k / float(fps) for k in range(n)]   # lands exactly on re-encoded frames
    idx, j = [], 0
    for t in wanted:
        while j + 1 < len(times) and abs(times[j + 1] - t) <= abs(times[j] - t):
            j += 1
        idx.append(j)
    w0, h0 = frames[0][1].width, frames[0][1].height
    tw, th = target_size(w0, h0, max_pixels)
    out = np.stack([frames[i][1].to_ndarray(format="rgb24", width=tw, height=th) for i in idx])
    return out, float(fps)


def clip_window(row: Row, clip_index: int) -> Tuple[float, Optional[float]]:
    """The part of the source clip this row was asked about, in CLIP time."""
    if row.window is not None:
        return float(row.window[0]), float(row.window[1])
    if row.crop:
        s = float(row.crop.get("start_s", 0.0))
        return s, s + float(row.crop.get("length_s", 0.0))
    return 0.0, None


# =================================================================================================
# Dataset
# =================================================================================================

class PhysionDataset:
    """Rendered examples + their rows; decoding happens in DataLoader workers."""

    def __init__(self, examples: Sequence[Example], rows: Dict[str, Row], video_root: Path,
                 video_cfg: Dict[str, Any]):
        self.examples = list(examples)
        self.rows = rows
        self.video_root = Path(video_root)
        self.cfg = video_cfg

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        ex = self.examples[i]
        row = self.rows[ex.row_id]
        videos, fpss = [], []
        try:
            for k, rel in enumerate(ex.video_paths):
                s, e = clip_window(row, k)
                frames, fps = decode_video(resolve_video(rel, self.video_root), start_s=s,
                                           end_s=e, fps_cap=int(self.cfg.get("fps_cap", 8)),
                                           frame_budget=int(self.cfg.get("frame_budget", 64)),
                                           max_pixels=int(self.cfg.get("max_pixels", 114688)))
                videos.append(frames)
                fpss.append(fps)
        except Exception as exc:         # reported, never raised: see the training loop
            return {"example": ex, "error": "decode %s: %s" % (ex.row_id, exc)}
        return {"example": ex, "videos": videos, "fps": fpss}


def make_collate(processor, *, max_tokens: int = 16384):
    """Micro-batch of ONE (videos differ in length and size); the loss mask is found in the
    expanded token stream by locating the LAST ``<|im_start|>assistant\\n`` header."""
    tok = processor.tokenizer
    header = tok(assistant_header(processor), add_special_tokens=False)["input_ids"]
    think_off = tok(THINK_OFF, add_special_tokens=False)["input_ids"]

    def collate(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        assert len(batch) == 1, "micro-batch 1: pad-free by construction"
        item = batch[0]
        if "error" in item:
            return {"skip": item["error"]}
        try:
            return _collate_one(item)
        except Exception as exc:
            return {"skip": "collate %s: %s" % (item["example"].row_id, exc)}

    def _collate_one(item: Dict[str, Any]) -> Dict[str, Any]:
        import torch                                      # noqa: PLC0415
        ex: Example = item["example"]
        content: List[Dict[str, Any]] = [{"type": "video"} for _ in item["videos"]]
        content.append({"type": "text", "text": ex.user})
        messages = [{"role": "system", "content": [{"type": "text", "text": ex.system}]},
                    {"role": "user", "content": content},
                    {"role": "assistant", "content": [{"type": "text", "text": ex.assistant()}]}]
        text = render_chat(processor, messages, add_generation_prompt=False)
        metadata = _metadata(item["videos"], item["fps"])
        kwargs = dict(text=[text], videos=list(item["videos"]), return_tensors="pt")
        try:
            enc = processor(**kwargs, video_metadata=metadata, do_sample_frames=False)
        except TypeError:
            enc = processor(**kwargs)
        ids = enc["input_ids"][0]
        start = _find_last(ids.tolist(), header)
        if start < 0:
            raise ValueError("assistant header not found for %s" % ex.row_id)
        first = start + len(header)
        if ids[first:first + len(think_off)].tolist() == think_off:
            first += len(think_off)          # the empty think block is prompt (see THINK_OFF)
        labels = ids.clone()
        labels[:first] = -100
        enc["labels"] = labels.unsqueeze(0)
        enc["n_target"] = int(ids.shape[0]) - first
        if ids.shape[0] > max_tokens:
            raise ValueError("%s: %d tokens > max %d" % (ex.row_id, ids.shape[0], max_tokens))
        enc["weight"] = torch.tensor([float(ex.weight)])
        enc["schema_id"] = ex.schema_id
        enc["row_id"] = ex.row_id
        return dict(enc)

    return collate


def _metadata(videos: Sequence[Any], fpss: Sequence[float]) -> List[Any]:
    """Per-video metadata so the processor writes TRUE timestamps (Qwen3-VL puts "<t seconds>"
    into the text).  Without it the model's clock and the target's clock disagree."""
    out = []
    try:
        from transformers.video_utils import VideoMetadata   # noqa: PLC0415
    except Exception:                                        # pragma: no cover - older transformers
        VideoMetadata = None
    for v, fps in zip(videos, fpss):
        n = int(v.shape[0])
        if VideoMetadata is not None:
            out.append(VideoMetadata(total_num_frames=n, fps=float(fps), duration=n / float(fps),
                                     frames_indices=list(range(n))))
        else:
            out.append({"total_num_frames": n, "fps": float(fps), "duration": n / float(fps),
                        "frames_indices": list(range(n))})
    return out


def _find_last(seq: List[int], sub: List[int]) -> int:
    for i in range(len(seq) - len(sub), -1, -1):
        if seq[i:i + len(sub)] == sub:
            return i
    return -1


# =================================================================================================
# Resumable sampler
# =================================================================================================

def epoch_indices(n: int, *, seed: int, epoch: int, rank: int, world: int) -> List[int]:
    """This rank's order for one epoch.  Depends only on (seed, epoch, rank, world), so a
    resumed run replays exactly the order it was killed in."""
    order = list(range(n))
    random.Random(seed * 1000 + epoch).shuffle(order)
    per = int(math.ceil(n / float(world)))
    order = (order + order[: per * world - n])[: per * world]    # pad so every rank steps equally
    return order[rank::world]


# =================================================================================================
# Model
# =================================================================================================

def load_pretrained(model_path: str, device, *, attn: str = "sdpa", waves: int = 4):
    """bf16 model on THIS rank's GPU, loaded on the CPU first, ``waves`` groups of ranks at a time.

    ``device_map={"": device}`` under transformers 5.18 put tensors of one rank on another rank's
    GPU (Muse-Glimmer base eval, 2026-10-09: ranks 1 and 7 OOM with ~29 GB of a sibling on their
    device).  A CPU load + ``.to(device)`` cannot do that; the waves bound the host RAM to
    world/waves bf16 copies at once (2 x 60 GB for Muse)."""
    import torch                                            # noqa: PLC0415
    import torch.distributed as dist                        # noqa: PLC0415
    from transformers import AutoModelForImageTextToText    # noqa: PLC0415
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    waves = max(1, min(int(waves), world))
    model = None
    for w in range(waves):
        if rank % waves == w:
            model = AutoModelForImageTextToText.from_pretrained(
                model_path, dtype=torch.bfloat16, attn_implementation=attn).to(device)
        if world > 1:
            dist.barrier()
    return model


def build_model(cfg: Dict[str, Any], model_path: str, device):
    import torch                                            # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415
    from peft import LoraConfig, get_peft_model             # noqa: PLC0415

    recipe = cfg.get("recipe") or {}
    base_cfg = cfg.get("base_model") or {}
    processor = AutoProcessor.from_pretrained(model_path)
    model = load_pretrained(model_path, device, attn=recipe.get("attn_implementation", "sdpa"),
                            waves=int(recipe.get("load_waves", 4)))
    lora_cfg = dict(base_cfg.get("lora") or {})
    lora = LoraConfig(r=int(lora_cfg.get("r", 64)), lora_alpha=int(lora_cfg.get("alpha", 128)),
                      lora_dropout=float(lora_cfg.get("dropout", 0.05)),
                      target_modules=lora_targets(lora_cfg),
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)

    tower, projector = vision_parts(cfg)
    frozen = trainable_merger = 0
    for name, p in model.named_parameters():
        role = part_of(name, tower, projector)
        if role == "lm":
            continue
        if role == "projector" and base_cfg.get("patch_merger") == "train":
            p.requires_grad = True
            trainable_merger += p.numel()
        else:
            p.requires_grad = False
            frozen += p.numel()
    if frozen == 0:
        raise RuntimeError("no vision-tower parameters matched %r: the ViT is NOT frozen" % tower)
    if base_cfg.get("patch_merger") == "train" and trainable_merger == 0:
        raise RuntimeError("no projector parameters matched %r: §3 trains it in SFT" % (projector,))
    # LoRA must not have landed on the ViT or the projector.
    for name, p in model.named_parameters():
        if "lora_" in name and part_of(name, tower, projector) != "lm":
            raise RuntimeError("LoRA reached the vision side (%s)" % name)

    if recipe.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    return model, processor, {"frozen_vit": frozen, "trainable_merger": trainable_merger,
                              "trainable": n_train, "total": n_all}


def build_full_model(cfg: Dict[str, Any], model_path: str, device, *, lora: bool = False):
    """FULL fine-tuning: every language-model weight and the patch merger train; the ViT stays
    frozen (as in the LoRA arm, so the two arms differ only in which LM weights move).

    fp32 master weights sharded with FSDP2 across the node's GPUs, bf16 compute
    (MixedPrecisionPolicy), fp32 gradient reduction.  Per GPU: ~4.5 GB params + 4.5 GB grads +
    9 GB Adam state for the 8.9 B model, plus one unsharded bf16 layer at a time.
    """
    import torch                                            # noqa: PLC0415
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

    import torch.distributed as dist                        # noqa: PLC0415
    from torch.distributed.device_mesh import init_device_mesh  # noqa: PLC0415

    recipe = cfg.get("recipe") or {}
    processor = AutoProcessor.from_pretrained(model_path)
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    # The mesh exists BEFORE any rank loads, so ranks can load in waves (recipe.load_waves):
    # each rank holds a full bf16 CPU copy until its units are sharded onto the GPU, and 8 copies
    # of the 27B (440 GB) exceed a 512 GB node.  fully_shard itself issues no collectives.
    mesh = init_device_mesh("cuda", (world,)) if world > 1 else None

    def load_and_shard():
        # Loaded in bf16 (the checkpoint's own dtype) and upcast to fp32 ONE sharding unit at a time
        # below: loading fp32 directly holds a 109 GB copy per rank for the 27B model (8 ranks = most
        # of the node's RAM), and moving it to one GPU before sharding cannot fit at all.
        model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16,
            attn_implementation=recipe.get("attn_implementation", "sdpa"))
        core = model
        if lora:
            # lora_fsdp: the LoRA arm SHARDED like the full arm, for a model whose bf16 copy plus
            # training state does not fit one GPU (Muse-Glimmer-30B, 60 GB).  Base weights are
            # frozen fp32 shards, adapters fp32 -- one dtype per FSDP unit.
            from peft import LoraConfig, get_peft_model     # noqa: PLC0415
            lora_cfg = dict((cfg.get("base_model") or {}).get("lora") or {})
            model = get_peft_model(model, LoraConfig(
                r=int(lora_cfg.get("r", 64)), lora_alpha=int(lora_cfg.get("alpha", 128)),
                lora_dropout=float(lora_cfg.get("dropout", 0.05)),
                target_modules=lora_targets(lora_cfg), task_type="CAUSAL_LM"))
            core = model.get_base_model()
        tower, projector = vision_parts(cfg)
        frozen = trainable_merger = trainable_lm = 0
        for name, prm in model.named_parameters():
            role = part_of(name, tower, projector)
            if role == "lm":
                prm.requires_grad = (not lora) or ("lora_" in name)
                if prm.requires_grad:
                    trainable_lm += prm.numel()
                continue
            if lora and "lora_" in name:
                raise RuntimeError("LoRA reached the vision side (%s)" % name)
            prm.requires_grad = role == "projector"
            if prm.requires_grad:
                trainable_merger += prm.numel()
            else:
                frozen += prm.numel()
        if frozen == 0 or trainable_merger == 0:
            raise RuntimeError("full mode: ViT/projector name matching failed (frozen=%d "
                               "projector=%d, keys %r %r)" % (frozen, trainable_merger, tower,
                                                              projector))
        if recipe.get("gradient_checkpointing", True):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if lora:
                model.enable_input_require_grads()
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        inner = getattr(core, "model", core)
        lm = getattr(inner, "language_model", None)
        vis = getattr(inner, "visual", None) or getattr(inner, "vision_tower", None)
        vis_blocks = getattr(vis, "blocks", None) if vis is not None else None
        if vis_blocks is None and vis is not None:
            vis_blocks = getattr(vis, "layers", None)
        if lm is None or not hasattr(lm, "layers") or vis_blocks is None:
            raise RuntimeError("full mode: expected model.model.language_model.layers and the "
                               "vision tower's blocks/layers in this transformers version")
        # fp32 master weights, upcast per unit; fully_shard moves each unit's shard to this rank's GPU
        for layer in lm.layers:
            layer.float()
            fully_shard(layer, mp_policy=mp, mesh=mesh)
        for block in vis_blocks:
            block.float()
            fully_shard(block, mp_policy=mp, mesh=mesh)
        # embeddings and LM head as their OWN units: left in the root unit they stay gathered from
        # the first forward op to the end of backward (Muse-Glimmer: 2 x 202k x 6656 = 5.4 GB bf16
        # per GPU), which OOMed full SFT on GPU 0 at step 26 (2026-10-09).  Same FQNs, so a DCP
        # checkpoint written with the old wrapping still loads.
        emb = getattr(lm, "embed_tokens", None)
        head = getattr(inner, "lm_head", None) or getattr(core, "lm_head", None)
        if emb is not None and head is not None and head.weight is emb.weight:
            head = None                                         # tied: one parameter, one unit
        for unit in (emb, head):
            if unit is not None:
                unit.float()
                fully_shard(unit, mp_policy=mp, mesh=mesh)
        for prm in model.parameters():                          # the rest: norm, merger
            if not hasattr(prm, "device_mesh") and prm.dtype != torch.float32:
                prm.data = prm.data.float()
        fully_shard(model, mp_policy=mp, mesh=mesh)
        for mod in model.modules():                             # any buffer FSDP left behind
            for bname, buf in list(mod.named_buffers(recurse=False)):
                if buf is not None and buf.device != device:
                    mod.register_buffer(bname, buf.to(device),
                                        persistent=bname not in mod._non_persistent_buffers_set)
        return model, frozen, trainable_merger, trainable_lm

    waves = max(1, min(int(recipe.get("load_waves", 1)), world))
    built = None
    for wave in range(waves):
        if rank % waves == wave:
            built = load_and_shard()
        if world > 1:
            dist.barrier()
    model, frozen, trainable_merger, trainable_lm = built
    return model, processor, {"frozen_vit": frozen, "trainable_merger": trainable_merger,
                              "trainable_lm": trainable_lm,
                              "trainable": trainable_lm + trainable_merger,
                              "total": frozen + trainable_lm + trainable_merger}


def fsdp_modules(model) -> List[Any]:
    try:
        from torch.distributed.fsdp import FSDPModule        # noqa: PLC0415
    except Exception:                                        # pragma: no cover
        return []
    return [m for m in model.modules() if isinstance(m, FSDPModule)]


def export_full(model, processor, out: Path, is_main: bool) -> None:
    """Gather the sharded weights to rank 0 (CPU) and write a plain HF model directory in bf16:
    loadable by from_pretrained, by the evaluator and by the RL stage without FSDP."""
    import torch                                            # noqa: PLC0415
    from torch.distributed.checkpoint.state_dict import (StateDictOptions,  # noqa: PLC0415
                                                         get_model_state_dict)
    sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True,
                                                              cpu_offload=True))
    if is_main:
        sd = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in sd.items()}
        out.mkdir(parents=True, exist_ok=True)
        model.config.torch_dtype = torch.bfloat16
        model.save_pretrained(str(out), state_dict=sd, safe_serialization=True)
        processor.save_pretrained(str(out))


def target_only_loss(model, batch: Dict[str, Any], n_target: int):
    """The causal-LM loss computed from the logits of the TARGET positions only.

    Same value as ``model(**batch).loss`` (token-mean cross-entropy in fp32 over the unmasked
    labels), but the vocabulary projection runs on ``n_target + 1`` positions instead of the
    whole ~4-5k token video prompt: with a 248k vocabulary that is ~12 GB per GPU saved on the
    27B model.
    """
    import torch                                            # noqa: PLC0415
    labels = batch.pop("labels")
    out = model(**batch, logits_to_keep=n_target + 1, use_cache=False)
    logits = out.logits[0, :-1, :].float()                  # position t predicts token t+1
    tgt = labels[0, -n_target:]
    return torch.nn.functional.cross_entropy(logits, tgt, ignore_index=-100)


def dcp_save(model, optim, sched, out_dir: Path, state: Dict[str, Any], is_main: bool,
             world: int) -> None:
    """Resumable checkpoint of a SHARDED run (full / lora_fsdp): every rank writes its own shards
    of the trainable weights and their Adam state (torch.distributed.checkpoint), rank 0 the
    scheduler and the sampler position.  Written to dcp-tmp, then swapped in as dcp-latest, so a
    walltime kill mid-save leaves the previous checkpoint intact.  Frozen weights are not saved:
    they come back from the base model."""
    import torch                                            # noqa: PLC0415
    import torch.distributed as dist                        # noqa: PLC0415
    import torch.distributed.checkpoint as dcp              # noqa: PLC0415
    from torch.distributed.checkpoint.state_dict import (StateDictOptions,  # noqa: PLC0415
                                                         get_state_dict)
    t0 = time.time()
    # Hand the allocator's cached blocks back first: DCP's planning collectives need fresh NCCL
    # buffers, and right after a training step the cache can hold all but a few MB (Muse full SFT,
    # step 3, 2026-10-11: "NCCL WARN Cuda failure 2 'out of memory'" in scatter_object_list).
    torch.cuda.empty_cache()
    msd, osd = get_state_dict(model, optim, options=StateDictOptions(ignore_frozen_params=True))
    tmp = out_dir / "dcp-tmp"
    if is_main and tmp.exists():
        shutil.rmtree(tmp)
    if world > 1:
        dist.barrier()
    dcp.save({"model": msd, "optim": osd}, checkpoint_id=str(tmp))
    if world > 1:
        dist.barrier()
    if is_main:
        torch.save({"sched": sched.state_dict()}, tmp / "sched.pt")
        with open(tmp / "state.json", "w", encoding="utf-8") as f:
            json.dump(dict(state, world=world), f, indent=2)
        latest, old = out_dir / "dcp-latest", out_dir / "dcp-old"
        if old.exists():
            shutil.rmtree(old)
        if latest.exists():
            latest.rename(old)
        tmp.rename(latest)
        if old.exists():
            shutil.rmtree(old)
        logger.info("DCP checkpoint at step %d (%.0f s)", state["step"], time.time() - t0)
    if world > 1:
        dist.barrier()


def _dcp_keys(path: Path, prefix: str) -> set:
    import torch.distributed.checkpoint as dcp              # noqa: PLC0415
    md = dcp.FileSystemReader(str(path)).read_metadata()
    return {k[len(prefix):] for k in md.state_dict_metadata if k.startswith(prefix)}


def dcp_load(model, optim, sched, latest: Path) -> Dict[str, Any]:
    """Restore a :func:`dcp_save` checkpoint into the freshly built sharded model + optimiser
    (any world size: DCP reshards on load)."""
    import torch                                            # noqa: PLC0415
    import torch.distributed.checkpoint as dcp              # noqa: PLC0415
    from torch.distributed.checkpoint.state_dict import (StateDictOptions,  # noqa: PLC0415
                                                         get_state_dict, set_state_dict)
    from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner  # noqa: PLC0415
    opts = StateDictOptions(ignore_frozen_params=True)
    msd, osd = get_state_dict(model, optim, options=opts)
    # partial: a parameter that never received a gradient has no Adam state in the checkpoint
    # (its freshly initialised zeros are kept); every WEIGHT is still required to be present
    dcp.load({"model": msd, "optim": osd}, checkpoint_id=str(latest),
             planner=DefaultLoadPlanner(allow_partial_load=True))
    missing = [k for k in msd if k not in _dcp_keys(latest, "model.")]
    if missing:
        raise RuntimeError("DCP checkpoint %s lacks %d weights, e.g. %s" % (latest, len(missing),
                                                                           missing[:3]))
    # strict=False: the frozen weights are deliberately absent (they come from the base model);
    # every trainable weight was checked above
    set_state_dict(model, optim, model_state_dict=msd, optim_state_dict=osd,
                   options=StateDictOptions(ignore_frozen_params=True, strict=False))
    sched.load_state_dict(torch.load(latest / "sched.pt", map_location="cpu")["sched"])
    with open(latest / "state.json", "r", encoding="utf-8") as f:
        return json.load(f)


def save_sharded_trainable(model, out_dir: Path, state: Dict[str, Any], is_main: bool) -> None:
    """lora_fsdp: gather the TRAINABLE tensors (adapters + projector) from their shards on every
    rank (``full_tensor`` is a collective) and write ``ckpt-latest/trainable.pt`` on rank 0 --
    the same file the LoRA arm writes, so export_qwen3vl merges it the same way."""
    import torch                                            # noqa: PLC0415
    sd = {}
    for k, v in model.named_parameters():
        if v.requires_grad:
            t = v.full_tensor() if hasattr(v, "full_tensor") else v
            sd[k] = t.detach().to("cpu")
    if is_main:
        d = out_dir / "ckpt-latest"
        d.mkdir(parents=True, exist_ok=True)
        torch.save(sd, d / "trainable.pt")
        with open(d / "state.json", "w", encoding="utf-8") as f:
            json.dump(dict(state, sharded_lora=True), f, indent=2)


def trainable_state(model) -> Dict[str, Any]:
    return {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}


def load_trainable_state(model, state: Dict[str, Any]) -> int:
    params = dict(model.named_parameters())
    n = 0
    for k, v in state.items():
        if k in params:
            params[k].data.copy_(v.to(params[k].device, dtype=params[k].dtype))
            n += 1
    return n


# =================================================================================================
# Checkpoints
# =================================================================================================

def save_checkpoint(out_dir: Path, model, optim, sched, state: Dict[str, Any], *,
                    keep_step: bool) -> Path:
    import torch                                            # noqa: PLC0415
    tmp = out_dir / "ckpt-tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    inner = model.module if hasattr(model, "module") else model
    torch.save(trainable_state(inner), tmp / "trainable.pt")
    torch.save({"optim": optim.state_dict(), "sched": sched.state_dict()}, tmp / "optim.pt")
    with open(tmp / "state.json", "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    try:
        inner.save_pretrained(str(tmp / "adapter"))         # the LoRA, loadable by peft alone
    except Exception as exc:                                 # the .pt above is authoritative
        logger.warning("adapter save failed (%s); trainable.pt still holds everything", exc)
    latest = out_dir / "ckpt-latest"
    old = out_dir / "ckpt-old"
    if old.exists():
        shutil.rmtree(old)
    if latest.exists():
        latest.rename(old)
    tmp.rename(latest)
    if old.exists():
        shutil.rmtree(old)
    if keep_step:
        shutil.copytree(latest, out_dir / ("ckpt-step%06d" % state["step"]))
    return latest


# =================================================================================================
# Training
# =================================================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/training/physics_sft_qwen3vl8b.yaml")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--video-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N optimiser steps (smoke)")
    ap.add_argument("--stop-at", type=float, default=0.0,
                    help="unix time: checkpoint and exit before this (the allocation's walltime)")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--find-unused", type=int, default=1)
    ap.add_argument("--sequences-per-step", type=int, default=0, help="override (smoke runs)")
    ap.add_argument("--num-workers", type=int, default=-1, help="override DataLoader workers")
    ap.add_argument("--eval-rows", default=None, help="test rows for in-loop evaluation")
    ap.add_argument("--eval-every", type=int, default=0, help="override evaluation.every_steps")
    args = ap.parse_args(argv)

    import torch                                            # noqa: PLC0415
    import torch.distributed as dist                        # noqa: PLC0415
    from torch.utils.data import DataLoader, Subset         # noqa: PLC0415
    from transformers import get_cosine_schedule_with_warmup  # noqa: PLC0415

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
    is_main = rank == 0
    logging.basicConfig(level=logging.INFO if is_main else logging.WARNING,
                        format="%(asctime)s r" + str(rank) + " %(levelname)s %(message)s")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    recipe = cfg.setdefault("recipe", {})
    if args.sequences_per_step:
        recipe["sequences_per_step"] = args.sequences_per_step
    if args.num_workers >= 0:
        recipe["num_workers"] = args.num_workers
    contract = load_contract()
    out_dir = Path(args.out)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    def stage(msg: str) -> None:
        # Every rank, unbuffered: a multi-node hang is only diagnosable if each rank says where.
        print("[stage r%d %s] %s" % (rank, time.strftime("%H:%M:%S"), msg), flush=True)

    stage("init done, world=%d" % world)
    rows = {r.row_id: r for r in read_rows(Path(args.rows))}
    examples = load_examples(Path(args.rows), Path(args.targets), contract)   # re-parses targets
    dataset = PhysionDataset(examples, rows, Path(args.video_root), cfg.get("video") or {})

    stage("examples ready: %d" % len(dataset))
    model_path = args.model_path or (cfg.get("base_model") or {}).get("path")
    mode = str(recipe.get("mode", "lora"))
    full = mode in ("full", "lora_fsdp")              # both are FSDP2-sharded, neither uses DDP
    lora_fsdp = mode == "lora_fsdp"
    if full:
        if world > 1:
            dist.barrier()
        model, processor, counts = build_full_model(cfg, model_path, device, lora=lora_fsdp)
        stage("model built (FULL, FSDP2)")
    else:
        model, processor, counts = build_model(cfg, model_path, device)
        stage("model built")
    if world > 1 and not full:
        dist.barrier()
        stage("barrier passed, wrapping DDP")
        from torch.nn.parallel import DistributedDataParallel as DDP  # noqa: PLC0415
        model = DDP(model, device_ids=[local], find_unused_parameters=bool(args.find_unused))

    target_logits = bool(recipe.get("target_logits_only", False))
    micro = int(recipe.get("micro_batch", 1))
    accum = max(1, int(recipe.get("sequences_per_step", 64)) // (micro * world))
    epochs = int(recipe.get("epochs", 2))
    per_rank = int(math.ceil(len(dataset) / float(world)))
    steps_per_epoch = max(1, per_rank // accum)
    total_steps = steps_per_epoch * epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=float(recipe.get("lr", 1e-4)),
                              weight_decay=float(recipe.get("weight_decay", 0.0)),
                              foreach=False if full else None)
    sched = get_cosine_schedule_with_warmup(
        optim, int(float(recipe.get("warmup_ratio", 0.03)) * total_steps), total_steps)

    # -- resume ---------------------------------------------------------------------------------
    state = {"step": 0, "epoch": 0, "micro_in_epoch": 0, "seen": 0}
    latest = out_dir / "ckpt-latest"
    dcp_latest = out_dir / "dcp-latest"
    if full and dcp_latest.exists():
        state.update(dcp_load(model, optim, sched, dcp_latest))
        prev_world = int(state.get("world", world))
        if prev_world != world:
            state["micro_in_epoch"] = int(state["micro_in_epoch"]) * prev_world // world
        if is_main:
            logger.info("resumed (DCP) from %s: step %d epoch %d micro %d", dcp_latest,
                        state["step"], state["epoch"], state["micro_in_epoch"])
    if latest.exists() and not full:
        inner = model.module if hasattr(model, "module") else model
        n = load_trainable_state(inner, torch.load(latest / "trainable.pt", map_location="cpu"))
        opt = torch.load(latest / "optim.pt", map_location="cpu")
        optim.load_state_dict(opt["optim"])
        sched.load_state_dict(opt["sched"])
        with open(latest / "state.json", "r", encoding="utf-8") as f:
            state.update(json.load(f))
        prev_world = int(state.get("world", world))
        if prev_world != world:
            # The epoch order is one global permutation; rank r takes positions r, r+W, ...
            # After m micro-steps on W ranks the first m*W positions are done, so on W' ranks
            # the run continues at micro m*W // W'.
            state["micro_in_epoch"] = int(state["micro_in_epoch"]) * prev_world // world
        if is_main:
            logger.info("resumed from %s: step %d epoch %d micro %d (%d tensors)",
                        latest, state["step"], state["epoch"], state["micro_in_epoch"], n)

    stamp = {"config": args.config, "model_path": model_path, "world": world, "accum": accum,
             "examples": len(dataset), "steps_per_epoch": steps_per_epoch,
             "total_steps": total_steps, "contract": contract_version(),
             "prompt": prompt_version(), "counts": counts, "started": time.time()}
    if is_main:
        with open(out_dir / "run.json", "w", encoding="utf-8") as f:
            json.dump(stamp, f, indent=2)
        logger.info("run: %s", json.dumps(stamp))

    stage("ddp + optimiser ready")
    collate = make_collate(processor, max_tokens=args.max_tokens)

    # -- in-loop TEST evaluation ---------------------------------------------------------------
    ev_cfg = cfg.get("evaluation") or {}
    eval_rows = read_rows(Path(args.eval_rows or ev_cfg["rows"])) if (
        args.eval_rows or ev_cfg.get("rows")) else []
    eval_every = int(args.eval_every or ev_cfg.get("every_steps") or 0)
    test_log = out_dir / "test_log.jsonl"

    def run_eval(step: int, tag: str) -> None:
        """Every rank answers its shard of the test rows with the CURRENT weights; rank 0
        scores the union.  Checkpointing is switched off for generation (it would disable the
        KV cache) and back on afterwards."""
        if not eval_rows:
            return
        from scripts.physion.eval_tasks import score                    # noqa: PLC0415
        from training.physics.infer_qwen3vl import generate_rows         # noqa: PLC0415
        inner = model.module if hasattr(model, "module") else model
        t_ev = time.time()
        stage("eval %s at step %d: %d rows" % (tag, step, len(eval_rows)))
        model.eval()
        inner.gradient_checkpointing_disable()
        shards = fsdp_modules(model) if full else []
        # Gather EVERY shard explicitly, on every rank, in the same order, BEFORE any rank starts
        # generating.  Lazy gathering let a slow rank issue an FSDP all-gather while fast ranks
        # were already in all_gather_object; the two collectives paired up, the object size came
        # back as garbage ("allocate more than 1EB") and the run died at its first eval.
        for m in shards:
            m.set_reshard_after_forward(False, recurse=False)
        for m in shards:
            m.unshard()
        try:
            recs = generate_rows(inner, processor, eval_rows[rank::world],
                                 video_root=Path(args.video_root),
                                 video_cfg=cfg.get("video") or {}, contract=contract,
                                 device=device, log_every=0)
        finally:
            if world > 1 and shards:
                dist.barrier()               # nobody reshards (or gathers results) mid-generation
            for m in shards:
                m.reshard()
                m.set_reshard_after_forward(True, recurse=False)
            inner.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            model.train()
        gathered = [None] * world
        if world > 1:
            dist.all_gather_object(gathered, recs)
        else:
            gathered = [recs]
        if is_main:
            preds = {r["row_id"]: r.get("output", "") for part in gathered for r in part}
            res = score(eval_rows, preds, contract)
            rec = {"step": step, "tag": tag, "seen": int(state["seen"]),
                   "eval_seconds": round(time.time() - t_ev, 1),
                   "headline": res["headline"], "all": res.get("all", {}),
                   "by_cell": {k: v for k, v in res.items()
                               if k not in ("all", "headline")}}
            with open(test_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            with open(out_dir / ("test_predictions.step%06d.jsonl" % step), "w",
                      encoding="utf-8") as f:
                for part in gathered:
                    for r in part:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
            logger.info("TEST step %d (%s): %s", step, tag, json.dumps(res["headline"]))
        if world > 1:
            dist.barrier()

    if eval_rows and ev_cfg.get("at_start", True) and int(state["step"]) == 0:
        run_eval(0, "base")          # LoRA B = 0 and the merger untouched: the base model
    log_path = out_dir / "train_log.jsonl"
    save_every = int(recipe.get("save_every_steps", 50))
    log_every = int(recipe.get("log_every_steps", 5))
    seed = int(recipe.get("seed", 0))
    model.train()
    t_start = time.time()
    stop_reason = "done"

    running: Dict[str, List[float]] = {}
    loss_acc = torch.zeros(2, device=device)                 # [sum loss, count]
    skipped = 0
    for epoch in range(int(state["epoch"]), epochs):
        order = epoch_indices(len(dataset), seed=seed, epoch=epoch, rank=rank, world=world)
        start_micro = int(state["micro_in_epoch"]) if epoch == int(state["epoch"]) else 0
        loader = DataLoader(Subset(dataset, order[start_micro:]), batch_size=1, shuffle=False,
                            num_workers=int(recipe.get("num_workers", 6)), collate_fn=collate,
                            prefetch_factor=2, persistent_workers=False)
        micro_i = start_micro
        optim.zero_grad(set_to_none=True)
        it = iter(loader)
        last_good = None
        while True:
            try:
                batch = next(it)
            except StopIteration:
                break
            # A broken clip must neither kill 16 GPUs nor be SKIPPED: a rank that skips its
            # sync micro-step never enters the all-reduce and every other rank hangs.  It
            # re-runs the previous good batch at zero loss instead, so the collective schedule
            # is identical on every rank.
            zero = 0.0
            if "skip" in batch:
                skipped += 1
                logger.warning("bad sample (weight 0): %s", batch["skip"])
                with open(out_dir / ("bad_samples.r%d.txt" % rank), "a", encoding="utf-8") as f:
                    f.write(batch["skip"] + chr(10))
                if last_good is None:
                    micro_i += 1
                    if (micro_i % accum) == 0 and world > 1:
                        raise RuntimeError("first batch of a sync window is bad; cannot "
                                           "substitute (see bad_samples.*)")
                    continue
                batch = dict(last_good)
            else:
                zero = 1.0
                last_good = dict(batch)
            weight = batch.pop("weight").to(device) * zero
            schema = batch.pop("schema_id")
            batch.pop("row_id")
            n_target = int(batch.pop("n_target"))
            batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}
            sync = ((micro_i + 1) % accum == 0)
            if full:
                # Reduce-scatter EVERY micro-step: skipping it would make each GPU accumulate an
                # unsharded fp32 gradient (~35 GB) -- far costlier than ~0.1 s of NVLink traffic.
                ctx = _nullcontext()
            else:
                ctx = model.no_sync() if (world > 1 and not sync) else _nullcontext()
            with ctx:
                if target_logits:
                    raw = target_only_loss(model, batch, n_target)
                else:
                    raw = model(**batch).loss
                loss = raw * weight.mean()
                (loss / accum).backward()
            loss_acc[0] += float(raw.detach())
            loss_acc[1] += 1
            running.setdefault(schema, []).append(float(raw.detach()))
            micro_i += 1
            if not sync:
                continue

            torch.nn.utils.clip_grad_norm_(params, float(recipe.get("max_grad_norm", 1.0)))
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            state.update(step=int(state["step"]) + 1, epoch=epoch, micro_in_epoch=micro_i,
                         seen=int(state["seen"]) + accum * world, world=world)

            if state["step"] % log_every == 0:
                if world > 1:
                    dist.all_reduce(loss_acc)
                mean = float(loss_acc[0] / max(1.0, float(loss_acc[1])))
                loss_acc.zero_()
                if is_main:
                    rec = {"step": state["step"], "epoch": epoch, "loss": round(mean, 4),
                           "lr": sched.get_last_lr()[0], "seen": state["seen"],
                           "elapsed_s": round(time.time() - t_start, 1), "skipped_r0": skipped,
                           "by_schema_r0": {k: round(sum(v) / len(v), 4)
                                            for k, v in running.items()}}
                    running = {}
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    logger.info("step %d/%d loss %.4f lr %.2e", state["step"], total_steps,
                                mean, rec["lr"])

            deadline = bool(args.stop_at) and time.time() > args.stop_at
            if world > 1:
                flag = torch.tensor([1.0 if deadline else 0.0], device=device)
                dist.all_reduce(flag)                      # every rank stops at the same step
                deadline = bool(flag.item() > 0)
            done = args.max_steps and state["step"] >= args.max_steps
            if eval_every and state["step"] % eval_every == 0 and not deadline:
                run_eval(int(state["step"]), "periodic")
            if full and done:
                if lora_fsdp:
                    save_sharded_trainable(model, out_dir, state, is_main)
                else:
                    export_full(model, processor, out_dir / "final_model", is_main)
                stage("exported model at step %d" % state["step"])
            first_save = int(recipe.get("first_save_step", 0))
            if full and not done and (deadline or state["step"] % save_every == 0
                                      or state["step"] == first_save):
                dcp_save(model, optim, sched, out_dir, state, is_main, world)
                stage("DCP checkpoint at step %d" % state["step"])
            if not full and (state["step"] % save_every == 0 or deadline or done):
                if is_main:
                    save_checkpoint(out_dir, model, optim, sched, state,
                                    keep_step=(state["step"] % (save_every * 4) == 0))
                    logger.info("checkpoint at step %d", state["step"])
                if world > 1:
                    dist.barrier()
            if deadline:
                stop_reason = "stop_at"
                break
            if done:
                stop_reason = "max_steps"
                break
        if stop_reason != "done":
            break
        state.update(epoch=epoch + 1, micro_in_epoch=0)

    if stop_reason == "done" and ev_cfg.get("at_end", True) and eval_every and \
            int(state["step"]) % eval_every != 0:
        run_eval(int(state["step"]), "final")
    if full and stop_reason == "done":
        if lora_fsdp:
            save_sharded_trainable(model, out_dir, state, is_main)
        else:
            export_full(model, processor, out_dir / "final_model", is_main)
    if is_main:
        if stop_reason == "done" and not full:
            save_checkpoint(out_dir, model, optim, sched, state, keep_step=True)
            inner = model.module if hasattr(model, "module") else model
            inner.save_pretrained(str(out_dir / "final_adapter"))
        with open(out_dir / "run.json", "r", encoding="utf-8") as f:
            stamp = json.load(f)
        stamp.update(finished=time.time(), stop_reason=stop_reason, final_state=state)
        with open(out_dir / "run.json", "w", encoding="utf-8") as f:
            json.dump(stamp, f, indent=2)
        logger.info("stopped: %s at step %d", stop_reason, state["step"])
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


class _nullcontext:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    raise SystemExit(main())
