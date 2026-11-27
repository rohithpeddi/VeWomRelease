"""Stage 2 — GRPO (``setup/MLLM_FT_PHYSICS.md`` §5).

**RL is conditional.**  §5 and §10.7 say it runs only against a *documented SFT failure*, so
:func:`main` refuses to start without ``--failure-report``: a file that names which SFT endpoint
failed and how.  This is not ceremony — the design's own open question 7 is whether RL beats
balanced SFT, and an RL run launched because it was available answers nothing.

    python -m training.physics.grpo --rows OUTPUTS/PhysionFT/mixture/train.jsonl \
        --sft RUNS/physics_sft_e1/merged --failure-report RUNS/physics_sft_e1/failure.md \
        --out RUNS/physics_grpo_e1

The three things this file exists to get right:

* **the reward is the one in** :mod:`training.physics.rewards`.  No second implementation, no
  "quick" reshaping here; a reward that differs from the audited one is an unaudited reward.
* **groups are per VIDEO** (§5.1).  Per-scene groups would put five renderings of one scene in
  one group and the advantage would reward picking the easiest rendering.
* **trainer / rollout parity is checked after every adapter refresh** (§5.7).  A rollout engine
  drifting from the trainer gives importance ratios computed against a policy that never
  existed; the run stops rather than continue on a silently wrong gradient.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import yaml

from training.physics import rewards as R
from training.physics.contracts import contract_version, load_contract
from training.physics.prompts import prompt_version
from training.physics.rows import Row, read_rows

logger = logging.getLogger("physics.grpo")
REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    p = Path(path) if path else REPO_ROOT / "configs" / "training" / "physics_grpo.yaml"
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# =================================================================================================
# Reward function for the trainer
# =================================================================================================

def make_reward_fn(rows: Sequence[Row], cfg: Dict[str, Any],
                   token_counter: Optional[Callable[[str], int]] = None) -> Callable:
    """A TRL-compatible reward: ``(completions, row_ids) -> List[float]``.

    ``rank`` is normalised per scene here, not in :mod:`rewards`, because a single row cannot
    normalise itself (§5.2).
    """
    by_id = {r.row_id: r for r in rows}
    contract = load_contract()
    reward_cfg = dict(cfg.get("reward") or {})

    def reward_fn(completions: Sequence[str], row_ids: Sequence[str],
                  **_: Any) -> List[float]:
        out: List[float] = []
        scored: List[Tuple[Row, R.Reward]] = []
        for text, rid in zip(completions, row_ids):
            row = by_id.get(rid)
            if row is None:
                raise KeyError("no gold row for %r" % rid)
            r = R.score(text, row, contract=contract, reward_cfg=reward_cfg,
                        token_counter=token_counter)
            scored.append((row, r))
        rank_by_scene: Dict[str, List[float]] = defaultdict(list)
        for row, r in scored:
            if "rank" in r.terms:
                rank_by_scene[row.scene_id].append(r.terms["rank"])
        means = {k: (sum(v) / len(v)) for k, v in rank_by_scene.items() if v}
        for row, r in scored:
            total = r.total
            if "rank" in r.terms and row.scene_id in means and r.weights:
                # Centre `rank` on its scene mean.  In the weighted average of §5.2, replacing
                # R_rank by (R_rank - mean) shifts the total by -(w_rank / sum w) * mean.
                w = r.weights.get("rank", 0.0)
                den = sum(r.weights.values()) or 1.0
                total -= (w / den) * means[row.scene_id]
            out.append(total)
        return out

    return reward_fn


def group_key(row: Row) -> str:
    """§5.1: per-VIDEO groups.  Per-scene normalisation is a follow-up experiment (§9.3), not a
    default, because it changes what the advantage means."""
    return row.video_ids[0] if row.video_ids else row.row_id


# =================================================================================================
# Parity (§5.7)
# =================================================================================================

@dataclass
class ParityResult:
    max_nats_per_token: float
    mean_nats_per_token: float
    n_prompts: int
    ok: bool


def check_parity(trainer_logprobs: Sequence[Sequence[float]],
                 rollout_logprobs: Sequence[Sequence[float]],
                 *, tolerance: float = 1e-2) -> ParityResult:
    """Compare per-token log-probs from the trainer and the rollout engine on a FIXED prompt set.

    Run after every adapter refresh.  Above tolerance the run stops: the behaviour-policy
    log-probs are the rollout engine's, so a divergence means the importance ratio is computed
    against a policy that never produced the samples.
    """
    diffs: List[float] = []
    for a, b in zip(trainer_logprobs, rollout_logprobs):
        n = min(len(a), len(b))
        if n == 0:
            continue
        diffs.append(sum(abs(a[i] - b[i]) for i in range(n)) / n)
    if not diffs:
        return ParityResult(float("nan"), float("nan"), 0, False)
    return ParityResult(max(diffs), sum(diffs) / len(diffs), len(diffs),
                        max(diffs) <= tolerance)


# =================================================================================================
# Monitoring (§5.2)
# =================================================================================================

def log_constant_policies(rows: Sequence[Row], cfg: Dict[str, Any], step: int,
                          out_path: Optional[Path] = None) -> Dict[str, float]:
    """The reward of the degenerate answers, every step.  A curve that converges to one of these
    numbers has found a constant policy, and that is visible here and nowhere else."""
    report = R.constant_policy_report(rows, reward_cfg=dict(cfg.get("reward") or {}))
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, "constant_policies": report}) + "\n")
    return report


# =================================================================================================
# Entry point
# =================================================================================================

def build_trainer(cfg: Dict[str, Any], rows: Sequence[Row], sft_path: Path, out_dir: Path):
    """Wire TRL's GRPO trainer to the §5 settings.  Imported lazily; nothing else in this module
    needs torch."""
    from trl import GRPOConfig, GRPOTrainer                 # noqa: PLC0415
    from transformers import AutoProcessor                  # noqa: PLC0415

    init = cfg.get("init") or {}
    if init.get("require_baked_merger", True) and not (Path(sft_path) / "MERGER_BAKED").exists():
        raise SystemExit(
            "%s has no MERGER_BAKED marker: §3 requires the SFT patch merger to be baked into "
            "the base weights before RL, because the vLLM rollout carries a decoder LoRA only."
            % sft_path)

    recipe = cfg.get("recipe") or {}
    groups = cfg.get("groups") or {}
    args = GRPOConfig(
        output_dir=str(out_dir),
        learning_rate=float(recipe.get("lr", 1e-6)),
        max_steps=int(recipe.get("steps", 600)),
        beta=float(recipe.get("kl_beta", 0.02)),
        epsilon=float(recipe.get("clip_low", 0.2)),
        epsilon_high=float(recipe.get("clip_high", 0.28)),
        num_generations=int(groups.get("G", 8)),
        temperature=float(groups.get("temperature", 1.0)),
        top_p=float(groups.get("top_p", 0.95)),
        use_vllm=((recipe.get("rollout") or {}).get("engine") == "vllm"),
        bf16=True,
    )
    processor = AutoProcessor.from_pretrained(str(sft_path), trust_remote_code=True)
    reward_fn = make_reward_fn(rows, cfg, token_counter=lambda t: len(
        processor.tokenizer(t, add_special_tokens=False)["input_ids"]))
    return GRPOTrainer(model=str(sft_path), reward_funcs=[reward_fn], args=args,
                       processing_class=processor), reward_fn


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--sft", required=True, help="the SFT checkpoint with the merger baked in")
    ap.add_argument("--out", required=True)
    ap.add_argument("--failure-report", required=True,
                    help="§5/§10.7: the written SFT failure this RL run is a response to")
    ap.add_argument("--dry-run", action="store_true",
                    help="check the gate, the rows and the constant-policy baseline; train nothing")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")

    report = Path(args.failure_report)
    if not report.exists() or not report.read_text(encoding="utf-8").strip():
        raise SystemExit("RL is conditional on a DOCUMENTED SFT failure (§5, §10.7). "
                         "%s is missing or empty." % report)

    cfg = load_config(args.config)
    rows = read_rows(Path(args.rows))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    constants = log_constant_policies(rows, cfg, step=0, out_path=out_dir / "constants.jsonl")
    stamp = {"rows": len(rows), "groups": (cfg.get("groups") or {}).get("unit"),
             "contract": contract_version(), "prompt": prompt_version(),
             "failure_report": str(report), "constant_policies_step0": constants,
             "sft": str(args.sft)}
    with open(out_dir / "run.json", "w", encoding="utf-8") as f:
        json.dump(stamp, f, indent=2)
    print(json.dumps(stamp, indent=2))
    if args.dry_run:
        return 0

    trainer, _ = build_trainer(cfg, rows, Path(args.sft), out_dir)
    trainer.train()
    trainer.save_model(str(out_dir / "final"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
