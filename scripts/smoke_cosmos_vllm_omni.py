#!/usr/bin/env python
"""
vLLM-Omni + Cosmos3-Super smoke test (checkpoint G).

Exercises the vllm-omni >= 0.22 API DIRECTLY (not through
VLLMOmniBackend) so engine/API drift is diagnosed in isolation before
any repo plumbing is blamed. Three stages, each gated on the previous:

  1. import  — vllm_omni (or legacy vllm.omni) imports and reports
               its version + any Cosmos registrations it exposes.
  2. engine  — Omni engine instantiates on the local weights with
               the requested tensor parallelism.
  3. generate — one short text+frame-conditioned video decodes and
               saves to outputs/test_results/smoke_cosmos_vllm_omni.mp4.

Run on an ALLOCATED GPU node. Defaults exercise the official 8-GPU
Super topology (CFG=2 x Ulysses=4, HSDP shard 8, TP=1):

    conda activate vewom_cosmos
    export HF_HUB_OFFLINE=1
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
        python scripts/smoke_cosmos_vllm_omni.py \
        [--model-path .../WEIGHTS/cosmos3_super] [--stage import]

--stage import is safe on the login node (no GPU). Use --no-hsdp /
--cfg-parallel 0 --ulysses 0 --tp N for reduced-GPU debugging only —
that configuration is NOT the production deployment.
"""

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

OUTPUT_PATH = REPO_ROOT / "outputs" / "test_results" / \
    "smoke_cosmos_vllm_omni.mp4"


def stage_import():
    print("=" * 70)
    print("STAGE 1: import")
    print("=" * 70)
    omni_cls = None
    try:
        import vllm_omni
        print(f"  vllm_omni {getattr(vllm_omni, '__version__', '?')} "
              f"(top-level package)")
        omni_cls = getattr(vllm_omni, "Omni", None)
    except ImportError as e:
        print(f"  top-level vllm_omni not importable ({e}); trying legacy "
              f"vllm.omni ...")
        from vllm.omni import Omni as omni_cls  # noqa: N813
        print("  legacy vllm.omni import OK")

    try:
        import vllm
        print(f"  vllm {vllm.__version__}")
    except ImportError:
        print("  vllm not importable (may be fine if vllm_omni vendors it)")

    # Surface whatever Cosmos registration the installed build exposes —
    # this is the string that belongs in generation_pragya.yaml's
    # vllm_omni.model_classes.cosmos3_super.
    try:
        import vllm_omni as vo
        root = Path(vo.__file__).parent
        hits = []
        for py in root.rglob("*.py"):
            try:
                text = py.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if "cosmos" in text.lower():
                hits.append(str(py.relative_to(root)))
        print(f"  files mentioning 'cosmos' ({len(hits)}):")
        for h in hits[:20]:
            print(f"    {h}")
    except Exception as e:  # noqa: BLE001
        print(f"  cosmos registration scan failed: {e}")

    if omni_cls is None:
        sys.exit("FAIL: no Omni engine class found.")
    print("STAGE 1 PASS")
    return omni_cls


def stage_engine(omni_cls, model_path: str, tp: int,
                 cfg_parallel: int = 0, ulysses: int = 0,
                 use_hsdp: bool = False, hsdp_shard: int = 0):
    print("=" * 70)
    print(f"STAGE 2: engine init (tp={tp}, cfg_parallel={cfg_parallel}, "
          f"ulysses={ulysses}, hsdp={use_hsdp}/{hsdp_shard})")
    print("=" * 70)
    kwargs = dict(
        model=model_path,
        model_class_name="Cosmos3OmniDiffusersPipeline",
        flow_shift=10.0,
        init_timeout=1800,
    )
    if cfg_parallel or ulysses or use_hsdp:
        # 0.26 contract: topology goes into DiffusionParallelConfig
        # passed as parallel_config= (NOT flat Omni kwargs).
        from vllm_omni.diffusion.data import DiffusionParallelConfig
        pc_fields = {"tensor_parallel_size": tp}
        if cfg_parallel:
            pc_fields["cfg_parallel_size"] = cfg_parallel
        if ulysses:
            pc_fields["ulysses_degree"] = ulysses
        if use_hsdp:
            pc_fields["use_hsdp"] = True
            if hsdp_shard:
                pc_fields["hsdp_shard_size"] = hsdp_shard
        kwargs["parallel_config"] = DiffusionParallelConfig(**pc_fields)
    else:
        kwargs["tensor_parallel_size"] = tp
    # NO minimal-constructor fallback: the env is pinned to vllm-omni
    # 0.26, so a TypeError here IS the diagnosis this smoke exists to
    # surface (a silent retry would hide the topology/class error and
    # test a configuration production never uses).
    engine = omni_cls(**kwargs)
    print("STAGE 2 PASS")
    return engine


def stage_generate(engine, width: int, height: int):
    print("=" * 70)
    print("STAGE 3: conditioned generation")
    print("=" * 70)
    from PIL import Image

    from models.vid_gen.vllm_omni_backend import (
        VLLMOmniBackend,
        _build_sampling_params,
        _unwrap_output,
        normalize_output_frames,
    )

    from models.vid_gen.cosmos3_prompt import (
        build_json_prompt,
        load_model_yaml_defaults,
    )

    # Mirror the PRODUCTION backend exactly: structured JSON prompt,
    # yaml-driven conditioning indexes, template suppression, and
    # frame_rate — so the smoke validates what experiments will run.
    cond_idx = list(
        load_model_yaml_defaults().get("condition_latent_indexes")
        or [0, 1]
    )
    cond_px = max(cond_idx) * 4 + 1
    frames = [
        Image.new("RGB", (width, height), (128 + 10 * i,) * 3)
        for i in range(cond_px)
    ]
    # num_frames is the TOTAL output (conditioning occupies the head):
    # cond_px + 28 new, snapped to the 4k+1 grid.
    total = cond_px + 28
    total += (4 - (total - 1) % 4) % 4
    prompt = {
        "prompt": build_json_prompt(
            "The gray scene slowly brightens.",
            width=width, height=height, fps=24.0,
            duration_s=total / 24.0,
        ),
        "multi_modal_data": {"video": frames},
    }
    params = _build_sampling_params(
        height=height, width=width, num_frames=total,
        fps=24.0, frame_rate=24.0,
        num_inference_steps=10, guidance_scale=6.0, seed=42,
        extra_args={
            "condition_frame_indexes_vision": cond_idx,
            "condition_video_keep": "last",
            "use_resolution_template": False,
            "use_duration_template": False,
            # Official Super recipe (vLLM default 512 truncates the
            # structured JSON prompts).
            "max_sequence_length": 4096,
        },
    )

    try:
        result = engine.generate(prompt, params)
    except TypeError as e:
        # Retry the legacy keyword form ONLY for a signature-level
        # mismatch (mirrors the production backend's filter) — a
        # TypeError from inside the model must surface.
        msg = str(e)
        if "multi_modal_data" not in msg and "prompt" not in msg \
                and "unexpected keyword" not in msg \
                and "positional argument" not in msg:
            raise
        result = engine.generate(
            {"prompt": prompt["prompt"]}, params,
            multi_modal_data={"video": frames},
        )
    output = _unwrap_output(result)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    VLLMOmniBackend._save_output_video(output, str(OUTPUT_PATH), fps=24)
    print(f"  saved: {OUTPUT_PATH}")
    frames = normalize_output_frames(output)
    if frames is None:
        sys.exit(f"FAIL: output not normalizable to a frame list "
                 f"({type(output).__name__}) — the production backend "
                 f"would reject this form too.")
    print(f"  frames returned: {len(frames)} "
          f"(expect {total} total incl. {cond_px} cond echo)")
    if len(frames) != total:
        sys.exit(f"FAIL: expected {total} total frames, got "
                 f"{len(frames)} — frame accounting contract violated.")
    print("STAGE 3 PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--tp", type=int, default=1)
    # Official Super 8-GPU topology: --cfg-parallel 2 --ulysses 4
    # --use-hsdp --hsdp-shard 8 (recipe defaults below fit 8 GPUs).
    parser.add_argument("--cfg-parallel", type=int, default=2)
    parser.add_argument("--ulysses", type=int, default=4)
    parser.add_argument("--use-hsdp", action="store_true", default=True)
    parser.add_argument("--no-hsdp", dest="use_hsdp",
                        action="store_false")
    parser.add_argument("--hsdp-shard", type=int, default=8)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--stage", choices=["import", "engine", "all"],
                        default="all",
                        help="'import' is login-node safe (no GPU).")
    args = parser.parse_args()

    omni_cls = stage_import()
    if args.stage == "import":
        return

    model_path = args.model_path
    if model_path is None:
        from configs import resolve_model_path
        model_path = str(resolve_model_path("cosmos3_super"))
    print(f"model path: {model_path}")
    if not os.path.isdir(model_path):
        sys.exit(f"FAIL: weights dir missing: {model_path}")

    engine = stage_engine(
        omni_cls, model_path, args.tp,
        cfg_parallel=args.cfg_parallel, ulysses=args.ulysses,
        use_hsdp=args.use_hsdp, hsdp_shard=args.hsdp_shard,
    )
    try:
        if args.stage == "engine":
            return
        stage_generate(engine, args.width, args.height)
        print("\nALL STAGES PASS — vllm-omni is enabled for "
              "cosmos3_super.")
    finally:
        # Shut down worker processes so they never outlive the smoke.
        for meth in ("close", "shutdown"):
            fn = getattr(engine, meth, None)
            if callable(fn):
                try:
                    fn()
                except Exception as e:  # noqa: BLE001
                    print(f"  engine.{meth}() failed: {e}")
                break


if __name__ == "__main__":
    main()
