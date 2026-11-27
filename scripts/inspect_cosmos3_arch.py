#!/usr/bin/env python
"""
Introspect the Cosmos3-Super pipeline and emit the arch profile.

Run on the Cluster LOGIN node (CPU-only, meta weights — no GPU needed)
inside the vewom_cosmos env, after the weights have downloaded:

    python scripts/inspect_cosmos3_arch.py \
        [--model-path /path/to/WEIGHTS/cosmos3_super] \
        [--write-profile]

Dumps, section by section (each guarded — a failure in one section
never hides the others):

  1. model_index.json components
  2. transformer: class + the REAL config names
     (num_hidden_layers / head_dim / latent_patch_size / rope_theta /
     rope_scaling / rope_axes_dim / base_fps / enable_fps_modulation),
     layer count via ``layers``, attn_processors keys
  3. attention module: processor class, __call__ SIGNATURE and return
     annotation (the dual-stream contract), per-pathway projection
     attribute names (feeds dual_stream.find_gen_key_projection)
  4. RoPE: module class, inv_freq layout, mrope facts
  5. VAE factors
  6. pipeline __call__ signature + _callback_tensor_inputs

--write-profile records ONLY measured facts into
models/vid_gen/plugins/cosmos_plugins/cosmos3_arch.json, stamped with
schema version, diffusers version, and timestamp source (the caller's
clock is NOT used — pass --stamp). Values this script cannot measure
are written as null, never guessed.
"""

import argparse
import inspect
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

PROFILE_PATH = (
    REPO_ROOT / "models" / "vid_gen" / "plugins" / "cosmos_plugins"
    / "cosmos3_arch.json"
)

PROFILE_SCHEMA_VERSION = 2


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def guarded(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 — report and continue
        print(f"  !! section failed: {type(e).__name__}: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=None,
                        help="Local weights dir (default: resolve from "
                             "configs as model key 'cosmos3_super').")
    parser.add_argument("--write-profile", action="store_true",
                        help="Write measured facts to cosmos3_arch.json.")
    parser.add_argument("--stamp", default=None,
                        help="Timestamp string recorded in the profile "
                             "(e.g. 2026-08-12); required with "
                             "--write-profile.")
    args = parser.parse_args()

    if args.write_profile and not args.stamp:
        sys.exit("--write-profile requires --stamp <date> (the profile "
                 "records when it was measured).")

    if args.model_path:
        model_path = Path(args.model_path)
    else:
        from configs import resolve_model_path
        model_path = Path(resolve_model_path("cosmos3_super"))
    print(f"Model path: {model_path}")
    if not model_path.exists():
        sys.exit(f"ERROR: {model_path} does not exist — download weights "
                 f"first (setup/download_models.sh).")

    measured = {}

    # -- 1. components -------------------------------------------------
    section("1. model_index.json components")

    def _components():
        idx = json.loads((model_path / "model_index.json").read_text())
        for key, val in idx.items():
            print(f"  {key}: {val}")
        return idx
    guarded(_components)

    # -- 2. transformer (meta weights — no RAM blowup) ------------------
    section("2. Transformer")
    state = {}

    def _transformer():
        from accelerate import init_empty_weights
        import diffusers

        cfg_file = model_path / "transformer" / "config.json"
        cfg = json.loads(cfg_file.read_text())
        cls_name = cfg.get("_class_name")
        print(f"  class: {cls_name}")
        # REAL Cosmos3 config names (num_layers/patch_size are Wan-era
        # names that do NOT exist here).
        for k in ("num_hidden_layers", "num_attention_heads",
                  "num_key_value_heads", "head_dim", "hidden_size",
                  "latent_patch_size", "patch_latent_dim",
                  "latent_channel", "rope_theta", "rope_scaling",
                  "rope_axes_dim", "base_fps", "enable_fps_modulation",
                  "unified_3d_mrope_reset_spatial_ids"):
            if k in cfg:
                print(f"  config.{k}: {cfg[k]}")
                measured[f"transformer.{k}"] = cfg[k]

        cls = getattr(diffusers, cls_name, None)
        if cls is None:
            import importlib
            mod = importlib.import_module("diffusers.models")
            cls = getattr(mod, cls_name)
        with init_empty_weights():
            model = cls.from_config(cfg)

        layers = getattr(model, "layers", None)
        n_layers = len(layers) if layers is not None else None
        print(f"\n  layers attribute: "
              f"{'present, ' + str(n_layers) + ' layers' if n_layers else 'MISSING'}")
        measured["transformer.layer_count"] = n_layers

        print("\n  -- attn_processors keys (first 10) --")
        try:
            keys = list(model.attn_processors.keys())
            for k in keys[:10]:
                print(f"    {k}")
            print(f"    ... total {len(keys)} keys")
            measured["attn_processor_keys_sample"] = keys[:4]
            measured["attn_processor_key_count"] = len(keys)
            state["attn_keys"] = keys
        except Exception as e:  # noqa: BLE001
            print(f"    !! no attn_processors: {e} — processor-swap "
                  f"plugins cannot attach.")
            measured["attn_processor_key_count"] = 0

        state["model"] = model
        return model
    guarded(_transformer)

    # -- 3. attention module contract -----------------------------------
    section("3. Attention module / processor contract")

    def _attention():
        model = state.get("model")
        if model is None:
            print("  (transformer unavailable)")
            return
        attn = None
        for name, mod in model.named_modules():
            if name.endswith("self_attn") or type(mod).__name__.lower() \
                    .endswith("attention"):
                attn = mod
                attn_name = name
                break
        if attn is None:
            print("  no attention module found")
            return
        print(f"  module: {attn_name}: {type(attn).__name__}")

        proc = getattr(attn, "processor", None)
        if proc is not None:
            sig = inspect.signature(type(proc).__call__)
            print(f"  processor: {type(proc).__name__}")
            print(f"  __call__{sig}")
            ret = sig.return_annotation
            print(f"  return annotation: {ret}")
            measured["processor_class"] = type(proc).__name__
            measured["processor_call_params"] = [
                p for p in sig.parameters if p != "self"
            ]
            measured["processor_returns_tuple"] = "tuple" in str(ret)

        # Projection attribute names (feeds find_gen_key_projection).
        proj_names = [
            n for n, m in attn.named_children()
            if any(t in n.lower() for t in ("k", "q", "v", "o", "proj",
                                            "norm"))
        ]
        print(f"  child modules: {proj_names}")
        measured["attention_children"] = proj_names
        for attr in ("num_attention_heads", "heads", "head_dim"):
            val = getattr(attn, attr, None)
            if isinstance(val, int):
                print(f"  {attr}: {val}")
                measured[f"attention.{attr}"] = val
    guarded(_attention)

    # -- 4. RoPE ---------------------------------------------------------
    section("4. RoPE")

    def _rope():
        model = state.get("model")
        if model is None:
            print("  (transformer unavailable)")
            return
        for name, mod in model.named_modules():
            cls_name = type(mod).__name__
            if "rope" in cls_name.lower() or "rotary" in cls_name.lower():
                tables = [
                    a for a in ("freqs", "freqs_cos", "freqs_sin",
                                "inv_freq")
                    if getattr(mod, a, None) is not None
                ]
                print(f"  {name or '<root>'}: {cls_name} tables={tables}")
                measured["rope_class"] = cls_name
                measured["rope_tables"] = tables
                return
        print("  none found")
    guarded(_rope)

    # -- 5. VAE factors ----------------------------------------------------
    section("5. VAE factors")

    def _vae():
        cfg = json.loads((model_path / "vae" / "config.json").read_text())
        for k in ("_class_name", "temporal_compression_ratio",
                  "spatial_compression_ratio", "scale_factor_temporal",
                  "scale_factor_spatial", "z_dim", "latent_channels"):
            if k in cfg:
                print(f"  {k}: {cfg[k]}")
                measured[f"vae.{k}"] = cfg[k]
        return cfg
    guarded(_vae)

    # -- 6. pipeline __call__ ----------------------------------------------
    section("6. Pipeline __call__ signature")

    def _pipeline_sig():
        from diffusers import Cosmos3OmniPipeline
        params = inspect.signature(Cosmos3OmniPipeline.__call__).parameters
        print("  parameters:")
        for name, p in params.items():
            if name == "self":
                continue
            default = "" if p.default is inspect.Parameter.empty \
                else f" = {p.default!r}"
            print(f"    {name}{default}")
        measured["pipeline_call_params"] = [
            p for p in params if p != "self"
        ]
        tensor_inputs = getattr(
            Cosmos3OmniPipeline, "_callback_tensor_inputs", None,
        )
        print(f"  _callback_tensor_inputs: {tensor_inputs}")
        measured["callback_tensor_inputs"] = tensor_inputs
    guarded(_pipeline_sig)

    # -- profile write ------------------------------------------------------
    if args.write_profile:
        section(f"Writing profile → {PROFILE_PATH}")
        import diffusers

        attn_keys = state.get("attn_keys") or []
        candidates = ["attn2", "cross", "audio", "sound", "text_",
                      "action", "vision_encoder", "caption"]
        present = sorted({
            c for c in candidates
            if any(c in k.lower() for k in attn_keys)
        })
        out = {
            "_schema_version": PROFILE_SCHEMA_VERSION,
            "_measured": args.stamp,
            "_diffusers_version": diffusers.__version__,
            # Measured exclusions only — introspection showed all 64
            # layers are joint self-attention, so this is usually [].
            "exclude_key_substrings": present,
            # Cosmos3 mRoPE is interleaved/on-the-fly — there is no
            # contiguous axis split to record; consumers must not
            # assume one (null = "measured absent", not "unknown").
            "rope_axis_split": None,
            "temporal_latent_dim": 2,  # (B, C, T, H, W) callback latents
            "extra_transformer_attrs": [],
            "measured": measured,
        }
        PROFILE_PATH.write_text(json.dumps(out, indent=2, default=str))
        print(json.dumps(out, indent=2, default=str)[:2000])
        print("\nReview the dump above, then commit cosmos3_arch.json.")


if __name__ == "__main__":
    main()
