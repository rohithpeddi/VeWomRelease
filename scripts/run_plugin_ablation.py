#!/usr/bin/env python3
"""
Plugin Ablation — measure the influence of each inference-time plugin.

Generates the SAME real dataset segment(s) multiple times — once with no
plugins (baseline), once with each plugin enabled individually, and once
with all plugins enabled — so the visual and timing effect of every
plugin can be compared side by side on identical inputs.

Unlike ``test_plugins_gpu.py`` (which uses synthetic gradient frames and
only exercises chunk 0), this runs the real V2V chunked pipeline on real
PNR segments, so stateful/cross-chunk plugins (BachVid) and the chunk
transitions are actually exercised.

Outputs are written to::

    <output_dir>/<output_subdir>/<dataset>/<segment>/<variant>.mp4

plus a ``summary.json`` with per-variant timings and an overhead table
printed at the end.

With ``--layout method`` the tree is instead organised per method so
repeated runs of the same variant accumulate as numbered iterations
(the layout used for generation testing / Box sync)::

    <output_dir>/<output_subdir>/<variant>/<iteration>/<dataset>/<segment>.mp4
    <output_dir>/<output_subdir>/<variant>/<iteration>/<dataset>/summary.json

``<iteration>`` auto-increments per method (next integer after the
highest existing one) unless pinned with ``--iteration N``.

Run on a GPU machine::

    conda activate vewom_gen

    # Ablate all plugins on the first long segment of one dataset
    python scripts/run_plugin_ablation.py \
        configs/generation/generation_pragya_wan.yaml \
        --datasets captaincook --num-segments 1

    # Only a subset of plugins, a specific video, smaller/faster frames
    python scripts/run_plugin_ablation.py \
        configs/generation/generation_pragya_wan.yaml \
        --plugins tedio,freelong,bachvid \
        --video-ids ood_captaincook_54 \
        --width 480 --height 272

    # Explicit variants / combinations, one per GPU (see
    # setup/GENERATION_TESTING.md for the full manual-run recipe)
    CUDA_VISIBLE_DEVICES=0 python scripts/run_plugin_ablation.py \
        configs/generation/generation_pragya_wan.yaml \
        --layout method --output-subdir generation_testing \
        --variants tedio+bachvid

Notes
-----
* Runtime ≈ (#variants) × (one full generation).  Keep it small:
  ``--num-segments 1`` and a reduced ``--width/--height`` for a quick look.
* BachVid only injects across chunk boundaries, so its effect is visible
  only on segments long enough to span >1 chunk.  The script prints a
  warning when the chosen segment fits in a single call.
* RIFLEx auto-skips at or below the model's native length (81 frames),
  so on the default 81-frame chunked pipeline its "variant" is expected
  to match baseline — that is itself the correct, documented behavior.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Project root on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Canonical plugin order (matches PluginStack ordering).
# The experimental plugins are excluded by default — intent_align needs a
# prompt whose intention tokens exist; ug_future/memalign are
# diagnose-first methods; mix_experts targets multi-future runs. Ablate
# them explicitly, e.g. --plugins memalign,ug_future.
# freelong is DEPRECATED (2026-07-20, moved to plugins/deprecated/ — its
# local branch runs without RoPE; fix before re-benchmarking) and
# freeloc/lvsa are RETIRED (reduced-resolution only, underperformed — see
# setup/OLD_GENERATION_PLUGINS.md); all three stay listed as optional only
# so old variant specs still parse.
ALL_PLUGINS = ["riflex", "tedio", "bachvid"]
# Cosmos3-portable set (riflex/mix_experts have no cosmos3 port; the
# TTO trio except memalign is unported). Spec validation only.
COSMOS_SUPPORTED_PLUGINS = ["tedio", "bachvid", "memalign"]
# Quality-ablation defaults for cosmos (default selection + the "all"
# variant). memalign is deliberately EXCLUDED: its default mode is
# "diagnose" (capture-only, baseline-equivalent output) — request it
# explicitly, and diagnose-mode variants are auto-renamed
# *_diagnose so their labels never claim a quality effect.
COSMOS_DEFAULT_PLUGINS = ["tedio", "bachvid"]
# LTX-2.5: only bachvid is portable (torch-forward-hook cache/inject);
# the ltx stack exposes no per-step latent access, so the
# latent-mutation plugins can never act there.
LTX25_SUPPORTED_PLUGINS = ["bachvid"]

# Per-model plugin capability table (models absent here use the Wan
# defaults). "supported" gates spec validation; "default" drives the
# no-flags selection and the "all" variant.
MODEL_PLUGIN_SETS = {
    "cosmos3_super": {"supported": COSMOS_SUPPORTED_PLUGINS,
                      "default": COSMOS_DEFAULT_PLUGINS},
    "ltx25": {"supported": LTX25_SUPPORTED_PLUGINS,
              "default": LTX25_SUPPORTED_PLUGINS},
}
OPTIONAL_PLUGINS = ["intent_align", "ug_future", "memalign", "mix_experts",
                    "freelong", "freeloc", "lvsa"]


def _plugin_variant_config(base_plugins: dict, names) -> dict:
    """Build a plugins config enabling ONLY *names* (str or list of str).

    Tuned per-plugin params are taken from the base config when present
    so the ablation reflects the settings you actually ship; every other
    plugin is forced off.
    """
    if isinstance(names, str):
        names = [names]
    cfg = {p: {"enabled": False} for p in ALL_PLUGINS + OPTIONAL_PLUGINS}
    for name in names:
        params = dict((base_plugins or {}).get(name, {}))
        params["enabled"] = True
        cfg[name] = params
    return cfg


def _model_all_config(base_plugins: dict, enabled_set: list) -> dict:
    """A model's "all" variant: its portable default set enabled.

    The per-model plugin sections (plugins_cosmos3 / plugins_ltx25)
    ship all-disabled (clean default baseline), so passing them through
    unchanged would make "all" a second baseline — silently mislabeled.
    This materializes the real combined arm.
    """
    import copy
    cfg = copy.deepcopy(base_plugins or {})
    for name in enabled_set:
        cfg.setdefault(name, {})["enabled"] = True
    for name, sub in cfg.items():
        if name not in enabled_set:
            sub["enabled"] = False
    return cfg


def _cosmos_all_config(base_plugins: dict) -> dict:
    """Back-compat alias (tests import it) — the cosmos "all" arm."""
    return _model_all_config(base_plugins, COSMOS_DEFAULT_PLUGINS)


def _rename_diagnose_variants(variants: list) -> list:
    """Label honesty: a variant running memalign in diagnose mode is
    capture-only (baseline-equivalent output) — rename ``memalign`` to
    ``memalign_diagnose`` in the variant/folder name so results never
    claim a quality effect they do not have."""
    renamed = []
    for name, cfg in variants:
        mem = (cfg or {}).get("memalign", {})
        if mem.get("enabled") and \
                str(mem.get("mode", "diagnose")).lower() == "diagnose" \
                and "memalign_diagnose" not in name:
            new = name.replace("memalign", "memalign_diagnose") \
                if "memalign" in name else f"{name}+memalign_diagnose"
            print(f"  Variant '{name}' runs memalign in DIAGNOSE mode "
                  f"(capture-only) — renamed to '{new}'.")
            name = new
        renamed.append((name, cfg))
    return renamed


def _variants_from_specs(base_plugins: dict, specs,
                         all_config: dict = None,
                         allowed: list = None) -> list:
    """Build variants from explicit ``--variants`` specs.

    Each spec is ``baseline``, ``all``, a single plugin name, or a
    ``+``-joined combination (e.g. ``tedio+freelong``). The spec string
    itself becomes the method (folder) name. ``allowed`` restricts the
    usable plugin names (cosmos: its supported set) — violations fail
    HERE, before any model load.
    """
    known = ALL_PLUGINS + OPTIONAL_PLUGINS
    variants = []
    for spec in specs:
        spec = spec.strip()
        if not spec:
            continue
        if spec == "baseline":
            variants.append(("baseline", None))
        elif spec == "all":
            variants.append((
                "all",
                all_config if all_config is not None else base_plugins,
            ))
        else:
            names = [n.strip() for n in spec.split("+") if n.strip()]
            unknown = [n for n in names if n not in known]
            if unknown:
                raise SystemExit(
                    f"Unknown plugin(s) {unknown} in --variants spec "
                    f"{spec!r}. Available: {sorted(known)} "
                    f"(plus 'baseline' and 'all').")
            if allowed is not None:
                blocked = [n for n in names if n not in allowed]
                if blocked:
                    raise SystemExit(
                        f"Plugin(s) {blocked} in --variants spec "
                        f"{spec!r} are not supported for this model. "
                        f"Supported: {sorted(allowed)}")
            variants.append((spec, _plugin_variant_config(base_plugins,
                                                          names)))
    return variants


def _next_iteration(root: str, variant: str) -> int:
    """Next free integer iteration dir under ``<root>/<variant>`` (1-based)."""
    vdir = Path(root) / variant
    if not vdir.is_dir():
        return 1
    nums = [int(p.name) for p in vdir.iterdir()
            if p.is_dir() and p.name.isdigit()]
    return max(nums, default=0) + 1


def _build_variants(base_plugins: dict, selected, include_all: bool,
                    all_config: dict = None):
    """Return an ordered list of (variant_name, plugin_config)."""
    variants = [("baseline", None)]
    for name in selected:
        variants.append((name, _plugin_variant_config(base_plugins, name)))
    if include_all and base_plugins:
        # "all" = the shipped config as-is (respects each plugin's
        # enabled flag from the YAML) — unless a model-specific
        # all_config is supplied (cosmos: base ships all-disabled).
        all_cfg = all_config if all_config is not None else base_plugins

        def _enabled_view(cfg):
            return {k: v for k, v in (cfg or {}).items()
                    if isinstance(v, dict) and v.get("enabled")}

        # Dedup: for single-plugin models (ltx25: bachvid only) the
        # "all" arm is IDENTICAL to the per-plugin arm — running both
        # would silently double an expensive experiment.
        dup = next((n for n, c in variants[1:]
                    if _enabled_view(c) == _enabled_view(all_cfg)), None)
        if dup is not None:
            print(f"  [variants] 'all' is identical to '{dup}' for "
                  f"this model — deduplicated.")
        else:
            variants.append(("all", all_cfg))
    return variants


def main():
    parser = argparse.ArgumentParser(
        description="Per-plugin ablation on real V2V segments.",
    )
    parser.add_argument("config", nargs="?", default=None,
                        help="Path to generation config YAML")
    parser.add_argument("--datasets", type=str, default=None,
                        help="Comma-separated dataset names "
                             "(default: scripts.run.datasets)")
    parser.add_argument("--num-segments", type=int, default=1,
                        help="Segments per dataset to ablate (default 1; "
                             "0 or negative = ALL segments)")
    parser.add_argument("--shard", type=str, default=None,
                        help="'k/M': process only segments whose index "
                             "%% M == k — split one variant across GPUs. "
                             "With --layout method, requires --iteration "
                             "so all shards share one iteration folder.")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip a variant/segment whose output .mp4 "
                             "already exists (resume interrupted runs; "
                             "pair with --iteration, else the fresh "
                             "iteration folder makes it a no-op)")
    parser.add_argument("--video-ids", type=str, default=None,
                        help="Comma-separated video IDs to restrict to")
    parser.add_argument("--plugins", type=str, default=None,
                        help="Comma-separated plugins to ablate "
                             "(default: riflex, tedio, bachvid)")
    parser.add_argument("--variants", type=str, default=None,
                        help="Explicit comma-separated variant specs; each "
                             "is 'baseline', 'all', a plugin name, or a "
                             "'+'-joined combination (e.g. "
                             "'tedio+freelong,tedio+bachvid'). Overrides "
                             "--plugins/--no-all and skips the implicit "
                             "baseline — run exactly what you list.")
    parser.add_argument("--model", type=str, default="wan22_vace",
                        help="V2V model (default wan22_vace)")
    parser.add_argument("--no-all", action="store_true",
                        help="Skip the all-plugins-enabled variant")
    parser.add_argument("--width", type=int, default=None,
                        help="Override output width (smaller = faster)")
    parser.add_argument("--height", type=int, default=None,
                        help="Override output height")
    parser.add_argument("--output-subdir", type=str, default="plugin_ablation",
                        help="Subdir under output_dir for results")
    parser.add_argument("--layout", choices=["segment", "method"],
                        default="segment",
                        help="Output tree: 'segment' = <dataset>/<segment>/"
                             "<variant>.mp4 (default); 'method' = "
                             "<variant>/<iteration>/<dataset>/<segment>.mp4")
    parser.add_argument("--iteration", type=int, default=None,
                        help="Pin the iteration number for --layout method "
                             "(default: auto-increment per method)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Base seed (default: generation.seed)")
    args = parser.parse_args()

    shard = None
    if args.shard:
        try:
            k, m = args.shard.split("/")
            shard = (int(k), int(m))
            assert 0 <= shard[0] < shard[1]
        except (ValueError, AssertionError):
            raise SystemExit(
                f"--shard must be 'k/M' with 0 <= k < M, got {args.shard!r}")
        if args.layout == "method" and args.iteration is None:
            raise SystemExit(
                "--shard with --layout method requires --iteration N: "
                "shards auto-incrementing independently would scatter one "
                "logical run across several iteration folders.")

    from configs import load_base_config, get_output_dir, set_config_path
    if args.config:
        set_config_path(args.config)

    # Import the real pipeline helpers so ablation matches production.
    from scripts.run_generation_v2v import (
        MODEL_MAX_FRAMES, MODEL_NATIVE_FPS, DEFAULT_ANCHOR_FRAMES,
        _extract_context_frames, _compute_post_pnr_seconds,
        _resample_frames_to_fps, _read_segment_fps, _generate_v2v_chunked,
        _resize_video_to_match, _prepend_input_frames, _load_v2v_backend,
        _align_ctx_budget, DEFAULT_CHUNK_CONTEXT,
        LOSSLESS_ASSEMBLY_MODELS, finalize_output_video,
        output_is_complete, mark_output_in_progress, new_run_id,
    )
    from scripts.generation_alignment import (
        MODE_FUTURE_ONLY, build_align_meta,
    )
    from models.vid_gen.prompt_builder import V2VPromptBuilder
    from dataloader.generation_loader import get_generation_datasets

    cfg = load_base_config()
    gen_cfg = cfg.get("generation", {})
    model_name = args.model
    # Per-model base: cosmos3_super uses generation.plugins_cosmos3
    # (the Wan-tuned 'plugins' block enables riflex, which has no
    # cosmos3 port and hard-fails Cosmos runs).
    from scripts.run_generation_v2v import plugin_config_for_model
    base_plugins = plugin_config_for_model(gen_cfg, model_name) or {}
    prompt_builder = V2VPromptBuilder(gen_cfg.get("prompt_config", {}))
    seed = args.seed if args.seed is not None else int(gen_cfg.get("seed", 42))
    res = gen_cfg.get("resolution", {}).get(
        model_name, {"width": 832, "height": 480},
    )
    width = args.width or res["width"]
    height = args.height or res["height"]

    datasets = (args.datasets.split(",") if args.datasets
                else cfg.get("scripts", {}).get("run", {}).get("datasets"))
    video_ids = set(args.video_ids.split(",")) if args.video_ids else None
    model_sets = MODEL_PLUGIN_SETS.get(model_name)
    is_cosmos = model_name == "cosmos3_super"
    default_set = model_sets["default"] if model_sets else ALL_PLUGINS
    model_all = (_model_all_config(base_plugins, model_sets["default"])
                 if model_sets else None)
    cosmos_all = model_all  # name kept for the spec-path call below
    selected = [p.strip() for p in
                (args.plugins.split(",") if args.plugins
                 else list(default_set)) if p.strip()]
    # Validate EARLY and strictly — explicit user input is never
    # silently discarded, and an unsupported name must fail before the
    # (133 GB for cosmos) model load, not after.
    known = ALL_PLUGINS + OPTIONAL_PLUGINS
    unknown = [p for p in selected if p not in known]
    if unknown:
        raise SystemExit(
            f"Unknown plugin(s) {unknown} in --plugins. "
            f"Available: {sorted(known)}")
    if model_sets:
        unsupported = [p for p in selected
                       if p not in model_sets["supported"]]
        if unsupported:
            raise SystemExit(
                f"Plugin(s) {unsupported} have no {model_name} port. "
                f"Supported for {model_name}: "
                f"{model_sets['supported']}")

    v2v_cfg = cfg.get("scripts", {}).get("generation_v2v", {})
    ctx_budget_cfg = v2v_cfg.get("chunk_context_frames", DEFAULT_CHUNK_CONTEXT)
    anchor_frames = int(v2v_cfg.get("anchor_frames", DEFAULT_ANCHOR_FRAMES))

    if args.variants:
        variants = _variants_from_specs(
            base_plugins, args.variants.split(","),
            all_config=cosmos_all,
            allowed=model_sets["supported"] if model_sets else None)
        if not variants:
            raise SystemExit("--variants produced no runnable variants.")
    else:
        variants = _build_variants(base_plugins, selected, not args.no_all,
                                   all_config=cosmos_all)
    if is_cosmos:
        variants = _rename_diagnose_variants(variants)

    output_dir = str(get_output_dir())
    ablation_root = os.path.join(output_dir, args.output_subdir)

    # Per-method iteration numbers (method layout only).
    iteration_by_variant = {}
    if args.layout == "method":
        for vname, _ in variants:
            iteration_by_variant[vname] = (
                args.iteration if args.iteration is not None
                else _next_iteration(ablation_root, vname))

    print("=" * 68)
    print("  PLUGIN ABLATION")
    print("=" * 68)
    print(f"  Model:     {model_name}  ({width}x{height})")
    print(f"  Datasets:  {datasets}")
    print(f"  Segments:  {args.num_segments} per dataset")
    print(f"  Variants:  {[v[0] for v in variants]}")
    print(f"  Output:    {ablation_root}")
    print(f"  Layout:    {args.layout}")
    if iteration_by_variant:
        print(f"  Iteration: {iteration_by_variant}")
    if shard:
        print(f"  Shard:     {shard[0]}/{shard[1]}")
    print("=" * 68)

    print(f"\n  Loading {model_name}...")
    backend = _load_v2v_backend(model_name)
    print("  Loaded.\n")

    ds_map = get_generation_datasets(datasets)
    model_max = MODEL_MAX_FRAMES.get(model_name, 81)

    results = []
    for ds_name, ds in ds_map.items():
        done = 0
        for seg_idx in range(len(ds)):
            if args.num_segments > 0 and done >= args.num_segments:
                break
            if shard and seg_idx % shard[1] != shard[0]:
                continue
            try:
                sample = ds[seg_idx]
            except Exception as e:
                print(f"  [skip] {ds_name}[{seg_idx}]: load error {e}")
                continue
            if sample.get("num_frames", 0) == 0:
                continue
            video_id = sample["video_id"]
            segment_id = sample["segment_id"]
            if video_ids and video_id not in video_ids:
                continue

            frames_dir = sample.get("frames_dir", "") or str(
                sample.get("metadata", {}).get("frames_dir", ""))
            if frames_dir:
                sample.setdefault("metadata", {})["frames_dir"] = frames_dir
            seg_name = Path(frames_dir).name if frames_dir else \
                f"{video_id}_seg{segment_id}"

            seg_fps = _read_segment_fps(frames_dir)
            gen_fps = float(MODEL_NATIVE_FPS.get(model_name, seg_fps))
            if seg_fps > 0:
                gen_fps = min(gen_fps, seg_fps)

            post_s = _compute_post_pnr_seconds(sample, seg_fps)
            num_gen_frames = max(9, int(round(post_s * gen_fps)))

            context_frames, pnr_idx = _extract_context_frames(sample)
            if gen_fps < seg_fps:
                context_frames = _resample_frames_to_fps(
                    context_frames, seg_fps, gen_fps)

            prompt = prompt_builder.build(
                sample=sample, dataset_name=ds_name, prompt_style="baseline")

            # Warn if BachVid can't demonstrate cross-chunk injection.
            ctx_budget = _align_ctx_budget(ctx_budget_cfg, model_max)
            single_call_gen = model_max - _align_ctx_budget(
                min(len(context_frames), ctx_budget), model_max)
            multi_chunk = num_gen_frames > single_call_gen
            print(f"\n  ── {ds_name}/{seg_name} ── "
                  f"ctx={len(context_frames)}f gen={num_gen_frames}f "
                  f"@ {gen_fps:.0f}fps "
                  f"({'multi-chunk' if multi_chunk else 'SINGLE-chunk'})")
            if not multi_chunk and ("bachvid" in selected or not args.no_all):
                print("     ⚠ single-chunk segment: BachVid injection "
                      "won't be exercised (need a longer post-PNR clip).")

            if args.layout == "segment":
                seg_out = os.path.join(ablation_root, ds_name, seg_name)
                os.makedirs(seg_out, exist_ok=True)

            for vname, vcfg in variants:
                if args.layout == "method":
                    out_path = os.path.join(
                        ablation_root, vname,
                        str(iteration_by_variant[vname]),
                        ds_name, f"{seg_name}.mp4")
                    os.makedirs(os.path.dirname(out_path), exist_ok=True)
                else:
                    out_path = os.path.join(seg_out, f"{vname}.mp4")
                if args.skip_existing \
                        and output_is_complete(out_path, model_name) \
                        and os.path.getsize(out_path) > 0:
                    print(f"     [{vname:<9}] exists → skip")
                    continue
                t0 = time.time()
                use_lossless = model_name in LOSSLESS_ASSEMBLY_MODELS
                try:
                    run_id = None
                    if use_lossless:
                        # Invalidate stale completion state before
                        # generation (forced reruns must never pair
                        # new media with an old sidecar).
                        run_id = new_run_id()
                        mark_output_in_progress(
                            out_path, run_id,
                            extra={"model": model_name,
                                   "variant": vname})
                    gen_result = _generate_v2v_chunked(
                        backend=backend,
                        model_name=model_name,
                        context_frames=context_frames,
                        prompt=prompt,
                        num_gen_frames=num_gen_frames,
                        width=width,
                        height=height,
                        output_path=out_path,
                        fps=int(round(gen_fps)),
                        chunk_context_frames=ctx_budget_cfg,
                        seed=seed,
                        anchor_frames=anchor_frames,
                        plugin_config=vcfg,
                        collect_frames=use_lossless,
                        run_id=run_id,
                    )
                    if use_lossless:
                        _, gen_frames_final, chunk_meta = gen_result
                        # Alignment is part of the completion
                        # transaction (mandatory): ablation outputs
                        # are scored future-only like the main runs —
                        # no more backfill dependence.
                        align_meta = build_align_meta(
                            stem=seg_name,
                            comparison_mode=MODE_FUTURE_ONLY,
                            gen_start=len(context_frames),
                            gen_fps=gen_fps,
                            orig_fps=seg_fps,
                            pnr_frame_relative=pnr_idx,
                            source="plugin_ablation",
                        )
                        finalize_output_video(
                            gen_frames_final, context_frames, out_path,
                            int(round(gen_fps)),
                            context_frames[0].width,
                            context_frames[0].height,
                            chunk_meta=chunk_meta,
                            extra_meta={"model": model_name,
                                        "variant": vname},
                            align_meta=align_meta,
                            run_id=run_id,
                        )
                        # Finalize succeeded — drop the retained chunk
                        # artifacts (spool/manifest/sidecars).
                        _cleanup = getattr(gen_frames_final,
                                           "cleanup", None)
                        if callable(_cleanup):
                            _cleanup()
                    else:
                        _prepend_input_frames(
                            out_path, context_frames,
                            int(round(gen_fps)))
                    elapsed = time.time() - t0
                    status = "ok"
                    print(f"     [{vname:<9}] {elapsed:6.1f}s → {out_path}")
                except Exception as e:
                    elapsed = time.time() - t0
                    status = f"ERROR: {e}"
                    print(f"     [{vname:<9}] FAILED after {elapsed:.1f}s: {e}")
                # Machine-parseable timing line (consumed by
                # scripts/summarize_generation_testing.py). Keep status
                # last: error messages may contain arbitrary text.
                print(f"TIMING | variant={vname} | dataset={ds_name} | "
                      f"segment={seg_name} | "
                      f"iteration={iteration_by_variant.get(vname)} | "
                      f"res={width}x{height} | "
                      f"elapsed_s={elapsed:.2f} | output={out_path} | "
                      f"status={status}", flush=True)
                results.append({
                    "dataset": ds_name, "segment": seg_name,
                    "variant": vname, "status": status,
                    "elapsed_s": round(elapsed, 2),
                    "output": out_path,
                    "multi_chunk": multi_chunk,
                    "iteration": iteration_by_variant.get(vname),
                    "resolution": f"{width}x{height}",
                })
            done += 1

    # Persist + summarize
    os.makedirs(ablation_root, exist_ok=True)
    if args.layout == "method":
        # Unique run-level summary name: parallel runs (e.g. one dataset
        # per GPU) must not clobber each other's summary at the root.
        summary_path = os.path.join(
            ablation_root,
            f"summary_{time.strftime('%Y%m%d_%H%M%S')}.json")
    else:
        summary_path = os.path.join(ablation_root, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Method layout: also drop a per-variant summary inside each
    # <variant>/<iteration>/<dataset>/ dir so the Box mirror is
    # self-describing and concurrent runs on different datasets never
    # write the same file. Shards get their own filename; a resumed run
    # merges into (rather than clobbers) what a prior run wrote.
    if args.layout == "method":
        sum_name = ("summary.json" if not shard
                    else f"summary_shard{shard[0]}of{shard[1]}.json")
        for vname, _ in variants:
            vdir = os.path.join(ablation_root, vname,
                                str(iteration_by_variant[vname]))
            for dsn in sorted({r["dataset"] for r in results
                               if r["variant"] == vname}):
                ddir = os.path.join(vdir, dsn)
                os.makedirs(ddir, exist_ok=True)
                rows = [r for r in results
                        if r["variant"] == vname and r["dataset"] == dsn]
                spath = os.path.join(ddir, sum_name)
                if os.path.exists(spath):
                    try:
                        with open(spath, encoding="utf-8") as f:
                            old = {r.get("segment"): r for r in json.load(f)}
                    except (OSError, ValueError):
                        old = {}
                    old.update({r["segment"]: r for r in rows})
                    rows = sorted(old.values(),
                                  key=lambda r: r.get("segment") or "")
                with open(spath, "w", encoding="utf-8") as f:
                    json.dump(rows, f, indent=2)

    print("\n" + "=" * 68)
    print("  SUMMARY (overhead vs baseline, per segment)")
    print("=" * 68)
    by_seg = {}
    for r in results:
        by_seg.setdefault((r["dataset"], r["segment"]), []).append(r)
    for (dsn, seg), rows in by_seg.items():
        base = next((x["elapsed_s"] for x in rows
                     if x["variant"] == "baseline"), None)
        print(f"\n  {dsn}/{seg}")
        print(f"    {'variant':<10} {'time(s)':>8} {'overhead':>10} status")
        for x in rows:
            oh = ""
            if base and x["variant"] != "baseline" and x["elapsed_s"] > 0:
                oh = f"{(x['elapsed_s'] - base) / base * 100:+.0f}%"
            print(f"    {x['variant']:<10} {x['elapsed_s']:>8.1f} "
                  f"{oh:>10} {x['status']}")
    print(f"\n  Wrote {summary_path}")
    print("=" * 68)


if __name__ == "__main__":
    main()
