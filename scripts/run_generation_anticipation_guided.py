#!/usr/bin/env python3
"""
Anticipation-Guided V2V Generation — sweep conditioning settings × plugins.

Conditions Wan (VACE) future-frame generation on the hierarchical
anticipation pipeline's structured predictions (GlobalPrediction JSONs from
``run_anticipation.py`` / ``run_api_anticipation.py``).

The three canonical model variants (config default):

    baseline           Plugins-only control: the built baseline prompt
                        (same as run_generation_v2v prompt_style
                        "baseline"), no prediction text.  Runs on the same
                        segment set / seeds / output tree as the text arms.
    detection_text      Early-Detection ``mishap`` clause as the single text
                        conditioning (no anticipation levels) — isolates
                        what detection-pipeline text alone buys.
    anticipation_text   Condensed L1+L2+L3 narrative (event + mishap +
                        interaction rollout + scene-graph summary) as a
                        single whole-horizon prompt.

Finer-grained anticipation settings (level ablations):

    event_text          Level-1 final event prediction sentence as the single
                        text conditioning for the whole continuation.
    interaction_chunked Level-2 interaction anticipations break the future
                        into chunks — one narrated prompt per chunk; with
                        ``--chunk-policy interaction`` the chunk boundaries
                        themselves align to interaction phase changes.
    sg_chunked          Level-3 scene-graph rollouts (nodes, subject/
                        predicate/object edges, edge deltas) are woven into
                        each chunk's narration on top of the interactions.

Every conditioning setting can be crossed with inference-time plugin
combinations (same variant specs as ``run_plugin_ablation.py``: ``baseline``,
``all``, plugin names, or ``+``-joined combos like ``tedio+bachvid``).

Outputs (``--layout method``, default — the generation-testing/Box tree)::

    <output_dir>/<output_subdir>/<conditioning>/<variant>/<iteration>/<dataset>/<segment>.mp4
    <output_dir>/<output_subdir>/<conditioning>/<variant>/<iteration>/<dataset>/<segment>_prompts.json

or side-by-side per segment (``--layout segment``)::

    <output_dir>/<output_subdir>/<dataset>/<segment>/<conditioning>__<variant>.mp4

plus a run-level ``summary_<timestamp>.json`` and machine-parseable
``TIMING |`` lines (same fields as run_plugin_ablation.py).

Prediction JSONs are located under (first hit wins; see
models/vid_gen/anticipation_conditioning.py). With the default
``predictions_source: "textual"`` only the finalized TextualAnticipations
tree is searched — the local anticipation/api_anticipation CACHE trees are
skipped (set ``predictions_source: "all"`` to restore the fallback)::

    {predictions_root}/{method}/{model}/{dataset}/{stem}.json
    {output_dir}/TextualAnticipations/Predictions/{method}/{model}/{dataset}/{stem}.json
    # "all" only: {output_dir}/{anticipation,api_anticipation}/{method}/{model}/{dataset}/{stem}.json

Run on a GPU machine::

    conda activate vewom_gen

    # Full sweep: all three conditionings × baseline + shipped plugins
    python scripts/run_generation_anticipation_guided.py \
        configs/generation/generation_anticipation_guided.yaml \
        --datasets captaincook --num-segments 2

    # One conditioning, explicit plugin combos, phase-aligned chunks
    python scripts/run_generation_anticipation_guided.py \
        configs/generation/generation_anticipation_guided.yaml \
        --conditioning sg_chunked --variants baseline,tedio+bachvid,all \
        --chunk-policy interaction

    # Preview the built prompts / chunk plans without generating
    python scripts/run_generation_anticipation_guided.py \
        configs/generation/generation_anticipation_guided.yaml --dry-run
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Project root on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.setting_aliases import normalize_settings  # noqa: E402
from models.vid_gen.anticipation_conditioning import (  # noqa: E402
    DEFAULT_STYLE_SUFFIX,
    build_anticipation_text_prompt,
    build_detection_prompt,
    build_event_prompt,
    build_interaction_chunk_prompts,
    build_scenegraph_chunk_prompts,
    chunk_bounds_seconds,
    find_prediction_path,
    load_global_prediction,
    plan_fixed_chunks,
    plan_interaction_chunks,
)
from models.vid_gen.prompt_builder import V2VPromptBuilder  # noqa: E402
from dataloader.datasets.video_id_filter import (  # noqa: E402
    segment_key,
)

# The three canonical model variants map to:
#   baseline          — plugins only (built baseline prompt, no
#                        prediction text; same prompt as run_generation_v2v
#                        prompt_style "baseline")
#   detection_text     — plugins + Early-Detection mishap clause
#   anticipation_text  — plugins + condensed L1+L2+L3 narrative
# The finer-grained anticipation settings (event_text /
# interaction_chunked / sg_chunked) remain available for level ablations.
CONDITIONING_MODES = ["baseline", "detection_text", "anticipation_text",
                      "event_text", "interaction_chunked", "sg_chunked"]

_PROMPT_BUILDERS = {
    "interaction_chunked": build_interaction_chunk_prompts,
    "sg_chunked": build_scenegraph_chunk_prompts,
}


# ---------------------------------------------------------------------------
# Variant specs (same syntax as run_plugin_ablation.py)
# ---------------------------------------------------------------------------

def _build_variants(base_plugins: dict, specs,
                    all_config: dict = None,
                    allowed: list = None) -> list:
    from scripts.run_plugin_ablation import _variants_from_specs
    variants = _variants_from_specs(base_plugins, specs,
                                    all_config=all_config,
                                    allowed=allowed)
    if not variants:
        raise SystemExit("No runnable plugin variants.")
    return variants


def _load_id_selection(spec):
    """Parse an ID selection: a comma-separated list, or ``@path`` to a file.

    The file form reads one ID per line (blank lines and ``#`` comments
    ignored) so a large subset - e.g. the 519 segments that also have closed
    video extensions - can be passed without a 10 kB command line.
    Returns ``None`` when *spec* is empty, meaning "no restriction".
    """
    if not spec:
        return None
    if spec.startswith("@"):
        path = Path(spec[1:]).expanduser()
        if not path.is_file():
            raise SystemExit(f"ID list file not found: {path}")
        raw = [ln.split("#", 1)[0] for ln in
               path.read_text(encoding="utf-8").splitlines()]
    else:
        raw = spec.split(",")
    ids = {t.strip() for t in raw if t.strip()}
    if not ids:
        raise SystemExit(f"ID selection {spec!r} selects nothing.")
    return ids


def _next_iteration(root: str, conditioning: str, variant: str) -> int:
    """Next free integer iteration under ``<root>/<conditioning>/<variant>``."""
    vdir = Path(root) / conditioning / variant
    if not vdir.is_dir():
        return 1
    nums = [int(p.name) for p in vdir.iterdir()
            if p.is_dir() and p.name.isdigit()]
    return max(nums, default=0) + 1


# ---------------------------------------------------------------------------
# Chunk-plan generation (generalizes _generate_v2v_chunked to variable sizes)
# ---------------------------------------------------------------------------

def _generate_with_chunk_plan(
    backend,
    model_name: str,
    context_frames,
    chunk_sizes,
    chunk_entries,
    fallback_prompt: str,
    width: int,
    height: int,
    output_path: str,
    fps: int,
    ctx_budget: int,
    seed: int = 42,
    anchor_frames: int = 1,
    plugin_config: dict = None,
    collect_frames: bool = False,
    run_id: str = None,
):
    """Chunked V2V generation following an explicit per-chunk plan.

    Same contiguous rolling-context mechanics as
    ``run_generation_v2v._generate_v2v_chunked`` (in-memory frame handoff,
    persistent identity anchor, per-chunk seed), but chunk sizes and the
    per-chunk prompt entries are supplied by the caller instead of being
    derived from a fixed ``gen_per_chunk``.  ``chunk_entries[i]`` supplies
    chunk ``i``'s ``positive_prompt`` / ``negative_prompt`` / ``events``;
    when the plan is longer than the entry list the last entry carries over.

    ``collect_frames=True`` (LOSSLESS_ASSEMBLY_MODELS) mirrors the main
    runner's contract exactly: no concatenation encode, raw frames
    returned as ``(None, frames_or_spool, chunk_sidecar_meta)`` for the
    caller's ``finalize_output_video``; chunk artifacts retained until
    the caller's finalize succeeds; backends with
    ``raw_handoff_no_encode`` skip the per-chunk H.264 encode.
    """
    import json as _json
    from models.vid_gen.native_backend import MODEL_CAPABILITIES
    from scripts.generation_finalize import FrameSpool, new_run_id
    from scripts.run_generation_v2v import (
        _concatenate_videos, _read_frames_from_video, _unpack_v2v_result,
        _v2v_extra_kwargs, _write_frames_to_video,
    )

    num_gen_frames = sum(chunk_sizes)
    _caps = MODEL_CAPABILITIES.get(model_name, {})
    no_encode = (False if collect_frames
                 and _caps.get("raw_handoff_no_encode") else None)

    def _entry(idx: int) -> dict:
        if not chunk_entries:
            return {}
        return chunk_entries[min(idx, len(chunk_entries) - 1)]

    def _chunk_sidecar_meta(paths):
        meta = []
        for cp in paths:
            sc = str(cp) + ".run.json"
            if os.path.exists(sc):
                try:
                    meta.append(_json.loads(Path(sc).read_text()))
                except (OSError, _json.JSONDecodeError):
                    pass
        return meta

    anchor = context_frames[:anchor_frames] if anchor_frames > 0 else None

    # Single-call fast path: full real context, VACE-internal subsample.
    if len(chunk_sizes) == 1:
        from scripts.run_generation_v2v import (
            assert_plugins_valid_for_single_call,
        )
        assert_plugins_valid_for_single_call(plugin_config, model_name)
        e = _entry(0)
        result = backend.generate_v2v(
            context_frames=context_frames,
            prompt=e.get("positive_prompt") or fallback_prompt,
            num_gen_frames=num_gen_frames,
            width=width,
            height=height,
            output_path=output_path,
            fps=fps,
            seed=seed,
            **_v2v_extra_kwargs(
                backend,
                reference_images=anchor,
                plugin_config=plugin_config,
                negative_prompt=e.get("negative_prompt"),
                chunk_idx=0,
                return_frames=True,
                encode_output=no_encode,
                intent_events=e.get("events"),
            ),
        )
        path, frames = _unpack_v2v_result(result)
        if collect_frames:
            if frames is None:
                frames = _read_frames_from_video(path)
            if not frames:
                raise RuntimeError(
                    f"{model_name}: single-call generation produced "
                    f"ZERO frames — backend/pipeline fault.")
            return (None, frames[:num_gen_frames],
                    _chunk_sidecar_meta([path]))
        if frames is not None and len(frames) > num_gen_frames:
            _write_frames_to_video(frames[:num_gen_frames], path, fps)
        return path

    print(f"    Planned chunks: {list(chunk_sizes)} frames "
          f"(ctx_budget={ctx_budget}, total={num_gen_frames})")

    chunk_extra = _v2v_extra_kwargs(
        backend, subsample=False, reference_images=anchor,
        plugin_config=plugin_config, return_frames=True,
        encode_output=no_encode,
    )

    # Run-scoped chunk dir: concurrent attempts and same-process
    # retries must never share stale spool frames / manifests.
    chunk_dir = Path(output_path).parent / (
        f".chunks_{Path(output_path).stem}.{run_id or new_run_id()}")
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunk_paths = []
    gen_spool = FrameSpool(chunk_dir / "spool") if collect_frames else None
    if gen_spool is not None:
        gen_spool.cleanup_root = chunk_dir

    tail_buffer = list(context_frames[-ctx_budget:])
    for chunk_idx, this_gen in enumerate(chunk_sizes):
        e = _entry(chunk_idx)
        chunk_seed = seed + chunk_idx
        chunk_path = str(chunk_dir / f"chunk_{chunk_idx:03d}.mp4")
        print(f"    Chunk {chunk_idx}: {this_gen} gen frames with "
              f"{len(tail_buffer)} contiguous context, seed={chunk_seed}")

        result = backend.generate_v2v(
            context_frames=tail_buffer,
            prompt=e.get("positive_prompt") or fallback_prompt,
            num_gen_frames=this_gen,
            width=width,
            height=height,
            output_path=chunk_path,
            fps=fps,
            seed=chunk_seed,
            **{
                **chunk_extra,
                **_v2v_extra_kwargs(
                    backend,
                    chunk_idx=chunk_idx,
                    negative_prompt=e.get("negative_prompt"),
                    intent_events=e.get("events"),
                ),
            },
        )
        chunk_path, gen_frames = _unpack_v2v_result(result)
        if gen_frames is None:
            gen_frames = _read_frames_from_video(chunk_path)
        if not gen_frames:
            raise RuntimeError(
                f"{model_name}: chunk {chunk_idx} produced ZERO frames "
                f"— backend/pipeline fault; aborting.")
        chunk_paths.append(chunk_path)
        if gen_spool is not None:
            gen_spool.extend(gen_frames)
        tail_buffer = (tail_buffer + gen_frames)[-ctx_budget:]

    if collect_frames:
        # Artifacts retained until the caller's finalize succeeds and
        # calls the spool's cleanup() (matching the main runner).
        return (None, gen_spool.trim(num_gen_frames),
                _chunk_sidecar_meta(chunk_paths))

    result = _concatenate_videos(
        chunk_paths, output_path, fps, max_frames=num_gen_frames,
    )
    try:
        chunk_dir.rmdir()
    except OSError:
        pass
    return result


# ---------------------------------------------------------------------------
# Per-segment conditioning: plan + prompts
# ---------------------------------------------------------------------------

def build_conditioning(
    conditioning: str,
    pred: dict,
    num_gen_frames: int,
    gen_fps: float,
    gen_per_chunk: int,
    chunk_policy: str = "fixed",
    min_chunk_frames: int = 16,
    style_suffix: str = DEFAULT_STYLE_SUFFIX,
    include_mishap: bool = True,
    negative_prompt: str = None,
    sample: dict = None,
    dataset_name: str = None,
    prompt_builder: V2VPromptBuilder = None,
):
    """Return ``(chunk_sizes, chunk_entries)`` for one conditioning mode."""
    if conditioning == "baseline":
        # Plugins-only control arm: the built baseline prompt, no
        # prediction text.  Runs on the same segment set / seeds / output
        # tree as the text arms so the three model variants compare
        # directly.
        sizes = plan_fixed_chunks(num_gen_frames, gen_per_chunk)
        builder = prompt_builder or V2VPromptBuilder({})
        positive = builder.build(
            sample=sample or {}, dataset_name=dataset_name or "",
            prompt_style="baseline",
        )
        entry = {"positive_prompt": positive}
        if negative_prompt:
            entry["negative_prompt"] = negative_prompt
        return sizes, [entry]

    if conditioning == "detection_text":
        # One prompt for the whole horizon, built from the Early-Detection
        # mishap sub-object only (no anticipation levels).
        sizes = plan_fixed_chunks(num_gen_frames, gen_per_chunk)
        entry = build_detection_prompt(
            pred, style_suffix=style_suffix,
            negative_prompt=negative_prompt,
        )
        return sizes, [entry]

    if conditioning == "anticipation_text":
        # One condensed L1+L2+L3 narrative for the whole horizon
        # (whole-horizon counterpart of the chunked settings).
        sizes = plan_fixed_chunks(num_gen_frames, gen_per_chunk)
        entry = build_anticipation_text_prompt(
            pred, style_suffix=style_suffix,
            negative_prompt=negative_prompt,
        )
        return sizes, [entry]

    if conditioning == "event_text":
        # One prompt for the whole horizon; equal-size chunks purely for
        # the model's frame limit.
        sizes = plan_fixed_chunks(num_gen_frames, gen_per_chunk)
        entry = build_event_prompt(
            pred, style_suffix=style_suffix, include_mishap=include_mishap,
            negative_prompt=negative_prompt,
        )
        return sizes, [entry]

    if conditioning not in _PROMPT_BUILDERS:
        raise ValueError(f"Unknown conditioning mode: {conditioning!r}")

    if chunk_policy == "interaction":
        sizes = plan_interaction_chunks(
            pred, num_gen_frames, gen_fps, gen_per_chunk,
            min_chunk_frames=min_chunk_frames,
        )
    else:
        sizes = plan_fixed_chunks(num_gen_frames, gen_per_chunk)

    bounds = chunk_bounds_seconds(sizes, gen_fps)
    entries = _PROMPT_BUILDERS[conditioning](
        pred, bounds, style_suffix=style_suffix,
        include_mishap=include_mishap, negative_prompt=negative_prompt,
    )
    return sizes, entries


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None, forced_conditioning=None):
    parser = argparse.ArgumentParser(
        description="Anticipation-guided V2V generation "
                    "(conditioning settings × plugin combinations).",
    )
    parser.add_argument("config", nargs="?", default=None,
                        help="Path to generation config YAML")
    if forced_conditioning is None:
        parser.add_argument(
            "--conditioning", type=str, default=None,
            help="Comma-separated conditioning modes "
                 f"({','.join(CONDITIONING_MODES)}) or 'all' "
                 "(default: scripts.anticipation_guided.conditioning)")
    parser.add_argument("--variants", type=str, default=None,
                        help="Comma-separated plugin variant specs: "
                             "'baseline', 'all', plugin names, or "
                             "'+'-joined combos (e.g. 'tedio+bachvid'). "
                             "Default: scripts.anticipation_guided.variants")
    # Per-run mode overrides for the diagnose-first experimental plugins.
    # These override generation.plugins.<name>.mode for THIS run only (no
    # config edit), applied before variants are built so every variant that
    # includes the plugin picks up the mode. "guide" actually edits latents;
    # "diagnose" only dumps maps (a no-op vs baseline for the video itself).
    parser.add_argument("--memalign-mode", choices=["guide", "diagnose"],
                        default=None,
                        help="Override memalign mode for this run "
                             "(default: config, currently 'guide').")
    parser.add_argument("--intent-align-mode", choices=["guide", "diagnose"],
                        default=None,
                        help="Override intent_align mode for this run "
                             "(default: config, currently 'guide').")
    parser.add_argument("--ug-future-mode", choices=["guide", "diagnose"],
                        default=None,
                        help="Override ug_future mode for this run "
                             "(default: config, currently 'guide').")
    parser.add_argument("--datasets", type=str, default=None,
                        help="Comma-separated dataset names "
                             "(default: scripts.run.datasets)")
    parser.add_argument("--num-segments", type=int, default=None,
                        help="Segments per dataset (default from config; "
                             "0 or negative = ALL)")
    parser.add_argument("--video-ids", type=str, default=None,
                        help="Comma-separated video IDs to restrict to, "
                             "or '@path' to a file with one per line")
    parser.add_argument("--segment-ids", type=str, default=None,
                        help="Comma-separated canonical segment keys "
                             "('{video_id}_seg{N}') to restrict to, or "
                             "'@path' to a file with one per line. Finer "
                             "than --video-ids: picks individual segments "
                             "of a multi-segment video.")
    parser.add_argument("--shard", type=str, default=None,
                        help="'k/M': process segments whose index %% M == k. "
                             "With --layout method requires --iteration.")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip outputs that already exist "
                             "(pair with --iteration under --layout method)")
    parser.add_argument("--model", type=str, default="wan22_vace",
                        help="V2V model (default wan22_vace)")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--chunk-policy", choices=["fixed", "interaction"],
                        default=None,
                        help="Chunk boundaries: 'fixed' model-max chunks, or "
                             "'interaction' = aligned to anticipated "
                             "interaction phase changes (chunked modes only)")
    parser.add_argument("--anticipation-method", type=str, default=None,
                        help="Prediction method folder: agent | zero_shot")
    parser.add_argument("--anticipation-model", type=str, default=None,
                        help="VLM key of the predictions to consume "
                             "(e.g. qwen25_vl_7b); '*' = any")
    parser.add_argument("--predictions-root", type=str, default=None,
                        help="Explicit root of {method}/{model}/{dataset} "
                             "prediction trees")
    parser.add_argument("--output-subdir", type=str, default=None,
                        help="Subdir under output_dir "
                             "(default: scripts.anticipation_guided"
                             ".output_subdir or 'anticipation_guided')")
    parser.add_argument("--layout", choices=["method", "segment"],
                        default=None,
                        help="'method' = <conditioning>/<variant>/<iter>/"
                             "<dataset>/<segment>.mp4 (default); 'segment' = "
                             "<dataset>/<segment>/<conditioning>__"
                             "<variant>.mp4")
    parser.add_argument("--iteration", type=int, default=None,
                        help="Pin iteration number (--layout method)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Base seed (default: generation.seed)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Build and print chunk plans + prompts; "
                             "skip generation (no model load)")
    parser.add_argument("--export-textual", action="store_true",
                        help="Also write the built per-chunk prompts as "
                             "<output_dir>/anticipation/textual/<dataset>/"
                             "<segment>_anticipation.json so "
                             "run_generation_v2v.py (prompt_style: "
                             "anticipated) can consume them. Requires a "
                             "single conditioning mode; use "
                             "--chunk-policy fixed so chunk windows match "
                             "the V2V pipeline's fixed 40-frame chunks.")
    args = parser.parse_args(argv)

    shard = None
    if args.shard:
        try:
            k, m = args.shard.split("/")
            shard = (int(k), int(m))
            assert 0 <= shard[0] < shard[1]
        except (ValueError, AssertionError):
            raise SystemExit(
                f"--shard must be 'k/M' with 0 <= k < M, got {args.shard!r}")

    from configs import load_base_config, get_output_dir, set_config_path
    if args.config:
        set_config_path(args.config)

    cfg = load_base_config()
    gen_cfg = cfg.get("generation", {})
    import copy
    # Per-model base: cosmos3_super uses generation.plugins_cosmos3
    # (the Wan-tuned 'plugins' block enables riflex, which has no
    # cosmos3 port and hard-fails Cosmos runs).
    from scripts.run_generation_v2v import plugin_config_for_model
    base_plugins = copy.deepcopy(
        plugin_config_for_model(gen_cfg, args.model) or {},
    )
    # Per-run mode overrides for the diagnose-first experimental plugins.
    # Applied to base_plugins BEFORE variants are built, so every variant
    # spec that includes the plugin (_plugin_variant_config copies these
    # params) picks up the overridden mode. Only affects plugins actually
    # enabled by a variant; harmless for the others.
    _mode_overrides = {
        "memalign": args.memalign_mode,
        "intent_align": args.intent_align_mode,
        "ug_future": args.ug_future_mode,
    }
    for _pname, _pmode in _mode_overrides.items():
        if _pmode:
            base_plugins.setdefault(_pname, {})["mode"] = _pmode
            print(f"  [override] {_pname}.mode = {_pmode}")
    prompt_builder = V2VPromptBuilder(gen_cfg.get("prompt_config", {}))
    ag_cfg = cfg.get("scripts", {}).get("anticipation_guided", {}) or {}
    run_cfg = cfg.get("scripts", {}).get("run", {}) or {}
    v2v_cfg = cfg.get("scripts", {}).get("generation_v2v", {}) or {}

    # --- Resolve knobs: CLI > scripts.anticipation_guided > fallbacks ----
    if forced_conditioning is not None:
        conditioning_modes = [forced_conditioning]
    else:
        raw = args.conditioning or ag_cfg.get("conditioning") or "all"
        if isinstance(raw, str):
            raw = [c.strip() for c in raw.split(",") if c.strip()]
        conditioning_modes = (
            list(CONDITIONING_MODES) if "all" in raw else list(raw)
        )
    # Pre-rename CLI/config values ("cinematic") map to "baseline".
    conditioning_modes = normalize_settings(conditioning_modes)
    unknown = [c for c in conditioning_modes if c not in CONDITIONING_MODES]
    if unknown:
        raise SystemExit(f"Unknown conditioning mode(s) {unknown}. "
                         f"Available: {CONDITIONING_MODES}")
    if args.export_textual and len(conditioning_modes) != 1:
        raise SystemExit(
            "--export-textual requires exactly one conditioning mode "
            "(the exported _anticipation.json holds one prompt set per "
            f"segment); got {conditioning_modes}.")

    variant_specs = (
        args.variants.split(",") if args.variants
        else list(ag_cfg.get("variants", ["baseline", "all"]))
    )
    # Cosmos: "all" must materialize the cosmos-portable set — the
    # plugins_cosmos3 base ships all-disabled, which would silently
    # make "all" a second baseline.
    _model_all, _allowed = None, None
    from scripts.run_plugin_ablation import (
        MODEL_PLUGIN_SETS,
        _model_all_config,
    )
    _sets = MODEL_PLUGIN_SETS.get(args.model)
    if _sets:
        _model_all = _model_all_config(base_plugins, _sets["default"])
        _allowed = _sets["supported"]
    variants = _build_variants(base_plugins, variant_specs,
                               all_config=_model_all,
                               allowed=_allowed)
    if args.model == "cosmos3_super":
        from scripts.run_plugin_ablation import _rename_diagnose_variants
        variants = _rename_diagnose_variants(variants)

    ant_method = (args.anticipation_method
                  or ag_cfg.get("method", "agent"))
    ant_model = (args.anticipation_model
                 or ag_cfg.get("anticipation_model") or None)
    if ant_model == "*":
        ant_model = None
    predictions_root = (args.predictions_root
                        or ag_cfg.get("predictions_root") or None)
    # Prediction source: "textual" (default) consumes ONLY the finalized
    # <output_dir>/TextualAnticipations/Predictions tree; "all" also falls
    # back to the local anticipation/api_anticipation cache trees.
    pred_source = str(ag_cfg.get("predictions_source", "textual")).lower()
    textual_only = pred_source != "all"
    chunk_policy = (args.chunk_policy
                    or ag_cfg.get("chunk_policy", "fixed"))
    min_chunk_frames = int(ag_cfg.get("min_chunk_frames", 16))
    include_mishap = bool(ag_cfg.get("include_mishap", True))
    style_suffix = ag_cfg.get("style_suffix", DEFAULT_STYLE_SUFFIX)
    negative_prompt = ag_cfg.get("negative_prompt") or None
    layout = args.layout or ag_cfg.get("layout", "method")
    output_subdir = (args.output_subdir
                     or ag_cfg.get("output_subdir", "anticipation_guided"))
    num_segments = (args.num_segments if args.num_segments is not None
                    else int(ag_cfg.get("num_segments", 0) or 0))

    if shard and layout == "method" and args.iteration is None \
            and not args.dry_run:
        raise SystemExit(
            "--shard with --layout method requires --iteration N so all "
            "shards share one iteration folder.")

    datasets = (args.datasets.split(",") if args.datasets
                else run_cfg.get("datasets"))
    video_ids = _load_id_selection(args.video_ids)
    segment_ids = _load_id_selection(args.segment_ids)

    model_name = args.model
    res = gen_cfg.get("resolution", {}).get(
        model_name, {"width": 832, "height": 480})
    width = args.width or res["width"]
    height = args.height or res["height"]
    seed = args.seed if args.seed is not None else int(gen_cfg.get("seed", 42))

    # Pipeline helpers (require torch — after dry-run-independent parsing).
    from scripts.run_generation_v2v import (
        DEFAULT_ANCHOR_FRAMES, DEFAULT_CHUNK_CONTEXT, MODEL_MAX_FRAMES,
        MODEL_NATIVE_FPS, _align_ctx_budget, _compute_post_pnr_seconds,
        _extract_context_frames, _load_v2v_backend, _prepend_input_frames,
        _read_segment_fps, _resample_frames_to_fps,
        LOSSLESS_ASSEMBLY_MODELS, finalize_output_video,
        mark_output_in_progress, new_run_id, output_is_complete,
    )
    from scripts.generation_alignment import (
        MODE_FUTURE_ONLY, build_align_meta, write_align_sidecar,
    )
    from dataloader.generation_loader import get_generation_datasets

    ctx_budget_cfg = v2v_cfg.get("chunk_context_frames", DEFAULT_CHUNK_CONTEXT)
    anchor_frames = int(v2v_cfg.get("anchor_frames", DEFAULT_ANCHOR_FRAMES))
    model_max = MODEL_MAX_FRAMES.get(model_name, 81)
    ctx_budget = _align_ctx_budget(ctx_budget_cfg, model_max)
    gen_per_chunk = model_max - ctx_budget

    output_dir = str(get_output_dir())
    guided_root = os.path.join(output_dir, output_subdir)

    iteration_by_method = {}
    if layout == "method":
        for cond in conditioning_modes:
            for vname, _ in variants:
                iteration_by_method[(cond, vname)] = (
                    args.iteration if args.iteration is not None
                    else _next_iteration(guided_root, cond, vname))

    print("=" * 68)
    print("  ANTICIPATION-GUIDED GENERATION")
    print("=" * 68)
    print(f"  Model:        {model_name}  ({width}x{height})")
    print(f"  Datasets:     {datasets}")
    print(f"  Conditioning: {conditioning_modes}")
    print(f"  Variants:     {[v[0] for v in variants]}")
    print(f"  Chunk policy: {chunk_policy} "
          f"(ctx={ctx_budget}, gen/chunk<= {gen_per_chunk})")
    print(f"  Predictions:  method={ant_method} model={ant_model or 'any'} "
          f"root={predictions_root or '<output_dir defaults>'}")
    print(f"  Output:       {guided_root}  (layout={layout})")
    if shard:
        print(f"  Shard:        {shard[0]}/{shard[1]}")
    if args.dry_run:
        print("  DRY RUN — no generation")
    print("=" * 68)

    backend = None
    if not args.dry_run:
        print(f"\n  Loading {model_name}...")
        backend = _load_v2v_backend(model_name)
        print("  Loaded.\n")

    ds_map = get_generation_datasets(datasets)
    results = []

    for ds_name, ds in ds_map.items():
        # Apply the ID selection BEFORE sharding so each shard carries an
        # equal share of the SELECTED segments. Sharding the raw index
        # range first would hand every worker an arbitrary slice of the
        # subset, and idle workers whenever the subset is sparse.
        # With no selection this is exactly the old 'idx % M == k'.
        seg_indices = list(range(len(ds)))
        if video_ids or segment_ids:
            infos = getattr(ds, "segments", None)
            if infos is None:
                raise SystemExit(
                    "--video-ids/--segment-ids need a dataset exposing "
                    ".segments")
            kept = []
            for i in seg_indices:
                info = infos[i]
                if video_ids and info.video_id not in video_ids:
                    continue
                if segment_ids and segment_key(
                        info.video_id, info.segment_id) not in segment_ids:
                    continue
                kept.append(i)
            print(f"  [{ds_name}] ID selection: kept {len(kept)}/"
                  f"{len(seg_indices)} segments")
            seg_indices = kept
        if shard:
            seg_indices = seg_indices[shard[0]::shard[1]]
            print(f"  [{ds_name}] shard {shard[0]}/{shard[1]}: "
                  f"{len(seg_indices)} segments")
        done = 0
        for seg_idx in seg_indices:
            if num_segments > 0 and done >= num_segments:
                break
            try:
                sample = ds[seg_idx]
            except Exception as e:
                print(f"  [skip] {ds_name}[{seg_idx}]: load error {e}")
                continue
            if sample.get("num_frames", 0) == 0:
                continue
            video_id = sample["video_id"]
            segment_id = sample["segment_id"]

            frames_dir = sample.get("frames_dir", "") or str(
                sample.get("metadata", {}).get("frames_dir", ""))
            if frames_dir:
                sample.setdefault("metadata", {})["frames_dir"] = frames_dir
            seg_name = Path(frames_dir).name if frames_dir else \
                f"{video_id}_seg{segment_id}"

            # --- Locate the anticipation prediction --------------------
            pred_path = find_prediction_path(
                output_dir, ds_name, video_id, segment_id,
                method=ant_method, model=ant_model,
                predictions_root=predictions_root,
                textual_only=textual_only,
            )
            pred = load_global_prediction(pred_path) if pred_path else None
            if not pred:
                print(f"  [skip] {ds_name}/{seg_name}: no anticipation "
                      f"prediction found (method={ant_method}, "
                      f"model={ant_model or 'any'})")
                continue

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

            print(f"\n  ── {ds_name}/{seg_name} ── "
                  f"ctx={len(context_frames)}f gen={num_gen_frames}f "
                  f"@ {gen_fps:.0f}fps  pred={Path(pred_path).name}")

            for cond in conditioning_modes:
                try:
                    chunk_sizes, entries = build_conditioning(
                        cond, pred, num_gen_frames, gen_fps, gen_per_chunk,
                        chunk_policy=chunk_policy,
                        min_chunk_frames=min_chunk_frames,
                        style_suffix=style_suffix,
                        include_mishap=include_mishap,
                        negative_prompt=negative_prompt,
                        sample=sample, dataset_name=ds_name,
                        prompt_builder=prompt_builder,
                    )
                except Exception as e:
                    print(f"     [{cond}] prompt build FAILED: {e}")
                    continue

                prompt_record = {
                    "anticipation_prompts": entries,
                    "meta": {
                        "conditioning": cond,
                        "chunk_policy": chunk_policy,
                        "chunk_sizes": chunk_sizes,
                        "generation_fps": gen_fps,
                        "prediction_path": pred_path,
                        "anticipation_method": ant_method,
                        "anticipation_model": ant_model,
                    },
                }

                if args.export_textual:
                    # The textual-anticipation JSON consumed by
                    # run_generation_v2v.py (prompt_style: anticipated).
                    # Works under --dry-run too: export the prompts
                    # without generating any video (no model load).
                    tex_path = os.path.join(
                        output_dir, "anticipation", "textual", ds_name,
                        f"{seg_name}_anticipation.json")
                    os.makedirs(os.path.dirname(tex_path), exist_ok=True)
                    with open(tex_path, "w", encoding="utf-8") as f:
                        json.dump(prompt_record, f, indent=2)
                    print(f"     [{cond}] exported → {tex_path}")

                if args.dry_run:
                    print(f"     [{cond}] chunks={chunk_sizes}")
                    for i, e in enumerate(entries):
                        print(f"       chunk {i}: "
                              f"{e.get('positive_prompt', '')!r}")
                        if e.get("events"):
                            print(f"         events: {e['events']}")
                    continue

                for vname, vcfg in variants:
                    if layout == "method":
                        it = iteration_by_method[(cond, vname)]
                        out_path = os.path.join(
                            guided_root, cond, vname, str(it),
                            ds_name, f"{seg_name}.mp4")
                        prompts_path = os.path.join(
                            os.path.dirname(out_path),
                            f"{seg_name}_prompts.json")
                    else:
                        it = None
                        out_path = os.path.join(
                            guided_root, ds_name, seg_name,
                            f"{cond}__{vname}.mp4")
                        prompts_path = os.path.join(
                            os.path.dirname(out_path),
                            f"{cond}__{vname}_prompts.json")
                    os.makedirs(os.path.dirname(out_path), exist_ok=True)

                    if args.skip_existing \
                            and output_is_complete(out_path, model_name):
                        # Fail-closed for sidecar models: an
                        # interrupted/incomplete mp4 is regenerated,
                        # never accepted (legacy models keep the
                        # existence semantics inside output_is_complete).
                        print(f"     [{cond}/{vname}] complete → skip")
                        continue

                    with open(prompts_path, "w", encoding="utf-8") as f:
                        json.dump(prompt_record, f, indent=2)

                    t0 = time.time()
                    use_lossless = model_name in LOSSLESS_ASSEMBLY_MODELS
                    try:
                        run_id = None
                        if use_lossless:
                            run_id = new_run_id()
                            mark_output_in_progress(
                                out_path, run_id,
                                extra={"model": model_name,
                                       "variant": vname,
                                       "anticipation_conditioning": cond})
                        gen_result = _generate_with_chunk_plan(
                            backend=backend,
                            model_name=model_name,
                            context_frames=context_frames,
                            chunk_sizes=chunk_sizes,
                            chunk_entries=entries,
                            fallback_prompt=entries[0].get(
                                "positive_prompt", ""),
                            width=width,
                            height=height,
                            output_path=out_path,
                            fps=int(round(gen_fps)),
                            ctx_budget=ctx_budget,
                            seed=seed,
                            anchor_frames=anchor_frames,
                            plugin_config=vcfg,
                            collect_frames=use_lossless,
                            run_id=run_id,
                        )
                        align_meta = build_align_meta(
                            stem=seg_name,
                            comparison_mode=MODE_FUTURE_ONLY,
                            gen_start=len(context_frames),
                            gen_fps=gen_fps,
                            orig_fps=seg_fps,
                            pnr_frame_relative=pnr_idx,
                            source="anticipation_guided",
                        )
                        if use_lossless:
                            # Same completion transaction as the main
                            # runner: single encode → validate → align
                            # + run sidecars (shared run_id) → atomic
                            # complete flag; chunk artifacts dropped
                            # only after success.
                            _, gen_frames_final, chunk_meta = gen_result
                            gen_start = finalize_output_video(
                                gen_frames_final, context_frames,
                                out_path, int(round(gen_fps)),
                                context_frames[0].width,
                                context_frames[0].height,
                                chunk_meta=chunk_meta,
                                extra_meta={
                                    "model": model_name,
                                    "variant": vname,
                                    "anticipation_conditioning": cond,
                                    "anticipation_method": ant_method,
                                },
                                align_meta=align_meta,
                                run_id=run_id,
                            )
                            _cleanup = getattr(gen_frames_final,
                                               "cleanup", None)
                            if callable(_cleanup):
                                _cleanup()
                        else:
                            gen_start = _prepend_input_frames(
                                out_path, context_frames,
                                int(round(gen_fps)))
                            align_meta["gen_start"] = gen_start
                            try:
                                write_align_sidecar(out_path, align_meta)
                            except Exception as sidecar_err:
                                print(f"     [{cond}/{vname}] align "
                                      f"sidecar warning: {sidecar_err}")
                        elapsed = time.time() - t0
                        status = "ok"
                        print(f"     [{cond}/{vname}] {elapsed:6.1f}s "
                              f"→ {out_path}")
                    except Exception as e:
                        gen_start = None
                        elapsed = time.time() - t0
                        status = f"ERROR: {e}"
                        print(f"     [{cond}/{vname}] FAILED after "
                              f"{elapsed:.1f}s: {e}")
                    print(f"TIMING | variant={cond}.{vname} | "
                          f"dataset={ds_name} | segment={seg_name} | "
                          f"iteration={it} | res={width}x{height} | "
                          f"elapsed_s={elapsed:.2f} | output={out_path} | "
                          f"status={status}", flush=True)
                    plugin_stats = getattr(
                        backend, "last_plugin_stats", None) or {}
                    for _pname, _prec in plugin_stats.items():
                        print(f"PLUGIN | variant={cond}.{vname} | "
                              f"dataset={ds_name} | "
                              f"segment={seg_name} | "
                              f"plugin={_pname} | {_prec}",
                              flush=True)
                    results.append({
                        "dataset": ds_name, "segment": seg_name,
                        "conditioning": cond, "variant": vname,
                        "status": status,
                        "plugin_stats": plugin_stats,
                        "elapsed_s": round(elapsed, 2),
                        "output": out_path,
                        "n_chunks": len(chunk_sizes),
                        "chunk_sizes": chunk_sizes,
                        "iteration": it,
                        "resolution": f"{width}x{height}",
                        "prediction_path": pred_path,
                        "comparison_mode": MODE_FUTURE_ONLY,
                        "gen_start": gen_start,
                        "gen_fps": gen_fps,
                        "orig_fps": seg_fps,
                        "pnr_frame_relative": pnr_idx,
                    })
            done += 1

    if args.dry_run:
        print("\n  Dry run complete.")
        return 0

    os.makedirs(guided_root, exist_ok=True)
    summary_path = os.path.join(
        guided_root, f"summary_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 68)
    print("  SUMMARY")
    print("=" * 68)
    by_seg = {}
    for r in results:
        by_seg.setdefault((r["dataset"], r["segment"]), []).append(r)
    for (dsn, seg), rows in sorted(by_seg.items()):
        print(f"\n  {dsn}/{seg}")
        print(f"    {'conditioning':<20} {'variant':<14} {'time(s)':>8} "
              f"{'chunks':>6} status")
        for x in rows:
            print(f"    {x['conditioning']:<20} {x['variant']:<14} "
                  f"{x['elapsed_s']:>8.1f} {x['n_chunks']:>6} {x['status']}")
    print(f"\n  Wrote {summary_path}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())
