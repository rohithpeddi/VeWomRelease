#!/usr/bin/env python3
"""
IntentAlign Cross-Attention Diagnostic — does Wan's cross-attention
localize intention semantics?

This is the go/no-go experiment for the IntentAlign plugin: before
enabling gradient guidance, verify that the intention tokens of the
prompt (anticipated events) produce *localized* cross-attention over
the video latent tokens — in space (salient somewhere) and in time
(profiles that move with the described event order).  If the profiles
are diffuse, guidance has no signal to amplify and the learned-probe
fallback (a trained alignment head) is needed instead.

The script runs ONE single-call V2V generation per segment with the
real pipeline, IntentAlign in ``diagnose`` mode (capture-only, no
guidance), then summarizes the dumped attention profiles:

- **peak share** — max over latent frames of the frame-normalized
  profile (1/F = uniform; ≫1/F = localized in time).
- **temporal entropy** — normalized entropy of the profile
  (1.0 = uniform/diffuse, 0.0 = a single frame).
- **window mass** — attention mass inside the event's expected temporal
  window (only for events with windows).
- **order agreement** — fraction of event pairs whose attention peaks
  appear in the same order as their windows.

Run on a GPU machine::

    conda activate vewom_gen

    python scripts/run_intent_attn_diagnostic.py \
        configs/generation/generation_pragya_wan.yaml \
        --datasets captaincook --num-segments 1

    # Faster preview at reduced resolution
    python scripts/run_intent_attn_diagnostic.py \
        configs/generation/generation_pragya_wan.yaml \
        --video-ids ood_captaincook_54 --width 480 --height 272

    # Re-summarize existing dumps without a GPU
    python scripts/run_intent_attn_diagnostic.py --summarize-only \
        <output_dir>/intent_attn_diagnostics/<dataset>/<segment>

Interpretation rule of thumb: peak share ≥ 3x uniform and entropy
≤ 0.85 for most event groups → the training-free probe is viable;
profiles indistinguishable from uniform → don't enable guide mode.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

# Project root on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ---------------------------------------------------------------------------
# Summary math (numpy only — usable without torch/GPU via --summarize-only)
# ---------------------------------------------------------------------------

def summarize_diagnostics(diag_dir: str) -> dict:
    """Aggregate all ``intent_attn_chunk*.npz`` dumps in a directory.

    Returns a JSON-serializable summary with per-group localization
    statistics (averaged over denoising steps and query blocks).
    """
    import numpy as np

    diag_dir = Path(diag_dir)
    chunks = sorted(diag_dir.glob("intent_attn_chunk*.npz"))
    if not chunks:
        raise FileNotFoundError(f"No intent_attn_chunk*.npz in {diag_dir}")

    chunk_summaries = []
    for npz_path in chunks:
        meta_path = npz_path.with_suffix(".json")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        data = np.load(npz_path)
        profiles = data["profiles"].astype(np.float64)  # (n_records, G, F)
        if profiles.ndim != 3 or profiles.shape[0] == 0:
            continue

        # Mean over (step, block) records → (G, F); restrict to the
        # generated region so context frames don't dilute the stats.
        mean_prof = profiles.mean(axis=0)
        ctx = int(meta.get("context_latent_frames") or 0)
        gen_prof = mean_prof[:, ctx:] if ctx < mean_prof.shape[1] else mean_prof
        G, F = gen_prof.shape
        uniform = 1.0 / max(F, 1)

        groups = meta.get("groups", [])
        group_stats = []
        peaks = []
        for g in range(G):
            p = gen_prof[g]
            total = p.sum()
            if total <= 0:
                group_stats.append(None)
                peaks.append(None)
                continue
            p = p / total
            peak_share = float(p.max())
            peak_frame = int(p.argmax())
            ent = float(-(p * np.log(np.clip(p, 1e-12, None))).sum())
            ent_norm = ent / math.log(F) if F > 1 else 0.0
            stat = {
                "label": groups[g]["label"] if g < len(groups) else f"g{g}",
                "peak_share": round(peak_share, 4),
                "peak_over_uniform": round(peak_share / uniform, 2),
                "peak_frame": peak_frame,
                "temporal_entropy": round(ent_norm, 4),
            }
            window = groups[g].get("window") if g < len(groups) else None
            if window:
                f0 = max(int(math.floor(window[0] * F)), 0)
                f1 = min(max(int(math.ceil(window[1] * F)) - 1, f0), F - 1)
                stat["window"] = window
                stat["window_mass"] = round(float(p[f0:f1 + 1].sum()), 4)
                stat["window_frames"] = [f0, f1]
            group_stats.append(stat)
            peaks.append((window[0] if window else None, peak_frame))

        # Order agreement over windowed pairs: do attention peaks appear
        # in the same order as the event windows?
        windowed = [(w, pf) for w, pf in [p for p in peaks if p] if
                    w is not None]
        agree, pairs = 0, 0
        for i in range(len(windowed)):
            for j in range(i + 1, len(windowed)):
                (wi, pi), (wj, pj) = windowed[i], windowed[j]
                if wi == wj or pi == pj:
                    continue
                pairs += 1
                if (wi < wj) == (pi < pj):
                    agree += 1

        chunk_summaries.append({
            "chunk_idx": meta.get("chunk_idx"),
            "prompt": meta.get("prompt", "")[:200],
            "n_records": int(profiles.shape[0]),
            "gen_latent_frames": F,
            "uniform_share": round(uniform, 4),
            "order_agreement": round(agree / pairs, 3) if pairs else None,
            "groups": [s for s in group_stats if s],
        })

    return {"diag_dir": str(diag_dir), "chunks": chunk_summaries}


def _print_summary(summary: dict) -> None:
    for chunk in summary["chunks"]:
        print(f"\n  Chunk {chunk['chunk_idx']} "
              f"({chunk['n_records']} records, "
              f"{chunk['gen_latent_frames']} gen latent frames, "
              f"uniform={chunk['uniform_share']:.3f})")
        print(f"  {'event':<40} {'peak/unif':>9} {'entropy':>8} "
              f"{'win mass':>9} {'peak@':>6}")
        for g in chunk["groups"]:
            wm = g.get("window_mass")
            print(f"  {g['label'][:40]:<40} "
                  f"{g['peak_over_uniform']:>9.2f} "
                  f"{g['temporal_entropy']:>8.3f} "
                  f"{(f'{wm:.3f}' if wm is not None else '—'):>9} "
                  f"{g['peak_frame']:>6}")
        if chunk.get("order_agreement") is not None:
            print(f"  order agreement (windowed events): "
                  f"{chunk['order_agreement']:.0%}")


# ---------------------------------------------------------------------------
# Generation driver
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Probe Wan cross-attention localization of intention "
                    "tokens (IntentAlign diagnose mode).",
    )
    parser.add_argument("config", nargs="?", default=None,
                        help="Path to generation config YAML")
    parser.add_argument("--datasets", type=str, default=None,
                        help="Comma-separated dataset names")
    parser.add_argument("--num-segments", type=int, default=1,
                        help="Segments per dataset (default 1)")
    parser.add_argument("--video-ids", type=str, default=None,
                        help="Comma-separated video IDs to restrict to")
    parser.add_argument("--width", type=int, default=None,
                        help="Override width (smaller = faster)")
    parser.add_argument("--height", type=int, default=None,
                        help="Override height")
    parser.add_argument("--query-blocks", type=int, default=6,
                        help="Shallow blocks to probe (default 6)")
    parser.add_argument("--every-n-steps", type=int, default=1,
                        help="Capture every Nth denoising step (default 1)")
    parser.add_argument("--model", type=str, default="wan22_vace",
                        help="V2V model (only wan22_vace supports plugins)")
    parser.add_argument("--summarize-only", type=str, default=None,
                        metavar="DIR",
                        help="Skip generation; summarize existing dumps "
                             "in DIR (no GPU needed)")
    args = parser.parse_args()

    if args.summarize_only:
        summary = summarize_diagnostics(args.summarize_only)
        _print_summary(summary)
        out = os.path.join(args.summarize_only, "summary.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\n  Summary written → {out}")
        return

    from configs import load_base_config, get_output_dir, set_config_path
    if args.config:
        set_config_path(args.config)

    from models.vid_gen.prompt_builder import V2VPromptBuilder
    from scripts.run_generation_v2v import (
        MODEL_MAX_FRAMES, MODEL_NATIVE_FPS,
        _extract_context_frames, _compute_post_pnr_seconds,
        _resample_frames_to_fps, _read_segment_fps, _load_v2v_backend,
        _align_ctx_budget, DEFAULT_CHUNK_CONTEXT,
        _load_anticipated_prompts, _load_predicted_continuation,
    )
    from models.vid_gen.plugins.intent_align import derive_event_windows
    from dataloader.generation_loader import get_generation_datasets

    cfg = load_base_config()
    gen_cfg = cfg.get("generation", {})
    output_dir = str(get_output_dir())
    run_cfg = cfg.get("scripts", {}).get("run", {})
    v2v_cfg = cfg.get("scripts", {}).get("generation_v2v", {})

    datasets = (args.datasets.split(",") if args.datasets
                else run_cfg.get("datasets", ["captaincook"]))
    video_ids = set(args.video_ids.split(",")) if args.video_ids else None
    from configs.setting_aliases import normalize_setting
    prompt_style = normalize_setting(v2v_cfg.get("prompt_style", "baseline"))
    prompt_builder = V2VPromptBuilder(gen_cfg.get("prompt_config", {}))

    resolution = gen_cfg.get("resolution", {}).get(
        args.model, {"width": 832, "height": 480},
    )
    width = args.width or resolution["width"]
    height = args.height or resolution["height"]
    model_max = MODEL_MAX_FRAMES.get(args.model, 81)
    ctx_budget = _align_ctx_budget(
        v2v_cfg.get("chunk_context_frames", DEFAULT_CHUNK_CONTEXT),
        model_max,
    )

    print("=" * 70)
    print("  IntentAlign Cross-Attention Diagnostic (diagnose mode)")
    print("=" * 70)
    print(f"  Model: {args.model} @ {width}x{height} | "
          f"query_blocks={args.query_blocks} | "
          f"capture every {args.every_n_steps} step(s)")

    backend = _load_v2v_backend(args.model)

    ds_map = get_generation_datasets(datasets)
    for ds_name, ds in ds_map.items():
        done = 0
        for seg_idx in range(len(ds)):
            if done >= args.num_segments:
                break
            sample = ds[seg_idx]
            if sample["num_frames"] == 0:
                continue
            video_id = sample["video_id"]
            if video_ids and video_id not in video_ids:
                continue
            segment_id = sample["segment_id"]
            frames_dir = sample.get("frames_dir", "")
            seg_dir_name = Path(frames_dir).name if frames_dir else (
                f"{video_id}_seg{segment_id}"
            )

            seg_fps = _read_segment_fps(frames_dir)
            gen_fps = float(MODEL_NATIVE_FPS.get(args.model, seg_fps))
            gen_fps = min(gen_fps, seg_fps) if seg_fps > 0 else gen_fps

            context_frames, _pnr = _extract_context_frames(sample)
            if gen_fps < seg_fps:
                context_frames = _resample_frames_to_fps(
                    context_frames, seg_fps, gen_fps,
                )
            context_frames = context_frames[-ctx_budget:]

            post_pnr_s = _compute_post_pnr_seconds(sample, seg_fps)
            num_gen = min(
                max(9, int(round(post_pnr_s * gen_fps))),
                model_max - ctx_budget,
            )

            # Prompt + events: anticipated JSON chunk 0 if present,
            # otherwise built prompt + state-JSON-derived events.
            events = None
            chunk_prompts = _load_anticipated_prompts(
                output_dir, ds_name, frames_dir, video_id, segment_id,
            )
            if chunk_prompts:
                prompt = chunk_prompts[0]["positive_prompt"]
                events = chunk_prompts[0].get("events")
            else:
                prompt = prompt_builder.build(
                    sample=sample, dataset_name=ds_name,
                    prompt_style=(
                        prompt_style if prompt_style != "anticipated"
                        else "baseline"
                    ),
                )
            if not events:
                cont = _load_predicted_continuation(
                    output_dir, ds_name, frames_dir, video_id, segment_id,
                )
                if cont and gen_fps > 0:
                    events = derive_event_windows(
                        cont, chunk_start_s=0.0,
                        chunk_duration_s=num_gen / gen_fps,
                    ) or None

            diag_dir = os.path.join(
                output_dir, "intent_attn_diagnostics", ds_name, seg_dir_name,
            )
            plugin_config = {
                "intent_align": {
                    "enabled": True,
                    "mode": "diagnose",
                    "query_blocks": args.query_blocks,
                    "every_n_steps": args.every_n_steps,
                    "active_step_range": [0.0, 1.0],
                    "diagnostic_dir": diag_dir,
                },
            }

            print(f"\n  [{ds_name}] {seg_dir_name}: "
                  f"{len(context_frames)} ctx + {num_gen} gen frames | "
                  f"{len(events) if events else 0} events "
                  f"{'(state-derived)' if events else '(keyword fallback)'}")

            video_path = os.path.join(diag_dir, "diagnostic_gen.mp4")
            backend.generate_v2v(
                context_frames=context_frames,
                prompt=prompt,
                num_gen_frames=num_gen,
                width=width,
                height=height,
                output_path=video_path,
                fps=int(round(gen_fps)),
                seed=int(gen_cfg.get("seed", 42)),
                subsample=False,
                plugin_config=plugin_config,
                chunk_idx=0,
                intent_events=events,
            )

            summary = summarize_diagnostics(diag_dir)
            _print_summary(summary)
            with open(os.path.join(diag_dir, "summary.json"),
                      "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print(f"  Dumps + summary → {diag_dir}")
            done += 1

    backend.unload()
    print("\n  Diagnostic complete. peak/unif ≥ 3 and entropy ≤ 0.85 on "
          "most events → guide mode is viable.")


if __name__ == "__main__":
    main()
