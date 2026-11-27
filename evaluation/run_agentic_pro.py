#!/usr/bin/env python3
"""
CLI for the PRO evaluator (setup/AGENTIC_EVALUATION_PRO.md §10).

    python -m evaluation.run_agentic_pro \
        --original-cache <root>/original --generated-cache <root>/<cell> \
        --segments-root <segments> --model-key qwen38_27b \
        --timelines timelines.json --layers L1 L2 L3 L4 L5

``--layers`` runs any PREFIX (L1 only; L1-L2; ...) — that is what the §13.4 layer ablation needs,
and it is part of the EXECUTION PROFILE, so an L1-only run can never be tabulated beside a full
one without the aggregator saying so.

``--dry-run`` validates the configs, prints the manifests, the evaluator version and the execution
profile, and touches no cache and no model.

``--replay`` RESCORES: it loads the immutable records already written under the cache root and
recomputes the scores from them, without a model and without rewriting them.  It fails when the
records are absent, because a replay reproduces a run rather than standing in for one.
``--no-model`` is the different thing that used to share that flag: run the deterministic layers
with no judge at all.  Nothing is confirmed, every category's noise floor is unknown and nothing
is scored — useful for a smoke test or for auditing the tool rules, never for a benchmark number.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("agentic_pro")


def resolve_model_dir(model_dir: Optional[str], config: Optional[Path]) -> Optional[Path]:
    """Where the checkpoints live: ``--model-dir``, else ``--config``'s ``model_dir``, else the
    site config.

    The last of the three is what `configs.get_model_dir()` does, and it reads
    ``configs/evaluation/evaluation.yaml`` — a file that exists on no machine in this project;
    the repo ships ``evaluation_pragya.yaml`` and ``evaluation_utd.yaml`` and the r4 CLI picks one
    with ``--config``.  Resolving it here keeps the version stamp honest too: an unresolved
    directory makes ``model_revision`` degrade to ``@unknown``, i.e. an evaluator version that
    does not identify the weights it ran on.
    """
    if model_dir:
        return Path(model_dir)
    if config:
        try:
            import yaml
            with open(config, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
            if raw.get("model_dir"):
                return Path(str(raw["model_dir"]))
        except Exception as e:                     # noqa: BLE001 — a bad config is reported, not fatal
            logger.warning("could not read model_dir from %s: %s", config, e)
    try:
        from configs import get_model_dir
        return Path(get_model_dir())
    except Exception as e:                         # noqa: BLE001
        logger.warning("no site config for the checkpoint directory (%s); pass --model-dir "
                       "or --config configs/evaluation/evaluation_<site>.yaml", e)
        return None


def _load_model(model_key: str, model_dir: Optional[Path] = None):
    """The same loader ladder the r4 evaluator uses, so ``model_revision`` identifies the same
    checkpoint and the two evaluators cannot disagree about which weights ran."""
    if model_key == "qwen36":
        from models.vlms.qwen36 import Qwen36Model
        return Qwen36Model()
    if model_key == "qwen38_27b":
        from models.vlms.qwen36 import Qwen36Model
        if model_dir is None:
            raise SystemExit(
                "qwen38_27b needs a checkpoint directory: pass --model-dir <dir containing "
                "qwen38_27b> or --config configs/evaluation/evaluation_<site>.yaml")
        return Qwen36Model(model_id=str(Path(model_dir) / "qwen38_27b"))
    if model_key == "qwen25_vl":
        from models.vlms.qwen25_vl import Qwen25VLModel
        return Qwen25VLModel()
    raise SystemExit(f"unknown --model-key {model_key}")


def _video_for(cache_dir: Path, video_root: Optional[Path]) -> Optional[Path]:
    """The mp4 belonging to a cache directory, or ``None``.

    The segment videos are named by the `stem_of` form — `ood_oops_1004_seg0_4p380_7p942.mp4` —
    while a cache directory keeps the content hash and the `_original` / `__ext<N>s` suffixes.
    Asking for `<dir name>.mp4` therefore never matched anything, and a missing video means no
    evidence grid, which means `require_grid` refuses every confirmation and nothing is scorable.

    Tries the stem first, then the directory name, then a unique prefix match, and reports the
    miss rather than failing silently.
    """
    if not video_root:
        return None
    from evaluation.scoring import cache_io
    root = Path(video_root)
    name = cache_dir.name
    # `stem_of` is the right form for BOTH sides: it strips `_original` and the content hash but
    # keeps `__ext<N>s`, which is exactly how the mp4s are named —
    # `ood_oops_1004_seg0_4p380_7p942.mp4` and `ood_oops_1004_seg0_4p380_6p468__ext4s.mp4`.
    for cand in (cache_io.stem_of(name), name, cache_io.seg_base_of(name)):
        if not cand:
            continue
        p = root / f"{cand}.mp4"
        if p.exists():
            return p
    hits = sorted(root.glob(f"{cache_io.seg_base_of(name)}*.mp4"))
    if len(hits) == 1:
        return hits[0]
    logger.warning("no video for %s under %s (tried stem/name/base%s): evidence grids cannot be "
                   "rendered for it, so its confirmations will report unavailable",
                   name, root, f"; {len(hits)} ambiguous prefix matches" if hits else "")
    return None


def _root_tag(path: Path) -> str:
    """Which cache TREE a path belongs to, as a machine-independent name.

    `--generated-cache .../ClosedVideoWorldOODCache_fs3/detection/pixverse/oops` and its `_fs3`-less
    twin differ only in this one component — the per-cell subdirectories are named identically —
    so the tree name is the whole identity, and the absolute prefix is noise that would make the
    same logical run hash differently on two machines.  Falls back to the directory's own name
    when nothing in the path looks like a cache tree.
    """
    parts = Path(path).resolve().parts
    for part in reversed(parts):
        if "cache" in part.lower():
            return part
    return parts[-1] if parts else str(path)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Agentic PRO evaluation (design r0.3, implementation r0.4)")
    p.add_argument("--original-cache", type=Path, help="the segment's ORIGINAL cache directory")
    p.add_argument("--generated-cache", type=Path, help="the cell's generated cache root")
    p.add_argument("--bank-caches", type=Path, nargs="*", default=None,
                   help="calibration bank originals' cache directories (§3.6)")
    p.add_argument("--cache-overlay", type=Path, nargs="*", default=None,
                   help="further cache ROOTS holding the same segments under a different "
                        "directory hash. Each tool is resolved from the first root that has it, "
                        "primary first, so the roots UNION rather than replace one another. "
                        "Joined on `cache_io.stem_of`, which strips `_original` and the 8-hex "
                        "hash. Changes nothing about which tools are read — only where they are "
                        "found.")
    p.add_argument("--segments-root", type=Path, default=None)
    p.add_argument("--video-root", type=Path, default=None, help="original segment mp4s (for grids)")
    p.add_argument("--generated-videos", type=Path, default=None, help="<root>/<gen_video_id>.mp4")
    p.add_argument("--cache-root", type=Path, default=None,
                   help="where <root>/agentic_pro/<version>/<profile>/ is written")
    p.add_argument("--stem", type=str, default="", help="segment stem; inferred from the cache dir")
    p.add_argument("--video-ids", nargs="*", default=None,
                   help="generated video ids (or stems) to evaluate; default is every pair found")
    p.add_argument("--limit", type=int, default=None,
                   help="evaluate at most this many (original, generated) pairs")
    p.add_argument("--generator", type=str, default="", help="the experimental cell's generator")
    p.add_argument("--model-key", type=str, default="qwen38_27b")
    p.add_argument("--model-dir", type=str, default=None,
                   help="directory CONTAINING the checkpoint folder (e.g. ~/WEIGHTS)")
    p.add_argument("--config", type=Path, default=None,
                   help="site config supplying model_dir, e.g. "
                        "configs/evaluation/evaluation_pragya.yaml")
    p.add_argument("--gen-fps", type=float, default=16.0)
    p.add_argument("--orig-fps", type=float, default=30.0)
    p.add_argument("--pnr-frame", type=int, default=0)
    p.add_argument("--timelines", type=Path, default=None,
                   help="scripts/build_timeline_records.py output (G5); without it the cache "
                        "extent is used and the timeline is marked untrusted")
    p.add_argument("--layers", nargs="*", default=None, choices=["L1", "L2", "L3", "L4", "L5"],
                   help="run this PREFIX of the layers (part of the execution profile)")
    p.add_argument("--execution-config", type=Path, default=None)
    p.add_argument("--set", action="append", default=[], metavar="PATH=VALUE",
                   help="override an execution-profile field, e.g. --set caps.l1.max_looks=2 "
                        "(it changes the profile hash, which is the point)")
    p.add_argument("--config-dir", type=Path, default=None)
    p.add_argument("--prompt-dir", type=Path, default=None)
    p.add_argument("--batch-size", type=int, default=None,
                   help="widest group sent to the backend in one generate_batch (profile field "
                        "model.batch_size). 1 = sequential, the pre-r0.7 behaviour. Measured on "
                        "one A100-80GB with real grids: 1=9.342 s/call, 8=1.672, 16=0.984, "
                        "32=0.550.")
    p.add_argument("--no-l1-scan", action="store_true",
                   help="skip proposer 2, the L1 MLLM window scan (profile field "
                        "proposers.l1_scan=false). It raised 0 surviving candidates in all 7 "
                        "videos of job 72160 while costing 52-286 calls per cell. Turning it off "
                        "NARROWS what can be found, so it changes the profile hash and those runs "
                        "cannot be tabulated with scans-on runs.")
    p.add_argument("--no-reuse-records", action="store_true",
                   help="recompute L1-L4 for a video even when records for it already exist under "
                        "this evaluator_version and execution_profile. The default reuses them, "
                        "which is what stops each cell re-annotating the shared original.")
    p.add_argument("--replay", action="store_true",
                   help="RESCORE existing records: loads the immutable annotations, tuples, "
                        "events, links and verdicts from the cache and recomputes the scores "
                        "without a model and without rewriting them. Fails if they are absent.")
    p.add_argument("--no-model", action="store_true",
                   help="run the pipeline with NO model: the deterministic layers produce "
                        "records, nothing is confirmed, every category is unscored. For smoke "
                        "tests and for auditing the tool rules — not for a benchmark number.")
    p.add_argument("--verify-weights", action="store_true",
                   help="digest the weight CONTENTS for model_revision (minutes; release runs)")
    p.add_argument("--dry-run", action="store_true",
                   help="validate configs and print the versions; no caches, no model")
    p.add_argument("--output", type=Path, default=None, help="write the run summary here")
    p.add_argument("--log-level", type=str, default="INFO")
    return p


def _overrides(pairs: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for raw in pairs or []:
        if "=" not in raw:
            raise SystemExit(f"--set expects PATH=VALUE, got {raw!r}")
        path, value = raw.split("=", 1)
        try:
            out[path.strip()] = json.loads(value)
        except json.JSONDecodeError:
            out[path.strip()] = value
    return out


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, str(args.log_level).upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from evaluation.agentic_pro.execution import ExecutionProfile
    from evaluation.agentic_pro.runner import ProConfig, ProRunner, build_view, evaluator_version, versions

    overrides = _overrides(args.set)
    if args.layers:
        overrides["layers"] = list(args.layers)
    if args.batch_size is not None:
        overrides["model.batch_size"] = int(args.batch_size)
    if args.no_l1_scan:
        overrides["proposers.l1_scan"] = False
    if args.cache_overlay:
        overrides["inputs.cache_overlays"] = [_root_tag(d) for d in args.cache_overlay]
    if args.original_cache:
        overrides["inputs.original_root"] = _root_tag(args.original_cache)
    if args.generated_cache:
        overrides["inputs.generated_root"] = _root_tag(args.generated_cache)
    profile = ExecutionProfile.load(args.config_dir, args.execution_config, overrides)

    resolved_model_dir = resolve_model_dir(args.model_dir, args.config)
    version = evaluator_version(args.model_key, str(resolved_model_dir) if resolved_model_dir else None,
                                args.verify_weights, args.config_dir, args.prompt_dir)
    header = {"evaluator_version": version, "execution_profile": profile.profile_hash,
              "layers": profile.layers,
              "versions": versions(args.model_key,
                                   str(resolved_model_dir) if resolved_model_dir else None),
              "profile_fields": profile.fields()}
    print(json.dumps(header, indent=2, default=str))

    if args.dry_run:
        from evaluation.agentic_pro.taxonomy import load_config, load_rubrics, load_taxonomy
        tax = load_taxonomy(str(args.config_dir) if args.config_dir else None)
        rub = load_rubrics(str(args.config_dir) if args.config_dir else None)
        cfg = load_config(str(args.config_dir) if args.config_dir else None)
        print(json.dumps({"categories": sorted(tax.categories),
                          "mechanisms": sum(len(tax.mechanisms_of(c)) for c in tax.categories),
                          "rubric_families": sorted((rub.get("rubrics") or {}).keys()),
                          "scorable_categories": (cfg.get("scores") or {}).get("category_eligibility"),
                          }, indent=2))
        return 0

    if not args.original_cache or not args.generated_cache:
        raise SystemExit("--original-cache and --generated-cache are required (or use --dry-run)")

    timelines: Optional[Dict[str, Dict[str, Any]]] = None
    if args.timelines and Path(args.timelines).exists():
        from evaluation.scoring.timeline import load_records
        timelines = load_records(Path(args.timelines))
    elif args.timelines:
        logger.warning("%s does not exist: the cache extent is used and the timeline is untrusted",
                       args.timelines)

    # -- pair discovery -----------------------------------------------------------------------
    # `--original-cache` is either ONE segment's cache directory or a ROOT of many. The real
    # layout is the second, and an original is never named like its generation, so the pairing
    # goes through the repo's own `stem_of` normalisation rather than a name match.
    from evaluation.scoring import cache_io

    orig_arg, gen_arg = Path(args.original_cache), Path(args.generated_cache)
    single = (orig_arg / "object_tracker.json").exists()
    if single:
        work = [(args.stem or orig_arg.name, orig_arg, gen_arg / g)
                for g in (args.video_ids or [p.name for p in sorted(gen_arg.iterdir()) if p.is_dir()])]
    else:
        o_ids = cache_io.discover_videos(orig_arg)
        g_ids = cache_io.discover_videos(gen_arg)
        pairs = cache_io.match_pairs(o_ids, g_ids)
        if args.video_ids:
            # accept the full generated id, its `stem_of` form, or the SEGMENT BASE
            # (`ood_oops_1004_seg0`) — the base is the only name shared across cells, because the
            # end timestamp and the hash differ per generator
            want = set(args.video_ids)
            pairs = [(o, g) for o, g in pairs
                     if g in want or cache_io.stem_of(g) in want or cache_io.seg_base_of(g) in want]
        logger.info("pair discovery: %d originals x %d generated -> %d pairs",
                    len(o_ids), len(g_ids), len(pairs))
        work = [(cache_io.stem_of(g), orig_arg / o, gen_arg / g) for o, g in pairs]
    if args.limit:
        work = work[: int(args.limit)]
    if not work:
        raise SystemExit("no (original, generated) pair to evaluate: check the two cache roots")
    logger.info("evaluating %d pair(s)", len(work))

    cfg = ProConfig(cache_root=Path(args.cache_root or args.generated_cache),
                    model_key=args.model_key,
                    model_dir=str(resolved_model_dir) if resolved_model_dir else None,
                    gen_fps=args.gen_fps, orig_fps=args.orig_fps, timelines=timelines,
                    video_root=args.video_root, generated_videos=args.generated_videos,
                    replay=bool(args.replay), verify_weights=bool(args.verify_weights),
                    config_dir=args.config_dir, prompt_dir=args.prompt_dir,
                    cache_overlays=tuple(Path(d) for d in (args.cache_overlay or [])),
                    reuse_records=not args.no_reuse_records)

    model = None if (args.replay or args.no_model) else _load_model(args.model_key,
                                                                    resolved_model_dir)
    if args.no_model:
        logger.warning("--no-model: nothing will be confirmed, every category's noise floor is "
                       "unknown and no score is a benchmark number.")
    runner = ProRunner(cfg, profile, model)
    settings = runner.settings
    seam_s = float((settings.get("regions") or {}).get("seam_s", 0.5))

    reports: List[Dict[str, Any]] = []
    # the ORIGINAL's Phase 0-4 records are candidate-independent, so they are computed once per
    # segment and reused for every generation of it (§9.1)
    per_segment: Dict[str, Any] = {}
    for stem, orig_dir, gen_dir in work:
        gid = gen_dir.name
        try:
            if stem not in per_segment:
                orig_view = build_view(cfg, stem, "original", orig_dir, "original",
                                       args.pnr_frame, seam_s,
                                       _video_for(orig_dir, args.video_root))
                # the bank needs its videos too: without them its confirmation can never settle,
                # so every floor stays `unknown` and NOTHING is scorable (§3.6)
                bank_views = [build_view(cfg, stem, Path(d).name, Path(d), "original",
                                         args.pnr_frame, seam_s,
                                         _video_for(Path(d), args.video_root))
                              for d in (args.bank_caches or [])]
                pset, thresholds = runner.bootstrap(stem, orig_view, bank_views)
                if args.replay:
                    if bank_views:
                        logger.warning("--replay: ignoring --bank-caches; the frozen calibration "
                                       "is reused and no threshold is rewritten.")
                elif bank_views and thresholds.floors_measured():
                    # B0.7 is in the frozen Phase 0 already.  `bootstrap` reuses `participants`
                    # and `thresholds` from the same file but the bank was re-annotated anyway,
                    # so every cell after the first re-derived the SAME floors from the SAME
                    # eight originals: measured at 51/53/56 min (oops) and 68/70 min
                    # (captaincook) per cell, to byte-identical counts.  The floors ride in
                    # `thresholds.json` under the evaluator_version and execution_profile path,
                    # so reusing them cannot silently import a floor from another protocol.
                    logger.info("segment %s: reusing the measured bank floors from the frozen "
                                "Phase 0 (%d bank videos, %s); B0.7 is not recomputed",
                                stem, thresholds.n_bank,
                                ", ".join(f"{c}:n={len(f.rates)}"
                                          for c, f in sorted(thresholds.floors.items())
                                          if f.measured and f.rates))
                elif bank_views:
                    thresholds = runner.annotate_bank(stem, bank_views, pset, thresholds)
                    from evaluation.agentic.storage import write_json
                    write_json(runner.layout.thresholds_path(stem), thresholds.to_dict())
                else:
                    logger.warning("segment %s: no calibration bank supplied — every category's "
                                   "noise floor is UNKNOWN and nothing is scored", stem)
                orig_records = runner.process_video(stem, orig_view, pset, thresholds)
                runner.write_video(stem, orig_records)
                per_segment[stem] = (pset, thresholds, orig_records)

            pset, thresholds, orig_records = per_segment[stem]
            gen_video = _video_for(gen_dir, args.generated_videos)
            gen_view = build_view(cfg, stem, gid, gen_dir, "generated", args.pnr_frame, seam_s,
                                  gen_video)
            reports.append(runner.run_pair(stem, orig_records, gen_view, pset, thresholds,
                                           generator=args.generator))
        except Exception as e:                     # noqa: BLE001 — one bad candidate is not a run
            logger.exception("candidate %s failed", gid)
            reports.append({"video_id": gid, "stem": stem, "skipped": True,
                            "skip_reason": f"{type(e).__name__}: {e}"})

    stem = work[0][0]
    summary = {**header, "stem": stem, "n_candidates": len(reports),
               "reports": [{"video_id": r.get("video_id"),
                            "anomaly_quality": (r.get("per_video") or {}).get("anomaly_quality"),
                            "semantic_fidelity": (r.get("per_pair") or {}).get("semantic_fidelity"),
                            "verdict": (r.get("per_pair") or {}).get("verdict"),
                            "coverage": r.get("coverage")} for r in reports],
               "caps": runner.ledger.to_dict()}
    if args.output:
        from evaluation.agentic.storage import write_json
        write_json(Path(args.output), summary)
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
