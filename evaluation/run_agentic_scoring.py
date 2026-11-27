"""
run_agentic_scoring — Planner / Verifier / Controller scoring of generated
continuations (setup/AGENTIC_EVALUATION.md, §9 P4).

Phase A builds and freezes one agenda per segment from the original and its
calibration caches; Phase B scores every candidate of the segment on that
frozen agenda; the aggregate refuses mixed evaluator versions (dataset
level) and mixed agenda / anchor / adjudication hashes within a stem
(segment level), groups summaries by experimental cell, bootstraps at the
source-video level and reports pairwise win / loss / tie / abstain.

Usage::

    python -m evaluation.run_agentic_scoring \\
        --original-cache  ~/VideoWorldOODCache/oops \\
        --generated-cache ~/VideoWorldOODCache/oops \\
        --calibration-cache ~/VideoWorldOODCache/anchors/oops \\
        --segments-root /data/.../segments/oops \\
        --weights configs/evaluation/scoring_weights_v4_anchored.yaml \\
        --setting zero_shot --output results/agentic_oops.json

    # numbers only, no model: replay frozen agendas (§6.2)
    python -m evaluation.run_agentic_scoring ... --replay --no-verifier

    # validate configs + manifests without a model (no GPU)
    python -m evaluation.run_agentic_scoring --dry-run

Calibration caches are laid out as ``<calibration-cache>/<role>/<stem>_*``
with roles ``ceiling``, ``floor_frozen``, ``floor_mismatch`` (and the PP/VQ
floor roles of agentic_calibration.yaml once they exist). When no
``floor_mismatch`` directory exists the partner comes from the **calibration
bank** (§5a.3, ``configs/evaluation/agentic_calibration_bank.yaml``): a
versioned, candidate-independent mapping from the ORIGINAL segment's identity
to another segment, resolved to that segment's own original cache. It is never
drawn from the current candidate pool, which used to make Phase A calibration
depend on which candidates happened to be evaluated together. A segment with no
resolvable partner reports ``anchor_missing`` (and is refused outright under
``--require-anchors``).

r4.0 also builds an authoritative TIMELINE per video (§5a.1): pass
``--timelines`` (the output of ``scripts/build_timeline_records.py``) so the
real decoded length is known; without it the caches' own extent is used and the
report says so. ``--min-future-s`` excludes segments whose real post-PNR future
is too short to score — they are listed under ``skipped``, never averaged in.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from evaluation.agentic import comparison as cmp
from evaluation.agentic.calibration import assert_disjoint_corruptions
from evaluation.agentic.calibration_bank import CalibrationBank, MISMATCH_ROLE
from evaluation.agentic.controller import AgenticConfig, CandidateInputs, Controller, RefineConfig
from evaluation.agentic.manifests import load_manifests
from evaluation.agentic.parser import Inventory, Limits
from evaluation.agentic.planner import Planner, SegmentInputs
from evaluation.agentic.schema import ConstructScore
from evaluation.agentic.storage import Layout, sha256_file, write_json
from evaluation.agentic.verifier import Verifier
from evaluation.agentic.versioning import model_revision
from evaluation.scoring import cache_io, timeline as tlm
from evaluation.scoring.aggregate import load_weights

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("run_agentic_scoring")

DESCRIPTION_KEYS = ("description", "step_description", "modified_description", "caption", "narration")
FRAME_COUNT_KEYS = ("total_frames", "num_frames", "n_frames")


# --------------------------------------------------------------------------
# Candidate discovery (one-to-many, review finding 5)
# --------------------------------------------------------------------------


def match_candidates(original_ids: List[str], generated_ids: List[str]) -> Tuple[Dict[str, List[str]], Dict[str, int]]:
    """{original id: [generated ids]} by stem, then by seg-base for closed-model clips."""
    by_stem: Dict[str, str] = {cache_io.stem_of(o): o for o in original_ids}
    out: Dict[str, List[str]] = defaultdict(list)
    unmatched: List[str] = []
    for g in generated_ids:
        stem = cache_io.stem_of(g)
        if stem in by_stem:
            out[by_stem[stem]].append(g)
        else:
            unmatched.append(g)
    if unmatched:
        by_base: Dict[str, str] = {}
        for o in original_ids:
            by_base.setdefault(cache_io.seg_base_of(o), o)
        still: List[str] = []
        for g in unmatched:
            o = by_base.get(cache_io.seg_base_of(g))
            if o is not None:
                out[o].append(g)
            else:
                still.append(g)
        unmatched = still
    counts = {"originals": len(original_ids), "generated_discovered": len(generated_ids),
              "generated_paired": sum(len(v) for v in out.values()), "generated_unpaired": len(unmatched),
              "originals_with_candidates": len(out)}
    if unmatched:
        logger.warning("%d generated caches have no original: %s", len(unmatched), unmatched[:5])
    return dict(out), counts


#: sorted entry names per calibration role directory, listed once per process: a full-benchmark
#: role directory holds ~1,500 entries, and listing + stat-ing all of them for every segment
#: (the old loop) cost millions of metadata calls per cell on Lustre
_DIR_NAMES: Dict[str, List[str]] = {}


def _find_dir(root: Optional[Path], stem: str) -> Optional[Path]:
    """The first directory (in sorted name order) named ``stem`` or ``stem_<suffix>``."""
    if root is None:
        return None
    key = str(root)
    names = _DIR_NAMES.get(key)
    if names is None:
        if not Path(root).exists():
            return None
        names = _DIR_NAMES[key] = sorted(p.name for p in Path(root).iterdir())
    import bisect
    for name in names[bisect.bisect_left(names, stem):]:
        if not name.startswith(stem):
            break                     # names with the prefix `stem` form one contiguous block
        if name == stem or name.startswith(stem + "_"):
            d = Path(root) / name
            if d.is_dir():
                return d
    return None


def _cluster_of(stem: str) -> str:
    return stem.split("_seg")[0]


def mismatch_partner(stem: str, bank: CalibrationBank, cache_dir_of: Dict[str, Path],
                     pool_dir_of: Optional[Dict[str, Path]] = None,
                     source: str = "original") -> Tuple[Optional[Path], Dict[str, Any]]:
    """The ``floor_mismatch`` anchor of a segment, from the BANK (§5a.3).

    Candidate-independent by construction: the partner is a function of the original segment's
    identity and the bank's frozen universe, and its caches come from that segment's own
    original cache (or an explicit pool root).  Returns ``(cache_dir, provenance)``; a ``None``
    directory carries the reason, which the caller publishes as a calibration gap.
    """
    dirs = pool_dir_of if (source == "pool" and pool_dir_of) else cache_dir_of
    res = bank.resolve(stem)                     # the bank alone; the disk never picks the partner
    prov = res.to_dict()
    prov["cache_source"] = source
    if not res.ok:
        return None, prov
    path = dirs.get(res.partner)
    if path is None:
        # the named partner is not on this machine: that is a GAP to publish, not a licence to
        # pick the next available segment (§5a.3)
        prov["reason"] = f"{res.reason}; but {res.partner} has no cache under the {source} root"
        prov["unavailable_partner"] = res.partner
        return None, prov
    prov["cache_dir"] = str(path)
    return path, prov


# --------------------------------------------------------------------------
# Segment inputs (review finding 15)
# --------------------------------------------------------------------------


def _description(seg_meta: Dict[str, Any], stem: str, descriptions: Dict[str, str]) -> Tuple[str, str]:
    if stem in descriptions:
        return str(descriptions[stem]), "descriptions_file"
    base = cache_io.seg_base_of(stem)
    if base in descriptions:
        return str(descriptions[base]), "descriptions_file:seg_base"
    for k in DESCRIPTION_KEYS:
        if seg_meta.get(k):
            return str(seg_meta[k]), f"metadata:{k}"
    return "", "none"


def _video_path(seg_meta: Dict[str, Any], segments_root: Optional[Path], video_root: Optional[Path], stem: str) -> Optional[Path]:
    cands: List[Path] = []
    if seg_meta.get("video_path"):
        cands.append(Path(str(seg_meta["video_path"])))
    for root in (video_root, segments_root):
        if root is not None:
            cands += [Path(root) / f"{stem}.mp4", Path(root) / stem / f"{stem}.mp4"]
    for c in cands:
        if c.exists():
            return c
    return None


def segment_inputs(args: argparse.Namespace, stem: str, orig_dir: Path, descriptions: Dict[str, str],
                   calibration_dirs: Dict[str, Path], timelines: Optional[Dict[str, Dict[str, Any]]] = None,
                   extent_tools: Optional[List[str]] = None) -> SegmentInputs:
    seg_meta = cache_io.load_segment_metadata(args.segments_root, stem) if args.segments_root else {}
    fps = float(seg_meta.get("fps") or 0.0)
    pnr = int(seg_meta.get("pnr_frame_relative") or 0)
    # §5a.1: the length is MEASURED (decoded, else the caches' own extent), and what the metadata
    # claims is kept beside it as a disagreement rather than used as the answer. `total_frames`
    # overstates the real clip on ~90 % of segments and every cache inherits it.
    decoded = tlm.decoded_for(timelines or {}, stem)
    timeline = tlm.build_timeline(orig_dir, video_id=stem, kind="original", seg_meta=seg_meta,
                                  fps=fps or None, decoded=decoded, pnr_frame=pnr,
                                  tools=tuple(extent_tools or tlm.EXTENT_TOOLS))
    n_frames = timeline.n_frames
    if not n_frames:
        for k in FRAME_COUNT_KEYS:
            if seg_meta.get(k):
                n_frames = int(seg_meta[k]); break
    fps = fps or timeline.fps
    inv = Inventory.from_caches(cache_io.load_tool_data(orig_dir, "object_detector"),
                                cache_io.load_tool_data(orig_dir, "object_tracker"),
                                cache_io.load_tool_data(orig_dir, "vlm_discovery"))
    video = _video_path(seg_meta, args.segments_root, args.video_root, stem)
    desc, src = _description(seg_meta, stem, descriptions)
    if not fps:
        logger.warning("%s: no fps in segment metadata — windows in seconds cannot be trusted", stem)
    if video is None:
        logger.warning("%s: original video not found — Planner will run text-only (degraded)", stem)
    if not desc:
        logger.warning("%s: no dataset description found (pass --descriptions)", stem)
    for w in timeline.warnings:
        logger.warning("%s: timeline: %s", stem, w)
    return SegmentInputs(
        stem=stem, orig_dir=orig_dir, video_path=video, description=desc, description_source=src,
        pnr_s=pnr / fps if fps else 0.0, fps=fps or 30.0, duration_s=(n_frames / fps) if (fps and n_frames) else 0.0,
        comparison_mode=args.comparison_mode or "future_only", seg_meta=seg_meta, inventory=inv,
        calibration_dirs=calibration_dirs, has_anticipation_cells=bool(args.anticipation_dir),
        frame_step_s=(1.0 / fps) * max(1, args.frame_interval) if fps else 0.0,
        timeline=timeline, decoded_frames=decoded,
    )


def _load_model(model_key: str, backend: str = "hf", server_url: Optional[str] = None,
                served_model_name: Optional[str] = None):
    if backend == "server":
        # an OpenAI-compatible `vllm serve` of the same checkpoint (models/vlms/qwen36_server.py);
        # the decoding presets are resolved as the transformers path resolves them
        if model_key not in ("qwen36", "qwen38_27b"):
            raise SystemExit(f"--model-backend server supports qwen36 / qwen38_27b, not {model_key}")
        from models.vlms.qwen36_server import Qwen36ServerModel
        return Qwen36ServerModel(server_url or os.environ.get("VEWOM_LLM_URL", ""),
                                 served_model_name or model_key)
    if backend != "hf":
        raise SystemExit(f"unknown --model-backend {backend}")
    if model_key == "qwen36":
        from models.vlms.qwen36 import Qwen36Model
        return Qwen36Model()
    if model_key == "qwen38_27b":
        # Qwen3.8-27B (dense; same Qwen3.5-family architecture as the wired Qwen3.6 loader):
        # weights at <model_dir>/qwen38_27b (configs/all_models/perception.yaml)
        from configs import get_model_dir
        from models.vlms.qwen36 import Qwen36Model
        return Qwen36Model(model_id=str(get_model_dir() / "qwen38_27b"))
    if model_key == "qwen25_vl":
        from models.vlms.qwen25_vl_orchestrator import Qwen25VLOrchestrator
        return Qwen25VLOrchestrator()
    raise SystemExit(f"unknown --model-key {model_key}")


# --------------------------------------------------------------------------
# Scale-out helpers (sharding, per-segment RNG, per-candidate accounting)
# --------------------------------------------------------------------------


def _parse_shard(spec: Optional[str]) -> Optional[Tuple[int, int]]:
    """``"I/N"`` -> (I, N) with 0 <= I < N; None when not sharding."""
    if not spec:
        return None
    m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", spec)
    if not m:
        raise SystemExit(f"--shard expects I/N (e.g. 3/16), got {spec!r}")
    i, n = int(m.group(1)), int(m.group(2))
    if n < 1 or not 0 <= i < n:
        raise SystemExit(f"--shard {spec}: need 0 <= I < N")
    return i, n


def shard_candidates(cands_of: Dict[str, List[str]], index: int, count: int) -> Dict[str, List[str]]:
    """Every ``count``-th original (sorted by stem, then cache dir) starting at ``index``.

    The order is independent of directory listing order, so the shards of one cell partition its
    segments exactly, and every original keeps all of its candidates in the same shard.
    """
    ordered = sorted(cands_of.items(), key=lambda kv: (cache_io.stem_of(kv[0]), kv[0]))
    return {o: g for k, (o, g) in enumerate(ordered) if k % count == index}


def reseed_for_segment(controller: Any, verifier: Any, seed: Any, stem: str) -> None:
    """Display-order RNG streams keyed by (seed, stem), so a segment's A/B orders do not depend on
    the segments a process scored before it (string seeds hash with SHA-512: stable across runs)."""
    controller.rng = random.Random(f"{seed}:{stem}")
    if verifier is not None and hasattr(verifier, "rng"):
        verifier.rng = random.Random(f"{seed}:{stem}:verifier")


def generated_video_path(root: Optional[Path], gen_video_id: str) -> Optional[Path]:
    """``<root>/<gen_video_id>.mp4``, else the name without the cache dir's content hash.

    Cache dirs are ``<video name>_<8 hex>`` while the generation runs wrote ``<video name>.mp4``,
    so the generation output directories can be passed as they are, without a symlink farm.
    """
    if root is None:
        return None
    p = Path(root) / f"{gen_video_id}.mp4"
    if p.exists():
        return p
    base = re.sub(r"_[0-9a-f]{8}$", "", gen_video_id)
    q = Path(root) / f"{base}.mp4"
    return q if base != gen_video_id and q.exists() else None


def budget_delta(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, int]:
    return {k: int(after.get(k, 0)) - int(before.get(k, 0))
            for k in after if isinstance(after.get(k), (int, float))}


# --------------------------------------------------------------------------
# Aggregation (review finding 11)
# --------------------------------------------------------------------------


def _source_of(stem: str) -> str:
    return _cluster_of(stem)


def _bootstrap_mean(values_by_source: Dict[str, List[float]], n_boot: int = 500, seed: int = 0) -> Dict[str, Optional[float]]:
    """Mean with a source-video-level bootstrap CI."""
    sources = [s for s, v in values_by_source.items() if v]
    flat = [x for s in sources for x in values_by_source[s]]
    if not flat:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0, "n_sources": 0}
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        pick = [rng.choice(sources) for _ in sources]
        vals = [x for s in pick for x in values_by_source[s]]
        means.append(sum(vals) / len(vals))
    means.sort()
    return {"mean": sum(flat) / len(flat), "ci_low": means[int(0.025 * (n_boot - 1))],
            "ci_high": means[int(0.975 * (n_boot - 1))], "n": len(flat), "n_sources": len(sources)}


def _eligible(cs: ConstructScore, min_coverage: float) -> Optional[str]:
    """None when the aggregated construct score may enter a comparison population, else the exclusion reason."""
    if cs.absent or cs.lower is None:
        return "absent"
    if cs.essential_unmeasurable:
        return "essential_unmeasurable"
    if cs.pass_blocked:
        return "pass_blocked"
    if cs.no_evidence:
        return "no_evidence"
    if (cs.coverage or 0.0) < min_coverage:
        return "coverage_below_floor"
    return None


def aggregate_replicates(rows: List[Dict[str, Any]]) -> Dict[str, ConstructScore]:
    """Several generations of one cell on one segment -> one construct score per construct.

    Rule (documented, order-invariant): interval bounds and coverage are the MEAN over replicates
    sorted by ``gen_video_id``; flags are OR-ed; the replicate count is recorded. Replicates are
    never overwritten by input order (review-2 finding 4).
    """
    rows = sorted(rows, key=lambda r: r["gen_video_id"])
    per: Dict[str, List[ConstructScore]] = defaultdict(list)
    for r in rows:
        for k, v in (r.get("constructs") or {}).items():
            per[k].append(ConstructScore.from_dict(v))
    out: Dict[str, ConstructScore] = {}
    for k, css in per.items():
        live = [c for c in css if not c.absent and c.lower is not None]
        if not live:
            out[k] = ConstructScore(construct=k, absent=True)
            continue
        n = len(live)
        out[k] = ConstructScore(
            construct=k, planned=sum(c.planned for c in live) / n,
            lower=sum(c.lower for c in live) / n, upper=sum(c.upper for c in live) / n,
            coverage=sum((c.coverage or 0.0) for c in live) / n,
            unresolved_mass=sum(c.unresolved_mass for c in live) / n,
            unavailable_mass=sum(c.unavailable_mass for c in live) / n,
            essential_unmeasurable=any(c.essential_unmeasurable for c in live),
            pass_blocked=any(c.pass_blocked for c in live),
            no_evidence=all(c.no_evidence for c in live),
            provisional=any(c.provisional for c in live),
            floors_missing=any(c.floors_missing for c in live),
        )
    return out


def aggregate(reports: List[Dict[str, Any]], fallbacks: Optional[List[Dict[str, Any]]] = None,
              min_jnd: float = 0.01, min_compare_coverage: float = 0.8) -> Dict[str, Any]:
    """Two-level compatibility, replicate aggregation, per-cell summaries on a COMMON ELIGIBLE
    population per construct (plus separate all-rows descriptives), pairwise outcomes, exclusions."""
    fallbacks = fallbacks or []
    versions = {r["evaluator_version"] for r in reports}
    if len(versions) > 1:
        raise SystemExit(f"mixed evaluator versions in one table: {sorted(versions)}")
    by_stem: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in reports:
        by_stem[r["segment"]].append(r)
    dropped: Dict[str, Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []
    for stem, rs in by_stem.items():
        problems = {}
        for key in ("agenda_sha256", "anchors_sha256", "adjudications_sha256"):
            vals = {r.get(key) for r in rs}
            if len(vals) > 1:
                problems[key] = sorted(str(v) for v in vals)
        if problems:
            dropped[stem] = problems
            continue
        rows.extend(rs)

    # -- replicates: one aggregated score per (cell, segment) ------------------------------------
    by_cell_stem_rows: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cell_stem_rows[(r.get("cell") or "unknown", r["segment"])].append(r)
    agg: Dict[Tuple[str, str], Dict[str, ConstructScore]] = {k: aggregate_replicates(v) for k, v in by_cell_stem_rows.items()}
    n_replicates = {f"{c}/{s}": len(v) for (c, s), v in by_cell_stem_rows.items() if len(v) > 1}
    cells = sorted({c for c, _ in agg})
    stems_by_cell = {c: {s for (cc, s) in agg if cc == c} for c in cells}
    constructs = sorted({k for scores in agg.values() for k in scores})

    # -- eligibility and the common population per construct -------------------------------------
    eligible: Dict[str, Dict[Tuple[str, str], ConstructScore]] = defaultdict(dict)
    excluded: Dict[str, Dict[str, Dict[str, int]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for (cell, stem), scores in agg.items():
        for k in constructs:
            cs = scores.get(k) or ConstructScore(construct=k, absent=True)
            reason = _eligible(cs, min_compare_coverage)
            if reason is None:
                eligible[k][(cell, stem)] = cs
            else:
                excluded[cell][k][reason] += 1
    common: Dict[str, List[str]] = {}
    for k in constructs:
        sets = [{s for (c, s) in eligible[k] if c == cell} for cell in cells]
        common[k] = sorted(set.intersection(*sets)) if sets else []
    calibration_gaps = [{"cell": cell, "segment": stem, "construct": k, "reason": _eligible(cs, min_compare_coverage)}
                        for (cell, stem), scores in agg.items() for k, cs in scores.items()
                        if _eligible(cs, min_compare_coverage) not in (None, "absent")]

    # -- summaries --------------------------------------------------------------------------------
    summary: Dict[str, Any] = {}
    for cell in cells:
        entry: Dict[str, Any] = {"n_segments": len(stems_by_cell[cell]), "constructs": {},
                                 "excluded": {k: dict(v) for k, v in excluded[cell].items()}}
        # §5.6.7 descriptives: verdict shares and the tempo distribution of the cell (never compared)
        cell_rows = [r for r in rows if (r.get("cell") or "unknown") == cell]
        verdicts: Dict[str, int] = defaultdict(int)
        ratios: List[float] = []
        for r in cell_rows:
            v = (r.get("semantic") or {}).get("verdict")
            if v:
                verdicts[v] += 1
            t = r.get("tempo") or {}
            if t.get("status") == "estimated" and t.get("ratio") is not None:
                ratios.append(float(t["ratio"]))
        entry["semantic_verdicts"] = dict(verdicts)
        entry["tempo_ratio"] = ({"n": len(ratios), "mean": sum(ratios) / len(ratios), "min": min(ratios),
                                 "max": max(ratios)} if ratios else {"n": 0})
        entry["not_comparable_mass_rf_mean"] = (
            sum(float((r.get("constructs") or {}).get("reference_fidelity", {}).get("not_comparable_mass") or 0.0)
                for r in cell_rows) / len(cell_rows)) if cell_rows else None
        for k in constructs:
            tier = "provisional" if any(cs.provisional for (c, _), cs in eligible[k].items() if c == cell) else "calibrated"
            common_vals: Dict[str, List[float]] = defaultdict(list)
            common_widths: List[float] = []
            for stem in common[k]:
                cs = eligible[k].get((cell, stem))
                if cs is not None:
                    common_vals[_source_of(stem)].append(cs.lower)
                    common_widths.append(cs.upper - cs.lower)
            all_vals: Dict[str, List[float]] = defaultdict(list)
            for (c, stem), scores in agg.items():
                cs = scores.get(k)
                if c == cell and cs is not None and not cs.absent and cs.lower is not None:
                    all_vals[_source_of(stem)].append(cs.lower)
            entry["constructs"][k] = {
                "tier": tier,
                "common_population": {"n_segments": len(common[k]), "lower_bound": _bootstrap_mean(common_vals),
                                      "interval_width_mean": (sum(common_widths) / len(common_widths)) if common_widths else None},
                "all_rows_descriptive": _bootstrap_mean(all_vals),
            }
        summary[cell] = entry

    # -- pairwise on the common eligible population -----------------------------------------------
    pairwise: Dict[str, Any] = {}
    for i, a in enumerate(cells):
        for b in cells[i + 1:]:
            tally: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
            for k in constructs:
                if k == "conditioning_adherence":
                    continue                       # method-specific: never compared across cells
                for stem in common[k]:
                    sa, sb = eligible[k].get((a, stem)), eligible[k].get((b, stem))
                    if sa is None or sb is None:
                        continue
                    tally[k][cmp.compare(sa, sb, min_jnd, min_compare_coverage)] += 1
            pairwise[f"{a} vs {b}"] = {k: dict(v) for k, v in tally.items()}

    return {"evaluator_version": next(iter(versions)) if versions else None, "n_reports": len(rows),
            "dropped_stems": dropped, "cells": cells,
            "replicate_rule": "mean over replicates sorted by gen_video_id; flags OR-ed",
            "n_replicates": n_replicates, "common_population": common,
            "summary_by_cell": summary, "pairwise_on_common_population": pairwise,
            "calibration_gaps": calibration_gaps,
            "fallback": {"n": len(fallbacks), "stems": sorted({f["segment"] for f in fallbacks})}}


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--original-cache", type=Path)
    p.add_argument("--generated-cache", type=Path)
    p.add_argument("--calibration-cache", type=Path, default=None)
    p.add_argument("--segments-root", type=Path, default=None)
    p.add_argument("--video-root", type=Path, default=None, help="original segment mp4s if not next to metadata")
    p.add_argument("--generated-videos", type=Path, default=None, help="generated mp4s (<gen_video_id>.mp4) for Verifier frames")
    p.add_argument("--descriptions", type=Path, default=None, help="JSON {stem: dataset description}")
    p.add_argument("--anticipation-dir", type=Path, default=None)
    p.add_argument("--anticipation-method", type=str, default="")
    p.add_argument("--generator", type=str, default="", help="generator identity for the experimental cell")
    p.add_argument("--calibration-videos", type=Path, default=None, help="<root>/<role>/<stem>.mp4 for Verifier frames in Phase A")
    p.add_argument("--setting", type=str, default="")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--cache-root", type=Path, default=None, help="where <root>/agentic/<version>/ is written (default: generated cache)")
    p.add_argument("--weights", type=Path, default=Path("configs/evaluation/scoring_weights_v4_anchored.yaml"))
    p.add_argument("--mode", choices=["benchmark", "diagnostic", "adaptive_experimental"], default="benchmark")
    p.add_argument("--model-key", type=str, default="qwen36")
    p.add_argument("--gen-fps", type=float, default=16.0)
    p.add_argument("--comparison-mode", type=str, default=None, choices=[None, "future_only", "full_video"])
    p.add_argument("--frame-interval", type=int, default=1)
    p.add_argument("--video-ids", nargs="*", default=None)
    p.add_argument("--video-ids-file", type=Path, default=None,
                   help="one segment stem per line (added to --video-ids); for full-benchmark task lists")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-refine-rounds", type=int, default=2)
    p.add_argument("--timelines", type=Path, default=None,
                   help="§5a.1: decoded frame counts per stem (scripts/build_timeline_records.py or "
                        "scripts/audit_decodable_frames.py output); without it the caches' extent is used")
    p.add_argument("--min-future-s", type=float, default=None,
                   help="§5a.1: skip segments whose REAL post-PNR future is shorter than this "
                        "(default: agentic_v4.yaml timeline.min_future_s); skipped segments are listed, never averaged in")
    p.add_argument("--mismatch-pool", type=Path, default=None,
                   help="§5a.3: cache root the bank's mismatch partner is resolved against "
                        "(default: the ORIGINAL cache root, which is always candidate-independent)")
    p.add_argument("--verify-weights", action="store_true",
                   help="§5a.8: hash the weight CONTENTS for `model_revision` instead of the shard "
                        "manifest (minutes and tens of GB of reads; for a release run)")
    p.add_argument("--require-anchors", action="store_true",
                   help="§5a.3: refuse a segment whose mismatch anchor cannot be resolved, instead of "
                        "scoring it with a calibration gap")
    p.add_argument("--no-verifier", action="store_true", help="numbers only (reproducibility check, §6.2)")
    p.add_argument("--inquiry", action="store_true",
                   help="also run the ++ inquiry loop (§5.8) per candidate; base scores unchanged, variant under report.variants.pp")
    p.add_argument("--replay", action="store_true", help="model-free: reuse frozen agendas, fail on a missing one")
    p.add_argument("--compute-missing", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="validate configs and print manifests; no model, no caches")
    p.add_argument("--config", type=Path, default=None,
                   help="site config (model_dir for the VLM weights), e.g. configs/evaluation/evaluation_pragya.yaml")
    # -- scale-out (full-benchmark runs) ------------------------------------------------------
    p.add_argument("--model-backend", choices=["hf", "server"], default="hf",
                   help="hf = load the checkpoint in this process (transformers, one request at a time); "
                        "server = an OpenAI-compatible `vllm serve` of the same checkpoint, shared by "
                        "several runner processes so their requests are batched")
    p.add_argument("--server-url", type=str, default=None,
                   help="vLLM server for --model-backend server (default: $VEWOM_LLM_URL)")
    p.add_argument("--served-model-name", type=str, default=None,
                   help="the server's --served-model-name (default: the --model-key)")
    p.add_argument("--shard", type=str, default=None, metavar="I/N",
                   help="score only every N-th segment (sorted by stem), starting at index I; "
                        "shards of one cell partition its segments")
    p.add_argument("--agenda-only", action="store_true",
                   help="Phase A only: build (or load) the frozen agenda of every segment and score no "
                        "candidate. Run this stage first so that scoring processes never write agendas")
    p.add_argument("--require-frozen", action="store_true",
                   help="never build an agenda: a segment without a frozen agenda is skipped "
                        "(reason no_frozen_agenda). Use for every scoring process after --agenda-only")
    p.add_argument("--rng-per-segment", action="store_true",
                   help="reseed the Controller's and Verifier's display-order RNG from (seed, stem) "
                        "before each segment, so a report does not depend on which shard scored it")
    args = p.parse_args(argv)
    # Pre-rename arm names ("cinematic") -> "baseline"; input dirs fall back
    # to their pre-rename spelling (configs/setting_aliases.py).
    from configs.setting_aliases import apply_cli_aliases
    apply_cli_aliases(args)
    if args.config:
        from configs import set_config_path
        set_config_path(str(args.config))

    manifests = load_manifests()
    assert_disjoint_corruptions(manifests)
    weights = load_weights(args.weights) if args.weights else {}
    cfg = AgenticConfig(mode=args.mode, model_key=args.model_key, gen_fps=args.gen_fps,
                        weights_profile_sha=sha256_file(args.weights) or "", weights=weights,
                        refine=RefineConfig(max_refine_rounds=args.max_refine_rounds),
                        verifier_enabled=not args.no_verifier, comparison_mode=args.comparison_mode,
                        frame_interval=args.frame_interval, inquiry_enabled=bool(args.inquiry),
                        # §5a.8: the checkpoint on disk, not just its key
                        model_revision=model_revision(args.model_key, verify=bool(args.verify_weights)))
    tl_cfg = manifests.timeline_cfg()
    bank_cfg = manifests.bank_cfg()
    bank = CalibrationBank.load(manifests.config_dir)
    min_future_s = float(args.min_future_s if args.min_future_s is not None else tl_cfg.get("min_future_s", 0.0))
    require_anchors = bool(args.require_anchors or bank_cfg.get("require_anchors", False))
    version = cfg.evaluator_version(manifests)
    if args.dry_run:
        print(f"evaluator_version: {version}")
        print(f"plannable metrics: {len(manifests.plannable_metrics())}; v1 skills: {[s.name for s in manifests.v1_skills()]}")
        print(f"timeline: {tl_cfg}")
        print(f"calibration bank: {bank.describe()} (require_anchors={require_anchors})")
        print(manifests.render_phenomena_table())
        return 0
    if args.compute_missing:
        raise SystemExit("--compute-missing is not implemented: run evaluation.run_tools for the missing steps (Appendix A.5)")
    if args.mode == "adaptive_experimental":
        raise SystemExit("--mode adaptive_experimental is not implemented (§9 P6); its scores may never share a table "
                         "with benchmark scores, so the runner refuses rather than silently running benchmark mode")
    if not (args.original_cache and args.output and (args.generated_cache or args.agenda_only)):
        raise SystemExit("--original-cache, --generated-cache and --output are required "
                         "(--generated-cache may be omitted with --agenda-only)")
    if args.agenda_only and not (args.generated_cache or args.cache_root):
        raise SystemExit("--agenda-only without --generated-cache needs --cache-root (where agendas go)")
    if args.video_ids_file:
        extra = [ln.strip() for ln in Path(args.video_ids_file).read_text(encoding="utf-8").splitlines()
                 if ln.strip() and not ln.lstrip().startswith("#")]
        args.video_ids = list(args.video_ids or []) + extra
    if args.replay and not args.no_verifier:
        raise SystemExit("--replay is model-free; combine it with --no-verifier")
    if args.inquiry and args.no_verifier:
        raise SystemExit("--inquiry needs the Verifier; drop --no-verifier")
    if args.agenda_only and (args.require_frozen or args.replay):
        raise SystemExit("--agenda-only builds agendas; it cannot be combined with --require-frozen or --replay")
    shard = _parse_shard(args.shard)
    t_run = time.monotonic()

    orig_ids = cache_io.discover_videos(args.original_cache)
    if args.generated_cache is None:
        # --agenda-only over the originals themselves: an agenda depends on the reference and its
        # calibration videos only, so no candidate pool is needed to build it
        cands_of = {o: [] for o in orig_ids}
        counts = {"originals": len(orig_ids), "generated_discovered": 0, "generated_paired": 0,
                  "generated_unpaired": 0, "originals_with_candidates": 0}
    else:
        gen_ids = cache_io.discover_videos(args.generated_cache)
        if args.original_cache == args.generated_cache:
            orig_ids = [v for v in orig_ids if "_original" in v]
            gen_ids = [v for v in gen_ids if "_gen" in v]
        cands_of, counts = match_candidates(orig_ids, gen_ids)
    if args.video_ids:
        keep = set(args.video_ids)
        cands_of = {o: g for o, g in cands_of.items() if cache_io.stem_of(o) in keep}
    if shard is not None:
        cands_of = shard_candidates(cands_of, *shard)
    if args.limit:
        cands_of = dict(list(cands_of.items())[: args.limit])
    logger.info("candidates: %s", counts)

    descriptions: Dict[str, str] = {}
    if args.descriptions and Path(args.descriptions).exists():
        with open(args.descriptions, "r", encoding="utf-8") as f:
            descriptions = json.load(f)

    # §5a.3: the mismatch partner is resolved against caches that exist independently of the
    # candidate pool — every ORIGINAL cache in the root, not just the ones being scored now
    orig_dir_of = {cache_io.stem_of(o): args.original_cache / o for o in orig_ids}
    pool_dir_of = None
    if args.mismatch_pool and Path(args.mismatch_pool).exists():
        pool_dir_of = {cache_io.stem_of(v): Path(args.mismatch_pool) / v
                       for v in cache_io.discover_videos(args.mismatch_pool)}
    timelines = tlm.load_records(args.timelines)
    if args.timelines and not timelines:
        logger.warning("--timelines %s produced no rows: falling back to cache evidence", args.timelines)
    extent_tools = list(tl_cfg.get("extent_tools") or tlm.EXTENT_TOOLS)
    skipped: List[Dict[str, Any]] = []
    anchor_gaps: List[Dict[str, Any]] = []

    model = None if args.replay else _load_model(args.model_key, args.model_backend, args.server_url,
                                                 args.served_model_name)
    layout = Layout(args.cache_root or args.generated_cache, version)
    planner = Planner(model, manifests, Limits(), planner_fps=cfg.planner_fps) if model is not None else None
    verifier = Verifier(model, manifests, seed=cfg.seed) if (model is not None and not args.no_verifier) else None
    # §5a.1: the records reach the Controller so candidates and anchors get a MEASURED
    # length too, not only the original
    controller = Controller(cfg, manifests, layout, planner, verifier, timeline_records=timelines)

    reports: List[Dict[str, Any]] = []
    fallbacks: List[Dict[str, Any]] = []
    agendas: List[Dict[str, Any]] = []
    evaluated = rejected = 0
    for orig_id, gens in cands_of.items():
        stem = cache_io.stem_of(orig_id)
        orig_dir = args.original_cache / orig_id
        if args.rng_per_segment:
            reseed_for_segment(controller, verifier, cfg.seed, stem)
        cal_dirs: Dict[str, Path] = {}
        if args.calibration_cache and Path(args.calibration_cache).exists():
            for role_dir in sorted(Path(args.calibration_cache).iterdir()):
                d = _find_dir(role_dir, stem)
                if d is not None:
                    cal_dirs[role_dir.name] = d
        anchor_prov: Dict[str, Any] = {}
        if MISMATCH_ROLE not in cal_dirs:
            partner, anchor_prov = mismatch_partner(stem, bank, orig_dir_of, pool_dir_of,
                                                    str(bank_cfg.get("mismatch_source", "original")))
            if partner is not None:
                cal_dirs[MISMATCH_ROLE] = partner
            else:
                anchor_gaps.append({"segment": stem, "role": MISMATCH_ROLE, **anchor_prov})
                logger.warning("%s: no mismatch anchor (%s)", stem, anchor_prov.get("reason"))
                if require_anchors:
                    skipped.append({"segment": stem, "reason": "anchor_missing:floor_mismatch",
                                    "detail": anchor_prov, "candidates": len(gens)})
                    rejected += len(gens)
                    continue
        seg = segment_inputs(args, stem, orig_dir, descriptions, cal_dirs, timelines, extent_tools)
        # §5a.1: a segment whose real future is too short cannot be scored — OOPS 2447 has 0.20 s
        # of it. Reporting the exclusion is the point; averaging it in as thin coverage is not.
        if min_future_s > 0 and seg.timeline is not None and seg.timeline.future_s < min_future_s:
            skipped.append({"segment": stem, "reason": "future_too_short", "candidates": len(gens),
                            "future_s": round(seg.timeline.future_s, 3), "min_future_s": min_future_s,
                            "timeline": seg.timeline.to_dict()})
            logger.warning("%s: real future %.2f s < %.2f s — skipped", stem, seg.timeline.future_s, min_future_s)
            rejected += len(gens)
            continue
        if tl_cfg.get("require_trusted") and seg.timeline is not None and not seg.timeline.trusted:
            skipped.append({"segment": stem, "reason": "timeline_untrusted", "candidates": len(gens),
                            "timeline": seg.timeline.to_dict()})
            rejected += len(gens)
            continue
        if args.calibration_videos and Path(args.calibration_videos).exists():
            for role_dir in sorted(Path(args.calibration_videos).iterdir()):
                v = role_dir / f"{stem}.mp4"
                if v.exists():
                    seg.calibration_videos[role_dir.name] = v
        t_seg = time.monotonic()
        frozen = controller.load_frozen(stem, seg)
        agenda_row: Dict[str, Any] = {"segment": stem, "status": "loaded", "candidates": len(gens)}
        if frozen is None:
            if args.replay:
                logger.error("%s: no reusable frozen agenda in replay mode — skipped", stem)
                rejected += len(gens)
                continue
            if args.require_frozen:
                # scoring processes never write agendas (two writers corrupted an agenda json once)
                skipped.append({"segment": stem, "reason": "no_frozen_agenda", "candidates": len(gens)})
                agendas.append({**agenda_row, "status": "missing"})
                logger.warning("%s: no frozen agenda and --require-frozen — skipped", stem)
                rejected += len(gens)
                continue
            b0 = dict(controller.budget)
            frozen = controller.build_agenda(seg)
            agenda_row.update(status="built", budget=budget_delta(b0, controller.budget))
        if frozen.failed:
            agenda_row.update(status="failed", reason=frozen.reason)
        agenda_row["wall_s"] = round(time.monotonic() - t_seg, 1)
        agendas.append(agenda_row)
        if args.agenda_only:
            continue
        for g in gens:
            gen_dir = args.generated_cache / g
            text = None
            if args.anticipation_dir:
                prompts = cache_io.load_anticipation_prompts(args.anticipation_dir, stem)
                text = " ".join(pr["positive_prompt"] for pr in prompts) or None
            gen_video = generated_video_path(args.generated_videos, g)
            rep_m = re.search(r"_(gen_\d+)(?:_[0-9a-f]{8})?$", g)
            cand = CandidateInputs(gen_video_id=g, gen_dir=gen_dir, anticipation_text=text,
                                   align_meta=cache_io.load_alignment_meta(gen_dir), setting=args.setting,
                                   generator=args.generator, method=args.anticipation_method,
                                   replicate=rep_m.group(1) if rep_m else "gen",
                                   video_path=gen_video)
            if frozen.failed:
                fallbacks.append(controller.fallback(seg, cand, frozen.reason).to_dict())
                rejected += 1
                continue
            b0, t0 = dict(controller.budget), time.monotonic()
            rep = controller.evaluate_candidate(frozen, seg, cand)
            rep_d = rep.to_dict()
            # `budget_used` is the Controller's running total for the whole process (kept as is for
            # comparability with earlier runs); `budget_candidate` is what THIS candidate used
            rep_d["budget_candidate"] = budget_delta(b0, controller.budget)
            rep_d["wall_s"] = round(time.monotonic() - t0, 1)
            reports.append(rep_d)
            evaluated += 1
            if args.mode == "diagnostic":
                controller.diagnose_candidate(frozen, seg, cand, rep)

    counts.update({"evaluated": evaluated, "rejected_or_fallback": rejected,
                   "skipped_segments": len(skipped), "anchor_gaps": len(anchor_gaps),
                   "agendas_built": sum(a["status"] == "built" for a in agendas),
                   "agendas_loaded": sum(a["status"] == "loaded" for a in agendas),
                   "agendas_failed": sum(a["status"] == "failed" for a in agendas)})
    runtime = {"model_backend": "replay" if args.replay else args.model_backend,
               "server_url": args.server_url or os.environ.get("VEWOM_LLM_URL") if args.model_backend == "server" else None,
               "shard": args.shard, "agenda_only": bool(args.agenda_only),
               "require_frozen": bool(args.require_frozen), "rng_per_segment": bool(args.rng_per_segment),
               "wall_s": round(time.monotonic() - t_run, 1),
               "model_stats": model.stats() if hasattr(model, "stats") else None}
    out = {"evaluator_version": version, "effective_config": cfg.effective_config(), "candidate_counts": counts,
           "aggregate": aggregate(reports, fallbacks), "reports": reports, "fallbacks": fallbacks,
           # §5a.1 / §5a.3: what was NOT scored, and why, is part of the result
           "skipped": skipped, "anchor_gaps": anchor_gaps, "agendas": agendas, "runtime": runtime,
           "reliability": {"timeline": tl_cfg, "min_future_s": min_future_s,
                           "timeline_records": len(timelines), "require_anchors": require_anchors,
                           "calibration_bank": bank.describe()}}
    write_json(args.output, out)
    logger.info("wrote %s (%d reports, %d fallbacks, %d skipped) counts=%s",
                args.output, len(reports), len(fallbacks), len(skipped), counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
