"""
Orchestrator / Controller (§3.3, §4): Phase A (observe → calibrate →
review → refine → freeze), Phase B (execute → status → blind observe →
reconcile → assemble), Phase C (diagnose), fallback.

Pure Python. The VLM, the check executor, the evidence provider and the
frame-source factory are injected so the control flow is testable without
caches or a GPU. After the 2026-09-15/16 reviews: evidence providers are
built PER CALL from the videos of the pair being examined (Phase A: the
original and its calibration videos; Phase B: the candidate) and never
shared across segments; frozen agendas carry fingerprints of every Phase A
input (caches, segment metadata, description, videos, planning mode) and
are validated before reuse; the evaluator version hashes the effective
scoring AND observation configuration; calibration applies the same
sample-eligibility rule as Phase B.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from evaluation.agentic import evidence as ev
from evaluation.agentic.adjudication import apply_adjudications, load_adjudications, adjudications_sha256
from evaluation.agentic.calibration import anchor_value, calibrate_deferred, calibration_record, deferred_record
from evaluation.agentic.context import CheckContext, build_check_context
from evaluation.agentic.executor import execute_check as default_execute_check
from evaluation.agentic.freeze import FreezeError, effective_weights, freeze, with_fixed
from evaluation.agentic.manifests import Manifests
from evaluation.agentic.parser import Inventory, Limits
from evaluation.agentic.planner import Planner, SegmentInputs
from evaluation.agentic.semantic import (
    SEMANTIC_RULES_VERSION, apply_tempo, gate_calibration, semantic_verdict,
)
from evaluation.agentic.tempo import TEMPO_VERSION, estimate_tempo, warp_knots
from evaluation.agentic.schema import (
    CA, RF, CAL_CEILING_VALIDATED, CAL_DISCRIMINATES, SCHEMA_VERSION, SEM_UNDECIDABLE, ST_OBSERVED, ST_UNAVAILABLE,
    TEMPO_ESTIMATED,
    ST_UNRESOLVED, SemanticVerdict, TempoEstimate,
    AgenticReport, CalibrationRecord, Check, CheckFinding, CheckResult, DiagnosticReport,
    EvaluationAgenda, FallbackReport, FeedbackItem, FrozenAgenda, Observation, is_deferred, is_usable,
)
from evaluation.agentic.scoring import check_terms, group_rollup, phenomenon_rollup, score_all
from evaluation.agentic.status_rules import (
    STATUS_RULES_VERSION, apply_status, assign_status, propagate_instance_absence,
)
from evaluation.agentic.storage import Layout, append_jsonl, read_json, sha256_payload, write_json
from evaluation.agentic.verifier import Verifier
from evaluation.agentic.versioning import component_versions, implementation_sha256
from evaluation.agentic import identity as ident
from evaluation.agentic import outcome as outc
from evaluation.scoring import cache_io, timeline as tlm
from evaluation.scoring.cache_keys import CACHE_KEYS_VERSION
from evaluation.scoring.context import VideoPairContext, build_context

logger = logging.getLogger(__name__)

ExecuteFn = Callable[..., CheckResult]
EvidenceBundle = Tuple[List[ev.EvidenceRecord], List[ev.EvidenceRecord], Optional[Path]]
FrameSourceFactory = Callable[[Optional[Path], Optional[Path], Path], ev.FrameSource]


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


@dataclass
class RefineConfig:
    dead_mass: float = 0.25
    min_severity: float = 0.5
    structural_weight: float = 0.15
    max_refine_rounds: int = 2


@dataclass
class AgenticConfig:
    mode: str = "benchmark"                 # benchmark | diagnostic
    model_key: str = "qwen36"
    weights_profile_sha: str = ""
    weights: Dict[str, Any] = field(default_factory=dict)     # loaded weights profile (metric_params, strict_pair_checks, ...)
    limits: Limits = field(default_factory=Limits)
    refine: RefineConfig = field(default_factory=RefineConfig)
    min_valid_checks: int = 3
    planner_retries: int = 3                # observe attempts after the first, each fed the parser's warnings
    verifier_frames: int = 6
    planner_fps: float = 2.0
    max_diagnostic_checks: int = 3
    verifier_enabled: bool = True
    inquiry_enabled: bool = False           # §5.8: run the ++ inquiry loop after the base report (execution option)
    gen_fps: float = 16.0
    comparison_mode: Optional[str] = None   # explicit override of the alignment sidecar
    frame_interval: int = 1
    seed: Optional[int] = 0
    model_revision: str = ""                # §5a.8: the checkpoint actually on disk, not just its key

    @property
    def metric_params(self) -> Dict[str, Any]:
        return dict(self.weights.get("metric_params") or {})

    @property
    def strict_pair_checks(self) -> Dict[str, Any]:
        return dict(self.weights.get("strict_pair_checks") or {})

    def effective_config(self) -> Dict[str, Any]:
        """Everything that changes a number OR an anchor observation while BUILDING an agenda.

        Execution-only options (``verifier_enabled``, ``mode``, ``max_diagnostic_checks``) are
        deliberately excluded so a ``--replay --no-verifier`` run finds the agendas a verified
        run froze (review-3 finding 1); whether anchor review took part is recorded in the
        frozen agenda's capabilities and in every report instead.
        """
        return {
            # every named rule version in one place (§5a.8), plus the two components r3 was
            # missing: the CODE that produces the numbers and the WEIGHTS the model ran on. A
            # rule version is a promise about behaviour; only the implementation digest keeps it.
            **component_versions(),
            "implementation": implementation_sha256(),
            "model": self.model_key, "model_revision": self.model_revision or "unset",
            "weights_sha": self.weights_profile_sha, "metric_params": self.metric_params,
            "strict_pair_checks": self.strict_pair_checks, "gen_fps": self.gen_fps,
            "comparison_mode": self.comparison_mode, "frame_interval": self.frame_interval,
            "limits": [self.limits.max_phenomena, self.limits.max_checks, self.limits.max_windows],
            "refine": [self.refine.dead_mass, self.refine.min_severity, self.refine.structural_weight,
                       self.refine.max_refine_rounds],
            "min_valid_checks": self.min_valid_checks,
            "observation": {"planner_fps": self.planner_fps, "verifier_frames": self.verifier_frames,
                            "seed": self.seed},
        }

    def execution_options(self) -> Dict[str, Any]:
        return {"mode": self.mode, "verifier_enabled": self.verifier_enabled,
                "max_diagnostic_checks": self.max_diagnostic_checks, "inquiry_enabled": self.inquiry_enabled}

    def evaluator_version(self, manifests: Manifests) -> str:
        payload = {**self.effective_config(), "manifests": manifests.manifest_sha256()}
        return "ev_" + hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


@dataclass
class CandidateInputs:
    gen_video_id: str
    gen_dir: Path
    anticipation_text: Optional[str] = None
    align_meta: Optional[Dict[str, Any]] = None
    setting: str = ""
    generator: str = ""                     # generator identity (model / plugin cell)
    method: str = ""                        # anticipation method for textual cells
    replicate: str = ""                     # gen_0 / gen_1 … several generations of one cell on one segment
    video_path: Optional[Path] = None

    @property
    def cell(self) -> str:
        parts = [self.setting or "unknown", self.generator or "unknown"]
        if self.method:
            parts.append(self.method)
        return "|".join(parts)


# --------------------------------------------------------------------------
# Fingerprints
# --------------------------------------------------------------------------


def fingerprint_dir(path: Optional[Path]) -> Optional[str]:
    """Stable digest of a cache directory's files (name, size, mtime_ns)."""
    if path is None or not Path(path).exists():
        return None
    h = hashlib.sha256()
    for p in sorted(Path(path).rglob("*")):
        if p.is_file() and p.suffix in (".json", ".npy", ".npz"):
            st = p.stat()
            h.update(f"{p.relative_to(path)}|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()


def _gen_labels(base: VideoPairContext) -> List[str]:
    """Canonical classes the CANDIDATE's own perception knows about (§5a.2 vocabulary check)."""
    from evaluation.scoring.common import canonical_label, norm_label

    out = set()
    for tr in (base.gen("object_tracker").get("tracks") or {}).values():
        if isinstance(tr, dict) and tr.get("label"):
            out.add(canonical_label(norm_label(str(tr["label"]))))
    return sorted(x for x in out if x)


def fingerprint_file(path: Optional[Path]) -> Optional[str]:
    if path is None or not Path(path).exists():
        return None
    st = Path(path).stat()
    return hashlib.sha256(f"{Path(path).name}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()


# --------------------------------------------------------------------------
# Evidence provider (default: facts + frames)
# --------------------------------------------------------------------------

_SUMMARY_TOOLS = {"object_detector", "object_tracker", "depth_estimator", "motion_estimator", "spatial_relation",
                  "contact_detector", "scene_graph_builder", "vitpose_poses", "point_tracker", "material_classifier",
                  "scene_graph_builder_vlm", "frame_captioner", "optical_flow_estimator", "scene_flow_estimator"}
_GLOBAL_TOOLS = {"vbench", "vbench_consistency", "vbench_quality", "vbench_alignment", "vbench_motion",
                 "vbench_semantic", "pixel_metrics", "clip_extractor", "vjepa2_extractor", "video_captioner"}
# frame-keyed relation caches summarised as a TIMELINE for semantic checks (§5.6.1)
_TIMELINE_TOOLS = {"scene_graph_builder", "scene_graph_builder_vlm", "spatial_relation"}


class EvidenceProvider:
    """Distilled facts of both sides in the evidence-context window + frame grid in A/B order.

    One provider per (original, other-video) pair: it is built per call by
    the Controller and never outlives the pair it was built for.
    """

    def __init__(self, frame_source: Optional[ev.FrameSource] = None, n_frames: int = 6):
        self.frame_source = frame_source
        self.n_frames = n_frames

    MAX_SUMMARY_FRAMES = 64

    @staticmethod
    def spread_frames(frames: Sequence[int], n: int) -> List[int]:
        """At most ``n`` frames spread EVENLY over the whole set, first and last kept.

        Taking the first ``n`` would drop the end of a longer future (§5.6.1: the outcome a
        semantic check must verify is often there).
        """
        frames = sorted(set(int(f) for f in frames))
        if len(frames) <= n:
            return frames
        if n <= 1:
            return frames[:1]
        return sorted({frames[int(round(i * (len(frames) - 1) / (n - 1)))] for i in range(n)})

    def records(self, ctx: CheckContext, check: Check, side: str) -> List[ev.EvidenceRecord]:
        from anticipation.common.tools_io import summarize_tools_for_frames, distill_evidence
        tool_dir = ctx.orig_dir if side == "orig" else ctx.gen_dir
        frames = self.spread_frames([p[0 if side == "orig" else 1] for p in ctx.context_pairs], self.MAX_SUMMARY_FRAMES)
        recs: List[ev.EvidenceRecord] = []
        fps = ctx.align.orig_fps if side == "orig" else ctx.align.gen_fps
        pnr = ctx.align.pnr_frame if side == "orig" else ctx.align.pnr_gen_frame
        summary_tools = [t for t in (check.tools or []) if t in _SUMMARY_TOOLS]
        loader = ctx.orig_raw if side == "orig" else ctx.gen_raw
        if check.is_semantic:
            # §5.6.1: the anticipation summariser keeps one STATE (the latest frame); a semantic check
            # needs every relation the future showed and when, like the set metrics it accompanies
            for tool in list(summary_tools):
                if tool in _TIMELINE_TOOLS:
                    recs.extend(ev.relation_timeline_records(side, tool, loader(tool), frames, fps=fps, pnr_frame=pnr))
                    summary_tools.remove(tool)
        if summary_tools and frames:
            try:
                summary = distill_evidence(summarize_tools_for_frames(Path(tool_dir), summary_tools, frames))
            except Exception as e:  # noqa: BLE001
                summary = {"error": str(e)}
            for tool, s in (summary or {}).items():
                recs.extend(ev.records_from_summary(side, tool, s, fps=fps, pnr_frame=pnr))
        for tool in (check.tools or []):
            if tool in _GLOBAL_TOOLS and (side == "gen" or tool != "pixel_metrics"):
                recs.extend(ev.global_cache_records(side, tool, loader(tool)))
        return recs

    def __call__(self, ctx: CheckContext, check: Check, display_order: str,
                 out_dir: Optional[Path] = None) -> EvidenceBundle:
        ro, rg = self.records(ctx, check, "orig"), self.records(ctx, check, "gen")
        image: Optional[Path] = None
        if self.frame_source is not None and self.frame_source.available and out_dir is not None:
            pairs = ev.sample_pairs(ctx.context_pairs or ctx.scored_pairs, self.n_frames)
            frame_paths: List[Tuple[Path, Path]] = []
            for o, g in pairs:
                po, pg = self.frame_source.frame("orig", o), self.frame_source.frame("gen", g)
                if po is not None and pg is not None:
                    frame_paths.append((po, pg))
            if frame_paths:
                image = ev.evidence_grid(frame_paths, display_order, Path(out_dir) / f"{check.id}_{display_order}.jpg")
                if image is not None:
                    ro.extend(ev.frame_records("orig", [o for o, _ in pairs], ctx.align.orig_fps, ctx.align.pnr_frame))
                    rg.extend(ev.frame_records("gen", [g for _, g in pairs], ctx.align.gen_fps, ctx.align.pnr_gen_frame))
        return ro, rg, image


# --------------------------------------------------------------------------
# Controller
# --------------------------------------------------------------------------


class Controller:
    def __init__(self, cfg: AgenticConfig, manifests: Manifests, layout: Layout,
                 planner: Optional[Planner], verifier: Optional[Verifier],
                 execute: ExecuteFn = default_execute_check,
                 evidence_provider: Optional[Callable[..., EvidenceBundle]] = None,
                 frame_source_factory: Optional[FrameSourceFactory] = None,
                 adjudications_path: Optional[Path] = None,
                 timeline_records: Optional[Dict[str, Dict[str, Any]]] = None):
        self.cfg = cfg
        self.manifests = manifests
        self.layout = layout
        self.planner = planner
        self.verifier = verifier
        self.execute = execute
        self._injected_provider = evidence_provider           # tests: one provider for everything
        self.frame_source_factory = frame_source_factory or (
            lambda orig, other, out: ev.VideoFrameSource(orig, other, out))
        self.evaluator_version = cfg.evaluator_version(manifests)
        self.adjudications_path = adjudications_path or layout.adjudications_path()
        self.adjudications = load_adjudications(self.adjudications_path)
        self.rng = random.Random(cfg.seed)
        self.budget: Dict[str, int] = {"planner_calls": 0, "verifier_calls": 0, "executions": 0}
        self._timelines: Dict[str, tlm.Timeline] = {}           # §5a.1, one per cache directory
        self._orig_contexts: Dict[str, VideoPairContext] = {}   # §5a.2, normalised original caches
        self._phase_a_actor: Optional[ident.ActorSpec] = None   # §5a.2, pinned during calibration too
        # decoded counts for EVERY side (original, anchors, candidates), keyed by stem
        self.timeline_records: Dict[str, Dict[str, Any]] = dict(timeline_records or {})
        self.outcome_vocab = outc.load_vocabulary(manifests.config_dir)   # §5a.4, audited predicate names
        self.provider_log: List[Dict[str, Any]] = []            # (phase, stem, orig_video, other_video) per provider built

    # ----------------------------------------------------------------------
    # helpers
    # ----------------------------------------------------------------------
    def _log(self, path: Path, **payload: Any) -> None:
        append_jsonl(path, payload)

    def _pair_context(self, seg: SegmentInputs, gen_dir: Path, align_meta: Optional[Dict[str, Any]] = None,
                      setting: str = "", kind: str = "generated") -> VideoPairContext:
        meta = dict(align_meta or cache_io.load_alignment_meta(Path(gen_dir)) or {})
        if self.cfg.comparison_mode:
            meta["comparison_mode"] = self.cfg.comparison_mode      # explicit CLI mode wins (finding 10)
        elif not meta.get("comparison_mode") and seg.comparison_mode:
            meta["comparison_mode"] = seg.comparison_mode
        tempo = self.manifests.tempo_cfg()
        params = {**self.manifests.artefact_params(),          # §5a.5 corroboration policy
                  **self.cfg.metric_params, "strict_pair_checks": self.cfg.strict_pair_checks,
                  # the tempo-free CLIP metric applies the same path bounds as the tempo estimate (§5.6.2)
                  "tempo_max_ratio": float(tempo.get("max_ratio", 3.0)),
                  "tempo_band_fraction": float(tempo.get("band_fraction", 0.5))}
        ctx = build_context(seg.stem, Path(seg.orig_dir), Path(gen_dir), seg.seg_meta, self.cfg.gen_fps,
                            params=params, setting=setting, align_meta=meta)
        # §5a.1: the window must end where the VIDEO ends, not where `total_frames` claims it does
        self.clip_to_timeline(ctx, seg, Path(gen_dir), kind=kind)
        # Caches whose frame keys are not native frame indices are repaired before anything reads
        # them (`scoring.cache_keys`, tenth review): otherwise a post-PNR window silently addresses
        # the pre-PNR context, identically on both sides, and every frame-keyed metric describes the
        # wrong quarter of the clip. An unrecognised key layout becomes missing evidence, not a score.
        ctx.normalise_frame_keys = True
        return ctx

    # ---- §5a.1 timelines --------------------------------------------------
    def decoded_for(self, video_dir: Path) -> Optional[int]:
        """The decoded frame count of ANY side from the run's timeline records (§5a.1).

        Candidates and calibration anchors are videos too: giving only the original a measured
        length leaves the other side's boundary resting on `cache_extent`, which is what a
        truncated or sparsely observed generation looks like from the inside.  Records are keyed
        by stem, so a candidate (`<stem>_gen_0_<hash>`) and an anchor (`<stem>_ceiling`) resolve
        through the same table as the original when the record set covers them.
        """
        if not self.timeline_records:
            return None
        name = Path(video_dir).name
        for key in (name, cache_io.stem_of(name), cache_io.seg_base_of(name)):
            n = tlm.decoded_for(self.timeline_records, key)
            if n:
                return n
        return None

    def timeline_of(self, video_dir: Path, *, kind: str, seg: Optional[SegmentInputs] = None,
                    seg_meta: Optional[Dict[str, Any]] = None, fps: Optional[float] = None,
                    decoded: Optional[int] = None, pnr_frame: Optional[int] = None) -> tlm.Timeline:
        cfg = self.manifests.timeline_cfg()
        key = str(Path(video_dir))
        cached = self._timelines.get(key)
        if cached is not None:
            return cached
        if decoded is None:
            decoded = self.decoded_for(Path(video_dir))
        tl = tlm.build_timeline(Path(video_dir), video_id=Path(video_dir).name, kind=kind,
                                seg_meta=seg_meta if seg_meta is not None else (seg.seg_meta if seg else None),
                                fps=fps, decoded=decoded, pnr_frame=pnr_frame,
                                tools=tuple(cfg.get("extent_tools") or tlm.EXTENT_TOOLS))
        self._timelines[key] = tl
        return tl

    def timeline_eligible(self, tl: tlm.Timeline, *, side: str, check_future: bool = True) -> Tuple[bool, str]:
        """Is this side's timeline good enough to score over (§5a.1)?

        Applied to every side, not only the original: an anchor whose length is unverified
        calibrates the thresholds of every check on the segment from a window that is not there.

        ``check_future`` is False for CANDIDATES, deliberately. A short real future on an anchor
        or an original is an evaluator-side defect — the wrong window. On a candidate it is a
        property of the generation, and refusing to score it would let a model that emits short
        clips escape evaluation; there, thin evidence belongs in coverage and in the interval,
        which is what §5.3 already does with it.
        """
        cfg = self.manifests.timeline_cfg()
        if not tl.n_frames:
            return False, f"{side}:no_frame_count"
        if cfg.get("require_trusted") and not tl.trusted:
            return False, f"{side}:timeline_untrusted:{tl.source}"
        if tl.pnr_beyond_end:
            return False, f"{side}:pnr_beyond_end"
        min_future = float(cfg.get("min_future_s") or 0.0)
        if check_future and min_future > 0 and tl.fps > 0 and tl.pnr_frame is not None \
                and tl.future_s < min_future:
            return False, f"{side}:future_too_short:{tl.future_s:.2f}s<{min_future:.2f}s"
        return True, ""

    def clip_to_timeline(self, ctx: VideoPairContext, seg: SegmentInputs, gen_dir: Path,
                         kind: str = "generated") -> tlm.TimelinePair:
        """Point the pair's alignment at the frames that really exist (§5a.1).

        ``kind`` distinguishes a candidate from a calibration anchor in the record; both get a
        decoded count when the run supplied one, and both get the eligibility check.
        """
        cfg = self.manifests.timeline_cfg()
        orig_tl = seg.timeline or self.timeline_of(Path(seg.orig_dir), kind="original", seg=seg,
                                                   fps=seg.fps, decoded=seg.decoded_frames,
                                                   pnr_frame=int(round(seg.pnr_s * seg.fps)) if seg.fps else None)
        # the other side's PNR sits at its own compared-window start, which the alignment knows
        gen_pnr = int(getattr(ctx.align, "window_start_gen", 0) or 0)
        gen_tl = self.timeline_of(Path(gen_dir), kind=kind, seg_meta={}, fps=self.cfg.gen_fps,
                                  pnr_frame=gen_pnr)
        pair = tlm.TimelinePair(orig=orig_tl, gen=gen_tl)
        pair.issues = tlm.validate_pair(orig_tl, gen_tl, tuple(cfg.get("extent_tools") or tlm.EXTENT_TOOLS))
        ok_o, why_o = self.timeline_eligible(orig_tl, side="orig")
        # a candidate's short future is measured, not excluded (see `timeline_eligible`)
        ok_g, why_g = self.timeline_eligible(gen_tl, side=kind, check_future=not kind.startswith("gen"))
        pair.eligible = bool(ok_o and ok_g)
        pair.ineligible_reasons = [w for w in (why_o, why_g) if w]
        if cfg.get("clip_alignment", True):
            pair.clipped = tlm.clip_alignment(ctx.align, orig_tl, gen_tl)
        ctx.timeline = pair                                     # read by the report; never by a metric
        return pair

    def _run(self, seg: SegmentInputs, gen_dir: Path, check: Check, record: Optional[CalibrationRecord],
             text: Optional[str] = None, align_meta: Optional[Dict[str, Any]] = None,
             base: Optional[VideoPairContext] = None, raw_ok: bool = False,
             warp: Optional[List[Tuple[float, float]]] = None) -> Tuple[CheckResult, CheckContext]:
        """Execute one check. ``warp`` (§5.6.3) aligns the pair through the tempo warp: the check's
        original-clock window and every aligned pair are then warp-matched."""
        base = base or self._pair_context(seg, gen_dir, align_meta)
        if warp:
            import copy as _copy
            base = _copy.copy(base)
            base.align = base.align.with_warp(warp)
        ctx = build_check_context(base, check, text=text,
                                  orig_interval=base.tool_interval("orig", "object_detector"),
                                  gen_interval=base.tool_interval("gen", "object_detector"))
        self.budget["executions"] += 1
        try:
            res = self.execute(ctx, check, record, self.manifests, raw_ok=raw_ok)
        except TypeError:                                # executors that predate raw_ok
            res = self.execute(ctx, check, record, self.manifests)
        res.level = res.level or check.level
        res.warped = bool(warp)
        return res, ctx

    @staticmethod
    def _gen_future_cap(base: VideoPairContext, tempo: TempoEstimate) -> Optional[float]:
        """Generated seconds that correspond to the original's future under the estimated tempo (§5.6.3)."""
        if tempo.status != TEMPO_ESTIMATED or tempo.ratio is None or tempo.ratio <= 0 or base.align.orig_fps <= 0:
            return None
        orig_future_s = max(0.0, (base.align.orig_num_frames - base.align.orig_compare_start) / base.align.orig_fps)
        return orig_future_s * float(tempo.ratio) if orig_future_s > 0 else None

    def _anchored_view(self, check: Check, rec: CalibrationRecord, res: CheckResult) -> CheckResult:
        """A calibration-pair result as Phase B would score it (for the gate calibration, §5.6.6)."""
        import copy as _copy
        out = _copy.copy(res)
        if not rec.usable or res.value is None:
            out.status = ST_UNRESOLVED if res.status == ST_OBSERVED else res.status
            return out
        min_span = float(self.manifests.calibration.get("min_span", 0.02))
        out.anchored = anchor_value(res.value, rec, min_span)
        out.provisional = rec.status == CAL_CEILING_VALIDATED
        return apply_status(check, out)

    def _window_s(self, ctx: CheckContext) -> Tuple[Tuple[Any, Any], Tuple[Any, Any]]:
        def bounds(pairs):
            if not pairs:
                return ("?", "?")
            ts = [ctx.align.orig_time_s(o) for o, _ in pairs]
            return (f"{min(ts):.2f}", f"{max(ts):.2f}")
        return bounds(ctx.scored_pairs), bounds(ctx.context_pairs)

    def _provider(self, phase: str, stem: str, orig_video: Optional[Path], other_video: Optional[Path],
                  out_dir: Optional[Path]) -> Callable[..., EvidenceBundle]:
        """A provider bound to exactly this pair's videos (review-2 finding 6)."""
        self.provider_log.append({"phase": phase, "stem": stem, "orig_video": str(orig_video) if orig_video else None,
                                  "other_video": str(other_video) if other_video else None})
        if self._injected_provider is not None:
            return self._injected_provider
        source = self.frame_source_factory(orig_video, other_video, Path(out_dir) / "frames") if out_dir else None
        return EvidenceProvider(source, self.cfg.verifier_frames)

    def _evidence(self, provider: Callable[..., EvidenceBundle], ctx: CheckContext, check: Check,
                  out_dir: Optional[Path]) -> Tuple[str, EvidenceBundle]:
        order = ev.random_display_order(self.rng)
        try:
            bundle = provider(ctx, check, order, out_dir)
        except TypeError:                                # providers with the old (ctx, check) signature
            bundle = provider(ctx, check)
        return order, bundle

    _actor_unmeasurable_reason = "identity_unresolved:actor cannot be matched onto this anchor"

    def _anchor_base(self, seg: SegmentInputs, anchor_dir: Path,
                     check: Check) -> Optional[VideoPairContext]:
        """A pair context for a calibration anchor, with the frozen actor pinned (§5a.2).

        ``None`` when the check names the actor and the actor cannot be matched onto this anchor:
        the caller then records the check unmeasurable on this segment rather than calibrating it
        over a different object.
        """
        if not check.requires_actor:
            return None                                 # `_run` builds its own, unpinned
        spec = self._phase_a_actor
        if spec is None or not spec.resolved:
            return None
        base = self._pair_context(seg, anchor_dir, align_meta=None, kind=f"anchor")
        match = ident.match_actor(spec, base.gen("object_tracker"), self._gen_window(base),
                                  meta=base.gen_meta("object_tracker"),
                                  contacts=base.gen("contact_detector"),
                                  appearance=base.gen("instance_appearance"),
                                  cfg=self.manifests.identity_cfg())
        if not match.matched:
            return None
        base.params["actor_track_orig"] = spec.track_id
        base.params["actor_track_gen"] = match.track_id
        base.params["actor_labels"] = list(spec.labels)
        return base

    def anchor_timeline_reason(self, seg: SegmentInputs, anchor_dir: Path, role: str) -> str:
        """``""`` when this anchor may be calibrated over, else why not (§5a.1)."""
        tl = self.timeline_of(Path(anchor_dir), kind=f"anchor:{role}", seg_meta={}, fps=self.cfg.gen_fps)
        ok, why = self.timeline_eligible(tl, side=role)
        return "" if ok else why

    def _fingerprints(self, seg: SegmentInputs) -> Dict[str, Any]:
        fp: Dict[str, Any] = {
            "orig": fingerprint_dir(Path(seg.orig_dir)),
            "seg_meta": sha256_payload(seg.seg_meta or {}),
            "description": hashlib.sha256((seg.description or "").encode("utf-8")).hexdigest(),
            "orig_video": fingerprint_file(seg.video_path),
            # §5a.1: the timeline decides the scored window, so calibration performed over a
            # different window must not be reused. Adding or correcting --timelines changes this
            # digest and rebuilds the agenda instead of silently inheriting stale anchors.
            "timeline": sha256_payload(seg.timeline.to_dict() if seg.timeline is not None
                                       else {"source": "none"}),
            "decoded_frames": seg.decoded_frames,
            "timeline_policy": sha256_payload(self.manifests.timeline_cfg()),
        }
        for role, d in sorted(seg.calibration_dirs.items()):
            # the anchors' own authoritative lengths are Phase A inputs for the same reason
            tl = self.timeline_of(Path(d), kind=f"anchor:{role}", seg_meta={}, fps=self.cfg.gen_fps)
            fp[f"calibration_timeline:{role}"] = sha256_payload(
                {"n": tl.n_frames, "source": tl.source, "decoded": tl.decoded_frames})
        for role, d in sorted(seg.calibration_dirs.items()):
            fp[f"calibration:{role}"] = fingerprint_dir(Path(d))
        for role, v in sorted(seg.calibration_videos.items()):
            fp[f"calibration_video:{role}"] = fingerprint_file(v)
        return fp

    def _capabilities(self, seg: SegmentInputs) -> Dict[str, Any]:
        return {"has_ca": bool(seg.has_anticipation_cells), "comparison_mode": seg.comparison_mode,
                "planning_mode": seg.planning_mode, "evaluator_version": self.evaluator_version,
                "calibration_roles": sorted(seg.calibration_dirs),
                "anchor_review": bool(self.verifier is not None and self.cfg.verifier_enabled)}

    # ----------------------------------------------------------------------
    # Phase A — agenda construction (per segment)
    # ----------------------------------------------------------------------
    def calibrate_check(self, seg: SegmentInputs, check: Check) -> Tuple[CalibrationRecord, Dict[str, Any]]:
        """Execute a check on the ceiling pair and the floors of its construct.

        The same sample-eligibility rule as Phase B applies (review-2 finding 3).
        """
        if check.calibration == "deferred":
            policy = (self.manifests.calibration.get("deferred") or {}).get(check.construct, {})
            return deferred_record(check, policy), {}
        dirs = seg.calibration_dirs
        ceiling_dir = dirs.get("ceiling")
        if ceiling_dir is None:
            rec = CalibrationRecord(check_id=check.id, check_hash=check.hash, status="unmeasurable",
                                    reason="unavailable_on_original:no ceiling cache")
            return rec, {}
        # §5a.1: an anchor whose own timeline is ineligible calibrates every threshold on this
        # segment from a window that is not there. Refuse rather than calibrate.
        why = self.anchor_timeline_reason(seg, Path(ceiling_dir), "ceiling")
        if why:
            return CalibrationRecord(check_id=check.id, check_hash=check.hash, status="unmeasurable",
                                     reason=f"anchor_timeline:{why}"), {}
        # §5a.2: an actor-naming check is calibrated under the SAME identity Phase B will enforce.
        # Otherwise the ceiling is measured over whichever track salience liked on the anchor and
        # the candidate over the frozen actor — two different objects, one anchored scale. This is
        # also the 8714 criterion: where the actor cannot be matched onto the ceiling, the check is
        # unmeasurable ON THIS SEGMENT, which is the answer, not a number.
        ceiling_base = self._anchor_base(seg, Path(ceiling_dir), check)
        if check.requires_actor and ceiling_base is None:
            return CalibrationRecord(check_id=check.id, check_hash=check.hash, status="unmeasurable",
                                     reason=self._actor_unmeasurable_reason), {}
        ceil_res, ceil_ctx = self._run(seg, Path(ceiling_dir), check, None, base=ceiling_base)
        samples_ok = ceil_res.samples >= max(1, int(check.min_samples))
        # the SAME eligibility rules as Phase B (scope enforcement, correspondence, samples): a
        # check the candidate execution would refuse cannot calibrate (review-3 finding 5)
        gate_status, gate_reason = assign_status(check, ceil_res)
        if gate_status == ST_UNRESOLVED and gate_reason.startswith(("instance_", "matching_", "insufficient_samples")):
            rec = CalibrationRecord(check_id=check.id, check_hash=check.hash, status="unmeasurable",
                                    reason=gate_reason, ceiling=ceil_res.value, match_outcome=ceil_ctx.match_outcome,
                                    samples_ok=samples_ok)
            return rec, {"ceiling_ctx": ceil_ctx, "ceiling_result": ceil_res, "floor_ctxs": {}}
        floors: Dict[str, Optional[float]] = {}
        floor_reasons: Dict[str, str] = {}
        floor_ctxs: Dict[str, CheckContext] = {}
        floor_results: Dict[str, CheckResult] = {}
        for floor in self.manifests.floors_for(check.construct):
            role = floor.get("role")
            if role in dirs and floor.get("exists", True):
                why_f = self.anchor_timeline_reason(seg, Path(dirs[role]), str(role))
                if why_f:
                    floors[role] = None
                    floor_reasons[role] = f"anchor_timeline:{why_f}"
                    continue
                floor_base = self._anchor_base(seg, Path(dirs[role]), check)
                if check.requires_actor and floor_base is None:
                    floors[role] = None
                    floor_reasons[role] = self._actor_unmeasurable_reason
                    continue
                fres, fctx = self._run(seg, Path(dirs[role]), check, None, base=floor_base)
                floor_ctxs[role] = fctx
                floor_results[role] = fres
                # a floor's evidence must pass the SAME gate as a candidate's (review-4 finding 3)
                f_status, f_reason = assign_status(check, fres)
                if fres.value is None or (f_status != ST_OBSERVED and not f_reason.startswith(("no_score", "no_value"))):
                    floors[role] = None
                    floor_reasons[role] = f_reason or fres.reason or "no_value"
                else:
                    floors[role] = fres.value
            else:
                floors[role] = None
        rec = calibration_record(check, ceil_res.value, floors, self.manifests, samples_ok=samples_ok,
                                 match_outcome=ceil_ctx.match_outcome, floor_reasons=floor_reasons)
        if not samples_ok and rec.reason == "insufficient_samples":
            rec.reason = f"insufficient_samples:{ceil_res.samples}<{check.min_samples}"
        return rec, {"ceiling_ctx": ceil_ctx, "ceiling_result": ceil_res, "floor_ctxs": floor_ctxs,
                     "floor_results": floor_results}

    @staticmethod
    def focal_labels(agenda: EvaluationAgenda, seg: SegmentInputs) -> List[str]:
        """Canonical classes of the Planner's reference-fidelity subjects (§5.6.1, review 8)."""
        from evaluation.scoring.common import canonical_label, norm_label
        inv = getattr(seg.inventory, "instances", None) or {}
        labels = set()
        for p in agenda.phenomena:
            if p.fixed or p.construct != RF:
                continue
            for s in p.subjects or []:
                lbl = inv.get(s) or norm_label(s)
                c = canonical_label(lbl)
                if c:
                    labels.add(c)
        return sorted(labels)

    def _attach_focus(self, agenda: EvaluationAgenda, seg: SegmentInputs,
                      actor: Optional[ident.ActorSpec] = None) -> EvaluationAgenda:
        """The fixed semantic checks weight pairs and relations that involve the Planner's focal
        actors; the labels — and, since r4.0, the FROZEN ACTOR (§5a.2) — ride in ``params`` so the
        check hash records them per segment and no candidate can move them."""
        focal = self.focal_labels(agenda, seg)
        digest = actor.digest() if actor is not None else None
        for c in agenda.checks:
            if c.fixed and c.is_semantic and not c.params.get("scene_only"):
                c.params = {**c.params, "focal_labels": focal}
                if digest is not None:
                    c.params["actor"] = digest
        return agenda

    # ---- §5a.2 / §5a.4: the frozen actor and the frozen outcome ------------
    def _orig_window(self, seg: SegmentInputs) -> Tuple[int, int]:
        """The original's compared future in native frames, clipped to the real clip (§5a.1)."""
        tl = seg.timeline or self.timeline_of(Path(seg.orig_dir), kind="original", seg=seg, fps=seg.fps,
                                              decoded=seg.decoded_frames)
        lo = int(round(seg.pnr_s * seg.fps)) if seg.fps else 0
        hi = tl.n_frames or lo + 1
        if seg.comparison_mode == "full_video":
            lo = 0
        return max(0, min(lo, max(0, hi - 1))), hi

    def original_context(self, seg: SegmentInputs) -> VideoPairContext:
        """A context over the ORIGINAL alone, for reading its caches the way a metric does.

        Identity and the outcome derivation used to call ``cache_io.load_tool_data`` directly,
        which skips the ``cache_keys`` repair (tenth review): the actor was then selected over
        frames addressed by a different convention than every metric used, so the "frozen actor"
        could be a different object than the one the scores describe. Everything now reads
        through a normalised context.
        """
        key = f"__orig__{seg.stem}"
        ctx = self._orig_contexts.get(key)
        if ctx is None:
            ctx = self._pair_context(seg, Path(seg.orig_dir), align_meta={}, kind="original")
            self._orig_contexts[key] = ctx
        return ctx

    def resolve_actor(self, seg: SegmentInputs, agenda: EvaluationAgenda) -> ident.ActorSpec:
        """Freeze WHICH object the segment is about, from the original alone (§5a.2)."""
        cfg = self.manifests.identity_cfg()
        focal = self.focal_labels(agenda, seg) or list(cfg.get("default_focal") or ident.DEFAULT_FOCAL)
        lo, hi = self._orig_window(seg)
        octx = self.original_context(seg)
        spec = ident.select_actor(octx.orig("object_tracker"), (lo, hi), focal,
                                  segment=seg.stem, meta=octx.orig_meta("object_tracker"),
                                  contacts=octx.orig("contact_detector"),
                                  appearance=octx.orig("instance_appearance"), cfg=cfg,
                                  fps=seg.fps, tail_s=float(cfg.get("end_pose_tail_s", 0.2)))
        return spec

    def freeze_outcome(self, seg: SegmentInputs, actor: ident.ActorSpec) -> outc.OutcomeSpec:
        """Freeze WHAT HAPPENED as predicates over an audited vocabulary (§5a.4).

        The posture is the actor's TERMINAL one (§5a.6 finding): ``ActorCues.log_aspect`` is the
        median over the whole compared window, so a clip that stands for eight frames and lies
        flat for two "ends upright". The spec carries the tail-window posture instead.
        """
        cfg = self.manifests.outcome_cfg()
        lo, hi = self._orig_window(seg)
        octx = self.original_context(seg)
        posture = actor.end_posture if actor.resolved else "unknown"
        ev = outc.side_evidence(octx.orig("scene_graph_builder"), octx.orig("contact_detector"), (lo, hi),
                                actor.cues.cls, actor_matched=actor.resolved, posture=posture,
                                end_fraction=float(cfg.get("end_state_fraction", 0.25)),
                                min_contact_frames=int(cfg.get("min_contact_frames", 3)))
        return outc.derive_spec(ev, actor, segment=seg.stem, vocab=self.outcome_vocab)

    def calibrate_gate(self, agenda: EvaluationAgenda, calib: Dict[str, CalibrationRecord],
                       extras: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Is the semantic gate trustworthy on this segment (§5.6.6)?

        The level-S checks, scored as Phase B would score them, must read the ceiling as
        ``same_event`` and every existing floor as ``different_outcome``. When they do not, the
        gate is recorded as uncalibrated and Phase B never gates on this segment (every RF detail
        result is then flagged ``semantic_undecided`` instead of being forfeited).
        """
        sem = [c for c in agenda.checks if c.is_semantic and not c.is_fallback]
        cfg = self.manifests.semantic_cfg()
        ceiling_results: Dict[str, CheckResult] = {}
        floor_results: Dict[str, Dict[str, CheckResult]] = {}
        for c in sem:
            rec, extra = calib.get(c.id), extras.get(c.hash) or {}
            if rec is None or extra.get("ceiling_result") is None:
                continue
            ceiling_results[c.id] = self._anchored_view(c, rec, extra["ceiling_result"])
            for role, fres in (extra.get("floor_results") or {}).items():
                floor_results.setdefault(role, {})[c.id] = self._anchored_view(c, rec, fres)
        ceiling = semantic_verdict(sem, ceiling_results, cfg, records=calib) if sem else None
        floors = {role: semantic_verdict(sem, res, cfg, records=calib) for role, res in floor_results.items()}
        ok, reason = gate_calibration(ceiling, floors)
        return {"calibrated": ok, "reason": reason, "rules_version": SEMANTIC_RULES_VERSION,
                "ceiling": ceiling.to_dict() if ceiling else None, "floors": {k: v.to_dict() for k, v in floors.items()},
                "semantic_checks": [c.id for c in sem]}

    def refine_trigger(self, agenda: EvaluationAgenda, calib: Dict[str, CalibrationRecord],
                       digest: Sequence[FeedbackItem]) -> Optional[str]:
        rc = self.cfg.refine
        total = dead = 0.0
        usable_n = 0
        effective_weights(agenda, self.manifests)
        for c in agenda.checks:
            rec = calib.get(c.id)
            p = agenda.phenomenon_by_id(c.phenomenon)
            w = float(p.effective_weight or 0.0 if p else 0.0) * c.weight_in_phenomenon
            if rec is None or is_deferred(rec.status):
                continue
            total += w
            if is_usable(rec.status):
                usable_n += 1
            else:
                dead += w
        if total > 0 and dead / total >= rc.dead_mass:
            return f"dead_mass:{dead / total:.2f}"
        if usable_n < self.cfg.min_valid_checks:
            return f"thin_agenda:{usable_n}"
        for f in digest:
            if f.type == "missing_phenomenon" and f.severity >= rc.min_severity:
                return f"missing_phenomenon:{f.id}"
            if f.type in ("window_shift", "object_fix") and f.check_id:
                c = agenda.check_by_id(f.check_id)
                p = agenda.phenomenon_by_id(c.phenomenon) if c else None
                if p and (p.effective_weight or p.weight) >= rc.structural_weight:
                    return f"structural:{f.id}"
        return None

    @staticmethod
    def digest_feedback(findings: Dict[str, CheckFinding], agenda: EvaluationAgenda) -> List[FeedbackItem]:
        """Validate, de-duplicate (by type+check+suggest) and sum severity."""
        merged: Dict[str, FeedbackItem] = {}
        for finding in findings.values():
            for f in finding.feedback:
                if f.scope != "task":
                    continue
                if f.check_id and agenda.check_by_id(f.check_id) is None:
                    continue
                key = f"{f.type}|{f.check_id or ''}|{json.dumps(f.suggest, sort_keys=True, default=str)}"
                if key in merged:
                    merged[key].severity = min(1.0, merged[key].severity + f.severity)
                    merged[key].evidence = sorted(set(merged[key].evidence) | set(f.evidence))
                else:
                    merged[key] = FeedbackItem(**{**f.to_dict()})
        items = list(merged.values())
        for i, it in enumerate(items):
            it.id = f"f{i + 1}"
        return items

    def _anchor_review(self, seg: SegmentInputs, r: int, check: Check, rec: CalibrationRecord,
                       extra: Dict[str, Any]) -> CheckFinding:
        ctx: CheckContext = extra["ceiling_ctx"]
        seg_dir = self.layout.segment_dir(seg.stem)
        ceiling_out = seg_dir / "evidence" / f"r{r}" / "ceiling"
        provider = self._provider("A", seg.stem, seg.video_path, seg.calibration_videos.get("ceiling"), ceiling_out)
        order, (ro, rg, img) = self._evidence(provider, ctx, check, ceiling_out / check.id)
        obs, shown, mapping = self.verifier.observe_blind(check, ro, rg, *self._window_s(ctx),
                                                          image_path=img, display_order=order)
        floor_recs: Dict[str, List[ev.EvidenceRecord]] = {}
        for role, fctx in (extra.get("floor_ctxs") or {}).items():
            floor_out = seg_dir / "evidence" / f"r{r}" / role
            fprov = self._provider("A", seg.stem, seg.video_path, seg.calibration_videos.get(role), floor_out)
            _, (fro, frg, fimg) = self._evidence(fprov, fctx, check, floor_out / check.id)
            if fimg is not None:
                frg = list(frg) + [ev.record("gen", "frame_grid", [role], None, str(fimg))]
            floor_recs[role] = frg
        finding = self.verifier.review_anchor(seg.stem, check, obs, rec, set(mapping.values()),
                                              floor_records=floor_recs or None, image_path=img)
        self.budget["verifier_calls"] += 2
        return finding

    def build_agenda(self, seg: SegmentInputs) -> FrozenAgenda:
        log = self.layout.segment_log(seg.stem)
        if self.planner is None:
            return FrozenAgenda.failed_for(seg.stem, "no planner", self.evaluator_version)
        if seg.planning_mode == "text_only":
            logger.warning("%s: no original video available — the Planner runs text-only (degraded)", seg.stem)
        agenda, raw = self.planner.observe(seg)
        self.budget["planner_calls"] += 1
        self._log(log, phase="A", event="observe", revision=0, raw=raw, warnings=agenda.warnings,
                  planning_mode=seg.planning_mode)
        for attempt in range(self.cfg.planner_retries):
            if agenda.n_valid >= self.cfg.min_valid_checks:
                break
            # the parser's warnings go back verbatim: weight contract, unknown names, scopes (§3.1)
            agenda, raw = self.planner.observe(seg, feedback=agenda.warnings)
            self.budget["planner_calls"] += 1
            self._log(log, phase="A", event="observe_retry", attempt=attempt + 1, raw=raw, warnings=agenda.warnings)
        if agenda.n_valid < self.cfg.min_valid_checks:
            self._log(log, phase="A", event="agenda_failed", warnings=agenda.warnings)
            return FrozenAgenda.failed_for(seg.stem, "agenda invalid", self.evaluator_version)

        agenda = with_fixed(agenda, self.manifests, include_ca=seg.has_anticipation_cells)
        # §5a.2 / §5a.4: WHO the segment is about and WHAT happened are resolved once, here, from
        # the original alone, and then frozen — the actor digest rides in the fixed semantic
        # checks' params, so it is inside `agenda_sha256` and no candidate can move it.
        actor = self.resolve_actor(seg, agenda)
        self._phase_a_actor = actor                      # calibration pins the same identity
        agenda = self._attach_focus(agenda, seg, actor)
        outcome_spec = self.freeze_outcome(seg, actor)
        write_json(self.layout.actor_path(seg.stem), actor.to_dict())
        write_json(self.layout.outcome_spec_path(seg.stem), outcome_spec.to_dict())
        self._log(log, phase="A", event="actor", status=actor.status, track=actor.track_id,
                  margin=actor.margin, reason=actor.reason)
        self._log(log, phase="A", event="outcome_spec", sha=outcome_spec.sha256(),
                  n_predicates=len(outcome_spec.predicates), warnings=outcome_spec.warnings)
        write_json(self.layout.agenda_path(seg.stem, 0), agenda.to_dict())

        calib: Dict[str, CalibrationRecord] = {}
        calib_by_hash: Dict[str, CalibrationRecord] = {}
        extras_by_hash: Dict[str, Dict[str, Any]] = {}
        reviewed: Dict[str, CheckFinding] = {}
        for r in range(self.cfg.refine.max_refine_rounds + 1):
            for c in agenda.checks:
                if c.hash in calib_by_hash:
                    calib[c.id] = calib_by_hash[c.hash]
                    continue
                rec, extra = self.calibrate_check(seg, c)
                calib[c.id], calib_by_hash[c.hash] = rec, rec
                extras_by_hash[c.hash] = extra
                if rec.deferred or self.verifier is None or not self.cfg.verifier_enabled:
                    continue
                if c.hash not in reviewed and extra.get("ceiling_ctx") is not None and not c.is_fallback:
                    finding = self._anchor_review(seg, r, c, rec, extra)
                    reviewed[c.hash] = finding
                    write_json(self.layout.anchor_finding_path(seg.stem, r, c.hash), finding.to_dict())
            write_json(self.layout.calibration_path(seg.stem, r), {k: v.to_dict() for k, v in calib.items()})
            digest = self.digest_feedback(reviewed, agenda)
            trigger = self.refine_trigger(agenda, calib, digest)
            write_json(self.layout.digest_path(seg.stem, r), {"items": [f.to_dict() for f in digest], "trigger": trigger})
            self._log(log, phase="A", event="round", revision=r, trigger=trigger)
            if r == self.cfg.refine.max_refine_rounds or trigger is None:
                break
            budget = {"checks_left": max(0, self.cfg.limits.max_checks - agenda.n_valid),
                      "rounds_left": self.cfg.refine.max_refine_rounds - r}
            revised, raw = self.planner.refine(seg, agenda, calib, digest, budget)
            self.budget["planner_calls"] += 1
            revised = self._attach_focus(with_fixed(revised, self.manifests, include_ca=seg.has_anticipation_cells),
                                         seg, actor)
            self._log(log, phase="A", event="refine", revision=r + 1, raw=raw, warnings=revised.warnings)
            if revised.n_valid < self.cfg.min_valid_checks or revised.substantially_equal(agenda):
                break
            agenda = revised
            calib = {c.id: calib_by_hash[c.hash] for c in agenda.checks if c.hash in calib_by_hash}
            write_json(self.layout.agenda_path(seg.stem, agenda.revision), agenda.to_dict())

        gate = self.calibrate_gate(agenda, calib, extras_by_hash)
        self._log(log, phase="A", event="semantic_gate", calibrated=gate["calibrated"], reason=gate["reason"])
        try:
            frozen = freeze(agenda, calib, self.manifests, self.evaluator_version,
                            fingerprints=self._fingerprints(seg),
                            capabilities={**self._capabilities(seg), "semantic_gate": gate,
                                          "actor": actor.to_dict(),                     # §5a.2
                                          "outcome_spec": outcome_spec.to_dict(),       # §5a.4
                                          "timeline": (seg.timeline.to_dict() if seg.timeline else None)})
        except FreezeError as e:
            self._log(log, phase="A", event="freeze_failed", error=str(e))
            return FrozenAgenda.failed_for(seg.stem, f"freeze failed: {e}", self.evaluator_version)
        write_json(self.layout.frozen_path(seg.stem, frozen.agenda_sha256), frozen.to_dict())
        self._log(log, phase="A", event="frozen", agenda_sha256=frozen.agenda_sha256,
                  scored=frozen.scored_check_ids, capabilities=frozen.capabilities)
        return frozen

    def load_frozen(self, stem: str, seg: Optional[SegmentInputs] = None) -> Optional[FrozenAgenda]:
        """Reuse a frozen agenda only when EVERY Phase A input and capability still matches."""
        path = self.layout.find_frozen(stem)
        data = read_json(path) if path else None
        if not data:
            return None
        frozen = FrozenAgenda.from_dict(data)
        if frozen.evaluator_version != self.evaluator_version:
            logger.info("%s: frozen agenda is from evaluator %s, not %s — rebuilding", stem,
                        frozen.evaluator_version, self.evaluator_version)
            return None
        if seg is not None:
            fps = self._fingerprints(seg)
            caps = self._capabilities(seg)
            mismatched = [k for k in set(fps) | set(frozen.fingerprints) if fps.get(k) != frozen.fingerprints.get(k)]
            if mismatched:
                logger.info("%s: frozen agenda inputs changed (%s) — rebuilding", stem, sorted(mismatched))
                return None
            for k in ("has_ca", "comparison_mode", "planning_mode", "calibration_roles"):
                if frozen.capabilities.get(k) != caps.get(k):
                    logger.info("%s: frozen agenda capability %s=%r != %r — rebuilding", stem, k,
                                frozen.capabilities.get(k), caps.get(k))
                    return None
        return frozen

    # ----------------------------------------------------------------------
    # Phase B — candidate evaluation (agenda read-only)
    # ----------------------------------------------------------------------
    def evaluate_candidate(self, frozen: FrozenAgenda, seg: SegmentInputs, cand: CandidateInputs) -> AgenticReport:
        if frozen.failed:
            raise ValueError("cannot evaluate a candidate on a failed agenda; use fallback()")
        if frozen.capabilities.get("has_ca") is False and cand.anticipation_text:
            raise ValueError("frozen agenda has no conditioning checks; rebuild Phase A with has_anticipation_cells")
        sha = frozen.agenda_sha256
        log = self.layout.candidate_log(seg.stem, cand.gen_video_id)
        results: Dict[str, CheckResult] = {}
        findings: Dict[str, CheckFinding] = {}
        ca_calib: Dict[str, CalibrationRecord] = {}
        base = self._pair_context(seg, cand.gen_dir, cand.align_meta, cand.setting)
        # ---- §5a.2: identity is resolved BEFORE anything is executed, and it CONTROLS execution.
        # Matching after `assemble()` (as the first draft did) meant the match could only be
        # reported, never enforced: every metric had already run over whichever track it liked.
        actor_spec, actor_match = self.resolve_candidate_actor(frozen, base)
        identity_ok, identity_reason = self.identity_status(actor_spec, actor_match)
        base.params["actor_track_orig"] = actor_spec.track_id if actor_spec.resolved else None
        base.params["actor_track_gen"] = actor_match.track_id if actor_match.matched else None
        base.params["actor_labels"] = list(actor_spec.labels)
        base.params["actor_status"] = identity_reason or "resolved"
        # ---- §5a.1: a side whose length could not be established is an evaluator-side defect;
        # scoring over it would publish a number for a window that is not there
        timeline_block = "" if base.timeline is None or base.timeline.eligible else \
            "timeline_ineligible:" + ",".join(base.timeline.ineligible_reasons)
        if timeline_block:
            logger.warning("%s/%s: %s", seg.stem, cand.gen_video_id, timeline_block)
        visual = False
        provider = None
        if self.verifier is not None and self.cfg.verifier_enabled:
            provider = self._provider("B", seg.stem, seg.video_path, cand.video_path,
                                      self.layout.candidate_dir(seg.stem, cand.gen_video_id))
        pending: List[Tuple[Check, CheckContext, CheckResult]] = []   # stage-2 deferred until the verdict exists

        def _observe(check: Check, ctx: CheckContext, res: CheckResult, note: Optional[str]) -> None:
            """Stage 1 (blind) now; stage 2 now when ``note`` is known, else deferred."""
            nonlocal visual
            if provider is None:
                return
            out_dir = self.layout.evidence_dir(seg.stem, cand.gen_video_id, check.id)
            order, (ro, rg, img) = self._evidence(provider, ctx, check, out_dir)
            res.evidence_eids = sorted({r.eid for r in ro} | {r.eid for r in rg})
            visual = visual or img is not None
            obs, shown, mapping = self.verifier.observe_blind(check, ro, rg, *self._window_s(ctx),
                                                              image_path=img, display_order=order)
            self.budget["verifier_calls"] += 1
            res.detail["_stage1"] = (obs, set(mapping.values()))
            if note is not None:
                _reconcile(check, res, note)
            else:
                pending.append((check, ctx, res))

        verdict_holder: Dict[str, str] = {"verdict": ""}

        def _reconcile(check: Check, res: CheckResult, note: str) -> None:
            obs, shown = res.detail.pop("_stage1")
            finding = self.verifier.reconcile(check, obs, res, shown, semantic_note=note,
                                              verdict=verdict_holder["verdict"] if check.is_semantic else "")
            self.budget["verifier_calls"] += 1
            findings[check.id] = finding
            write_json(self.layout.finding_path(seg.stem, cand.gen_video_id, sha, check.hash), finding.to_dict())

        def _execute(check: Check, warp: Optional[List[Tuple[float, float]]]) -> Optional[Tuple[CheckResult, CheckContext]]:
            if timeline_block:
                results[check.id] = CheckResult.unavailable(check, timeline_block)
                return None
            # §5a.2: a check that NAMES the actor is not scored over a guess. An unresolved or
            # ambiguous identity is missing evidence (it widens the interval, §5.3); it is not a
            # licence to fall back to "the largest track of the focal class", which is the
            # heuristic whose instability made 8714's ceiling 0.32 in the first place.
            if check.requires_actor and not identity_ok:
                results[check.id] = CheckResult.unresolved(check, f"identity_unresolved:{identity_reason}")
                return None
            rec = frozen.record(check)
            if rec is not None and rec.deferred:
                if not cand.anticipation_text:
                    results[check.id] = CheckResult.unavailable(check, "missing_text")
                    return None
                rec = self._calibrate_deferred(seg, check, cand)
                ca_calib[check.id] = rec
                if rec.status != CAL_DISCRIMINATES:
                    results[check.id] = CheckResult.unresolved(check, rec.reason)
                    return None
            res, ctx = self._run(seg, cand.gen_dir, check, rec,
                                 text=cand.anticipation_text if check.construct == CA else None,
                                 align_meta=cand.align_meta, base=base, warp=warp)
            res = apply_status(check, res)
            # §5a.2: every semantic result records WHICH object it is about, at the moment it is
            # produced — so the persisted results file, the ++ loop's measurement-problem test and
            # a human reader all see the same identity the check ran under
            if check.is_semantic and isinstance(res.detail, dict):
                res.detail["actor_match"] = actor_match.to_dict()
                res.detail["actor_enforced"] = bool(getattr(ctx, "actor_enforced", False))
            results[check.id] = res
            return res, ctx

        scored = frozen.scored_checks()
        # ---- tempo first (§5.6.2, review 8): candidate-specific, deterministic from caches. The semantic
        # level then compares the original's future against the part of the generation that corresponds
        # to it (orig_future × tempo), never against everything a longer generation went on to produce.
        try:
            tempo = estimate_tempo(base, self.manifests.tempo_cfg())
        except Exception as e:  # noqa: BLE001 — a tempo failure is "none", never a crash
            tempo = TempoEstimate(reason=f"tool_failure:{type(e).__name__}")
        base.align.gen_future_cap_s = self._gen_future_cap(base, tempo)
        base.align.estimated_tempo = float(tempo.ratio) if base.align.gen_future_cap_s is not None else None
        # ---- level S: semantic correspondence, tempo-free, whole future, BEFORE any detail check (§5.6.1)
        sem_checks = [c for c in scored if c.is_semantic]
        for check in sem_checks:
            out = _execute(check, None)
            if out is not None and not check.is_fallback:          # fallbacks (§5.8): numbers only
                _observe(check, out[1], out[0], None)
        gate = (frozen.capabilities.get("semantic_gate") or {})
        verdict = semantic_verdict(sem_checks, results, self.manifests.semantic_cfg(),
                                   gate_calibrated=bool(gate.get("calibrated", False)),
                                   records=frozen.calibration)
        verdict = apply_tempo(verdict, tempo)
        verdict_holder["verdict"] = verdict.verdict
        knots = warp_knots(tempo) if not verdict.gates else None
        note = (f"verdict={verdict.verdict} ({verdict.reason}); tempo={tempo.status}"
                + (f", ratio={tempo.ratio:.2f}, gap_s={tempo.gap_s:.2f}" if tempo.ratio is not None else "")
                + ("; warp applied to dynamics/appearance checks" if knots else "; no warp applied"))
        for check, ctx, res in pending:
            _reconcile(check, res, note)
        pending.clear()
        write_json(self.layout.semantic_path(seg.stem, cand.gen_video_id, sha), verdict.to_dict())
        write_json(self.layout.tempo_path(seg.stem, cand.gen_video_id, sha), tempo.to_dict())
        self._log(log, phase="B", event="semantic", verdict=verdict.verdict, reason=verdict.reason,
                  tempo=tempo.status, ratio=tempo.ratio, gap_s=tempo.gap_s, gate_calibrated=verdict.gate_calibrated)

        # ---- dynamics and appearance under the gate and the warp (§5.6.3, §5.6.4); PP / VQ / CA always run
        for check in scored:
            if check.is_semantic:
                continue
            if check.gated_by_semantics and verdict.gates:
                results[check.id] = CheckResult.not_comparable(check)          # forfeited, not executed
                continue
            use_warp = knots if check.warpable else None
            out = _execute(check, use_warp)
            if out is None:
                continue
            res, ctx = out
            res.tempo_ratio = tempo.ratio if use_warp else None
            res.semantic_undecided = bool(check.gated_by_semantics and verdict.verdict == SEM_UNDECIDABLE)
            _observe(check, ctx, res, note)

        presence_untested = propagate_instance_absence(frozen, results)
        adjudicated = apply_adjudications(results, self.adjudications, seg.stem, cand.gen_video_id)
        write_json(self.layout.results_path(seg.stem, cand.gen_video_id, sha), {k: v.to_dict() for k, v in results.items()})
        ca_sha = None
        if ca_calib:
            payload = {k: v.to_dict() for k, v in ca_calib.items()}
            write_json(self.layout.ca_calibration_path(seg.stem, cand.gen_video_id, sha), payload)
            ca_sha = sha256_payload(payload)
        report = self.assemble(frozen, seg, cand, results, findings, base, presence_untested, adjudicated, ca_sha,
                               semantic=verdict, tempo=tempo)
        report.visual_evidence = visual
        # ---- r4.0: what the pair was really scored over, who the actor was on this candidate, and
        # whether the frozen outcome predicates hold (§5a.1 / §5a.2 / §5a.4). All three are
        # provenance beside the numbers; none of them changes a construct score.
        try:
            report.timeline = base.timeline.to_dict() if base.timeline is not None else {}
            if report.timeline:
                write_json(self.layout.timeline_path(seg.stem, cand.gen_video_id, sha), report.timeline)
            report.actor, report.outcome = self._actor_and_outcome(
                frozen, seg, cand, base, results, actor_spec, actor_match)
            if report.outcome:
                write_json(self.layout.outcome_path(seg.stem, cand.gen_video_id, sha), report.outcome)
            self._log(log, phase="B", event="outcome", actor=report.actor.get("match", {}).get("status"),
                      matched=report.outcome.get("n_matched"), failed=report.outcome.get("n_failed"),
                      unknown=report.outcome.get("n_unknown"))
        except Exception as e:  # noqa: BLE001 — provenance never breaks a report
            logger.warning("%s/%s: actor / outcome layer failed: %s", seg.stem, cand.gen_video_id, e)
            report.outcome = {"error": f"{type(e).__name__}: {e}"}
        if self.cfg.inquiry_enabled and self.verifier is not None and self.cfg.verifier_enabled:
            try:
                self._inquire(frozen, seg, cand, base, results, findings, verdict, tempo, provider, report, _execute)
            except Exception as e:  # noqa: BLE001 — the ++ variant never breaks the base report
                logger.warning("%s/%s: inquiry failed: %s", seg.stem, cand.gen_video_id, e)
                report.inquiry = {"enabled": True, "error": f"{type(e).__name__}: {e}"}
        write_json(self.layout.report_path(seg.stem, cand.gen_video_id, sha), report.to_dict())
        self._log(log, phase="B", event="report", agenda_sha256=sha, ca_calibration_sha=ca_sha, visual_evidence=visual,
                  semantic_verdict=verdict.verdict, tempo_ratio=tempo.ratio)
        return report

    # ---- §5a.2: identity, resolved before execution and enforced during it -------------------
    @staticmethod
    def _gen_window(base: VideoPairContext) -> Tuple[int, int]:
        lo, hi = base.align.frame_bounds("gen")
        return int(lo or 0), int(hi if hi is not None else base.align.gen_num_frames)

    def resolve_candidate_actor(self, frozen: FrozenAgenda,
                                base: VideoPairContext) -> Tuple[ident.ActorSpec, ident.ActorMatch]:
        """Match the FROZEN actor into this candidate, on NORMALISED caches, before scoring."""
        spec = ident.ActorSpec.from_dict((frozen.capabilities.get("actor") or {}))
        lo, hi = self._gen_window(base)
        match = ident.match_actor(spec, base.gen("object_tracker"), (lo, hi),
                                  meta=base.gen_meta("object_tracker"), contacts=base.gen("contact_detector"),
                                  appearance=base.gen("instance_appearance"),
                                  cfg=self.manifests.identity_cfg())
        return spec, match

    @staticmethod
    def identity_status(spec: ident.ActorSpec, match: ident.ActorMatch) -> Tuple[bool, str]:
        """``(usable, reason)`` — both sides must name the same object for an actor check to run."""
        if not spec.resolved:
            return False, f"spec_{spec.status}"
        if not match.matched:
            return False, f"match_{match.status}"
        return True, ""

    def _actor_and_outcome(self, frozen: FrozenAgenda, seg: SegmentInputs, cand: CandidateInputs,
                           base: VideoPairContext, results: Dict[str, CheckResult],
                           spec: ident.ActorSpec, match: ident.ActorMatch) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Report the identity execution ran under, and check the frozen predicates (§5a.2 / §5a.4).

        The match is NOT recomputed here: it is the one `evaluate_candidate` resolved before any
        check ran and enforced through `requires_actor`. It is stamped on every semantic result's
        detail so the ``++`` loop can see an unresolved identity as a measurement problem
        (§5a.6), and so a reader of one number knows which object it is about.
        """
        out_spec = outc.OutcomeSpec.from_dict((frozen.capabilities.get("outcome_spec") or {}))
        id_cfg = self.manifests.identity_cfg()
        out_cfg = self.manifests.outcome_cfg()
        lo, hi = self._gen_window(base)
        actor_payload = {"spec": spec.to_dict(), "match": match.to_dict(),
                         "enforced_on": sorted(c.id for c in frozen.scored_checks() if c.requires_actor),
                         "required_labels": ident.required_labels(spec),
                         "vocabulary_present": sorted(set(ident.required_labels(spec))
                                                      & set(_gen_labels(base)))}
        if not out_cfg.get("enabled", True) or not out_spec.predicates:
            return actor_payload, {}
        # §5a.6 finding: the candidate's posture is its TERMINAL one, over the same tail in
        # seconds as the original's — never the median of its whole future
        posture, posture_detail = "unknown", {"reason": "actor not matched"}
        if match.matched:
            tracks = ident.extract_tracks(base.gen("object_tracker"), lo, hi,
                                          int(id_cfg.get("actor_min_track_frames", 3)))
            t = next((x for x in tracks if x.tid == match.track_id), None)
            if t is not None:
                w, h = ident.frame_size(tracks, base.gen_meta("object_tracker"))
                posture, posture_detail = ident.terminal_posture(
                    t, w, h, fps=float(base.align.gen_fps or 0.0),
                    tail_s=float(id_cfg.get("end_pose_tail_s", 0.2)),
                    min_samples=int(id_cfg.get("actor_end_min_samples", 3)))
        actor_payload["end_posture"] = {"orig": spec.end_posture, "gen": posture,
                                        "gen_detail": posture_detail}
        ev = outc.side_evidence(base.gen("scene_graph_builder"), base.gen("contact_detector"), (lo, hi),
                                spec.cues.cls, actor_matched=match.matched, posture=posture,
                                end_fraction=float(out_cfg.get("end_state_fraction", 0.25)),
                                min_contact_frames=int(out_cfg.get("min_contact_frames", 3)))
        report = outc.evaluate(out_spec, ev, gen_video_id=cand.gen_video_id, actor_match=match.to_dict())
        payload = report.to_dict()
        payload["generated_evidence"] = ev.to_dict()
        return actor_payload, payload

    def _inquire(self, frozen: FrozenAgenda, seg: SegmentInputs, cand: CandidateInputs, base: VideoPairContext,
                 results: Dict[str, CheckResult], findings: Dict[str, CheckFinding], verdict: SemanticVerdict,
                 tempo: TempoEstimate, provider: Any, report: AgenticReport, execute_fn: Callable[..., Any]) -> None:
        """The ++ inquiry loop (§5.8) after the base report: promotions, looks, the variant verdict,
        then the variant's construct intervals. Nothing here touches ``report.constructs``."""
        from evaluation.agentic import inquiry as inq
        from evaluation.agentic.scoring import check_terms, level_rollup, score_all

        cfg = inq.load_inquiry_cfg()
        sem_checks = [c for c in frozen.scored_checks() if c.is_semantic and not c.is_fallback]
        anchor = sem_checks[0] if sem_checks else None
        sha = frozen.agenda_sha256
        out_dir = self.layout.evidence_dir(seg.stem, cand.gen_video_id, "inquiry")
        source = self.frame_source_factory(seg.video_path, cand.video_path, Path(out_dir) / "frames")
        focal = list((anchor.params.get("focal_labels") if anchor else None) or [])
        # §5a.2: the crops follow the FROZEN actor and its match on this candidate, so the two
        # sides of a look grid show the same object rather than the largest person on each side
        actor_ids = {"orig": str((report.actor.get("spec") or {}).get("track_id") or "") or None,
                     "gen": (str((report.actor.get("match") or {}).get("track_id") or "") or None)
                            if (report.actor.get("match") or {}).get("status") == "matched" else None}
        trackers = {"orig": base.orig("object_tracker") or {}, "gen": base.gen("object_tracker") or {}}
        cache_wh = {side: (float((base.orig_meta if side == "orig" else base.gen_meta)("object_tracker").get("width") or 0),
                           float((base.orig_meta if side == "orig" else base.gen_meta)("object_tracker").get("height") or 0))
                    for side in ("orig", "gen")}
        decodable: Dict[str, int] = {}

        def look(start_frac: float, end_frac: float, n: int, salt: int = 0):
            """A blind grid over [start_frac, end_frac] of both futures with actor crops; frames the
            source cannot decode are clamped away (§5.8: frames_unavailable)."""
            info: Dict[str, Any] = {"requested": [start_frac, end_frac], "salt": salt}
            if anchor is None:
                info["why"] = "no semantic check to align on"
                return None, [], info
            # §5.6.3: the look compares the original's future with the part of the generation that
            # corresponds to it. Without a tempo estimate the cap is the original's own future length —
            # otherwise a 4 s extension is judged on what happens after a 1.4 s original ended (on 8714
            # the man had got up and walked off: "different end state").
            look_base = base
            if base.align.gen_future_cap_s is None and base.align.orig_fps:
                import copy as _copy
                look_base = _copy.copy(base)
                look_base.align = _copy.copy(base.align)
                o_future = (int(base.align.orig_num_frames or 0) - int(base.align.orig_compare_start or 0)) / float(base.align.orig_fps)
                if o_future > 0:
                    look_base.align.gen_future_cap_s = o_future
                    info["cap_s"] = round(o_future, 3)
                    info["cap_source"] = "orig_future (no tempo)"
            else:
                info["cap_s"] = base.align.gen_future_cap_s
                info["cap_source"] = "tempo"
            ctx = build_check_context(look_base, anchor)
            pairs = list(ctx.context_pairs or ctx.scored_pairs)
            if not pairs:
                info["why"] = "no aligned pairs"
                return None, [], info
            if source is None or not source.available:
                info["why"] = "no frame source"
                lo, hi = int(start_frac * (len(pairs) - 1)), int(end_frac * (len(pairs) - 1))
                return None, ev.sample_pairs(pairs[lo:hi + 1] or pairs[-1:], n), info
            for side, idx in (("orig", 0), ("gen", 1)):
                if side not in decodable:
                    decodable[side] = ev.max_decodable(source, side, max(pp[idx] for pp in pairs))
            usable = [pp for pp in pairs if pp[0] <= decodable["orig"] and pp[1] <= decodable["gen"]]
            if len(usable) < len(pairs):
                info["clamped"] = {"pairs_total": len(pairs), "pairs_decodable": len(usable),
                                   "max_decodable": dict(decodable)}
            if not usable:
                info["why"] = "frames_unavailable"
                return None, [], info
            lo, hi = int(start_frac * (len(usable) - 1)), int(end_frac * (len(usable) - 1))
            window = usable[lo:hi + 1] or usable[-1:]
            if salt and len(window) > n:                              # an independent sample: shift by half a step
                off = max(1, len(window) // (2 * n))
                window = window[off:] if len(window) - off >= n else window
            chosen = ev.sample_pairs(window, n)
            order = ev.random_display_order(self.rng)
            rows, n_crops = [], 0
            for o, g in chosen:
                po, pg = source.frame("orig", o), source.frame("gen", g)
                if po is None or pg is None:
                    continue
                crop = cfg.get("crop_actor", True) and (focal or actor_ids["orig"])
                ob = ev.actor_box(trackers["orig"], focal, o, track_id=actor_ids["orig"]) if crop else None
                gb = ev.actor_box(trackers["gen"], focal, g, track_id=actor_ids["gen"]) if crop else None
                n_crops += int(ob is not None) + int(gb is not None)
                rows.append((po, ob, pg, gb))
            if not rows:
                info["why"] = "frames_unavailable"
                return None, chosen, info
            name = f"look_{start_frac:.2f}_{end_frac:.2f}_s{salt}_{order}.jpg"
            if cfg.get("crop_actor", True) and (focal or actor_ids["orig"]):
                image = ev.evidence_grid_with_crops(rows, order, Path(out_dir) / name, cache_wh)
            else:
                image = ev.evidence_grid([(a, c) for a, _, c, _ in rows], order, Path(out_dir) / name)
            info.update({"order": order, "crops": n_crops, "focal": focal, "actor_tracks": actor_ids,
                         "window_s": {"orig": [round(chosen[0][0] / (base.align.orig_fps or 1), 2), round(chosen[-1][0] / (base.align.orig_fps or 1), 2)],
                                      "gen": [round(chosen[0][1] / (base.align.gen_fps or 1), 2), round(chosen[-1][1] / (base.align.gen_fps or 1), 2)]}})
            return image, chosen, info

        def facts(check_id: str) -> str:
            check = next((c for c in frozen.agenda.checks if c.id == check_id), None)
            if check is None:
                return "(no such check)"
            r = results.get(check_id)
            detail = {k: v for k, v in ((r.detail if r else {}) or {}).items() if k in inq.DETAIL_KEYS}
            head = f"result: status={r.status if r else 'none'} score={None if r is None else r.score}\n" \
                   f"detail: {json.dumps(detail, default=str)[:1500]}\n"
            if provider is None:
                return head
            ctx = build_check_context(base, check)
            _, (ro, rg, _img) = self._evidence(provider, ctx, check, None)
            return head + "## original\n" + ev.render_records(ro, 1200) + "\n## generated\n" + ev.render_records(rg, 1200)

        rec, promotions, v_pp, vsource = inq.run_inquiry(
            frozen=frozen, results=results, findings=findings, verdict=verdict, tempo=tempo,
            sem_cfg=self.manifests.semantic_cfg(), cfg=cfg, verifier=self.verifier, look=look, facts=facts,
            base_align=base.align)
        self.budget["verifier_calls"] += rec.verifier_calls
        rec.version = inq.inquiry_version(cfg, self.verifier.prompts)
        # a variant verdict that un-gates detail checks the base run forfeited: execute them now (numbers only)
        results_pp = dict(results)
        if v_pp.verdict != "different_outcome":
            for check in frozen.scored_checks():
                r = results.get(check.id)
                if check.gated_by_semantics and r is not None and r.status == "not_comparable":
                    out = execute_fn(check, None)
                    if out is not None:
                        results_pp[check.id] = out[0]
                        results[check.id] = r                       # the base results stay as they were
                        rec.executed_late.append(check.id)
        gate = bool((frozen.capabilities.get("semantic_gate") or {}).get("calibrated", False))
        terms = check_terms(frozen, results_pp, promotions, v_pp.verdict, gate)
        constructs = score_all(frozen, results_pp, promotions, v_pp.verdict, gate)
        report.inquiry = rec.to_dict()
        report.variants["pp"] = {
            "semantic": v_pp.to_dict(), "verdict_source": vsource, "promotions": promotions,
            "promotion_reasons": rec.promotion_reasons, "confirmed_reading": rec.confirmed_reading,
            "constructs": {k: v.to_dict() for k, v in constructs.items()},
            "levels": level_rollup(terms), "inquiry_version": rec.version,
        }
        write_json(self.layout.inquiry_path(seg.stem, cand.gen_video_id, sha), {"inquiry": rec.to_dict(), "variant": report.variants["pp"]})
        self._log(self.layout.candidate_log(seg.stem, cand.gen_video_id), phase="B", event="inquiry",
                  triggered=rec.triggered, promotions=promotions, verdict_pp=v_pp.verdict, source=vsource,
                  verifier_calls=rec.verifier_calls)

    def _calibrate_deferred(self, seg: SegmentInputs, check: Check, cand: CandidateInputs) -> CalibrationRecord:
        """Ceiling: candidate text vs the original future; floor: the same text vs the mismatched generation."""
        dirs = seg.calibration_dirs
        ceiling_val = floor_val = None
        if dirs.get("ceiling") is not None:
            r, _ = self._run(seg, Path(dirs["ceiling"]), check, None, text=cand.anticipation_text)
            ceiling_val = r.value
        if dirs.get("floor_mismatch") is not None:
            r, _ = self._run(seg, Path(dirs["floor_mismatch"]), check, None, text=cand.anticipation_text)
            floor_val = r.value
        return calibrate_deferred(check, ceiling_val, floor_val, self.manifests)

    def assemble(self, frozen: FrozenAgenda, seg: SegmentInputs, cand: CandidateInputs,
                 results: Dict[str, CheckResult], findings: Dict[str, CheckFinding],
                 base: Optional[VideoPairContext], presence_untested: List[str], adjudicated: int,
                 ca_sha: Optional[str], semantic: Optional[SemanticVerdict] = None,
                 tempo: Optional[TempoEstimate] = None) -> AgenticReport:
        terms = check_terms(frozen, results)
        constructs = score_all(frozen, results)
        for cs in constructs.values():
            cs.presence_untested = list(presence_untested)
        checks_out = []
        for c in frozen.agenda.checks:
            rec = frozen.record(c)
            checks_out.append({"spec": c.to_dict(), "calibration": rec.to_dict() if rec else None,
                               "scored": c.id in frozen.scored_check_ids,
                               "result": results[c.id].to_dict() if c.id in results else None,
                               "finding": findings[c.id].to_dict() if c.id in findings else None,
                               "term": terms.get(c.id)})
        confs = [f.observation.confidence_stage1 for f in findings.values()
                 if f.observation and f.observation.confidence_stage1 is not None]
        return AgenticReport(
            segment=seg.stem, gen_video_id=cand.gen_video_id, evaluator_version=self.evaluator_version,
            agenda_sha256=frozen.agenda_sha256,
            anchors_sha256=sha256_payload({k: v.to_dict() for k, v in frozen.calibration.items()}),
            adjudications_sha256=adjudications_sha256(self.adjudications_path), ca_calibration_sha=ca_sha,
            comparison_mode=base.align.mode if base else seg.comparison_mode,
            alignment=({"mode": base.align.mode, "exact": base.align.exact, "pnr_frame": base.align.pnr_frame,
                        "gen_fps": base.align.gen_fps, "orig_fps": base.align.orig_fps,
                        "geometry_match": base.geometry_match(), "frame_interval_match": base.frame_interval_match()}
                       if base else {}),
            checks=checks_out, phenomena=phenomenon_rollup(frozen, terms), groups=group_rollup(terms),
            constructs=constructs,
            verifier_confidence_stage1_mean=(sum(confs) / len(confs)) if confs else None,
            contested_count=sum(1 for f in findings.values() if f.contested),
            outcome_conflicts=sum(1 for f in findings.values() if f.reconciliation.get("outcome_conflict")),
            adjudicated_count=adjudicated, budget_used={**self.budget, **self.cfg.execution_options()},
            mode=self.cfg.mode, cell=cand.cell, generator=cand.generator, replicate=cand.replicate,
            semantic=semantic.to_dict() if semantic else {}, tempo=tempo.to_dict() if tempo else {},
        )

    # ----------------------------------------------------------------------
    # Fallback (§6.4) — separate type, separate column, WITH a baseline (finding 16)
    # ----------------------------------------------------------------------
    def fallback(self, seg: SegmentInputs, cand: CandidateInputs, reason: str) -> FallbackReport:
        baseline: Dict[str, Any] = {}
        status = "not_scored"
        if self.cfg.weights:
            try:
                from evaluation.scoring.aggregate import score_video_pair
                base = self._pair_context(seg, cand.gen_dir, cand.align_meta, cand.setting)
                baseline = score_video_pair(base, self.cfg.weights)
                status = "scored_full_axes"
            except Exception as e:  # noqa: BLE001
                baseline = {"error": f"{type(e).__name__}: {e}"}
                status = "baseline_failed"
        else:
            baseline = {"error": "no weights profile loaded; full-axes baseline not computed"}
        rep = FallbackReport(segment=seg.stem, gen_video_id=cand.gen_video_id,
                             evaluator_version=self.evaluator_version, reason=f"{reason} [{status}]", baseline=baseline)
        write_json(self.layout.fallback_path(seg.stem, cand.gen_video_id), rep.to_dict())
        return rep

    # ----------------------------------------------------------------------
    # Phase C — diagnostic (never enters benchmark scores)
    # ----------------------------------------------------------------------
    def diagnose_candidate(self, frozen: FrozenAgenda, seg: SegmentInputs, cand: CandidateInputs,
                           report: AgenticReport) -> DiagnosticReport:
        diag = DiagnosticReport(segment=seg.stem, gen_video_id=cand.gen_video_id, agenda_sha256=frozen.agenda_sha256)
        if self.planner is None or self.verifier is None:
            return diag
        shown = {e for entry in report.checks for e in ((entry.get("result") or {}).get("evidence_eids") or [])}
        fb = self.verifier.candidate_feedback(seg.stem, cand.gen_video_id, report.to_dict(), shown)
        self.budget["verifier_calls"] += 1
        diag.feedback = [f.to_dict() for f in fb.feedback]
        extra, raw = self.planner.diagnose(seg, frozen.agenda, cand.gen_video_id, fb.feedback, self.cfg.max_diagnostic_checks)
        self.budget["planner_calls"] += 1
        base = self._pair_context(seg, cand.gen_dir, cand.align_meta, cand.setting)
        provider = self._provider("C", seg.stem, seg.video_path, cand.video_path,
                                  self.layout.candidate_dir(seg.stem, cand.gen_video_id))
        for check in extra.checks:
            res, ctx = self._run(seg, cand.gen_dir, check, None, base=base, raw_ok=True)    # raw values, flagged
            res = apply_status(check, res)
            out_dir = self.layout.evidence_dir(seg.stem, cand.gen_video_id, f"diag_{check.id}")
            order, (ro, rg, img) = self._evidence(provider, ctx, check, out_dir)
            res.evidence_eids = sorted({r.eid for r in ro} | {r.eid for r in rg})
            obs, shown_b, mapping = self.verifier.observe_blind(check, ro, rg, *self._window_s(ctx),
                                                                image_path=img, display_order=order)
            finding = self.verifier.reconcile(check, obs, res, set(mapping.values()))
            self.budget["verifier_calls"] += 2
            diag.checks.append(check.to_dict())
            diag.results[check.id] = res.to_dict()
            diag.findings[check.id] = finding.to_dict()
        for f in fb.feedback:
            append_jsonl(self.layout.proposals_path(seg.stem), {"from": cand.gen_video_id, **f.to_dict()})
            diag.proposals.append(f.to_dict())
        write_json(self.layout.diagnostic_path(seg.stem, cand.gen_video_id, frozen.agenda_sha256), diag.to_dict())
        return diag
