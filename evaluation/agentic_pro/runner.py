"""
The runner: phases, caching and the version stamps (§9, §10).

    Phase 0   per segment, once — the BOOTSTRAP of §9.1 in order (B0.1 .. B0.8)
    Phase 1   per video — L1 annotation
    Phase 2   per video — L2 interaction windows and spans
    Phase 3   per video — L3 events and causal links
    Phase 4   per video — L4 plausibility, back-links, impact stamping
    Phase 5   per pair  — L5 comparison
    Phase 6   per run   — scores, tables, proposals queue, version stamps

Phases 1-4 run on the ORIGINAL first, and the original's records are frozen and reused for every
generation of that segment: they are candidate-independent, and recomputing them per candidate
would let a candidate influence its own baseline.

Two version stamps ride on everything.  ``evaluator_version`` covers the configs, the prompts and
the IMPLEMENTATION digest, so editing a rule is a new evaluator rather than a silent change to old
numbers.  ``execution_profile`` covers the caps, the sampling and the seeds, because the caps
decide which failures were examined and two runs with different caps are not the same measurement.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from evaluation.agentic import evidence as ev
from evaluation.agentic import outcome as rf_outcome
from evaluation.agentic.calibration_bank import CalibrationBank
from evaluation.agentic.versioning import (
    component_versions, implementation_files, implementation_sha256, model_revision,
)
from evaluation.agentic_pro import annotation as L1
from evaluation.agentic_pro import calibration as cal
from evaluation.agentic_pro import comparison as L5
from evaluation.agentic_pro import events as L3
from evaluation.agentic_pro import plausibility as L4
from evaluation.agentic_pro import scores as SC
from evaluation.agentic_pro import windows as L2
from evaluation.agentic_pro.anomaly_rules import RULES, RuleContext, _tracks
from evaluation.agentic_pro.execution import CapLedger, ExecutionProfile
from evaluation.agentic_pro.grids import NullFrameSource, build_grid, sample_frames
from evaluation.agentic_pro.layout import ORIGINAL, ProLayout, append_proposal, write_records, write_windows
from evaluation.agentic_pro.mllm import ProModel, blind_single
from evaluation.agentic_pro.participants import (
    ParticipantSet, build_inventory, discover_participants, match_participants,
)
from evaluation.agentic_pro.records import (
    IDENTITY_ABSENT, OBSERVED, SemanticDiff, merge_lineage,
)
from evaluation.agentic_pro.taxonomy import (
    CONFIG_DIR, MECHANISMS_FILE, RUBRICS_FILE, TAXONOMY_FILE, VOCABULARY_FILE, CONFIG_FILE,
    load_config, load_mechanisms, load_rubrics, load_taxonomy, load_vocabulary,
)
from evaluation.agentic_pro.video import KIND_GENERATED, KIND_ORIGINAL, VideoView, sampled_frames
from evaluation.scoring import artefact_corroboration as corr

logger = logging.getLogger(__name__)

RUNNER_VERSION = "agentic_pro_runner_v1"

PROMPT_DIR = Path(__file__).resolve().parents[2] / "configs" / "prompts" / "agentic_pro"
MANIFEST_FILES = (CONFIG_FILE, TAXONOMY_FILE, VOCABULARY_FILE, MECHANISMS_FILE, RUBRICS_FILE)


# ------------------------------------------------------------------------------------------
# Versioning
# ------------------------------------------------------------------------------------------


def manifest_sha256(config_dir: Optional[Path] = None, prompt_dir: Optional[Path] = None) -> str:
    """Digest of every frozen config and prompt.  Editing any of them is a new evaluator."""
    h = hashlib.sha256()
    for name in MANIFEST_FILES:
        p = Path(config_dir or CONFIG_DIR) / name
        h.update(name.encode())
        h.update(p.read_bytes() if p.exists() else b"<missing>")
    for p in sorted(Path(prompt_dir or PROMPT_DIR).glob("*.yaml")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


#: PRO's own implementation surface, on top of the shared one. It is kept SEPARATE from
#: `versioning.IMPLEMENTATION_GLOBS` deliberately: adding these patterns there would change the
#: r4 evaluator's version too and invalidate every frozen r4 agenda, although not one r4 number
#: depends on this code. PRO therefore digests the shared files AND its own.
PRO_IMPLEMENTATION_GLOBS: Tuple[str, ...] = (
    "evaluation/agentic_pro/*.py",
    "evaluation/run_agentic_pro.py",
)


def pro_implementation_files(root: Optional[Path] = None) -> List[Path]:
    base = Path(root) if root else Path(__file__).resolve().parents[2]
    out: List[Path] = list(implementation_files(base))
    for pattern in PRO_IMPLEMENTATION_GLOBS:
        out.extend(sorted(q for q in base.glob(pattern)
                          if q.is_file() and "__pycache__" not in q.parts))
    return sorted(set(out))


def pro_implementation_sha256(root: Optional[Path] = None) -> str:
    """Content digest of every file that decides a PRO number — including PRO's own.

    The shared digest covers `evaluation/agentic`, `evaluation/scoring`, `evaluation/skills` and
    the VLM loaders, and it stops there: before r0.4 an edit to `scores.py` or `comparison.py`
    changed every PRO number while the evaluator's identity stayed the same — exactly the defect
    the shared digest was introduced to prevent, reproduced one directory over.
    """
    h = hashlib.sha256()
    base = Path(root) if root else Path(__file__).resolve().parents[2]
    for q in pro_implementation_files(base):
        try:
            rel = str(q.relative_to(base)).replace("\\", "/")
        except ValueError:
            rel = q.name
        h.update(rel.encode("utf-8"))
        try:
            # LINE-ENDING NORMALISED.  The raw bytes made the stamp a property of the checkout,
            # not of the code: a Windows tree with `core.autocrlf=true` mixes CRLF (checked-out)
            # and LF (tool-written) files, so the same commit digested to three different values
            # there and a fourth on the cluster, and records written on one machine were
            # invisible to a replay on another (`evaluator_version` is a path component).
            h.update(q.read_bytes().replace(b"\r\n", b"\n"))
        except OSError as e:
            h.update(f"|unreadable:{type(e).__name__}".encode())
    return h.hexdigest()[:16]


def evaluator_version(model_key: str = "", model_dir: Optional[str] = None,
                      verify_weights: bool = False, config_dir: Optional[Path] = None,
                      prompt_dir: Optional[Path] = None) -> str:
    """``pro-<manifests>-<implementation>-<model>``.

    The implementation digest is there because r4.0 learned the hard way that a "rule version" is
    a promise only its author keeps: editing a metric changed every number while the evaluator's
    identity stayed the same.  The model revision is there because a loader that instantiates a
    different checkpoint changes every observation with the configuration untouched.
    """
    mrev = model_revision(model_key or "unknown", model_dir, verify_weights) if model_key else "nomodel"
    return (f"pro-{manifest_sha256(config_dir, prompt_dir)}-{pro_implementation_sha256()}"
            f"-{mrev.split('@')[-1][:12]}")


def versions(model_key: str = "", model_dir: Optional[str] = None) -> Dict[str, Any]:
    out = dict(component_versions())
    out.update({
        "runner": RUNNER_VERSION,
        "manifests": manifest_sha256(),
        "implementation": implementation_sha256(),
        "pro_implementation": pro_implementation_sha256(),
        "model_revision": model_revision(model_key, model_dir) if model_key else "nomodel",
        "records": "agentic_pro_records_v1",
        "taxonomy": "agentic_pro_taxonomy_v1",
    })
    return out


# ------------------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------------------


@dataclass
class ProConfig:
    """Everything a run needs that is not a per-segment path."""

    cache_root: Path = Path(".")
    model_key: str = "qwen38_27b"
    model_dir: Optional[str] = None
    gen_fps: float = 16.0
    orig_fps: float = 30.0
    timelines: Optional[Dict[str, Dict[str, Any]]] = None
    video_root: Optional[Path] = None
    generated_videos: Optional[Path] = None
    replay: bool = False
    #: reuse L1-L4 records already written for a video under THIS `evaluator_version` and
    #: `execution_profile` instead of recomputing them.  Unlike `replay` this is not strict: a
    #: video with no records is processed normally.  It matters because the original of a segment
    #: is processed once per CELL today — 106 (oops) / 128 (captaincook) confirmation looks
    #: re-derived per cell on job 72160, the same waste the bank had.
    reuse_records: bool = True
    verify_weights: bool = False
    config_dir: Optional[Path] = None
    prompt_dir: Optional[Path] = None
    #: extra cache ROOTS holding the same segments under a different directory hash, searched
    #: per tool after the primary (see `VideoView.dir_for`).
    cache_overlays: Tuple[Path, ...] = ()
    _overlay_index: Dict[str, Dict[str, Path]] = field(default_factory=dict, repr=False)

    def load(self) -> Dict[str, Any]:
        return load_config(str(self.config_dir) if self.config_dir else None)

    def overlays_for(self, cache_dir: Path) -> List[Path]:
        """This video's directory inside each overlay root, in the order the roots were given.

        The join key is `cache_io.stem_of`, because the roots disagree on the directory name: the
        same segment is `..._991828f9_original` in one and `..._02f2fa37` in another.  Each root is
        indexed ONCE and memoised — a per-view rescan of a 1548-directory root would cost more
        than the caches it finds.
        """
        if not self.cache_overlays:
            return []
        from evaluation.scoring import cache_io
        want = cache_io.stem_of(Path(cache_dir).name)
        out: List[Path] = []
        for root in self.cache_overlays:
            key = str(root)
            if key not in self._overlay_index:
                self._overlay_index[key] = cache_io.index_by_stem(Path(root))
                logger.info("cache overlay %s: indexed %d segments",
                            root, len(self._overlay_index[key]))
            hit = self._overlay_index[key].get(want)
            if hit is not None and Path(hit) != Path(cache_dir):
                out.append(Path(hit))
        if not out:
            logger.warning("no overlay directory for %s (stem %s) in %d root(s): its caches are "
                           "whatever the primary root holds", Path(cache_dir).name, want,
                           len(self.cache_overlays))
        return out


@dataclass
class VideoRecords:
    """One video's L1-L4 output, cached under the segment."""

    view: VideoView
    annotation: Optional[L1.AnnotationResult] = None
    windows: List[Any] = field(default_factory=list)
    spans: List[Any] = field(default_factory=list)
    events: List[Any] = field(default_factory=list)
    links: List[Any] = field(default_factory=list)
    verdicts: List[Any] = field(default_factory=list)
    inventory: Any = None
    matches: Dict[str, Any] = field(default_factory=dict)
    exposure: Dict[str, Any] = field(default_factory=dict)   # category -> Exposure (§8.1)
    rho: float = 0.25                                        # interaction density
    rho_events: float = 0.25
    rho_links: float = 0.25
    coverage: float = 0.0
    unprocessed_windows: int = 0
    ends_early: bool = False
    #: True when these records were READ from disk by a replay and must not be overwritten
    loaded: bool = False


# ------------------------------------------------------------------------------------------
# The runner
# ------------------------------------------------------------------------------------------


class ProRunner:
    def __init__(self, cfg: ProConfig, profile: ExecutionProfile, model: Optional[Any] = None):
        self.cfg = cfg
        self.profile = profile
        self.settings = cfg.load()
        self.taxonomy = load_taxonomy(str(cfg.config_dir) if cfg.config_dir else None)
        self.vocabulary = load_vocabulary(str(cfg.config_dir) if cfg.config_dir else None)
        self.mechanisms = load_mechanisms(str(cfg.config_dir) if cfg.config_dir else None)
        self.rubrics = load_rubrics(str(cfg.config_dir) if cfg.config_dir else None)
        self.evaluator_version = evaluator_version(cfg.model_key, cfg.model_dir, cfg.verify_weights,
                                                   cfg.config_dir, cfg.prompt_dir)
        self.layout = ProLayout(cfg.cache_root, self.evaluator_version, profile.profile_hash)
        self.model = None if cfg.replay or model is None else ProModel(
            model, prompt_dir=cfg.prompt_dir, seed=int(profile.get("model.seed", 0)),
            max_new_tokens=int(profile.get("model.max_new_tokens", 1024)),
            # every sampling value the profile RECORDS must be the value that is SENT, or the
            # version string describes an instrument that was never used
            temperature=float(profile.get("model.temperature", 0.0)),
            top_p=float(profile.get("model.top_p", 1.0)),
            top_k=profile.get("model.top_k"),
            repetition_penalty=profile.get("model.repetition_penalty"),
            enable_thinking=bool(profile.get("model.enable_thinking", False)),
            max_batch=int(profile.get("model.batch_size", 1) or 1))
        self.ledger = CapLedger()
        # `proposals` is PER THREAD (see the property): with `runner.parallel_videos > 1` several
        # generated videos run `run_pair` at once, and one shared list would let one thread's
        # `flush_proposals` write another thread's proposals under its own generator, then empty
        # the list under the other thread's feet.
        self._tls = threading.local()
        self._flush_lock = threading.Lock()
        # a visual question asked without an image is a different question (§3.5, §6.3): when no
        # frames can be decoded, confirmation and the rubric report UNAVAILABLE rather than
        # answering from text. Set False only for a deliberately text-only ablation.
        self.require_grid = True
        self.outcome_spec: Optional[Any] = None

    @property
    def proposals(self) -> List[Dict[str, Any]]:
        """This thread's §12 proposal sink (L2 verbs, L3 mechanisms) until `flush_proposals`."""
        sink = getattr(self._tls, "proposals", None)
        if sink is None:
            sink = self._tls.proposals = []
        return sink

    @proposals.setter
    def proposals(self, value: List[Dict[str, Any]]) -> None:
        self._tls.proposals = value

    # -- helpers --------------------------------------------------------------------------------
    def _rule_ctx(self, view: VideoView, thresholds: Optional[cal.Thresholds],
                  matches: Optional[Dict[str, Any]] = None) -> RuleContext:
        params = dict(self.settings.get("rule_params") or {})
        w, h = view.geometry()
        # `motion_estimator` records per-object motion only and is NOT a camera source (the
        # corroboration module says so explicitly); it is passed for signature compatibility.
        camera = corr.camera_track(view.cache("motion_estimator") or None,
                                   view.cache("optical_flow_estimator") or None,
                                   view.cache("depth_estimator") or None,
                                   flow_interval=view.interval("optical_flow_estimator"),
                                   diagonal=math.hypot(w, h))
        weights = self._entity_weights(view)
        participants = {m.track_id: pid for pid, m in (matches or {}).items() if getattr(m, "track_id", "")}
        return RuleContext(thresholds=(thresholds.values if thresholds else {}), params=params,
                           inventory_weights=weights, participants=participants, camera=camera,
                           taxonomy=self.taxonomy)

    def _entity_weights(self, view: VideoView) -> Dict[str, float]:
        """area^¼ fraction, as axis M — a small object still counts, a two-pixel fragment barely."""
        lo, hi = view.annotatable
        w, h = view.geometry()
        area = max(1.0, w * h)
        # The lower clamp has to sit below the extent-1 threshold or extent 1 is UNREACHABLE.
        # `0.001 ** 0.25 == 0.177828` -- the value that recurs all over the live entity weights --
        # and §2.3 asks for `weight < 0.15` before a defect can be extent 1.  Every annotation was
        # therefore stamped extent >= 2 and carried at least two thirds of the severity scale,
        # including defects on two-pixel tracker fragments.  `1e-5 ** 0.25 == 0.0562` restores the
        # bottom of the scale and matches this method's own stated intent.
        return {t.tid: min(1.0, max(1e-5, t.mean_area() / area)) ** 0.25
                for t in _tracks(view, lo, hi)}

    def _frame_source(self, view: VideoView, out_dir: Path):
        path = view.video_path
        if path is None or not Path(path).exists():
            return NullFrameSource()
        return ev.VideoFrameSource(Path(path), Path(path), Path(out_dir))

    # -- evidence bundles ---------------------------------------------------------------------
    def _window_specs(self, view: VideoView) -> List[Any]:
        w = self.settings.get("windows") or {}
        return L2.lay_windows(view, window_s=float(w.get("window_s", 1.0)),
                              stride_s=float(w.get("stride_s", 0.5)),
                              min_sampled_frames=int(w.get("min_sampled_frames", 3)))

    def _scan_windows(self, view: VideoView, ctx: RuleContext, inventory: Any,
                      participant_tracks: Sequence[str], grids_dir: Path, source: Any,
                      specs: Optional[Sequence[Any]] = None
                      ) -> Tuple[List[Any], Dict[str, Path], Dict[str, str], Dict[str, Set[str]]]:
        """The L1/L2 window bundles: grid, blinded facts and citable eids per window.

        Shared by `process_video` and `annotate_bank` so the calibration bank faces the SAME
        proposers as a candidate.  Handing the bank no scan windows left it with the tool proposer
        alone, and a floor that measures half the annotator is not this annotator's floor.
        """
        specs = list(specs) if specs is not None else self._window_specs(view)
        n_grid = int(self.profile.get("sampling.frames_per_grid", 8))
        tile = int(self.profile.get("sampling.crop_px", 224))
        cache_wh = view.geometry()
        grids: Dict[str, Path] = {}
        facts: Dict[str, str] = {}
        shown: Dict[str, Set[str]] = {}
        out: List[Any] = []
        for spec in specs:
            frames = sample_frames(spec.frames, n_grid)
            rows = [(f, [inventory.box_at(t, f) for t in participant_tracks]) for f in frames]
            g = build_grid(source, "orig", rows, grids_dir / f"{spec.window_id}.jpg",
                           cache_wh=cache_wh, tile=tile)
            if g is not None:
                grids[spec.window_id] = g
            facts[spec.window_id], shown[spec.window_id] = self._facts(view, spec.lo, spec.hi)
            out.append(L1.ScanWindow(spec.window_id, spec.lo, spec.hi, frames,
                                     grids.get(spec.window_id), facts[spec.window_id],
                                     shown[spec.window_id], spec.processed))
        return out, grids, facts, shown

    def _candidate_bundles(self, view: VideoView, annotations: Sequence[Any], inventory: Any,
                           participant_tracks: Sequence[str], grids_dir: Path, source: Any,
                           context_s: float = 0.5
                           ) -> Tuple[Dict[str, Path], Dict[str, str], Dict[str, Set[str]]]:
        """§3.5: one grid per CANDIDATE — its span with +/- ``context_s``, the participant crops
        and the candidate's own entity crop on every row — plus that span's blinded facts.

        r0.3 passed empty dictionaries here, so every confirmation look was a text-only call with
        no facts and no citable eids.  That silently converted the visual protocol of §3.5 into a
        different one, and made the citation requirement unenforceable: a look cannot cite an eid
        it was never shown.
        """
        grids: Dict[str, Path] = {}
        facts: Dict[str, str] = {}
        shown: Dict[str, Set[str]] = {}
        n_grid = int(self.profile.get("sampling.frames_per_grid", 8))
        tile = int(self.profile.get("sampling.crop_px", 224))
        cache_wh = view.geometry()
        pad = view.f(context_s)
        last = max(0, view.n_frames - 1)
        for a in annotations:
            lo = max(0, int(a.span.start_frame) - pad)
            hi = min(last, int(a.span.end_frame) + pad)
            frames = sample_frames(list(range(lo, hi + 1)), n_grid)
            entity_ids = [e.id for e in a.entities if getattr(e, "id", "")]
            crops = list(participant_tracks) + [e for e in entity_ids if e not in participant_tracks]
            rows = [(f, [inventory.box_at(t, f) for t in crops]) for f in frames]
            g = build_grid(source, "orig", rows, grids_dir / f"{a.anomaly_id}.jpg",
                           cache_wh=cache_wh, tile=tile)
            if g is not None:
                grids[a.anomaly_id] = g
            facts[a.anomaly_id], shown[a.anomaly_id] = self._facts(view, lo, hi)
        return grids, facts, shown

    def _span_bundles(self, view: VideoView, spans: Sequence[Any], inventory: Any,
                      participant_tracks: Sequence[str], grids_dir: Path, source: Any,
                      context_s: float = 1.0
                      ) -> Tuple[Dict[str, Path], Dict[str, str], Dict[str, Set[str]]]:
        """§6.3: BEFORE / DURING / AFTER for one interaction, with crops of the patient and the actor.

        The three phases are rendered as one image whose rows run before -> during -> after, in
        that order, because a call carries a single image; the row order is what the prompt
        describes.  The facts span the whole before..after window so a rubric answer can cite the
        state it is reasoning from.
        """
        grids: Dict[str, Path] = {}
        facts: Dict[str, str] = {}
        shown: Dict[str, Set[str]] = {}
        n_grid = max(3, int(self.profile.get("sampling.frames_per_grid", 8)))
        per_phase = max(1, n_grid // 3)
        tile = int(self.profile.get("sampling.crop_px", 224))
        cache_wh = view.geometry()
        pad = view.f(context_s)
        last = max(0, view.n_frames - 1)
        for sp in spans:
            s0, s1 = int(sp.span.start_frame), int(sp.span.end_frame)
            before = sample_frames(list(range(max(0, s0 - pad), s0)), per_phase)
            during = sample_frames(list(range(s0, s1 + 1)), per_phase)
            after = sample_frames(list(range(min(last, s1 + 1), min(last, s1 + pad) + 1)), per_phase)
            crops = list(participant_tracks)
            for slot in ("primary_object", "actor"):
                e = getattr(sp.tuple, slot, None)
                if e is not None and getattr(e, "id", "") and e.id not in crops:
                    crops.append(e.id)
            rows = [(f, [inventory.box_at(t, f) for t in crops]) for f in (before + during + after)]
            g = build_grid(source, "orig", rows, grids_dir / f"{sp.span_id}.jpg",
                           cache_wh=cache_wh, tile=tile)
            if g is not None:
                grids[sp.span_id] = g
            lo = before[0] if before else s0
            hi = after[-1] if after else s1
            facts[sp.span_id], shown[sp.span_id] = self._facts(view, lo, hi)
        return grids, facts, shown

    def _facts(self, view: VideoView, lo: int, hi: int) -> Tuple[str, Set[str]]:
        """Blinded, distilled tool facts for a span.  The model never sees a role or a number."""
        records: List[ev.EvidenceRecord] = []
        for tool in ("contact_detector", "spatial_relation", "object_tracker"):
            data = view.cache(tool)
            if not data or data.get("error"):
                continue
            try:
                records.extend(ev.records_from_summary("gen", tool, data, fps=view.fps))
            except Exception:                     # noqa: BLE001 — a summariser that fails yields no facts
                logger.debug("facts for %s/%s unavailable", view.video_id, tool)
        blinded, shown = blind_single(records)
        return ev.render_records(blinded), shown

    # -- Phase 0 ---------------------------------------------------------------------------------
    def _discover(self, view: VideoView, stem: str) -> ParticipantSet:
        """B0.1-B0.3 on ONE video: preliminary discovery, then freeze."""
        lo, hi = view.annotatable
        return discover_participants(
            view.cache("object_tracker"), (lo, hi + 1), segment=stem,
            meta=view.meta("object_tracker"), contacts=view.cache("contact_detector"),
            relations=view.cache("spatial_relation"), poses=view.cache("vitpose_poses"),
            appearance=view.cache("instance_appearance"), fps=view.fps,
            grasp_px=float((self.settings.get("rule_params") or {}).get("grasp_px", 24)),
            kp_conf=float((self.settings.get("rule_params") or {}).get("kp_conf", 0.3)))

    def bootstrap(self, stem: str, orig: VideoView, bank_views: Sequence[VideoView],
                  global_thr: Optional[cal.Thresholds] = None
                  ) -> Tuple[ParticipantSet, cal.Thresholds]:
        """§9.1 B0.1-B0.8, in order.  Every step reads only earlier ones.

        With ``global_thr`` (``calibration.bank_scope: global``) B0.5-B0.7 are NOT recomputed:
        the rule thresholds, the floor distributions and the reliability verdicts are the global
        bank's, measured once for the dataset.  What stays per segment is what is a property of
        THIS original — the frozen participants, the exposure universe (entity weights) and the
        outcome predicates — none of which needs the model.
        """
        cached_p = self.layout.participants_path(stem)
        cached_t = self.layout.thresholds_path(stem)
        if cached_p.exists() and cached_t.exists():
            from evaluation.agentic.storage import read_json
            pset = ParticipantSet.from_dict(read_json(cached_p))
            thr = cal.Thresholds.from_dict(read_json(cached_t))
            logger.info("segment %s: reusing the frozen Phase 0 (participants %s)", stem, pset.sha256())
            return pset, thr
        if self.cfg.replay:
            # a replay rescores an existing run; it has no model, so computing Phase 0 here would
            # replace the MEASURED calibration with unknown floors and silently change which
            # categories are scorable — the run being replayed would no longer be that run.
            raise FileNotFoundError(
                f"--replay: no frozen Phase 0 for {stem} under {self.layout.root}. A replay reuses "
                f"the calibration of the run it replays; it does not recompute it.")

        # B0.1 + B0.2 + B0.3: preliminary discovery, then FREEZE
        pset = self._discover(orig, stem)

        if global_thr is not None:
            from evaluation.agentic.storage import write_json
            # a deep copy through the frozen form: the global object is shared by every segment
            thr = cal.Thresholds.from_dict(global_thr.to_dict())
            thr.segment = stem
            orig_matches = match_participants(pset, orig.cache("object_tracker"), orig.annotatable)
            _alias, thr.entity_weights = self.canonical_identities(orig, orig_matches)
            thr.outcome_spec = self._derive_outcome_spec(stem, orig, pset)
            write_json(cached_p, pset.to_dict())
            write_json(cached_t, thr.to_dict())
            logger.info("segment %s: Phase 0 inherits the global bank (%d videos, floors measured "
                        "for %s)", stem, thr.n_bank,
                        ", ".join(c for c, f in sorted(thr.floors.items()) if f.measured) or "none")
            return pset, thr

        # B0.5 + B0.6: statistics at fixed bootstrap settings, then thresholds.
        #
        # The context is built PER VIEW, each with that view's OWN participant matching, exactly as
        # `annotate_bank` does.  `participants`, `inventory_weights` and `camera` are keyed by (or
        # derived from) one video's track ids, so one shared context measured nine bank videos with
        # the original's tracker — and with `matches=None` it measured them with NO participants at
        # all, so every rule that needs a matched participant collected nothing, no percentile could
        # be taken, and six calibrated rules could never fire although their caches were all there.
        orig_matches = match_participants(pset, orig.cache("object_tracker"), orig.annotatable)
        matches_cache: Dict[str, Dict[str, Any]] = {orig.video_id: orig_matches}

        def _bootstrap_ctx(view: VideoView) -> RuleContext:
            if view.video_id not in matches_cache:
                matches_cache[view.video_id] = match_participants(
                    pset, view.cache("object_tracker"), view.annotatable)
            return self._rule_ctx(view, None, matches_cache[view.video_id])

        views = list(bank_views) + [orig]
        thr = cal.bootstrap(stem, views, _bootstrap_ctx, self.settings, self.mechanisms)

        # B0.6 also freezes the EXPOSURE UNIVERSE and the OutcomeSpec, both from the original.
        # The entity weights must be frozen here and shared by every candidate: derived per video
        # they would make `E_total` a property of the candidate's own tracker, so losing tracks
        # would move the denominator of its own rate (§8.1 "fixed for the region, both sides").
        _alias, thr.entity_weights = self.canonical_identities(orig, orig_matches)
        thr.outcome_spec = self._derive_outcome_spec(stem, orig, pset)

        # B0.7 is filled by `annotate_bank` once the bank has been annotated UNDER these
        # thresholds; B0.8 writes both files.
        from evaluation.agentic.storage import write_json
        write_json(cached_p, pset.to_dict())
        write_json(cached_t, thr.to_dict())
        return pset, thr

    @staticmethod
    def global_bank_key(dataset: str, bank_views: Sequence[VideoView]) -> str:
        """``<dataset>_<n>_<sha of the sorted bank ids>`` — two different banks never share a file."""
        ids = sorted(v.video_id for v in bank_views)
        sha = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()[:10]
        return f"{dataset}_{len(ids)}_{sha}"

    def load_global_bank(self, key: str) -> Optional[cal.Thresholds]:
        path = self.layout.global_bank_path(key)
        if not path.exists():
            return None
        from evaluation.agentic.storage import read_json
        return cal.Thresholds.from_dict(read_json(path))

    def global_bank(self, key: str, bank_views: Sequence[VideoView]) -> cal.Thresholds:
        """``calibration.bank_scope: global`` — B0.5-B0.7 ONCE for a whole dataset.

        r0.7 recomputed the bank for every segment (~35 min of confirmation per segment on the
        transformers backend) although the bank videos never change, and it matched the
        SEGMENT's participants into those unrelated videos — a floor that depended on which
        segment happened to ask for it.  Here every bank video is annotated under its OWN frozen
        participants and weighed with its OWN exposure universe, which is what "the annotator's
        false-positive rate on real footage" means; the result is written once and every segment
        inherits it through :meth:`bootstrap`.

        The thresholds (B0.5/B0.6) are percentiles over the bank videos only.  r0.7 also folded
        the segment's own original into them; a global threshold cannot, because it must not
        depend on the segment that reads it.
        """
        cached = self.load_global_bank(key)
        if cached is not None:
            logger.info("global bank %s: reusing (%d videos)", key, cached.n_bank)
            return cached
        if self.cfg.replay:
            raise FileNotFoundError(f"--replay: no global bank {key} under {self.layout.root}")
        if not bank_views:
            raise ValueError("a global bank needs at least one bank video")
        psets = {v.video_id: self._discover(v, f"bank:{v.video_id}") for v in bank_views}
        matches = {v.video_id: match_participants(psets[v.video_id], v.cache("object_tracker"),
                                                  v.annotatable) for v in bank_views}

        def _ctx(view: VideoView) -> RuleContext:
            return self._rule_ctx(view, None, matches[view.video_id])

        thr = cal.bootstrap(f"global:{key}", list(bank_views), _ctx, self.settings, self.mechanisms)
        thr = self.annotate_bank(f"global:{key}", bank_views, None, thr, psets=psets)
        thr.calibration_coverage = {**(thr.calibration_coverage or {}), "scope": "global",
                                    "key": key}
        from evaluation.agentic.storage import write_json
        write_json(self.layout.global_bank_path(key), thr.to_dict())
        logger.info("global bank %s: written (%d videos; measured: %s)", key, len(bank_views),
                    ", ".join(c for c, f in sorted(thr.floors.items()) if f.measured) or "none")
        # return the FROZEN form, not the in-memory one: `to_dict` rounds thresholds to 6 dp, so
        # the worker that built the bank would otherwise fire its rules at 5.7e-13 while every
        # worker that loads the file fires them at 0.0 — two calibrations under one key
        return self.load_global_bank(key) or thr

    def annotate_bank(self, stem: str, bank_views: Sequence[VideoView],
                      pset: Optional[ParticipantSet], thr: cal.Thresholds, *,
                      psets: Optional[Dict[str, ParticipantSet]] = None) -> cal.Thresholds:
        """B0.7: the floor DISTRIBUTION — the annotator's noise under ITS OWN protocol.

        The bank must be annotated by the same pipeline the candidates face, with the same
        confirmation and the same rate function; otherwise the floor measures something other
        than the evaluator that runs.  r0.3 annotated the bank with no model at all, so every
        annotation stayed ``unresolved``, the floor counted only ``confirmed`` ones, and the
        result was a confident zero that had measured nothing — the most flattering possible
        assumption about the annotator, stated as a fact.

        When the protocol cannot run (no model, no frames), the floors are UNKNOWN and every
        category is reported rather than scored.
        """
        from evaluation.agentic_pro.anomaly_rules import UNOBSERVED
        from evaluation.agentic_pro.records import STATUS_CONFIRMED, STATUS_REJECTED
        from evaluation.agentic_pro.taxonomy import CATEGORIES
        if self.cfg.replay:
            raise RuntimeError(
                "--replay must not re-annotate the calibration bank: it would overwrite measured "
                "floors with unknown ones and change score eligibility.")
        anns: Dict[str, List[Any]] = {}
        exposure: Dict[str, Any] = {}
        n_candidates = n_settled = 0
        observed_exposure = 0.0
        # per category: did a proposer LOOK, and did the candidates it raised SETTLE?
        tool_looked: Dict[str, bool] = {c: False for c in CATEGORIES}
        # §3.6 sets thresholds PER RULE, so the floor is measured per rule too: these record
        # which of a category's rules could look anywhere in the bank and which never could.
        rules_looked: Dict[str, set] = {c: set() for c in CATEGORIES}
        rules_blind: Dict[str, set] = {c: set() for c in CATEGORIES}
        scan_looked = False
        raised: Dict[str, int] = {c: 0 for c in CATEGORIES}
        settled: Dict[str, int] = {c: 0 for c in CATEGORIES}
        observed_c: Dict[str, float] = {c: 0.0 for c in CATEGORIES}
        for view in bank_views:
            # `psets` (global scope): each bank video under its OWN participants; otherwise the
            # segment's participant set matched into it, as r0.7 did
            # membership, not truthiness: a bank video with NO participants has an EMPTY set,
            # which is falsy, and `or pset` then fell through to None (found on the first GPU run)
            view_pset = psets[view.video_id] if psets and view.video_id in psets else pset
            if view_pset is None:
                raise ValueError(f"annotate_bank: no participant set for {view.video_id}")
            matches = match_participants(view_pset, view.cache("object_tracker"), view.annotatable)
            ctx = self._rule_ctx(view, thr, matches)
            inv = build_inventory(view.cache("object_tracker"), view.annotatable, matches)
            grids_dir = self.layout.bank_dir(view.video_id) / "grids"
            source = self._frame_source(view, grids_dir / "frames")
            tracks = [m.track_id for m in matches.values() if m.track_id]

            # the SAME proposers the candidates face. Passing no scan windows left the bank with
            # the tool proposer only, so the floor measured half the annotator: every MLLM-proposed
            # defect on a candidate was compared against a baseline that could not raise one.
            scan_windows, _grids, _facts, _shown = self._scan_windows(
                view, ctx, inv, tracks, grids_dir / "windows", source)

            # `stamp_extent` resolves an entity by its TRACK id, so it must be given the
            # track-keyed weights.  `thr.entity_weights` is keyed by CANONICAL identity (`P1`,
            # `other:object#0`) because exposure has to name the same entity across two videos;
            # passed here every lookup missed and every bank annotation took `default_weight`.
            # The floor was then measured on a constant extent while the videos it is subtracted
            # from used real ones.  Extent is a per-video property: track-keyed weights, as the
            # original/generated path at `_evaluate_side` already does.
            # `scan_enabled` MUST be the same here as in `process_video`.  The bank measures the
            # annotator's false-positive rate under "the same pipeline the candidates face"
            # (B0.7); a bank that runs proposer 2 while the candidates do not is measuring a
            # different annotator, and the floor it produces does not describe the run.  r0.7
            # shipped with this line missing, so `--no-l1-scan` silently turned the scan off for
            # candidates only while the profile recorded `proposers.l1_scan: false` for both.
            res = L1.annotate(view, ctx, self.model, scan_windows, inv, taxonomy=self.taxonomy,
                              entity_weights=ctx.inventory_weights,
                              ledger=self.ledger,
                              scan_enabled=self.profile.scan_enabled,
                              confirm_candidates=False)
            if self.model is not None and res.annotations:
                # render evidence only for the candidates the cap will actually keep
                short = L1.select_candidates(res.annotations,
                                             self.profile.cap("l1.max_candidates", 12),
                                             ctx.inventory_weights)
                g, f, sh = self._candidate_bundles(view, short, inv, tracks,
                                                   grids_dir / "candidates", source)
                L1.confirm(self.model, view, res.annotations, g, f, sh, taxonomy=self.taxonomy,
                           max_candidates=self.profile.cap("l1.max_candidates", 12),
                           max_looks=self.profile.cap("l1.max_looks", 3),
                           seeds=[self.profile.look_seed(i) for i in range(3)],
                           ledger=self.ledger, require_grid=self.require_grid,
                           entity_weights=ctx.inventory_weights)
            n_candidates += len(res.annotations)
            for a in res.annotations:
                raised[a.category] = raised.get(a.category, 0) + 1
                if a.status in (STATUS_CONFIRMED, STATUS_REJECTED):
                    settled[a.category] = settled.get(a.category, 0) + 1
                    n_settled += 1
            # §3.6 derives a threshold per RULE and a floor distribution per CATEGORY, and takes
            # observability "per category from each rule's `requires`".  The floor is therefore
            # measured from the rules that COULD look, and a rule that could not contributes its
            # blindness as unknown mass rather than silencing the whole category.
            #
            # r0.6 required EVERY rule of a category to have looked.  That is safe but, on real
            # caches, absolute: `instance_appearance` was never generated and
            # `material_classifier_windows` is unimplemented, so C1, C2 and C3 could never be
            # measured, and C4 and C7 were each disqualified by ONE rule out of four.  Six of
            # eight categories went permanently silent and `anomaly_quality` rested on C6 alone.
            #
            # Nothing is certified clean that was not looked at: a rule blocked by a missing cache
            # already raises `E_unknown` for that category through the per-cell `processed`
            # timeline (§8.1), so its blindness widens the category's bounds.  A rule that was
            # `not_applicable` carries no mass by design -- a rule that does not apply is not
            # blindness.  What changes here is only that partial sight is no longer reported as
            # no sight.
            for outcome in res.rule_outcomes:
                name = getattr(outcome, "rule", "")
                cat = next((r.category for r in RULES if r.name == name), None)
                if not cat:
                    continue
                if outcome.status != UNOBSERVED:
                    rules_looked[cat].add(name)
                    tool_looked[cat] = True
                else:
                    rules_blind[cat].add(name)
            scan_looked = scan_looked or res.scan_ran
            anns[view.video_id] = res.annotations
            # a bank video's exposure universe is its OWN when it was annotated under its own
            # participants; the segment's frozen weights name entities it does not contain
            weights = (self.canonical_identities(view, matches)[1] if psets
                       else thr.entity_weights)
            exp = self.build_exposures(view, weights, matches=matches)
            exposure[view.video_id] = exp
            observed_exposure += sum(e.E_observed for e in exp.values())
            for c, e in exp.items():
                observed_c[c] = observed_c.get(c, 0.0) + e.E_observed

        # §3.6: calibration is MEASURED, per CATEGORY, only when a proposer that can raise that
        # category actually LOOKED and whatever it raised SETTLED.
        #
        # Two things r0.5 got wrong here. "A model object exists" was treated as a measurement, so
        # a silent judge with no frames and no tool proposals produced `measured=True` and a
        # confident zero floor for every category — a completely blind run certified as clean. And
        # the flag was GLOBAL, so one settled C4 candidate certified C1 through C8 as well.
        measured: Dict[str, bool] = {}
        tool_categories = {r.category for r in RULES}
        # a rule that looked on any bank video has a baseline; only one blind everywhere is blind
        for c in CATEGORIES:
            rules_blind[c] -= rules_looked[c]
        for c in CATEGORIES:
            # EVERY proposer that can raise the category must have looked, because that is what a
            # candidate faces: a floor measured by the tool rules alone is not a baseline for a
            # defect the MLLM scan raised.  And a category NO proposer examined here has no floor
            # at all — C5 is raised by the L4 pre-checks over L3 links, which Phase 0 does not run,
            # so its bank floor is always unknown and it is reported rather than scored.
            channels: List[bool] = []
            if c in tool_categories:
                channels.append(tool_looked.get(c, False))
            if self.taxonomy.may_propose(c, "mllm_proposed"):
                channels.append(scan_looked)
            looked = bool(channels) and all(channels)
            resolved = raised.get(c, 0) == 0 or settled.get(c, 0) > 0
            measured[c] = bool(self.model is not None and bank_views
                               and observed_c.get(c, 0.0) > 0
                               and looked and resolved)

        thr.calibration_coverage = {
            "n_bank_videos": len(bank_views), "n_candidates": n_candidates,
            "n_settled": n_settled, "observed_exposure": round(observed_exposure, 6),
            "scan_looked": scan_looked,
            "measured": dict(measured),
            "per_category": {c: {"tool_looked": tool_looked.get(c, False),
                                 "has_tool_rules": c in tool_categories,
                                 "mllm_proposable": self.taxonomy.may_propose(c, "mllm_proposed"),
                                 "raised": raised.get(c, 0), "settled": settled.get(c, 0),
                                 "observed_exposure": round(observed_c.get(c, 0.0), 6),
                                 # the floor rests on `rules_measured`; `rules_blind` never looked
                                 # anywhere in the bank and its mass stays unknown (§8.1)
                                 "rules_measured": sorted(rules_looked.get(c, ())),
                                 "rules_blind": sorted(rules_blind.get(c, ())),
                                 "partial": bool(rules_blind.get(c)) and bool(rules_looked.get(c)),
                                 "measured": measured[c]} for c in CATEGORIES},
            "settled_fraction": (n_settled / n_candidates) if n_candidates else None}
        unmeasured = sorted(c for c in CATEGORIES if not measured[c])
        if unmeasured:
            logger.warning(
                "segment %s: the calibration bank measured nothing for %s (model=%s, "
                "scan_answered=%s, candidates=%d, settled=%d). Those categories' noise floors are "
                "UNKNOWN and they are reported, not scored.",
                stem, ", ".join(unmeasured), self.model is not None, scan_looked,
                n_candidates, n_settled)
        return cal.finish_bootstrap(thr, anns, exposure, self.settings, measured=measured)

    # -- outcomes (§5.2, §8.2) -----------------------------------------------------------------
    def _observed_actor(self, view: VideoView, pset: ParticipantSet) -> Tuple[str, bool]:
        """``(end_posture, actor_matched)`` AS OBSERVED IN THIS VIDEO.

        The frozen ``ActorSpec`` says what the ORIGINAL's actor did; reusing its ``end_posture``
        and ``resolved`` flag for a generation tells ``outcome.side_evidence`` that the generated
        actor ends in the posture the real one ended in.  A generation with no pose evidence was
        marked ``has_posture=True, posture="flat"`` and could be credited with a resulting state
        nobody observed — the frozen SPEC is candidate-independent, but the OBSERVATION of it must
        be made on the candidate.
        """
        from evaluation.agentic.identity import extract_tracks, frame_size, match_actor, terminal_posture
        spec = pset.actor.spec if pset.actor is not None else None
        if spec is None or not spec.resolved:
            return "unknown", False
        lo, hi = view.annotatable
        m = match_actor(spec, view.cache("object_tracker"), (lo, hi + 1),
                        meta=view.meta("object_tracker"),
                        contacts=view.cache("contact_detector"),
                        appearance=view.cache("instance_appearance"))
        if not m.matched or not m.track_id:
            logger.info("%s: the frozen actor is %s here; posture is unknown and the outcome's "
                        "posture channel is unavailable", view.video_id, m.status)
            return "unknown", False
        tracks = extract_tracks(view.cache("object_tracker"), lo, hi + 1)
        track = next((t for t in tracks if t.tid == m.track_id), None)
        if track is None:
            return "unknown", False
        w, h = frame_size(tracks, view.meta("object_tracker"))
        posture, _detail = terminal_posture(track, w, h, fps=view.fps)
        return posture, True

    def _side_evidence(self, view: VideoView, pset: ParticipantSet, lo: int, hi: int):
        """The three channels the frozen predicates read, on one video's own future.

        The predicate LIST is frozen from the original (candidate-independent, §0.2 rule 1); what
        is observed against it must come from the video being judged.
        """
        actor = pset.actor.spec if pset.actor is not None else None
        if actor is None:
            from evaluation.agentic.identity import ActorSpec
            actor = ActorSpec()
        posture, matched = self._observed_actor(view, pset)
        try:
            return rf_outcome.side_evidence(
                view.cache("scene_graph_builder"), view.cache("contact_detector"),
                (int(lo), int(hi) + 1), actor.cues.cls, actor_matched=matched,
                posture=posture), actor
        except Exception:                          # noqa: BLE001 — an unreadable channel is unknown
            logger.exception("side_evidence failed on %s", view.video_id)
            return None, actor

    def _derive_outcome_spec(self, stem: str, orig: VideoView, pset: ParticipantSet):
        """The frozen resulting-state predicates, derived from the ORIGINAL's caches (B0.6).

        Candidate-independent by construction: they are what the real future did, and every
        generation is checked against the same list.
        """
        lo, hi = orig.annotatable
        evidence, actor = self._side_evidence(orig, pset, lo, hi)
        if evidence is None:
            return None
        try:
            return rf_outcome.derive_spec(evidence, actor, segment=stem)
        except Exception:                          # noqa: BLE001
            logger.exception("derive_spec failed on %s", stem)
            return None

    def _evaluate_outcome(self, gen: "VideoRecords", pset: ParticipantSet, spec,
                          warp: Any) -> Tuple[Optional[Dict[str, Any]], List[str]]:
        """``(report, not_reached_predicate_ids)`` — the generation judged on the frozen spec.

        A predicate whose evidence window lies past the generation's end is FAILED, not unknown:
        the generation stopped before it, which is an observed absence and a fact about the
        generation (§3.1, §8.2).  Without this, stopping early was the cheapest way to avoid a
        difficult outcome.
        """
        if spec is None or not getattr(spec, "usable", False):
            return None, []
        lo, hi = gen.view.annotatable
        evidence, _actor = self._side_evidence(gen.view, pset, lo, hi)
        if evidence is None:
            return None, []
        try:
            report = rf_outcome.evaluate(spec, evidence, gen_video_id=gen.view.video_id)
        except Exception:                          # noqa: BLE001
            logger.exception("outcome.evaluate failed on %s", gen.view.video_id)
            return None, []
        payload = report.to_dict()
        payload["predicates"] = [
            {**r, "source": r.get("source", "derived")} for r in payload.get("results") or []]
        not_reached = [str(r.get("id")) for r in payload["predicates"]
                       if str(r.get("stage")) == rf_outcome.STAGE_RESULTING
                       and str(r.get("status")) == rf_outcome.UNKNOWN]
        payload["matched"] = payload.get("n_matched", 0)
        payload["failed"] = payload.get("n_failed", 0)
        payload["unknown"] = payload.get("n_unknown", 0)
        return payload, (not_reached if self._ends_early(gen, warp) else [])

    @staticmethod
    def _ends_early(gen: "VideoRecords", warp: Any) -> bool:
        """Did the generation stop before the reference horizon it was judged against?"""
        return bool(getattr(gen, "ends_early", False))

    # -- replay (§9.3) --------------------------------------------------------------------------
    def load_video(self, stem: str, view: VideoView, pset: ParticipantSet,
                   thr: cal.Thresholds) -> Optional["VideoRecords"]:
        """Rebuild one video's :class:`VideoRecords` from the records already on disk.

        This is what ``--replay`` means: the annotations, tuples, events, links and verdicts are
        IMMUTABLE evidence, and a replay recomputes the scores from them.  r0.3's ``--replay``
        only disabled the model and then re-ran the whole pipeline, overwriting the records it
        claimed to be replaying — so a replay could not reproduce a run, it could only produce a
        model-free imitation of one and destroy the original in the process.
        """
        from evaluation.agentic.storage import read_json
        from evaluation.agentic_pro.layout import read_records, read_windows
        from evaluation.agentic_pro.records import (
            CausalLink, EventRecord, InteractionSpan, PlausibilityVerdict, WindowRecord,
        )
        vid = view.video_id
        path = self.layout.anomalies_path(stem, vid)
        if not path.exists():
            return None
        rec = VideoRecords(view=view)
        rec.matches = match_participants(pset, view.cache("object_tracker"), view.annotatable)
        rec.inventory = build_inventory(view.cache("object_tracker"), view.annotatable, rec.matches)

        payload = read_json(path) or {}
        rec.annotation = L1.AnnotationResult(
            annotations=[L1.AnomalyAnnotation.from_dict(r) for r in payload.get("records") or []],
            tally=dict((payload.get("summary") or {}).get("proposer_confirmation_tally") or {}),
            ungrounded=int((payload.get("summary") or {}).get("n_ungrounded", 0)),
            n_explained=int((payload.get("summary") or {}).get("n_explained", 0)))
        rec.windows = read_windows(self.layout.windows_path(stem, vid), WindowRecord)
        rec.spans = read_records(self.layout.interactions_path(stem, vid), InteractionSpan)
        rec.events = read_records(self.layout.events_path(stem, vid), EventRecord)
        rec.links = read_records(self.layout.links_path(stem, vid), CausalLink)
        rec.verdicts = read_records(self.layout.plausibility_path(stem, vid), PlausibilityVerdict)

        rho_min = float((self.settings.get("scores") or {}).get("rho_min", 0.25))
        rec.rho = L2.density(rec.windows, rec.spans, rho_min)
        rec.rho_events = L2.density(rec.windows, rec.events, rho_min)
        rec.rho_links = L2.density(rec.windows, rec.links, rho_min)
        rec.coverage = L2.coverage(rec.windows)
        rec.unprocessed_windows = L2.unobserved_windows(rec.windows)
        rec.exposure = self.build_exposures(view, thr.entity_weights, matches=rec.matches)
        rec.loaded = True
        logger.info("%s: reusing %d annotations / %d spans already written under this "
                    "evaluator_version and execution_profile; L1-L4 are not recomputed",
                    vid, len(rec.annotation.annotations), len(rec.spans))
        return rec

    # -- Phases 1-4 --------------------------------------------------------------------------------
    def process_video(self, stem: str, view: VideoView, pset: ParticipantSet,
                      thr: cal.Thresholds) -> VideoRecords:
        """L1 -> L2 -> L3 -> L4 on one video, in that order (each layer feeds the next)."""
        if self.cfg.replay:
            loaded = self.load_video(stem, view, pset, thr)
            if loaded is not None:
                return loaded
            raise FileNotFoundError(
                f"--replay: no records for {view.video_id} under {self.layout.root}. A replay "
                f"rescores existing records; it does not create them.")
        if self.cfg.reuse_records:
            # The SAME argument the frozen Phase 0 and the bank floors rely on: the records live
            # under `<evaluator_version>/<execution_profile>/`, so a record found at this path was
            # produced by this implementation, these prompts, these caps, this sampling and this
            # model.  Anything that would change the answer changes the path.  Unlike `replay`
            # this is permissive — a video with no records is processed normally — so it is also
            # the resume path for a run that hit a walltime.
            loaded = self.load_video(stem, view, pset, thr)
            if loaded is not None:
                return loaded
        rec = VideoRecords(view=view)
        rec.matches = match_participants(pset, view.cache("object_tracker"), view.annotatable)
        ctx = self._rule_ctx(view, thr, rec.matches)
        rec.inventory = build_inventory(view.cache("object_tracker"), view.annotatable, rec.matches)

        grids_dir = self.layout.grids_dir(stem, view.video_id)
        source = self._frame_source(view, grids_dir / "frames")
        participant_tracks = [m.track_id for m in rec.matches.values() if m.track_id]

        specs = self._window_specs(view)
        scan_windows, win_grids, win_facts, win_shown = self._scan_windows(
            view, ctx, rec.inventory, participant_tracks, grids_dir, source, specs)

        # -- L1 ------------------------------------------------------------------------------------
        # the candidates do not exist until the rules and the scan have run, so annotation happens
        # in two steps: propose without confirming, build each candidate's evidence bundle, then
        # confirm against it.
        rec.annotation = L1.annotate(
            view, ctx, self.model, scan_windows, rec.inventory, taxonomy=self.taxonomy,
            entity_weights=ctx.inventory_weights, ledger=self.ledger,
            scan_enabled=self.profile.scan_enabled,
            confirm_candidates=False)
        if self.model is not None and rec.annotation.annotations:
            proposals = rec.annotation.annotations      # `confirm` settles them in place
            # only the candidates that survive the cap need an evidence grid; rendering one for
            # every proposal meant discarding ~99% of the rendering on a long video
            short = L1.select_candidates(proposals, self.profile.cap("l1.max_candidates", 12),
                                         ctx.inventory_weights)
            cand_grids, cand_facts, cand_shown = self._candidate_bundles(
                view, short, rec.inventory, participant_tracks, grids_dir / "candidates", source)
            L1.confirm(self.model, view, proposals, cand_grids, cand_facts, cand_shown,
                       taxonomy=self.taxonomy,
                       max_candidates=self.profile.cap("l1.max_candidates", 12),
                       max_looks=self.profile.cap("l1.max_looks", 3),
                       seeds=[self.profile.look_seed(i) for i in range(3)],
                       ledger=self.ledger, require_grid=self.require_grid,
                       entity_weights=ctx.inventory_weights)
            rec.annotation.tally = L1.tally(proposals, rec.annotation.n_explained)

        if not self.profile.runs_layer("L2"):
            return rec

        # -- L2 ------------------------------------------------------------------------------------
        # -1 (the default) = no cap and no collapsing, exactly r0.7's prompt
        max_sk = int(self.profile.get("caps.l2.max_skeletons", -1))
        rec.windows = L2.detect_interactions(self.model, view, ctx, specs, rec.inventory,
                                             win_grids, win_facts, win_shown, self.proposals,
                                             max_skeletons=(None if max_sk < 0 else max_sk),
                                             ledger=self.ledger)
        rec.spans = L2.merge_spans(view, rec.windows)
        rho_min = float((self.settings.get("scores") or {}).get("rho_min", 0.25))
        rec.rho = L2.density(rec.windows, rec.spans, rho_min)
        rec.coverage = L2.coverage(rec.windows)
        rec.unprocessed_windows = L2.unobserved_windows(rec.windows)

        if not self.profile.runs_layer("L3"):
            return rec

        # -- L3 ------------------------------------------------------------------------------------
        actor = (pset.actor.spec if pset.actor is not None else None)
        if actor is None:
            from evaluation.agentic.identity import ActorSpec
            actor = ActorSpec(segment=stem)
        event_spans = L3.segment_events(view, rec.spans, rec.windows,
                                        min_event_s=float((self.settings.get("events") or {})
                                                          .get("min_event_s", 1.0)))
        rec.events = L3.build_events(view, event_spans, rec.spans,
                                     rec.annotation.annotations if rec.annotation else [],
                                     pset, actor, segment=stem)
        ev_facts = {e.event_id: win_facts.get(next(iter(e.interactions), ""), "") for e in rec.events}
        rec.events, rec.links = L3.describe_events(
            self.model, view, rec.events, rec.spans, facts=ev_facts,
            mechanisms_cfg=self.mechanisms,
            boundary_move_windows=int((self.settings.get("events") or {}).get("boundary_move_windows", 1)),
            window_s=float((self.settings.get("windows") or {}).get("window_s", 1.0)),
            proposals_sink=self.proposals)
        # each component's unknown-window mass is its OWN density times the unread windows (§8.2)
        rec.rho_events = L2.density(rec.windows, rec.events, rho_min)
        rec.rho_links = L2.density(rec.windows, rec.links, rho_min)

        if not self.profile.runs_layer("L4"):
            return rec

        # -- L4 ------------------------------------------------------------------------------------
        span_grids, span_facts, span_shown = self._span_bundles(
            view, rec.spans, rec.inventory, participant_tracks, grids_dir / "spans", source)
        rec.verdicts, new_anns = L4.assess(
            view, ctx, rec.spans, rec.links, model=self.model, taxonomy=self.taxonomy,
            rubrics=self.rubrics, latency_ceilings=thr.latency_ceilings,
            grids=span_grids, facts=span_facts, shown=span_shown,
            max_rubrics=self.profile.cap("l4.max_rubrics", 8),
            max_new_candidates=self.profile.cap("l4.max_new_candidates", 4),
            seeds=[self.profile.look_seed(i) for i in range(2)], ledger=self.ledger,
            require_grid=self.require_grid)

        if new_anns and rec.annotation is not None:
            if self.model is not None:
                # an annotation a pre-check or a rubric created is confirmed like any other
                # candidate (§6.2), which means it needs its own evidence bundle too
                new_short = L1.select_candidates(
                    new_anns, self.profile.cap("l4.max_new_candidates", 4))
                new_grids, new_facts, new_shown = self._candidate_bundles(
                    view, new_short, rec.inventory, participant_tracks,
                    grids_dir / "candidates", source)
                L1.confirm(self.model, view, new_anns, new_grids, new_facts, new_shown,
                           taxonomy=self.taxonomy,
                           max_candidates=self.profile.cap("l4.max_new_candidates", 4),
                           max_looks=self.profile.cap("l1.max_looks", 3),
                           seeds=[self.profile.look_seed(i) for i in range(3)],
                           ledger=self.ledger, require_grid=self.require_grid)
            rec.annotation.annotations.extend(new_anns)
        L4.back_link(rec.verdicts, rec.annotation.annotations if rec.annotation else [])
        L4.stamp_impact(rec.annotation.annotations if rec.annotation else [], rec.spans,
                        rec.events, rec.verdicts)
        rec.exposure = self.build_exposures(view, thr.entity_weights, matches=rec.matches)
        return rec

    def canonical_identities(self, view: VideoView, matches: Dict[str, Any]
                             ) -> Tuple[Dict[str, str], Dict[str, float]]:
        """``(alias, weights)`` for one video, in CANONICAL identities (§8.1).

        A frozen participant is its participant id on every side, so ``P2`` means the same cup in
        the original and in the generation.  Everything else is named
        ``other:<class>#<rank>``, ranked by mean area within the video, which gives the same
        canonical name to the largest table on both sides without claiming they are the same
        instance (they are not participants; nothing object-sensitive reads them).

        The weights returned here are this video's OWN; Phase 0 keeps the frozen ones, and
        :meth:`build_exposures` uses the frozen map with these as the fallback for entities the
        frozen universe does not contain.
        """
        lo, hi = view.annotatable
        by_track_pid = {m.track_id: pid for pid, m in (matches or {}).items()
                        if getattr(m, "track_id", "")}
        w, h = view.geometry()
        area = max(1.0, w * h)
        alias: Dict[str, str] = {}
        weights: Dict[str, float] = {}
        per_class: Dict[str, int] = {}
        for t in sorted(_tracks(view, lo, hi), key=lambda t: (-t.mean_area(), t.tid)):
            weight = min(1.0, max(0.001, t.mean_area() / area)) ** 0.25
            pid = by_track_pid.get(t.tid)
            if pid:
                key = pid
            else:
                rank = per_class.get(t.cls, 0)
                per_class[t.cls] = rank + 1
                key = f"other:{t.cls}#{rank}"
            alias[t.tid] = key
            weights.setdefault(key, weight)
        return alias, weights

    def build_exposures(self, view: VideoView, frozen_weights: Dict[str, float],
                        frames: Optional[Sequence[int]] = None,
                        matches: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """§8.1.  One exposure per CATEGORY, over a FIXED frame set and FROZEN entity weights.

        Two properties the r0.3 version did not have:

        * the weights come from Phase 0 and are the same on both sides, so ``E_total`` is a
          property of the region and the frozen entity set rather than of the candidate's own
          tracker — losing tracks can no longer move the denominator of a candidate's own rate;
        * observability is per category, derived from the ``requires`` of the rules that can
          propose it, so losing the contact or depth cache widens C4 and C7 instead of leaving
          them looking fully observed.
        """
        lo, hi = view.annotatable
        if frames is None:
            frames = sampled_frames(view, lo, hi)
        alias, local = self.canonical_identities(view, matches or {})
        frozen = dict(frozen_weights)
        if not frozen:
            frozen = dict(local)
        here = set(alias.values())
        # a frozen identity this video does not hold is UNMATCHED: its cells stay in E_total and
        # are unobservable here, so it widens the upper bound instead of leaving the denominator
        unmatched = set(frozen) - here
        # an identity this video holds that the frozen universe does not is ADDITIONAL — a
        # generated hallucination. Dropping it would make an invented object free; it is scored at
        # the frozen median weight so its defects carry mass.
        additional = here - set(frozen)
        # the additional identities are weighted OUTSIDE `frozen`: the denominator is fixed for
        # the region on both sides (§8.1), and adding to it let a candidate dilute its own
        # penalties by inventing clean objects. They are reported on `rate_additional` instead.
        additional_weight = {key: local.get(key, 0.2) for key in additional}
        if additional:
            logger.info("%s: %d entity identities are absent from the frozen universe; their "
                        "defects are scored on the `rate_additional` row, outside the denominator",
                        view.video_id, len(additional))
        return SC.build_exposures(view, list(frames), frozen, alias=alias,
                                  unmatched=unmatched, additional=additional,
                                  additional_weight=additional_weight)

    #: the pre-r0.4 name, kept so a caller that wanted one exposure still gets a usable one
    def build_exposure(self, view: VideoView, ctx: RuleContext) -> Any:
        return self.build_exposures(view, ctx.inventory_weights)

    # -- Phase 5 -----------------------------------------------------------------------------------
    def compare(self, stem: str, orig: VideoRecords, gen: VideoRecords, pset: ParticipantSet,
                tempo_knots: Optional[Sequence[Tuple[float, float]]] = None,
                tempo_ratio: float = 1.0, outcome_spec: Optional[Any] = None
                ) -> Tuple[SemanticDiff, Optional[Dict[str, Any]], List[str]]:
        """``(diff, outcome_report, not_reached_predicate_ids)``.

        The outcome report is produced HERE and returned, because three different consumers need
        the same one: the 35 %% ``outcome_agreement`` component, the pair vote (where the outcome
        predicates are the only judgements with a primary family other than ``mllm``), and the
        explanation.  r0.3 passed ``None`` to the vote and nothing to the scores, so the component
        was renormalised away and every remaining judgement voted in the ``mllm`` family — which
        made ``min_sources: 2`` unsatisfiable and every pair ``undecidable``.
        """
        comp = dict(self.settings.get("comparison") or {})
        comp.setdefault("window_s", float((self.settings.get("windows") or {}).get("window_s", 1.0)))
        warp = L5.build_warp(tempo_knots, tempo_ratio,
                             pnr_o=orig.view.t(orig.view.pnr_frame),
                             pnr_g=gen.view.t(gen.view.pnr_frame),
                             max_ratio=float(comp.get("tempo_max_ratio", 3.0)))
        assignment = L5.assign_spans(orig.spans, gen.spans, warp, comp)
        absent = {pid for pid, m in gen.matches.items() if m.identity == IDENTITY_ABSENT}
        gen_unobservable = {s.span_id for s in orig.spans
                            if any(not w.processed for w in gen.windows
                                   if w.span.overlaps(s.span))}
        entries = L5.classify_entries(orig.spans, gen.spans, assignment, warp, comp,
                                      gen_end_s=gen.view.t(max(0, gen.view.n_frames - 1)),
                                      gen_unobservable=gen_unobservable,
                                      absent_participants=absent)
        diff = SemanticDiff(orig.view.video_id, gen.view.video_id, warp.to_dict())
        diff.interactions = entries
        diff.order_agreement, diff.reordered = L5.order_agreement(
            entries, {s.span_id: s for s in orig.spans}, {s.span_id: s for s in gen.spans}, warp,
            float(comp.get("onset_tolerance_s", 0.25)))
        diff.timing = L5.timing_report(entries, float(comp.get("onset_tolerance_s", 0.25)))
        diff.events = L5.match_events(orig.events, gen.events, entries,
                                      float(comp.get("event_membership_jaccard_min", 0.5)))
        diff.causal_links = L5.match_links(orig.links, gen.links, entries)
        diff.plausibility = L4.tally_verdicts(gen.verdicts)
        # each component carries its OWN density x the windows nobody read, on each side (§8.2)
        diff.unknown_windows = {
            "orig": SC.unknown_interactions(orig.rho, orig.unprocessed_windows),
            "gen": SC.unknown_interactions(orig.rho, gen.unprocessed_windows),
            "events_orig": SC.unknown_interactions(orig.rho_events, orig.unprocessed_windows),
            "events_gen": SC.unknown_interactions(orig.rho_events, gen.unprocessed_windows),
            "links_orig": SC.unknown_interactions(orig.rho_links, orig.unprocessed_windows),
            "links_gen": SC.unknown_interactions(orig.rho_links, gen.unprocessed_windows)}
        gen.ends_early = bool(
            warp.to_gen(orig.view.t(max(0, orig.view.n_frames - 1)))
            > gen.view.t(max(0, gen.view.n_frames - 1)) + 1e-6)
        diff.lineage = merge_lineage(*[s.lineage for s in orig.spans],
                                     *[s.lineage for s in gen.spans], ["mllm"])

        L5.explain_entries(self.model, entries, {s.span_id: s for s in orig.spans},
                           {s.span_id: s for s in gen.spans},
                           self.vocabulary.get("diff_reasons") or [],
                           max_explanations=self.profile.cap("l5.max_explanations", 7),
                           ledger=self.ledger)

        # the frozen resulting-state predicates, judged on this generation (§5.2, §8.2)
        report, not_reached = self._evaluate_outcome(gen, pset, outcome_spec, warp)
        diff.outcome = dict(report or {})

        inter = SC.prf(entries, n_unknown_orig=diff.unknown_windows["orig"],
                       n_unknown_gen=diff.unknown_windows["gen"])
        judgements = L5.judgements_from(diff, report, inter["f1"].point)
        verdict_cfg = dict(self.settings.get("verdict") or {})
        diff.verdict = L5.pair_verdict(judgements, min_sources=int(verdict_cfg.get("min_sources", 2)),
                                       majority=float(verdict_cfg.get("majority", 0.6)))
        implausible = [v.verdict_id for v in gen.verdicts if v.verdict == "implausible"]
        failed = sorted({str(r.get("id")) for r in (report or {}).get("predicates") or []
                         if str(r.get("status")) == "failed"} | set(not_reached))
        composition = L5.compose_explanation(diff, failed, implausible)
        diff.explanation = L5.paraphrase(self.model, composition, failed, implausible)
        return diff, report, not_reached

    def _common_exposures(self, orig: "VideoRecords", gen: "VideoRecords", thr: cal.Thresholds,
                          diff: SemanticDiff) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """The §3.1 COMMON exposure, as two per-category maps over corresponding footage.

        ``H_ref ∩ φ⁻¹(generation)`` on the original's clock and its image on the generated one.
        The frame sets are built explicitly rather than each side using its own whole future, so
        a paired rate is a rate per unit of the SAME footage on both sides.
        """
        ratio = float((diff.tempo or {}).get("ratio") or 1.0) or 1.0
        o_lo, o_hi = orig.view.annotatable
        g_lo, g_hi = gen.view.annotatable
        if o_hi < o_lo or g_hi < g_lo:
            return gen.exposure, orig.exposure

        # the generation's real end, expressed on the original's clock
        o_end_from_gen = orig.view.f(
            orig.view.t(orig.view.pnr_frame)
            + (gen.view.t(g_hi) - gen.view.t(gen.view.pnr_frame)) / max(ratio, 1e-6))
        o_hi_common = min(o_hi, max(o_lo, o_end_from_gen))
        o_frames = sampled_frames(orig.view, o_lo, o_hi_common)
        # the same interval on the generated clock
        g_hi_common = min(g_hi, max(g_lo, gen.view.f(
            gen.view.t(gen.view.pnr_frame)
            + (orig.view.t(o_hi_common) - orig.view.t(orig.view.pnr_frame)) * ratio)))
        g_frames = sampled_frames(gen.view, g_lo, g_hi_common)
        if not o_frames or not g_frames:
            return gen.exposure, orig.exposure
        return (self.build_exposures(gen.view, thr.entity_weights, g_frames, gen.matches),
                self.build_exposures(orig.view, thr.entity_weights, o_frames, orig.matches))

    # -- persistence --------------------------------------------------------------------------------
    def write_video(self, stem: str, rec: VideoRecords) -> None:
        if rec.loaded:
            logger.debug("replay: %s was loaded from disk; its records are not rewritten",
                         rec.view.video_id)
            return
        vid = rec.view.video_id
        meta = {"video": rec.view.describe(), "evaluator_version": self.evaluator_version,
                "execution_profile": self.profile.profile_hash}
        if rec.annotation is not None:
            write_records(self.layout.anomalies_path(stem, vid), rec.annotation.annotations,
                          summary=rec.annotation.to_dict(), **meta)
        write_windows(self.layout.windows_path(stem, vid), rec.windows)
        write_records(self.layout.interactions_path(stem, vid), rec.spans, **meta)
        write_records(self.layout.events_path(stem, vid), rec.events, **meta)
        write_records(self.layout.links_path(stem, vid), rec.links, **meta)
        write_records(self.layout.plausibility_path(stem, vid), rec.verdicts, **meta)

    def write_pair(self, stem: str, gen_id: str, diff: SemanticDiff, report: Dict[str, Any],
                   matches: Dict[str, Any]) -> None:
        from evaluation.agentic.storage import write_json
        write_json(self.layout.diff_path(stem, gen_id), diff.to_dict())
        write_json(self.layout.participants_match_path(stem, gen_id),
                   {pid: m.to_dict() for pid, m in matches.items()})
        write_json(self.layout.report_path(stem, gen_id), report)

    def flush_proposals(self, stem: str, generator: str = "") -> None:
        """§12.  Three things the model may propose and none it may apply."""
        mine = self.proposals
        self.proposals = []
        with self._flush_lock:                     # one shared proposals.jsonl per profile root
            for p in mine:
                append_proposal(self.layout, str(p.get("kind", "unknown")),
                                {**p, "stem": stem, "generator": generator})

    # -- one pair -----------------------------------------------------------------------------------
    def run_pair(self, stem: str, orig: VideoRecords, gen_view: VideoView, pset: ParticipantSet,
                 thr: cal.Thresholds, *, generator: str = "",
                 tempo_knots: Optional[Sequence[Tuple[float, float]]] = None,
                 tempo_ratio: float = 1.0) -> Dict[str, Any]:
        gen = self.process_video(stem, gen_view, pset, thr)
        self.write_video(stem, gen)

        report: Optional[Dict[str, Any]] = None
        not_reached: List[str] = []
        if self.profile.runs_layer("L5"):
            diff, report, not_reached = self.compare(
                stem, orig, gen, pset, tempo_knots, tempo_ratio, thr.outcome_spec)
        else:
            diff = SemanticDiff(orig.view.video_id, gen_view.video_id)

        scorable = {c: thr.scorable(c) for c in self.taxonomy.categories}
        event_participants = {p.get("participant", "") for e in gen.events for p in e.participants}

        # §3.1: a PAIRED rate is measured over the COMMON exposure — the reference horizon
        # intersected with what the generation actually reached, expressed on each side's clock.
        # Scoring the two sides over their own separate spans compares rates per unit of
        # different footage, which is not a comparison.
        gen_exp, orig_exp = self._common_exposures(orig, gen, thr, diff)

        per_video = SC.per_video(
            gen_exp, gen.annotation.annotations if gen.annotation else [],
            gen.verdicts, self.settings, orig_exposure=orig_exp,
            orig_annotations=orig.annotation.annotations if orig.annotation else [],
            scorable=scorable,
            n_unknown_interactions=SC.unknown_interactions(orig.rho, gen.unprocessed_windows),
            event_participants=event_participants,
            baseline_width={c: thr.baseline_width(c) for c in self.taxonomy.categories})
        per_pair = SC.per_pair(
            diff, self.settings,
            n_unknown_orig=diff.unknown_windows.get("orig", 0.0),
            n_unknown_gen=diff.unknown_windows.get("gen", 0.0),
            orig_full_coverage=orig.unprocessed_windows == 0,
            gen_full_coverage=gen.unprocessed_windows == 0,
            outcome_report=report, not_reached_predicates=not_reached,
            interaction_coverage=gen.coverage,
            event_unknown=(diff.unknown_windows.get("events_orig", 0.0),
                           diff.unknown_windows.get("events_gen", 0.0)),
            link_unknown=(diff.unknown_windows.get("links_orig", 0.0),
                          diff.unknown_windows.get("links_gen", 0.0)))

        report = {
            "stem": stem, "video_id": gen_view.video_id, "source_video": stem,
            "generator": generator,
            "evaluator_version": self.evaluator_version,
            "execution_profile": self.profile.profile_hash,
            "execution_profile_fields": self.profile.fields(),
            "versions": versions(self.cfg.model_key, self.cfg.model_dir),
            "per_video": per_video, "per_pair": per_pair,
            # §8.3: the two constructs are reported SEPARATELY and never combined into one
            # total. "Is this a faithful reconstruction of the recorded future?" and "is this a
            # physically sound future at all?" are different questions, and a generation can
            # answer one well and the other badly.
            "physical_plausibility": {k: v for k, v in per_video.items()
                                      if isinstance(v, dict) and "headline" in v},
            "reference_fidelity": {k: v for k, v in per_pair.items()
                                   if isinstance(v, dict) and "headline" in v},
            "constructs_combined": False,
            "scores": {**{k: v for k, v in per_video.items() if isinstance(v, dict) and "headline" in v},
                       **{k: v for k, v in per_pair.items() if isinstance(v, dict) and "headline" in v}},
            "outcome_report": report,
            "lineage": diff.lineage,
            "caps": self.ledger.to_dict(),
            "mllm_usage": self.model.usage() if self.model is not None else {"n_calls": 0},
            "coverage": {"interaction": gen.coverage,
                         # per-category, because observability is per category (§8.1); the mean
                         # is the headline coverage the §13.3 gate reads
                         "exposure": (sum(e.coverage for e in gen.exposure.values())
                                      / len(gen.exposure)) if gen.exposure else 0.0,
                         "exposure_by_category": {c: round(e.coverage, 4)
                                                  for c, e in sorted(gen.exposure.items())}},
            "unobservable_rules": L1.unobservable_rules(
                gen.annotation.rule_outcomes if gen.annotation else []),
            # Which root each tool was actually read from. Empty unless overlays are in play.
            # An `unobservable` rule beside a cache_sources entry naming an overlay means the
            # cache was found and the rule still could not fire — a different fault from the
            # cache simply not being there, and the report should not make them look alike.
            "cache_sources": {"original": orig.view.cache_sources(),
                              gen_view.video_id: gen_view.cache_sources()},
        }
        self.write_pair(stem, gen_view.video_id, diff, report, gen.matches)
        self.flush_proposals(stem, generator)
        return report


def build_view(cfg: ProConfig, stem: str, video_id: str, cache_dir: Path, kind: str,
               pnr_frame: int, seam_s: float, video_path: Optional[Path] = None,
               seg_meta: Optional[Dict[str, Any]] = None) -> VideoView:
    fps = cfg.gen_fps if kind == KIND_GENERATED else cfg.orig_fps
    return VideoView.build(stem, video_id, cache_dir, kind=kind, fps=fps, pnr_frame=pnr_frame,
                           seam_s=seam_s, video_path=video_path,
                           timeline_records=cfg.timelines, seg_meta=seg_meta,
                           overlay_dirs=cfg.overlays_for(Path(cache_dir)))


def resolve_bank(stem: str, config_dir: Optional[Path] = None) -> List[str]:
    """The §3.6 calibration bank partners for a segment (``calibration_bank_v1``).

    A segment whose bank cannot be resolved gets NO thresholds, and every rule that needed one is
    ``unobservable`` over its whole span — which is unknown mass, not a clean look.
    """
    try:
        bank = CalibrationBank.load(config_dir)
        res = bank.resolve(stem)
        return list(getattr(res, "videos", []) or getattr(res, "floors", []) or [])
    except Exception:                             # noqa: BLE001 — a missing bank is a reported state
        logger.warning("segment %s: the calibration bank could not be resolved", stem)
        return []
