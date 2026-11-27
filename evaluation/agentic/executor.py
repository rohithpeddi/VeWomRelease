"""
Deterministic execution of one check over a CheckContext -> CheckResult.

Metric checks dispatch to the axis modules with the context's alignment
restricted to the scored window and its caches scope-filtered; skill
checks run the deterministic skills through the full skill registry,
dispatched by ``skill_mode`` (§3.3 evidence table):

- ``agreement``        (RF, axis I): original vs candidate verdict → 1 / 0 / None
- ``candidate_verdict`` (PP, axis G): the candidate's own verdict → 1 / 0 / None

Sample eligibility is counted in the metric's declared ``sample_unit``
(frames | events | windows | objects | clip): a unit-consistent count the
metric reports, else evidence COUNTED from the scoped caches inside the
scored window, never the aligned-pair count (review-2 finding 3). Cache
dependencies are resolved per storage side (finding 12). Integrity gates
(geometry, frame interval, alignment exactness) are applied per check
(finding 10). Nothing here decides eligibility; ``status_rules`` does.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from evaluation.agentic.calibration import anchor_value
from evaluation.agentic.context import CheckContext, filter_facts_instances, filter_facts_window
from evaluation.agentic.manifests import Manifests
from evaluation.agentic.schema import (
    CAL_CEILING_VALIDATED, CalibrationRecord, Check, CheckResult, RF, SKILL_MODE_CANDIDATE, ST_UNAVAILABLE,
)
from evaluation.scoring import (
    axis_a_quality, axis_b_semantic, axis_c_entity, axis_d_dynamics, axis_e_relational,
    axis_f_text, axis_j_pixel, axis_k_vjepa, axis_l_consistency, axis_m_artefacts,
)
from evaluation.scoring import skill_sweeper
from evaluation.scoring.axes_ghi import compute_ghi
from evaluation.scoring.common import norm_label
from evaluation.scoring.skill_sweeper import SWEEP_TOOLS
from evaluation.skills.base_skill import SkillInput

logger = logging.getLogger(__name__)

AXIS_MODULES = {
    "A": axis_a_quality, "B": axis_b_semantic, "C": axis_c_entity, "D": axis_d_dynamics,
    "E": axis_e_relational, "F": axis_f_text, "J": axis_j_pixel, "K": axis_k_vjepa,
    "L": axis_l_consistency, "M": axis_m_artefacts,
}
GHI_AXES = ("G", "H_internal", "H_paired", "I")
TIMING_KEYS = ("timing_error_s", "mean_onset_error_s", "onset_error_s", "horizon_s")
# metric fields that count usable observations, PER UNIT (never interchanged)
SAMPLE_KEYS = {
    "frames": ("num_samples", "n_samples", "num_compared", "n_compared", "num_frames", "n_frames", "num_steps"),
    # available event EVIDENCE (the original's events in the window), never the number of
    # successful matches: a missing expected contact is a measurable outcome (review-4 finding 2)
    "events": ("num_events", "n_events", "num_orig_events"),
    # matched windows are the usable observations of a window-paired metric (review-5 finding 1)
    "windows": ("num_matched_windows", "num_windows", "n_windows", "num_compared"),
    "objects": ("num_objects", "n_objects", "num_labels", "num_compared"),
    "clip": (),
}
# pixel-space paired axes gated by a geometry mismatch; frame-index-paired axes by a frame_interval mismatch
GEOMETRY_AXES = ("C", "D", "J")
INTERVAL_AXES = ("C", "D", "E")
DETECTION_TOOLS = ("object_detector", "object_tracker", "vitpose_poses", "depth_estimator", "spatial_relation",
                   "contact_detector", "scene_graph_builder", "scene_graph_builder_vlm", "motion_estimator",
                   "point_tracker")

_SKILL_REGISTRY: Dict[str, Any] = {}


def _skills() -> Dict[str, Any]:
    """Every registered skill (not just the sweeper's subset) — review finding 13."""
    if not _SKILL_REGISTRY:
        from evaluation.orchestrator.skill_registry import SkillRegistry
        reg = SkillRegistry()
        reg.auto_discover()
        for name in reg.list_skills():
            _SKILL_REGISTRY[name] = reg.get(name)
    return _SKILL_REGISTRY


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _metric_entry(metrics: Dict[str, Any], name: str) -> Tuple[Optional[float], Dict[str, Any]]:
    entry = metrics.get(name)
    if entry is None:
        return None, {"reason": "not computed"}
    if isinstance(entry, dict):
        score = entry.get("score")
        return (float(score) if score is not None else None), dict(entry)
    try:
        return float(entry), {}
    except (TypeError, ValueError):
        return None, {"reason": "non-numeric"}


def sample_unit_of(check: Check, manifests: Manifests) -> str:
    if check.kind == "skill":
        return "frames"
    spec = manifests.metric(check.metric)
    return spec.sample_unit if spec else "frames"


def _frames_with_detections(data: Dict[str, Any], frames: Sequence[int]) -> Set[int]:
    fd = data.get("frame_detections") or {}
    return {int(f) for f in frames if fd.get(str(int(f)))}


def _frames_processed(data: Dict[str, Any], key: str, frames: Sequence[int]) -> Set[int]:
    """Frames the tool PROCESSED (a key exists, even with an empty result): confirmed absence is evidence."""
    table = data.get(key) or {}
    return {int(f) for f in frames if str(int(f)) in table}


def _frames_with_tracks(data: Dict[str, Any], frames: Sequence[int]) -> Set[int]:
    want = {int(f) for f in frames}
    out = set()
    for tr in (data.get("tracks") or {}).values():
        for p in tr.get("trajectory", []) or []:
            if isinstance(p, dict) and p.get("visible", True) and p.get("bbox") is not None and int(p.get("frame", -1)) in want:
                out.add(int(p["frame"]))
    return out


def _point_track_frames(data: Dict[str, Any], frames: Sequence[int], interval: int) -> Set[int]:
    """Native frames whose point-tracker row has at least one visible point in a scoped entry."""
    want = {int(f) for f in frames}
    out = set()
    for entry in (data.get("object_tracks") or {}).values():
        vis = entry.get("visibility") if isinstance(entry, dict) else None
        if not isinstance(vis, list):
            continue
        for row, v in enumerate(vis):
            f = row * max(1, interval)
            if f in want and (any(v) if isinstance(v, list) else bool(v)):
                out.add(f)
    return out


def _series_rows_in_window(ctx: CheckContext, side: str, tool: str) -> int:
    """Rows of a per-frame series cache (clip features, flow) that fall inside the scored window."""
    lo, hi = ctx.align.frame_bounds(side)
    interval = ctx.tool_interval(side, tool)
    if tool == "clip_extractor":
        feats = ctx.orig_clip() if side == "orig" else ctx.gen_clip()
        n = 0 if feats is None else int(feats.shape[0])
    elif tool == "vjepa2_extractor":
        # only windows lying INSIDE the scored interval count (axis K's own window selection)
        from evaluation.scoring.axis_k_vjepa import _window_times
        _, times = _window_times(ctx, side)
        return len(times)
    else:
        data = ctx.orig(tool) if side == "orig" else ctx.gen(tool)
        series = data.get("global_flow_time_series") or data.get("frame_flows") or data.get("scene_flow_time_series") or []
        n = len(series) if isinstance(series, (list, dict)) else 0
    rows = [r for r in range(n) if lo <= r * interval < hi]
    return len(rows)


def primary_cache(check: Check, manifests: Manifests) -> str:
    """The cache whose observations the metric actually consumes (its dependency_group_key)."""
    if check.kind == "skill":
        return "object_tracker"
    spec = manifests.metric(check.metric)
    key = (spec.dependency_group_key if spec else "") or ""
    if key in ("skills", "clip_text"):
        key = ""
    return key or (check.tools[0] if check.tools else "")


CAMERA_METRICS = ("camera_agreement", "camera_rotation_geodesic")


def _frames_for_cache(ctx: CheckContext, side: str, cache: str, frames: Sequence[int], check: Check) -> Optional[Set[int]]:
    """Frames inside the scored window carrying an observation of ``cache`` on ``side`` (None = not a frame cache)."""
    loader = ctx.orig if side == "orig" else ctx.gen
    raw = ctx.orig_raw if side == "orig" else ctx.gen_raw
    if cache == "object_detector":
        return _frames_processed(raw("object_detector"), "frame_detections", frames)
    if cache in ("object_tracker", "motion_estimator"):
        return _frames_with_tracks(loader("object_tracker"), frames)
    if cache == "point_tracker":
        return _point_track_frames(loader("point_tracker"), frames, ctx.tool_interval(side, "point_tracker"))
    if cache == "vitpose_poses":
        poses = loader("vitpose_poses").get("poses") or {}
        return {int(f) for f in frames if poses.get(str(int(f)))}
    if cache == "frame_captioner":
        return {int(f) for f in frames if (loader("frame_captioner").get("frame_captions") or {}).get(str(int(f)))}
    if cache == "spatial_relation":
        return _frames_processed(loader("spatial_relation"), "frame_relations", frames)
    if cache in ("scene_graph_builder", "scene_graph_builder_vlm"):
        return _frames_processed(loader(cache), "frame_graphs", frames)
    if cache == "contact_detector":
        return _frames_processed(loader("contact_detector"), "frame_contacts", frames)
    if cache == "depth_estimator":
        if check.metric in CAMERA_METRICS:
            return _frames_processed(raw("depth_estimator"), "camera_poses", frames)
        return _frames_processed(loader("depth_estimator"), "frame_depths", frames)
    return None


def count_evidence(ctx: CheckContext, check: Check, unit: str, manifests: Optional[Manifests] = None) -> Tuple[int, str]:
    """Usable observations of the check's PRIMARY evidence cache inside the scored window, in ``unit``.

    Only the cache the metric consumes is counted (review-3 finding 2); frames the tool processed
    with an empty result count as observations (finding 3); camera metrics count pose transitions
    (finding 6).
    """
    sides = ("gen",) if check.sides in ("candidate", "seam") else ("orig", "gen")
    cache = primary_cache(check, manifests) if manifests is not None else (check.tools[0] if check.tools else "")
    if unit == "clip":
        return 1, "clip"
    if unit == "events":
        data = ctx.orig("contact_detector") if "orig" in sides else ctx.gen("contact_detector")
        lo, hi = ctx.align.frame_bounds("orig" if "orig" in sides else "gen")
        n = 0
        for ev in data.get("contact_events") or []:
            if not isinstance(ev, dict):
                continue
            s = ev.get("start_frame", ev.get("frame"))
            e = ev.get("end_frame", s)
            if s is None:
                continue
            if int(e if e is not None else s) >= lo and int(s) < hi:
                n += 1
        return n, "counted_events"
    if unit == "windows":
        counts = [_series_rows_in_window(ctx, s, "vjepa2_extractor") for s in sides]
        return (min(counts) if counts else 0), "counted_windows"
    if unit == "objects":
        labels: List[Set[str]] = []
        for s in sides:
            loader = ctx.orig if s == "orig" else ctx.gen
            found: Set[str] = set()
            data = loader(cache) if cache else {}
            for key in ("object_materials", "fused_obbs", "objects", "unique_objects"):
                v = data.get(key)
                if isinstance(v, dict):
                    found |= {norm_label(k) for k in v}
                elif isinstance(v, list):
                    found |= {norm_label(x) for x in v if isinstance(x, str)}
            if not found and isinstance(data.get("tracks"), dict):
                found |= {str(k) for k in data["tracks"]}           # tracker-backed: one object per track
            labels.append(found)
        common = set.intersection(*labels) if labels else set()
        return len(common), "counted_objects"
    # frames unit
    if cache == "clip_extractor":
        return min(_series_rows_in_window(ctx, s, "clip_extractor") for s in sides), "counted_feature_rows"
    if cache in ("optical_flow_estimator", "scene_flow_estimator"):
        return min(_series_rows_in_window(ctx, s, cache) for s in sides), "counted_series_rows"
    per_side: List[Set[int]] = []
    for s in sides:
        frames = [p[0 if s == "orig" else 1] for p in ctx.scored_pairs]
        found = _frames_for_cache(ctx, s, cache, frames, check)
        if found is None:
            return 0, f"no_evidence_count:{cache or 'unknown'}"
        per_side.append(found)
    if not per_side:
        return 0, "no_evidence_count"
    if len(per_side) == 2 and ctx.scored_pairs:
        n = sum(1 for o, g in ctx.scored_pairs if o in per_side[0] and g in per_side[1])
    else:
        n = len(per_side[0])
    if check.metric in CAMERA_METRICS:
        return max(0, n - 1), "counted_pose_transitions"
    return n, "counted_frames"


def usable_samples(detail: Dict[str, Any], fallback: int, unit: str = "frames") -> Tuple[int, str]:
    """A unit-consistent count the metric reports, else the caller's counted evidence."""
    for key in SAMPLE_KEYS.get(unit, ()):
        v = detail.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0:
            return int(v), key
    if unit == "frames":
        cov = detail.get("evidence_coverage")
        if isinstance(cov, (int, float)) and not isinstance(cov, bool) and detail.get("num_pairs"):
            return int(round(float(cov) * float(detail["num_pairs"]))), "evidence_coverage"
    return int(fallback), "counted"


def cache_sides(tool: str, manifests: Manifests) -> Tuple[str, ...]:
    """Which storage side(s) a cache lives on (paired caches are stored under the generated video)."""
    storage = manifests.vocabulary.get("cache_storage") or {}
    sides = storage.get(tool)
    return tuple(sides) if sides else ("orig", "gen")


def _sides_present(ctx: CheckContext, check: Check, manifests: Manifests) -> Dict[str, bool]:
    """Per side: are the caches this check needs present (on the sides where they are stored)?"""
    present: Dict[str, bool] = {}
    tools = [t for t in (check.tools or []) if t != "vbench"] or []
    wanted = ("gen",) if check.sides == "candidate" else ("orig", "gen")
    for side in wanted:
        loader = ctx.orig_raw if side == "orig" else ctx.gen_raw
        ok = True
        for t in tools:
            if side not in cache_sides(t, manifests):
                continue
            data = loader(t)
            if not data or data.get("error"):
                ok = False
            # feature caches need their matrix too, not only the JSON summary
            if t == "vjepa2_extractor" and (ctx.orig_vjepa2() if side == "orig" else ctx.gen_vjepa2()) is None:
                ok = False
            if t == "clip_extractor" and (ctx.orig_clip() if side == "orig" else ctx.gen_clip()) is None:
                ok = False
        present[side] = ok
    if check.sides == "seam":
        present = {"gen": present.get("gen", True)}
    return present


def integrity_gate(ctx: CheckContext, check: Check) -> Optional[str]:
    """Per-check integrity gate from the weights profile's strict_pair_checks (finding 10)."""
    strict = ctx.params.get("strict_pair_checks") or {}
    if not strict:
        return None

    def _reason(setting: Any, match: Optional[bool], name: str) -> Optional[str]:
        if not setting:
            return None
        if match is False:
            return f"{name}_mismatch"
        if match is None and str(setting).lower() == "require":
            return f"{name}_unknown"
        return None

    if check.axis in GEOMETRY_AXES and check.sides != "candidate":
        r = _reason(strict.get("geometry"), ctx.geometry_match(), "geometry")
        if r:
            return r
    if check.axis in INTERVAL_AXES and check.sides != "candidate":
        r = _reason(strict.get("frame_interval"), ctx.frame_interval_match(), "frame_interval")
        if r:
            return r
    if check.construct == RF and strict.get("alignment") and not ctx.align.exact:
        return "alignment_inexact"
    return None


def _skill_facts(ctx: CheckContext, side: str, check: Check) -> Dict[str, Dict[str, Any]]:
    """Sweeper fact bundle for one side: context-windowed, instance-scoped, normalised."""
    loader = ctx.orig_raw if side == "orig" else ctx.gen_raw
    facts = {tool: loader(tool) for tool in SWEEP_TOOLS}
    lo, hi = ctx.frame_bounds_context(side)
    if ctx.context_pairs:
        facts = filter_facts_window(facts, lo, hi)      # every side, every mode (finding 14)
    if ctx.instance_allow:
        ids = ctx._ids_for(side)
        facts = filter_facts_instances(facts, ids, ctx.labels_allow, ctx.pair_allow)
    return skill_sweeper.normalize_facts(facts)


def _skill_params(check: Check) -> Dict[str, Any]:
    """Instance ids -> bare labels (skills key facts by label)."""
    params = dict(check.params)
    for k, v in list(params.items()):
        if isinstance(v, str) and k in ("object", "occluder", "screen", "subject", "container", "support",
                                        "query_subject", "query_object"):
            params[k] = norm_label(v)
    if not params and check.objects:
        params["object"] = norm_label(check.objects[0][0])
    return params


def _run_skill(facts: Dict[str, Any], check: Check) -> Optional[skill_sweeper.CheckResult]:
    skill = _skills().get(check.skill)
    if skill is None:
        return None
    params = _skill_params(check)
    try:
        res = skill.evaluate(SkillInput(question=f"[agentic] {check.id}", template_id="agentic",
                                        facts=facts, parameters=dict(params)))
        return skill_sweeper.CheckResult(check_id=check.id, skill=check.skill, parameters=params,
                                         execution_status=res.execution_status, physics_verdict=res.physics_verdict,
                                         answer=res.answer, confidence=float(res.confidence or 0.0),
                                         explanation=res.explanation)
    except Exception as e:  # noqa: BLE001 — a skill error is an indeterminate result
        return skill_sweeper.CheckResult(check_id=check.id, skill=check.skill, parameters=params,
                                         execution_status="error", physics_verdict="indeterminate",
                                         explanation=f"{type(e).__name__}: {e}")


def skill_value_candidate(gen_result: Optional[skill_sweeper.CheckResult]) -> Tuple[Optional[float], Optional[str]]:
    """PP: the candidate's own verdict: 1 consistent / 0 violated / None indeterminate."""
    if gen_result is None or not gen_result.determinate():
        return None, None if gen_result is None else gen_result.physics_verdict
    return (1.0 if gen_result.physics_verdict == "consistent" else 0.0), gen_result.physics_verdict


def skill_value_agreement(orig_result: Optional[skill_sweeper.CheckResult],
                          gen_result: Optional[skill_sweeper.CheckResult]) -> Tuple[Optional[float], Optional[bool]]:
    """RF: original/candidate agreement 1 / 0; None when either side is indeterminate."""
    if orig_result is None or gen_result is None or not orig_result.determinate() or not gen_result.determinate():
        return None, None
    same = (orig_result.physics_verdict == gen_result.physics_verdict
            and orig_result.answer == gen_result.answer)
    return (1.0 if same else 0.0), same


def _label_present(facts: Dict[str, Any], label: str) -> bool:
    tracks = (facts.get("object_tracker", {}) or {}).get("tracks", {}) or {}
    if any(norm_label(t.get("label", "") or k) == label for k, t in tracks.items()):
        return True
    for dets in ((facts.get("object_detector", {}) or {}).get("frame_detections", {}) or {}).values():
        if any(norm_label(d.get("label", "")) == label for d in dets or []):
            return True
    return False


def _skill_samples(ctx: CheckContext, check: Check) -> Tuple[int, str]:
    """Frames (in the context window) where the named object is visible on every required side."""
    sides = ("gen",) if check.sides == "candidate" else ("orig", "gen")
    per_side = []
    for s in sides:
        loader = ctx.orig if s == "orig" else ctx.gen
        frames = [p[0 if s == "orig" else 1] for p in (ctx.context_pairs or ctx.scored_pairs)]
        per_side.append(_frames_with_tracks(loader("object_tracker"), frames)
                        | _frames_with_detections(loader("object_detector"), frames))
    if len(per_side) == 2:
        pairs = ctx.context_pairs or ctx.scored_pairs
        return sum(1 for o, g in pairs if o in per_side[0] and g in per_side[1]), "counted_frames"
    return (len(per_side[0]) if per_side else 0), "counted_frames"


# --------------------------------------------------------------------------
# metric checks
# --------------------------------------------------------------------------


def execute_metric(ctx: CheckContext, check: Check, manifests: Manifests) -> CheckResult:
    res = CheckResult(check_id=check.id, check_hash=check.hash, samples=0, samples_source="",
                      match_outcome=ctx.match_outcome, sides_present=_sides_present(ctx, check, manifests))
    missing = [s for s, ok in res.sides_present.items() if ok is False]
    if missing:
        return CheckResult.unavailable(check, f"missing_cache:{','.join(missing)}")
    gate = integrity_gate(ctx, check)
    if gate:
        return CheckResult.unavailable(check, f"integrity:{gate}")
    try:
        if check.axis in GHI_AXES:
            orig_facts = _skill_facts(ctx, "orig", check)
            gen_facts = _skill_facts(ctx, "gen", check)
            ghi = compute_ghi(orig_facts, gen_facts, sweep_params=ctx.params)
            if check.axis == "G":
                metrics = ghi["G"]
            elif check.axis == "I":
                metrics = ghi["I"]
            else:
                head = "internal" if check.axis == "H_internal" else "paired"
                metrics = {k: v for k, v in ghi["H"].items() if v.get("_headline") == head}
        else:
            module = AXIS_MODULES.get(check.axis)
            if module is None:
                return CheckResult.unavailable(check, f"tool_failure:unknown axis {check.axis}")
            if check.axis == "F" and ctx.text:
                ctx.prompts = [{"positive_prompt": ctx.text}]
            metrics = module.compute(ctx)
    except Exception as e:  # noqa: BLE001 — a tool failure is a status, not a crash
        logger.warning("%s: %s failed: %s", ctx.stem, check.name, e)
        return CheckResult.unavailable(check, f"tool_failure:{type(e).__name__}")
    value, detail = _metric_entry(metrics, check.metric)
    res.value, res.detail = value, detail
    res.scope_level = ctx.scope_level
    unit = sample_unit_of(check, manifests)
    counted, counted_src = count_evidence(ctx, check, unit, manifests)
    res.samples, src = usable_samples(detail, counted, unit)
    res.samples_source = counted_src if src == "counted" else src
    detail["sample_unit"] = unit
    detail["alignment_policy"] = check.alignment_policy
    status = str(detail.get("status", "")).lower()
    if value is None:
        reason = str(detail.get("reason") or status or "no_value")
        if status == "missing" or "missing" in reason or "not computed" in reason:
            # the caches ARE present (checked above): a metric reporting "missing" then means it
            # found no usable observation inside the scored window — starved, not unavailable
            if res.sides_present and all(res.sides_present.values()) and "not computed" not in reason:
                # keep the metric's wording out of the reason: status rules key on "missing".
                # One exception (review 10): a semantic metric that refuses to score because the
                # generated side's perception never sought the classes being compared says so in the
                # reason — "no usable evidence" would read as a starved window and hide a cache defect
                # that a reader must act on (regenerate the caches with the original's vocabulary).
                named = next((k for k in ("label_vocabulary_mismatch", "detector meltdown", "flood")
                              if k in reason), "")
                res.status = "unresolved"
                res.reason = reason if named else "no_usable_evidence_in_window"
                detail["metric_reason"] = reason
                return res
            return CheckResult.unavailable(check, f"missing_cache:{reason}")
        if status == "not_applicable":
            res.status, res.reason = "unresolved", "metric_not_applicable_on_candidate"
            return res
        res.status, res.reason = "unresolved", reason
        return res
    for key in TIMING_KEYS:
        if detail.get(key) is not None:
            try:
                res.timing_error_s = float(detail[key]); break
            except (TypeError, ValueError):
                continue
    if detail.get("order_reversed") is not None:
        res.order_reversed = bool(detail["order_reversed"])
    if detail.get("tempo_gap") is not None:
        res.tempo_gap = float(detail["tempo_gap"])
    if check.alignment_policy in ("event", "dtw") and res.timing_error_s is None and res.tempo_gap is None:
        detail["policy_note"] = f"metric exposes no timing field; alignment_policy={check.alignment_policy} recorded only"
    return res


# --------------------------------------------------------------------------
# skill checks
# --------------------------------------------------------------------------


def _caches_present(ctx: CheckContext, side: str, check: Check) -> bool:
    loader = ctx.orig_raw if side == "orig" else ctx.gen_raw
    tools = [t for t in (check.tools or []) if t in SWEEP_TOOLS] or ["object_tracker"]
    return all(bool(loader(t)) and not loader(t).get("error") for t in tools)


def execute_skill(ctx: CheckContext, check: Check, manifests: Manifests) -> CheckResult:
    samples, src = _skill_samples(ctx, check)
    res = CheckResult(check_id=check.id, check_hash=check.hash, samples=samples, samples_source=src,
                      match_outcome=ctx.match_outcome, scope_level=ctx.scope_level)
    if check.skill not in _skills():
        return CheckResult.unavailable(check, f"tool_failure:skill {check.skill} not registered")
    try:
        if check.skill == "material_consistency":
            r = skill_sweeper.run_material_consistency(_skill_facts(ctx, "orig", check), _skill_facts(ctx, "gen", check))
            res.sides_present = {"orig": _caches_present(ctx, "orig", check), "gen": _caches_present(ctx, "gen", check)}
            if r is None or not r.determinate():
                res.reason = "skill_indeterminate"
                return res
            res.value = 1.0 if r.physics_verdict == "consistent" else 0.0
            res.detail = {"agreement": r.physics_verdict == "consistent", "answer": r.answer}
            return res
        gen_facts = _skill_facts(ctx, "gen", check)
        gen_res = _run_skill(gen_facts, check)
        label = norm_label(_skill_params(check).get("object", ""))
        res.sides_present["gen"] = _caches_present(ctx, "gen", check)
        gen_present = _label_present(gen_facts, label) if label else True
        if check.skill_mode == SKILL_MODE_CANDIDATE:
            value, verdict = skill_value_candidate(gen_res)
            res.value = value
            res.detail = {"verdict": verdict, "instance_present": gen_present, "sample_unit": "frames",
                          "explanation": getattr(gen_res, "explanation", "")}
            return res
        orig_facts = _skill_facts(ctx, "orig", check)
        orig_res = _run_skill(orig_facts, check)
        res.sides_present["orig"] = _caches_present(ctx, "orig", check)
        value, same = skill_value_agreement(orig_res, gen_res)
        res.value = value
        res.detail = {"agreement": same, "instance_present": gen_present, "sample_unit": "frames",
                      "instance_present_orig": _label_present(orig_facts, label) if label else True,
                      "verdict_orig": getattr(orig_res, "physics_verdict", None),
                      "verdict_gen": getattr(gen_res, "physics_verdict", None)}
        if value is None:
            res.reason = "skill_indeterminate"
        return res
    except Exception as e:  # noqa: BLE001
        logger.warning("%s: skill %s failed: %s", ctx.stem, check.skill, e)
        return CheckResult.unavailable(check, f"tool_failure:{type(e).__name__}")


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------


def execute_check(ctx: CheckContext, check: Check, record: Optional[CalibrationRecord],
                  manifests: Manifests, raw_ok: bool = False) -> CheckResult:
    """Execute + anchor. Status is assigned afterwards by ``status_rules.apply_status``.

    ``raw_ok`` (diagnostics only) lets an uncalibrated raw value be a score;
    such results are flagged ``raw`` and never enter benchmark tables.
    """
    res = execute_skill(ctx, check, manifests) if check.kind == "skill" else execute_metric(ctx, check, manifests)
    if res.status == ST_UNAVAILABLE and res.reason:
        return res
    min_span = float(manifests.calibration.get("min_span", 0.02))
    if record is not None:
        res.floor, res.ceiling = record.floor_value, record.ceiling
        res.provisional = record.status == CAL_CEILING_VALIDATED
        res.anchored = anchor_value(res.value, record, min_span)
        if res.provisional and res.value is not None:
            res.value = max(0.0, min(1.0, float(res.value)))
    elif raw_ok and res.value is not None:
        res.raw = True
        res.value = max(0.0, min(1.0, float(res.value)))
    return res
