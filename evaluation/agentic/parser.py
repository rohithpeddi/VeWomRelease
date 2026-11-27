"""
Parsing + validation of Planner and Verifier outputs (§3.1, §3.2).

The Planner's JSON is repaired with the existing ``program_parser``
helpers, then validated against the vocabulary, the construct rules, the
weight contract, the windows and the object inventory. Invalid checks are
dropped with a warning (never silently renamed); inconsistent, negative
or non-finite weights make the agenda invalid (``valid=False``) rather
than being defaulted.

Capability fields — temporal support, sides, calibration, presence
semantics, alignment policy and required caches — are AUTHORITATIVE from
the manifest (review finding 8). The Planner may only refine: narrow a
scope, raise ``min_samples``, extend the evidence context, add tools.
"""

from __future__ import annotations

import difflib
import json
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from evaluation.agentic.manifests import Manifests
from evaluation.agentic.schema import (
    ALIGNMENT_POLICIES, CA, CHANGES, CONSTRUCTS, FEEDBACK_TYPES, PP, RF, SCOPES,
    SIDES, SKILL_MODE_AGREEMENT, SKILL_MODE_CANDIDATE, SKILL_MODE_FOR_CONSTRUCT,
    TEMPORAL_SUPPORTS, VQ, Check, CheckFinding, EvaluationAgenda, FeedbackItem,
    Observation, Phenomenon, Window, norm_construct,
)
from evaluation.orchestrator.program_parser import _extract_json
from evaluation.scoring.common import norm_label

logger = logging.getLogger(__name__)

WEIGHT_TOL = 0.01
# a Planner may narrow a scope, never widen it
SCOPE_NARROWING = {
    "set": ("set", "label", "label_pair", "instance", "instance_pair"),
    "label": ("label", "instance"),
    "label_pair": ("label_pair", "instance_pair"),
    "instance": ("instance",),
    "instance_pair": ("instance_pair",),
    "global": ("global",),
}


class ParseError(ValueError):
    pass


def extract_json(raw: Any) -> Dict[str, Any]:
    """LLM text (thinking tags, fences, trailing commas) -> dict."""
    if isinstance(raw, dict):
        return raw
    text = _extract_json(str(raw))
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise ParseError(f"no JSON object in response: {e}") from e
    if not isinstance(obj, dict):
        raise ParseError("top-level JSON is not an object")
    return obj


def _num(x: Any, lo: Optional[float] = None, hi: Optional[float] = None) -> Optional[float]:
    """Finite float within [lo, hi], else None (bools are not numbers)."""
    if isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    if lo is not None and v < lo:
        return None
    if hi is not None and v > hi:
        return None
    return v


def _int(x: Any, lo: int = 1) -> Optional[int]:
    v = _num(x, lo)
    return None if v is None or v != int(v) else int(v)


# --------------------------------------------------------------------------
# Inventory (labels + instance ids of the original)
# --------------------------------------------------------------------------


@dataclass
class Inventory:
    labels: Set[str] = field(default_factory=set)
    instances: Dict[str, str] = field(default_factory=dict)   # instance id -> bare label
    spans: Dict[str, Tuple[int, int]] = field(default_factory=dict)

    @classmethod
    def from_caches(cls, detector: Optional[Dict[str, Any]] = None,
                    tracker: Optional[Dict[str, Any]] = None,
                    discovery: Optional[Dict[str, Any]] = None) -> "Inventory":
        inv = cls()
        for dets in ((detector or {}).get("frame_detections", {}) or {}).values():
            for d in dets or []:
                lbl = norm_label(d.get("label", ""))
                if lbl:
                    inv.labels.add(lbl)
        for key, tr in ((tracker or {}).get("tracks", {}) or {}).items():
            lbl = norm_label(tr.get("label", "") or key)
            if not lbl:
                continue
            inv.labels.add(lbl)
            inv.instances[str(key)] = lbl
            frames = [p.get("frame") for p in tr.get("trajectory", []) if isinstance(p, dict)]
            frames = [int(f) for f in frames if f is not None]
            if frames:
                inv.spans[str(key)] = (min(frames), max(frames))
        for obj in (discovery or {}).get("objects", []) or []:
            if isinstance(obj, str):
                inv.labels.add(norm_label(obj))
            elif isinstance(obj, dict) and obj.get("name"):
                inv.labels.add(norm_label(obj["name"]))
        return inv

    @classmethod
    def from_lists(cls, labels: Iterable[str], instances: Optional[Dict[str, str]] = None) -> "Inventory":
        inv = cls(labels={norm_label(x) for x in labels})
        for k, v in (instances or {}).items():
            inv.instances[k] = norm_label(v)
            inv.labels.add(norm_label(v))
        return inv

    def resolve(self, name: str) -> Tuple[Optional[str], Optional[str]]:
        """(resolved name, note). Instances first, then labels, then fuzzy labels."""
        if name in self.instances:
            return name, None
        lbl = norm_label(name)
        if lbl in self.labels:
            return lbl, None
        if lbl in self.instances:
            return lbl, None
        cands = difflib.get_close_matches(lbl, sorted(self.labels), n=1, cutoff=0.8)
        if cands:
            return cands[0], f"resolved '{name}' -> '{cands[0]}'"
        return None, f"unknown object '{name}'"

    def render(self) -> str:
        lines = [f"labels: {', '.join(sorted(self.labels))}"]
        for k in sorted(self.instances):
            span = self.spans.get(k)
            lines.append(f"instance {k} ({self.instances[k]})" + (f" frames {span[0]}-{span[1]}" if span else ""))
        return "\n".join(lines)


@dataclass
class Limits:
    max_phenomena: int = 4
    max_checks: int = 8
    max_windows: int = 4


# --------------------------------------------------------------------------
# Agenda
# --------------------------------------------------------------------------


def _parse_window(raw: Any) -> Tuple[Optional[Window], Optional[str]]:
    """(window, error). Non-finite numbers are an error, not a default."""
    if raw is None:
        return Window(), None
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("full", "whole", "whole_clip"):
            return Window(start_s=None, full=True), None
        if s == "seam":
            return Window(seam=True), None
        return None, f"unknown window {raw!r}"
    if isinstance(raw, dict):
        if raw.get("full"):
            return Window(start_s=None, end_s=None, full=True), None
        if raw.get("seam"):
            return Window(seam=True), None
        start = _num(raw.get("start_s", 0.0), -3600.0, 3600.0)
        if start is None:
            return None, f"non-finite window start {raw.get('start_s')!r}"
        end_raw = raw.get("end_s")
        end = None
        if end_raw is not None:
            end = _num(end_raw, -3600.0, 3600.0)
            if end is None:
                return None, f"non-finite window end {end_raw!r}"
        return Window(start_s=start, end_s=end, ref=str(raw.get("ref", "pnr"))), None
    return None, f"unknown window {raw!r}"


def _parse_objects(raw: Any) -> List[List[str]]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [[raw]]
    out: List[List[str]] = []
    for item in raw:
        if isinstance(item, (list, tuple)):
            out.append([str(x) for x in item])
        elif isinstance(item, dict):
            out.append([str(item.get("instance") or item.get("label") or "")])
        else:
            out.append([str(item)])
    return [o for o in out if all(o)]


def parse_agenda(
    raw: Any,
    segment: str,
    manifests: Manifests,
    inventory: Inventory,
    limits: Optional[Limits] = None,
    comparison_mode: str = "future_only",
    frame_step_s: float = 0.0,
    based_on: Optional[EvaluationAgenda] = None,
    diagnostic: bool = False,
) -> EvaluationAgenda:
    """Planner JSON -> validated ``EvaluationAgenda`` (drops invalid checks, warns; rejects bad weights)."""
    limits = limits or Limits()
    warnings: List[str] = []
    try:
        data = extract_json(raw)
    except ParseError as e:
        return EvaluationAgenda(segment=segment, warnings=[str(e)], valid=False,
                                comparison_mode=comparison_mode)

    agenda = EvaluationAgenda(
        segment=segment,
        revision=_int(data.get("revision", 0), 0) or 0,
        based_on=(based_on.agenda_sha256 or based_on.compute_sha()) if based_on else None,
        comparison_mode=comparison_mode,
        focus=data.get("focus") or {},
        planner_confidence=_num(data.get("planner_confidence"), 0.0, 1.0) or 0.0,
    )

    def reject(msg: str) -> None:
        warnings.append(msg + "; agenda rejected")
        agenda.valid = False

    # -- phenomena ----------------------------------------------------------
    phenomena: List[Phenomenon] = []
    seen_pids: Set[str] = set()
    for i, p in enumerate(data.get("phenomena") or []):
        if not isinstance(p, dict):
            continue
        pid = str(p.get("id") or f"p{i + 1}")
        if pid in seen_pids:
            warnings.append(f"phenomenon {pid}: duplicate id; dropped")
            continue
        construct = norm_construct(p.get("construct"))
        if construct is None:
            warnings.append(f"phenomenon {pid}: unknown construct {p.get('construct')!r}; dropped")
            continue
        if construct == CA:
            warnings.append(f"phenomenon {pid}: conditioning is fixed, not plannable; dropped")
            continue
        weight = _num(p.get("weight"), 0.0, 1.0)
        if weight is None or weight <= 0:
            reject(f"phenomenon {pid}: missing, non-finite or out-of-range weight {p.get('weight')!r}")
            weight = 0.0
        onset = _num(p.get("onset_s", 0.0), -3600.0, 3600.0)
        duration = _num(p.get("duration_s"), 0.0, 3600.0) if p.get("duration_s") is not None else None
        if onset is None or (p.get("duration_s") is not None and duration is None):
            warnings.append(f"phenomenon {pid}: non-finite onset/duration; dropped")
            continue
        ptype = str(p.get("type", "")).strip()
        if ptype and manifests.phenomenon_defaults(ptype) is None:
            warnings.append(f"phenomenon {pid}: type '{ptype}' not in the phenomena table (kept)")
        subjects = []
        for s in p.get("subjects") or []:
            name = s if isinstance(s, str) else (s.get("instance") or s.get("label") or "")
            resolved, note = inventory.resolve(str(name))
            if note:
                warnings.append(f"phenomenon {pid}: {note}")
            if resolved:
                subjects.append(resolved)
        phenomena.append(Phenomenon(id=pid, type=ptype, construct=construct, subjects=subjects,
                                    onset_s=onset, duration_s=duration, weight=weight,
                                    essential=bool(p.get("essential", False))))
        seen_pids.add(pid)
    if len(phenomena) > limits.max_phenomena:
        warnings.append(f"{len(phenomena)} phenomena > max_phenomena={limits.max_phenomena}; extras dropped")
        phenomena = phenomena[: limits.max_phenomena]
    agenda.phenomena = phenomena
    by_id = {p.id: p for p in phenomena}

    # -- checks -------------------------------------------------------------
    checks: List[Check] = []
    seen_ids: Set[str] = set()
    legacy_w: Dict[str, float] = {}                      # check id -> weight_in_phenomenon (§3.1)
    for i, c in enumerate(data.get("checks") or []):
        if not isinstance(c, dict):
            continue
        cid = str(c.get("id") or f"c{i + 1}")
        if cid in seen_ids:
            cid = f"{cid}_{i}"
        pid = str(c.get("phenomenon", ""))
        phen = by_id.get(pid)
        if phen is None:
            warnings.append(f"check {cid}: unknown phenomenon '{pid}'; dropped")
            continue
        kind = str(c.get("kind") or ("skill" if c.get("skill") else "metric"))
        construct = norm_construct(c.get("construct")) or phen.construct
        if construct != phen.construct:
            warnings.append(f"check {cid}: construct {construct} != phenomenon construct {phen.construct}; dropped")
            continue

        check = Check(id=cid, phenomenon=pid, construct=construct, kind=kind,
                      rationale=str(c.get("rationale", "")), params=dict(c.get("params") or {}))
        overridden: List[str] = []
        if kind == "metric":
            spec = manifests.metric(str(c.get("metric", "")))
            if spec is None:
                warnings.append(f"check {cid}: unknown metric {c.get('metric')!r}; dropped")
                continue
            if not spec.plannable:
                warnings.append(f"check {cid}: metric {spec.name} is not plannable ({spec.note}); dropped")
                continue
            if spec.construct != construct:
                warnings.append(f"check {cid}: metric {spec.name} belongs to {spec.construct}, not {construct}; dropped")
                continue
            # -- authoritative capability fields (finding 8) --
            check.metric, check.axis = spec.name, spec.axis
            check.sides, check.calibration = spec.sides, spec.calibration
            check.temporal_support, check.alignment_policy = spec.temporal_support, spec.alignment_policy
            check.presence_check = bool(spec.presence_check)
            check.requires_actor = bool(spec.requires_actor)
            check.level = spec.level                                   # §5.6: the Planner cannot change it
            for fld in ("temporal_support", "sides", "calibration", "alignment_policy", "presence_check",
                        "level", "requires_actor"):
                if fld in c and c[fld] != getattr(spec, fld):
                    overridden.append(fld)
            # -- refinements the Planner may make --
            requested_scope = str(c.get("scope") or spec.scope)
            if requested_scope not in SCOPE_NARROWING.get(spec.scope, (spec.scope,)):
                warnings.append(f"check {cid}: scope {requested_scope!r} widens the manifest scope {spec.scope!r}; dropped")
                continue
            check.scope = requested_scope
            ms = _int(c.get("min_samples"), 1) if c.get("min_samples") is not None else None
            check.min_samples = max(spec.min_samples, ms) if ms is not None else spec.min_samples
            if ms is not None and ms < spec.min_samples:
                overridden.append("min_samples")
            cb = _num(c.get("context_before_s"), 0.0, 60.0) if c.get("context_before_s") is not None else None
            ca_ = _num(c.get("context_after_s"), 0.0, 60.0) if c.get("context_after_s") is not None else None
            check.context_before_s = max(spec.context_before_s, cb) if cb is not None else spec.context_before_s
            check.context_after_s = max(spec.context_after_s, ca_) if ca_ is not None else spec.context_after_s
            dep_key = spec.dependency_group_key or spec.name
            base_tools = list(spec.needs)
        elif kind == "skill":
            sspec = manifests.skill(str(c.get("skill", "")))
            if sspec is None:
                warnings.append(f"check {cid}: unknown skill {c.get('skill')!r}; dropped")
                continue
            if not sspec.v1:
                warnings.append(f"check {cid}: skill {sspec.name} unavailable ({sspec.status}: {sspec.reason}); dropped")
                continue
            mode = str(c.get("skill_mode") or SKILL_MODE_FOR_CONSTRUCT.get(construct, ""))
            if construct not in SKILL_MODE_FOR_CONSTRUCT or mode != SKILL_MODE_FOR_CONSTRUCT[construct]:
                warnings.append(f"check {cid}: skill_mode {mode!r} does not match construct {construct}; dropped")
                continue
            if mode not in sspec.modes:
                warnings.append(f"check {cid}: skill {sspec.name} does not support mode {mode}; dropped")
                continue
            check.skill, check.skill_mode = sspec.name, mode
            check.axis = "I" if mode == SKILL_MODE_AGREEMENT else "G"
            check.sides = "both" if mode == SKILL_MODE_AGREEMENT else "candidate"
            check.scope = str(c.get("scope") or "instance")
            check.temporal_support = "window_with_context"
            check.context_before_s = max(0.5, _num(c.get("context_before_s"), 0.0, 60.0) or 0.0)
            check.context_after_s = max(0.5, _num(c.get("context_after_s"), 0.0, 60.0) or 0.0)
            ms = _int(c.get("min_samples"), 1) if c.get("min_samples") is not None else None
            check.min_samples = max(4, ms) if ms is not None else 4
            check.alignment_policy = "warp"                    # skills read context-windowed facts: warped like dynamics
            check.level = "dynamics"
            dep_key = sspec.reads[0] if sspec.reads else sspec.name
            base_tools = [manifests.resolve_cache(r) or r for r in sspec.reads if not r.endswith("_gt")]
        else:
            warnings.append(f"check {cid}: unknown kind {kind!r}; dropped")
            continue
        if overridden:
            warnings.append(f"check {cid}: Planner tried to override capability fields {overridden}; manifest values kept")
        if check.scope not in SCOPES:
            warnings.append(f"check {cid}: unknown scope {check.scope!r}; dropped")
            continue

        # objects -> instances / labels from the inventory
        objects: List[List[str]] = []
        bad = False
        for group in _parse_objects(c.get("objects")):
            resolved_group = []
            for name in group:
                resolved, note = inventory.resolve(name)
                if note:
                    warnings.append(f"check {cid}: {note}")
                if resolved is None:
                    bad = True
                    break
                resolved_group.append(resolved)
            if bad:
                break
            objects.append(resolved_group)
        if bad:
            warnings.append(f"check {cid}: unresolvable object; dropped")
            continue
        check.objects = objects
        for pkey, pval in list(check.params.items()):
            if isinstance(pval, str) and pkey in ("object", "occluder", "screen", "subject", "container", "support",
                                                  "query_subject", "query_object"):
                resolved, note = inventory.resolve(pval)
                if resolved is not None:
                    check.params[pkey] = resolved
                elif note:
                    warnings.append(f"check {cid}: param {pkey}: {note}")
        if check.scope in ("instance", "instance_pair") and check.construct == RF:
            if not objects:
                warnings.append(f"check {cid}: instance scope without objects; dropped")
                continue
            # an instance scope needs instances: a bare label is accepted only when the
            # inventory has exactly one instance carrying it (otherwise correspondence is undefined)
            unresolved_label = None
            for group in objects:
                for j, name in enumerate(group):
                    if name in inventory.instances:
                        continue
                    same = [k for k, v in inventory.instances.items() if v == norm_label(name)]
                    if len(same) == 1:
                        warnings.append(f"check {cid}: label '{name}' resolved to its only instance '{same[0]}'")
                        group[j] = same[0]
                    else:
                        unresolved_label = name
            if unresolved_label is not None:
                warnings.append(f"check {cid}: instance scope but '{unresolved_label}' is a label with "
                                f"{len([k for k, v in inventory.instances.items() if v == norm_label(unresolved_label)])} "
                                f"instances; dropped")
                continue
            check.objects = objects

        # tools: manifest dependencies are required; Planner tools may only ADD (finding 8)
        tools: List[str] = [t for t in base_tools if t]
        for t in c.get("tools") or []:
            cache = manifests.resolve_cache(str(t))
            if cache is None:
                warnings.append(f"check {cid}: unknown tool/cache {t!r}; removed")
            elif cache not in tools:
                tools.append(cache)
        check.tools = tools

        # window
        window, werr = _parse_window(c.get("window"))
        if window is None:
            warnings.append(f"check {cid}: {werr}; dropped")
            continue
        if check.temporal_support == "whole_clip" and not window.full:
            warnings.append(f"check {cid}: whole-clip metric {check.name} needs window=full; dropped")
            continue
        if not window.full and not window.seam:
            if comparison_mode == "future_only" and window.start_s is not None and window.start_s < 0:
                window.start_s, window.clipped = 0.0, True
                warnings.append(f"check {cid}: pre-PNR window clipped to 0 (future_only)")
            if window.end_s is not None and window.start_s is not None and window.end_s <= window.start_s:
                warnings.append(f"check {cid}: empty window; dropped")
                continue
            if frame_step_s > 0 and window.end_s is not None and window.start_s is not None:
                n = int((window.end_s - window.start_s) / frame_step_s) + 1
                if n < check.min_samples:
                    warnings.append(f"check {cid}: window can hold {n} samples < min_samples={check.min_samples}; dropped")
                    continue
        check.window = window

        # weights + grouping (finite, in range, rejected not defaulted — finding 7)
        default_group = f"{dep_key}:" + ("__".join("_".join(g) for g in objects) if objects else "global")
        check.dependency_group = str(c.get("dependency_group") or default_group)
        gw = _num(c.get("group_weight"), 0.0, 1.0) if c.get("group_weight") is not None else None
        mw = _num(c.get("member_weight"), 0.0, 1.0) if c.get("member_weight") is not None else None
        legacy = _num(c.get("weight_in_phenomenon"), 0.0, 1.0)
        if gw is None and mw is None and legacy is not None:
            # one weight per check: group_weight / member_weight are DERIVED after all checks of the
            # phenomenon are known (group = sum of its members' weights, member = share of the group);
            # a faithful conversion, never a default
            legacy_w[cid] = legacy
            gw, mw = legacy, 1.0
        if gw is None or mw is None:
            reject(f"check {cid}: missing, non-finite or out-of-range group_weight/member_weight "
                   f"({c.get('group_weight')!r}, {c.get('member_weight')!r})")
            gw, mw = gw or 0.0, mw or 0.0
        check.group_weight, check.member_weight = gw, mw
        change = str(c.get("change", "")).strip()
        if change and change not in CHANGES:
            warnings.append(f"check {cid}: unknown change {change!r}")
            change = ""
        check.change, check.change_reason = change, str(c.get("change_reason", ""))

        checks.append(check)
        seen_ids.add(cid)

    if len(checks) > limits.max_checks:
        warnings.append(f"{len(checks)} checks > max_checks={limits.max_checks}; extras dropped")
        checks = checks[: limits.max_checks]
    # derive group / member weights from per-check weights, phenomenon by phenomenon
    for pid in {c.phenomenon for c in checks}:
        members = [c for c in checks if c.phenomenon == pid]
        if not any(c.id in legacy_w for c in members):
            continue
        if not all(c.id in legacy_w for c in members):
            reject(f"phenomenon {pid}: mixes weight_in_phenomenon with group_weight/member_weight")
            continue
        by_group: Dict[str, List[Check]] = {}
        for c in members:
            by_group.setdefault(c.dependency_group, []).append(c)
        for gname, gm in by_group.items():
            gsum = sum(legacy_w[c.id] for c in gm)
            for c in gm:
                c.group_weight = gsum
                c.member_weight = (legacy_w[c.id] / gsum) if gsum > 0 else 0.0
    windows = {c.window.key() for c in checks if not (c.window.full or c.window.seam)}
    if len(windows) > limits.max_windows:
        warnings.append(f"{len(windows)} distinct windows > max_windows={limits.max_windows}")
    agenda.checks = checks

    # phenomena with no surviving check: an ESSENTIAL one without checks is a contradiction
    for p in list(phenomena):
        if not agenda.checks_of(p.id):
            if p.essential and not diagnostic:
                reject(f"essential phenomenon {p.id} has no valid check")
            else:
                warnings.append(f"phenomenon {p.id}: no valid check; dropped")
                phenomena.remove(p)
    agenda.phenomena = phenomena

    # -- weight contract --------------------------------------------------------
    if not diagnostic:
        for construct in (RF, PP, VQ):
            ps = [p for p in phenomena if p.construct == construct]
            if ps:
                total = sum(p.weight for p in ps)
                if abs(total - 1.0) > WEIGHT_TOL:
                    reject(f"{construct}: phenomenon weights sum to {total:.3f}, not 1")
        for p in phenomena:
            cs = agenda.checks_of(p.id)
            if not cs:
                continue
            groups: Dict[str, List[Check]] = {}
            for c in cs:
                groups.setdefault(c.dependency_group, []).append(c)
            gsum = 0.0
            for g, members in groups.items():
                gws = {round(m.group_weight, 6) for m in members}
                if len(gws) != 1:
                    reject(f"phenomenon {p.id}: group {g} has inconsistent group_weight")
                gsum += members[0].group_weight
                msum = sum(m.member_weight for m in members)
                if abs(msum - 1.0) > WEIGHT_TOL:
                    reject(f"phenomenon {p.id}: member weights of {g} sum to {msum:.3f}")
            if abs(gsum - 1.0) > WEIGHT_TOL:
                reject(f"phenomenon {p.id}: group weights sum to {gsum:.3f}")

    agenda.warnings = warnings
    return agenda


# --------------------------------------------------------------------------
# Verifier outputs
# --------------------------------------------------------------------------


def validate_cites(cites: Any, shown: Set[str]) -> List[str]:
    """Keep only eids that were actually shown (§3.2)."""
    if not isinstance(cites, (list, tuple)):
        return []
    return [str(c) for c in cites if str(c) in shown]


def parse_observation(raw: Any, check_id: str, shown_blinded: Set[str],
                      blind_map: Dict[str, str], display_order: str) -> Observation:
    """Stage-1 JSON (A/B) -> Observation keyed orig/gen with unblinded eids."""
    try:
        data = extract_json(raw)
    except ParseError:
        return Observation(check_id=check_id, display_order=display_order, raw=str(raw),
                           sides={}, instance_match="", confidence_stage1=None)
    role_of = {"A": "gen" if display_order == "gen_left" else "orig"}
    role_of["B"] = "orig" if role_of["A"] == "gen" else "gen"
    sides: Dict[str, Dict[str, Any]] = {}
    for letter, role in role_of.items():
        entry = (data.get("sides") or {}).get(letter) or {}
        cites = validate_cites(entry.get("cites"), shown_blinded)
        sides[role] = {"summary": str(entry.get("summary", "")),
                       "cites": [blind_map.get(c, c) for c in cites]}
        if entry.get("summary") and not cites:
            sides[role]["uncited"] = True
    match = str(data.get("instance_match", "")).strip()
    outcome = str(data.get("outcome", "")).strip().lower()
    if outcome not in ("same", "different", "stalled", "unclear"):
        outcome = "unclear" if outcome else ""
    return Observation(check_id=check_id, display_order=display_order, sides=sides,
                       instance_match=match, confidence_stage1=_num(data.get("confidence"), 0.0, 1.0),
                       outcome=outcome, raw=str(raw) if not isinstance(raw, dict) else json.dumps(raw))


def parse_feedback_items(items: Any, shown: Set[str], allowed_types: Sequence[str],
                         default_scope: str, check_id: Optional[str] = None) -> List[FeedbackItem]:
    out: List[FeedbackItem] = []
    for i, it in enumerate(items or []):
        if not isinstance(it, dict):
            continue
        ftype = str(it.get("type", ""))
        if ftype not in allowed_types:
            logger.debug("feedback item %s: type %r not allowed here; dropped", i, ftype)
            continue
        cites = validate_cites(it.get("evidence"), shown)
        if not cites:
            logger.debug("feedback item %s: no surviving citation; dropped", i)
            continue
        scope = str(it.get("scope") or default_scope)
        if scope not in ("task", "candidate"):
            scope = default_scope
        out.append(FeedbackItem(
            id=str(it.get("id") or f"f{i + 1}"), type=ftype, scope=scope,
            claim=str(it.get("claim", "")), evidence=cites,
            suggest=dict(it.get("suggest") or {}), severity=_num(it.get("severity"), 0.0, 1.0) or 0.0,
            check_id=str(it.get("check_id") or check_id or "") or None,
        ))
    return out


def parse_finding(raw: Any, check_id: str, observation: Optional[Observation],
                  shown: Set[str], allowed_types: Sequence[str], default_scope: str) -> CheckFinding:
    """Stage-2 / anchor-review / diagnostic JSON -> CheckFinding (no score field)."""
    display = observation.display_order if observation else ""
    try:
        data = extract_json(raw)
    except ParseError:
        return CheckFinding(check_id=check_id, display_order=display, observation=observation,
                            reconciliation={"agreement": "cannot_tell", "parse_error": True},
                            raw=str(raw))
    agreement = str(data.get("agreement", "")).strip()
    if agreement not in ("agree", "disagree", "cannot_tell"):
        agreement = "cannot_tell" if "agreement" in data else ""
    rec = {"agreement": agreement, "mechanism": data.get("mechanism"),
           "note": str(data.get("note", ""))}
    rec["cites"] = validate_cites(data.get("cites") or data.get("evidence"), shown)
    verdict = str(data.get("verdict_reading", "")).strip()
    if verdict not in ("pass", "partial", "fail", "indeterminate"):
        verdict = ""
    return CheckFinding(
        check_id=check_id, display_order=display, observation=observation,
        reconciliation=rec, verdict_reading=verdict,
        confidence_stage2=_num(data.get("confidence"), 0.0, 1.0),
        feedback=parse_feedback_items(data.get("feedback"), shown, allowed_types, default_scope, check_id),
        raw=str(raw) if not isinstance(raw, dict) else json.dumps(raw),
    )
