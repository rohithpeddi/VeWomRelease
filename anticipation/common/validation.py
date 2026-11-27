"""
Deterministic structural validation for anticipation-level estimates.

No pipeline may hand an empty or schema-invalid estimate to the confidence
machinery or to autoregressive context: a P(True) probe happily endorses
``{}`` (the verifier sees a short, unobjectionable JSON string), which lets
junk win best-of-iterations selection with confidence ~1.0 and poison every
subsequent rollout step.

This module is the single validation authority shared by **all three
anticipation settings** — the agent/re_agent Plan→Observe→Reflect loop
(primary observation AND its sampling path), the cascaded three-phase chain,
and the single-pass zero-shot quality accounting — so every setting accepts
exactly the same shapes.  It is deliberately dependency-light (stdlib + the
schema helpers) so it can be unit tested without vLLM / torch.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from anticipation.common.schema.global_schema import (
    INTERACTION_SLOTS,
    normalize_interactions,
)

#: Level name → key to wrap a bare top-level JSON array under.  Models
#: frequently emit the interactions array WITHOUT the enclosing object
#: ("```json [ {...} ]") — that is a valid answer, not a parse failure.
LIST_WRAP_KEYS = {"interaction": "interactions"}


def coerce_parsed(parsed: Any, list_key: Optional[str]) -> Optional[Dict[str, Any]]:
    """A usable estimate dict from a parsed response, or ``None``.

    Accepts a plain dict, or (when ``list_key`` is given) two common model
    deviations from the requested envelope, both wrapped to the canonical
    multi-interaction shape:

    * a bare top-level array        ``[{...}, {...}]`` → ``{list_key: [...]}``
    * a single flat interaction tuple ``{"verb": ...}`` → ``{list_key: [{...}]}``
      (only for the interaction level; the schema layer deliberately rejects
      the flat shape, so it must be healed here at the response boundary).

    Coercion only heals the *envelope* — content validity is judged separately
    by :func:`validate_estimate`.
    """
    if isinstance(parsed, dict) and not parsed.get("parse_error"):
        if (list_key == "interactions" and list_key not in parsed
                and any(k in parsed for k in INTERACTION_SLOTS)):
            return {list_key: [parsed]}
        return parsed
    if isinstance(parsed, list) and list_key:
        return {list_key: parsed}
    return None


def _nonempty_str(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _valid_event(est: Dict[str, Any]) -> Tuple[bool, str]:
    if not _nonempty_str(est.get("event")):
        return False, "missing/empty 'event' string"
    return True, ""


#: Allowed edge-delta change operations.  ``changed`` means a predicate
#: replacement between the SAME subject and object (matched at the pair
#: level by confidence.transition_quality).
_DELTA_OPS = ("added", "removed", "changed")


def _valid_interaction(est: Dict[str, Any]) -> Tuple[bool, str]:
    """Every tuple needs a non-empty ``verb`` AND ``primary_object``.

    An "interaction" without an action or without a locus object is not an
    interaction — the scorer votes per slot, and GT tuples always carry both.
    Optional slots must be strings when present (``normalize_interactions``
    already stringifies them, so this guards the raw pre-normalized shape).
    """
    raw = est.get("interactions")
    if isinstance(raw, list):
        for idx, tup in enumerate(raw):
            if not isinstance(tup, dict):
                return False, f"interactions[{idx}] is not an object"
    inters = normalize_interactions(est)
    if not inters:
        return False, "no 'interactions' entries"
    for idx, tup in enumerate(inters):
        if not _nonempty_str(tup.get("verb")):
            return False, f"interactions[{idx}] missing 'verb'"
        if not _nonempty_str(tup.get("primary_object")):
            return False, f"interactions[{idx}] missing 'primary_object'"
    return True, ""


def _valid_scene_graph(est: Dict[str, Any]) -> Tuple[bool, str]:
    """Full canonical graph check: nodes, edges, endpoint refs, deltas.

    * every node is an object with a non-empty ``label``; ``id``s, when
      present, must be non-empty strings and unique;
    * every edge is an object with non-empty ``subject``/``predicate``/
      ``object``, and both endpoints must resolve to a known node ``id`` or
      node ``label`` (no dangling references);
    * ``edge_deltas``, when present, must be a list of objects whose
      ``change`` is one of added/removed/changed with a full triple.
    """
    nodes = est.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        return False, "missing/empty 'nodes' list"
    ids: set = set()
    endpoints: set = set()
    for idx, n in enumerate(nodes):
        if not isinstance(n, dict):
            return False, f"nodes[{idx}] is not an object"
        if not _nonempty_str(n.get("label")):
            return False, f"nodes[{idx}] missing a non-empty 'label'"
        endpoints.add(str(n["label"]).strip().lower())
        nid = n.get("id")
        if nid is not None:
            if not _nonempty_str(str(nid)):
                return False, f"nodes[{idx}] has an empty 'id'"
            nid_norm = str(nid).strip().lower()
            if nid_norm in ids:
                return False, f"duplicate node id {nid!r}"
            ids.add(nid_norm)
            endpoints.add(nid_norm)

    edges = est.get("edges")
    if edges is not None and not isinstance(edges, list):
        return False, "'edges' is not a list"
    for idx, e in enumerate(edges or []):
        if not isinstance(e, dict):
            return False, f"edges[{idx}] is not an object"
        for f in ("subject", "predicate", "object"):
            if not _nonempty_str(str(e.get(f) or "")):
                return False, f"edges[{idx}] missing '{f}'"
        for f in ("subject", "object"):
            if str(e[f]).strip().lower() not in endpoints:
                return False, (f"edges[{idx}].{f}={e[f]!r} references no "
                               f"known node id or label")

    deltas = est.get("edge_deltas")
    if deltas is not None:
        if not isinstance(deltas, list):
            return False, "'edge_deltas' is not a list"
        for idx, d in enumerate(deltas):
            if not isinstance(d, dict):
                return False, f"edge_deltas[{idx}] is not an object"
            change = str(d.get("change") or "").strip().lower()
            if change not in _DELTA_OPS:
                return False, (f"edge_deltas[{idx}].change={d.get('change')!r} "
                               f"not in {_DELTA_OPS}")
            for f in ("subject", "predicate", "object"):
                if not _nonempty_str(str(d.get(f) or "")):
                    return False, f"edge_deltas[{idx}] missing '{f}'"
            # added/changed deltas describe relations among CURRENT nodes —
            # ghost endpoints are invalid.  `removed` stays lenient: a
            # legitimately removed relation may reference an object that
            # just left the node list (transition scoring penalizes
            # fabricated removals on its own).
            if change in ("added", "changed"):
                for f in ("subject", "object"):
                    if str(d[f]).strip().lower() not in endpoints:
                        return False, (f"edge_deltas[{idx}].{f}={d[f]!r} "
                                       f"references no known node id or label")
    return True, ""


def heal_scene_graph(est: Dict[str, Any]) -> Dict[str, Any]:
    """Add a node for every edge / added-changed-delta endpoint the model
    NAMED but did not declare in ``nodes``.

    Models routinely write an edge like ``{"subject": "cup", "predicate":
    "on", "object": "floor"}`` while listing only "cup" in ``nodes`` — the
    "floor" is clearly perceived, just under-declared.  The strict validator
    rejects the whole segment for that dangling reference, discarding a real
    prediction (its valid event + interaction rollout with it).  This heals
    the graph the same way the response boundary already heals bare
    interaction arrays and flat tuples: the synthesized node carries only the
    label (``id`` = normalized label), no geometry, which is exactly what the
    scorer already assumes — ``confidence._triples`` resolves an unknown
    endpoint to its own label, so a healed graph matches how it is scored.

    Surgical by design: only endpoints are added.  ``removed`` deltas are NOT
    healed (a legitimately removed relation may name an object that has just
    left the scene — matching the lenient ``removed`` validation).  Empty
    graphs, blank labels, edges missing a predicate, and bad delta ops are
    left untouched, so :func:`validate_estimate` still rejects genuine junk.
    Idempotent: a graph with no dangling endpoints is returned unchanged.
    """
    if not isinstance(est, dict):
        return est
    # Copy node dicts (never mutate the input) and alias common label-key
    # variants → 'label'.  Several VLMs emit ``{"name": "cup"}`` instead of
    # ``{"label": "cup"}``; the schema requires 'label', so without this every
    # such node reads as unlabeled and the whole graph is refused (single-pass
    # has no retry to recover it — the agent/cascaded schema critique does).
    aliased = False
    nodes: List[Dict[str, Any]] = []
    for n in (est.get("nodes") or []):
        if not isinstance(n, dict):
            continue
        n = dict(n)
        if not _nonempty_str(str(n.get("label") or "")):
            for alt in ("name", "object_name", "label_name", "node"):
                if _nonempty_str(str(n.get(alt) or "")):
                    n["label"] = str(n[alt]).strip()
                    aliased = True
                    break
        nodes.append(n)
    known: set = set()
    for n in nodes:
        for k in ("id", "label"):
            v = n.get(k)
            if _nonempty_str(str(v or "")):
                known.add(str(v).strip().lower())

    added_any = False

    def _ensure(raw: Any) -> None:
        nonlocal added_any
        label = str(raw or "").strip()
        key = label.lower()
        if key and key not in known:
            nodes.append({"id": key, "label": label})
            known.add(key)
            added_any = True

    for e in (est.get("edges") or []):
        if isinstance(e, dict):
            # Only heal edges that are otherwise well-formed (have a
            # predicate) — a predicate-less edge is genuinely malformed and
            # should still be rejected, not papered over with nodes.
            if _nonempty_str(str(e.get("predicate") or "")):
                _ensure(e.get("subject"))
                _ensure(e.get("object"))
    for d in (est.get("edge_deltas") or []):
        if isinstance(d, dict) and str(d.get("change") or "").strip().lower() in ("added", "changed"):
            if _nonempty_str(str(d.get("predicate") or "")):
                _ensure(d.get("subject"))
                _ensure(d.get("object"))

    if not added_any and not aliased:
        return est
    return {**est, "nodes": nodes}


#: level → healer applied BEFORE validation.  Only scene_graph needs healing
#: (dangling endpoints); other levels are identity.
_HEALERS = {
    "scene_graph": heal_scene_graph,
}


def heal_estimate(level: str, estimate: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Apply the level's pre-validation healer (identity for levels without one)."""
    healer = _HEALERS.get(level)
    if healer is None or not isinstance(estimate, dict):
        return estimate
    return healer(estimate)


_VALIDATORS = {
    "event": _valid_event,
    "interaction": _valid_interaction,
    "scene_graph": _valid_scene_graph,
}


def validate_estimate(
    level: str, estimate: Optional[Dict[str, Any]],
) -> Tuple[bool, str]:
    """Deterministic structural + content check for one level's estimate.

    Returns ``(is_valid, reason)`` — ``reason`` is a short human-readable
    description of the first violation (empty string when valid).  An unknown
    level only requires a non-empty dict (future levels fail open, not silent).
    """
    if not isinstance(estimate, dict) or not estimate:
        return False, "estimate is empty / not a JSON object"
    validator = _VALIDATORS.get(level)
    if validator is None:
        return True, ""
    return validator(estimate)


def filter_valid_samples(
    parsed_samples: Sequence[Any], level: str,
) -> List[Dict[str, Any]]:
    """Coerce + validate sampled generations exactly like the primary path.

    ``parsed_samples`` are raw ``parse_json_from_response`` outputs.  Bare
    arrays / flat interaction tuples are healed (same as the primary
    observation), then each sample must pass :func:`validate_estimate` —
    so ``{}`` or off-schema dicts can never count as agreeing samples.
    """
    list_key = LIST_WRAP_KEYS.get(level)
    out: List[Dict[str, Any]] = []
    for p in parsed_samples:
        est = coerce_parsed(p, list_key)
        if est is None:
            continue
        est = heal_estimate(level, est)
        ok, _ = validate_estimate(level, est)
        if ok:
            out.append(est)
    return out


#: Deterministic critique injected when an estimate fails validation — no VLM
#: call needed to know a schema violation must be fixed.
def schema_failure_critique(level: str, reason: str) -> str:
    return (f"Your previous answer was structurally INVALID ({reason}). "
            f"You MUST respond with the exact JSON schema requested for the "
            f"{level} prediction — every required field present and non-empty. "
            f"Do not output prose, markdown fences, or extra keys.")
