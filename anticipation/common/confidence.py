"""
Grounded confidence estimation for the anticipation pipeline.

The VLM's *self-reported* ``confidence`` float (the number it writes into the
JSON) is not calibrated — it is just another token sequence the model emits.
This module replaces / augments it with two grounded signals:

1. **Logit-grounded confidence** (intrinsic).  Using the per-token logprobs
   returned by vLLM for the single canonical generation, we slice out the
   tokens that compose each field's *content* (the predicted strings — not the
   JSON scaffolding) and aggregate them into a probability.  This measures how
   probable the model considered the words it actually produced.

2. **Distribution-grounded confidence** (sampling / self-consistency).  We draw
   ``K`` independent generations at a non-zero temperature and measure how much
   the field agrees across samples.  Stable predictions → high confidence;
   predictions that change every sample → low.  The agreement metric is matched
   to the field's structure:

       event              → semantic text similarity (difflib ratio)
       interaction slots  → per-slot majority-vote fraction
       scene graph        → triplet / node-label recurrence fraction

The two are complementary — logit confidence is cheap (one extra ``logprobs``
flag) but only reflects token typicality; sampling confidence directly probes
the model's predictive distribution but costs ``K`` extra generations.  They
are combined into a single ``combined`` score per field, with the verbalized
self-report retained for reference.

Sampling confidence is **coverage-aware**: each sample is schema-validated
(``anticipation.common.validation``) and agreement is scaled by
``valid_samples / requested_samples`` — one agreeing valid sample out of five
requested reports ~0.2, never 1.0.

This module is deliberately dependency-light (stdlib + the schema-only
validation helpers) so it can be unit tested without vLLM / torch.  The
backend hands it plain Python lists.
"""

from __future__ import annotations

import difflib
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from anticipation.common.validation import validate_estimate

#: Sub-object key → validation level for sample schema-checking.  Keys not
#: listed (mishap, boundary) have their own lightweight validity notion
#: (a usable vote / a non-empty cue).
_KEY_TO_LEVEL = {
    "event_prediction": "event",
    "interaction_anticipation": "interaction",
    "scene_graph_anticipation": "scene_graph",
}

# ──────────────────────────────────────────────────────────────────────
# Token bookkeeping
# ──────────────────────────────────────────────────────────────────────

#: Per-generation logprob payload produced by the backend.  ``pieces`` and
#: ``logprobs`` are aligned: ``pieces[i]`` is the decoded text of the i-th
#: generated token and ``logprobs[i]`` is its (natural-log) probability.
TokenInfo = Dict[str, Any]  # {"text": str, "pieces": List[str], "logprobs": List[float]}


def _token_char_spans(pieces: Sequence[str]) -> List[Tuple[int, int]]:
    """Cumulative ``[start, end)`` character offsets for each token piece.

    The concatenation of ``pieces`` reproduces the generated text, so these
    offsets let us map a character span (where a field value lives) back to the
    set of tokens that produced it.
    """
    spans: List[Tuple[int, int]] = []
    cursor = 0
    for p in pieces:
        n = len(p)
        spans.append((cursor, cursor + n))
        cursor += n
    return spans


def _logprobs_for_char_span(
    char_span: Tuple[int, int],
    token_spans: Sequence[Tuple[int, int]],
    logprobs: Sequence[float],
) -> List[float]:
    """Collect the logprobs of every token overlapping ``char_span``."""
    s, e = char_span
    out: List[float] = []
    for i, (ts, te) in enumerate(token_spans):
        if ts < e and te > s:  # any overlap
            out.append(logprobs[i])
    return out


# ──────────────────────────────────────────────────────────────────────
# Which content strings represent each task sub-object
# ──────────────────────────────────────────────────────────────────────


def _scene_graph_strings(sg: Dict[str, Any]) -> List[str]:
    """Content strings that carry the scene-graph *prediction*.

    Node labels and edge predicates — not ids (trivial 'o1') or bbox numbers
    (high-variance noise that would drown the signal).
    """
    out: List[str] = []
    for node in sg.get("nodes", []) or []:
        if isinstance(node, dict):
            label = node.get("label")
            if isinstance(label, str) and label.strip():
                out.append(label.strip())
    for edge in sg.get("edges", []) or []:
        if isinstance(edge, dict):
            pred = edge.get("predicate")
            if isinstance(pred, str) and pred.strip():
                out.append(pred.strip())
    return out


def _as_dict(x: Any) -> Dict[str, Any]:
    """Coerce a parsed sub-object to a dict.

    Some VLMs (e.g. Kimi) return a sub-object as a bare string instead of an
    object; the confidence code then crashes calling ``.get()`` on it
    (``'str' object has no attribute 'get'``).  Treat any non-dict shape as an
    empty sub-object so confidence degrades to ``None`` instead of failing the
    whole segment.
    """
    return x if isinstance(x, dict) else {}


def content_strings(subobj_key: str, sub: Dict[str, Any]) -> List[str]:
    """Return the predicted *content* strings to score for a sub-object.

    Excludes structural / boilerplate fields (``time_horizon``, ids, the
    self-reported ``confidence`` itself).
    """
    sub = _as_dict(sub)
    if subobj_key == "event_prediction":
        ev = sub.get("event", "")
        return [ev.strip()] if isinstance(ev, str) and ev.strip() else []
    if subobj_key == "interaction_anticipation":
        slots = [
            "verb", "primary_object", "tool_object",
            "destination", "state_change_type", "final_state",
        ]
        # Score the content of EVERY interaction tuple (primary +
        # concurrent/unintended ones).  The nested ``interactions`` list is
        # the only recognized shape.
        out: List[str] = []
        for e in sub.get("interactions") or []:
            if isinstance(e, dict):
                out.extend(
                    str(e[s]).strip() for s in slots
                    if isinstance(e.get(s), str) and str(e[s]).strip()
                )
        return out
    if subobj_key == "scene_graph_anticipation":
        return _scene_graph_strings(sub)
    if subobj_key == "mishap":
        return [
            str(sub[k]).strip()
            for k in ("mishap_type", "mishap_description")
            if isinstance(sub.get(k), str) and str(sub[k]).strip()
        ]
    if subobj_key == "boundary":
        cue = sub.get("boundary_cue", "")
        return [cue.strip()] if isinstance(cue, str) and cue.strip() else []
    return []


# ──────────────────────────────────────────────────────────────────────
# (1) Logit-grounded confidence
# ──────────────────────────────────────────────────────────────────────


def _aggregate(logprobs: Sequence[float]) -> Dict[str, Any]:
    """Aggregate a list of (natural-log) token probabilities.

    Returns length-normalized scores in ``[0, 1]``:

        ``geo_mean`` = exp(mean logprob)  — average per-token probability;
                       the primary score (length-fair across fields).
        ``min_prob`` = exp(min logprob)   — weakest-link token (catches a
                       single hallucinated / improbable word).
    """
    lps = [lp for lp in logprobs if lp is not None and not math.isinf(lp)]
    if not lps:
        return {"geo_mean": None, "min_prob": None, "n_tokens": 0}
    mean_lp = sum(lps) / len(lps)
    return {
        "geo_mean": round(math.exp(mean_lp), 6),
        "min_prob": round(math.exp(min(lps)), 6),
        "n_tokens": len(lps),
    }


def logit_confidence(
    parsed: Dict[str, Any],
    token_info: Optional[TokenInfo],
    subobj_keys: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """Per-field logit-grounded confidence from a single generation's logprobs.

    Parameters
    ----------
    parsed : dict
        The parsed JSON prediction (used to know which content strings to find).
    token_info : dict or None
        ``{"text", "pieces", "logprobs"}`` from the backend.  When ``None``
        (e.g. a transformers backend that cannot expose logprobs) every field
        gets a ``None`` score and the caller falls back to other signals.
    subobj_keys : sequence of str
        Top-level sub-object keys to score (e.g. ``event_prediction``).
    """
    if not token_info:
        return {k: {"geo_mean": None, "min_prob": None, "n_tokens": 0}
                for k in subobj_keys}

    pieces = token_info.get("pieces") or []
    logprobs = token_info.get("logprobs") or []
    joined = "".join(pieces)
    token_spans = _token_char_spans(pieces)

    out: Dict[str, Dict[str, Any]] = {}
    for key in subobj_keys:
        strings = content_strings(key, _as_dict(parsed.get(key)))
        collected: List[float] = []
        search_from = 0
        for s in strings:
            # Locate this content string in the generated text.  Values come
            # from json.loads of this very text, so they appear verbatim except
            # for JSON-escaped characters (rare in these fields); skip if absent.
            idx = joined.find(s, search_from)
            if idx == -1:
                idx = joined.find(s)  # retry from the start (order may differ)
            if idx == -1:
                continue
            span = (idx, idx + len(s))
            collected.extend(
                _logprobs_for_char_span(span, token_spans, logprobs)
            )
            search_from = idx + len(s)
        out[key] = _aggregate(collected)
    return out


# ──────────────────────────────────────────────────────────────────────
# (2) Distribution-grounded (sampling / self-consistency) confidence
# ──────────────────────────────────────────────────────────────────────


def _norm(s: Any) -> str:
    """Normalize a slot value for agreement comparison."""
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def _text_agreement(primary: str, samples: Sequence[str]) -> Optional[float]:
    """Mean fuzzy similarity of ``primary`` to each sampled string.

    ``difflib`` ratio is a lightweight semantic-similarity proxy: it rewards
    paraphrases that share wording ("pours water" ≈ "pours the water in") while
    penalising unrelated predictions.  An embedding model would be strictly
    better here; this keeps the module dependency-free.
    """
    primary = _norm(primary)
    cmp = [_norm(s) for s in samples if _norm(s)]
    if not primary or not cmp:
        return None
    sims = [difflib.SequenceMatcher(None, primary, c).ratio() for c in cmp]
    return round(sum(sims) / len(sims), 6)


def _vote_fraction(primary: str, samples: Sequence[str]) -> Optional[float]:
    """Fraction of samples whose normalized value equals ``primary``."""
    p = _norm(primary)
    cmp = [_norm(s) for s in samples]
    cmp = [c for c in cmp if c]
    if not p or not cmp:
        return None
    return round(sum(1 for c in cmp if c == p) / len(cmp), 6)


def _triples(sg: Dict[str, Any]) -> set:
    """Resolve a scene graph's edges to ``(subj_label, predicate, obj_label)``.

    Comparing by *label* (not id) makes triples comparable across samples,
    whose node ids are arbitrary.
    """
    sg = sg or {}
    id2label = {}
    for node in sg.get("nodes", []) or []:
        if isinstance(node, dict):
            id2label[_norm(node.get("id"))] = _norm(node.get("label"))
    triples = set()
    for edge in sg.get("edges", []) or []:
        if not isinstance(edge, dict):
            continue
        subj = id2label.get(_norm(edge.get("subject")), _norm(edge.get("subject")))
        obj = id2label.get(_norm(edge.get("object")), _norm(edge.get("object")))
        pred = _norm(edge.get("predicate"))
        if subj and pred and obj:
            triples.add((subj, pred, obj))
    return triples


def _node_labels(sg: Dict[str, Any]) -> set:
    out = set()
    for node in (sg or {}).get("nodes", []) or []:
        if isinstance(node, dict):
            lbl = _norm(node.get("label"))
            if lbl:
                out.add(lbl)
    return out


def _jaccard(a: set, b: set) -> Optional[float]:
    """Jaccard overlap of two sets; ``None`` when both are empty."""
    union = len(a | b)
    if union == 0:
        return None
    return len(a & b) / union


def _scene_graph_agreement(
    primary: Dict[str, Any], samples: Sequence[Dict[str, Any]]
) -> Optional[float]:
    """Symmetric triple/node agreement between the primary graph and samples.

    Mean **Jaccard** overlap of the (label-resolved) triple sets — symmetric
    on purpose: the earlier one-sided recurrence metric only asked "do my
    triples recur in the samples", so a *sparse* primary graph scored 1.0 even
    when every sample carried additional, contradictory triples.  Jaccard
    penalizes both missing and extra structure.  Falls back to node-label
    Jaccard when neither side has edges.
    """
    p_triples = _triples(primary)
    sample_triples = [_triples(s) for s in samples]
    scores = [j for st in sample_triples
              if (j := _jaccard(p_triples, st)) is not None]
    if scores:
        return round(sum(scores) / len(scores), 6)

    # No edges anywhere → fall back to node-label Jaccard.
    p_nodes = _node_labels(primary)
    sample_nodes = [_node_labels(s) for s in samples]
    scores = [j for sn in sample_nodes
              if (j := _jaccard(p_nodes, sn)) is not None]
    if scores:
        return round(sum(scores) / len(scores), 6)
    return None


def temporal_consistency(frames_seq: Sequence[Dict[str, Any]]) -> Optional[float]:
    """Mean node **and edge** persistence between consecutive scene-graph frames.

    A temporal-coherence proxy in ``[0, 1]``: for each consecutive pair, the
    mean of the node-label Jaccard and the triple Jaccard (when either frame
    has edges).  Objects and relations should mostly persist frame-to-frame;
    the edge term keeps a graph that churns its relations every step from
    scoring as "consistent" on node labels alone.

    This is deliberately a *regularizer*, not a quality score — a frozen,
    never-changing rollout maxes it out, which is why the sequence aggregation
    (:func:`aggregate_sequence_confidence`) weights it low and pairs it with
    :func:`transition_quality`, which checks that the *declared* changes match
    the actual frame-to-frame diffs.  Returns ``None`` for sequences shorter
    than two frames.
    """
    pairs: List[float] = []
    for a, b in zip(frames_seq, frames_seq[1:]):
        a, b = a or {}, b or {}
        node_j = _jaccard(_node_labels(a), _node_labels(b))
        edge_j = _jaccard(_triples(a), _triples(b))
        parts = [x for x in (node_j, edge_j) if x is not None]
        if parts:
            pairs.append(sum(parts) / len(parts))
    return round(sum(pairs) / len(pairs), 6) if pairs else None


def _declared_deltas(frame: Dict[str, Any]) -> Tuple[set, set, set]:
    """``(added, removed, changed_decls)`` declared in a frame's ``edge_deltas``.

    ``added``/``removed`` are label-resolved triples.  A ``changed`` delta is
    a **predicate replacement between the same endpoints**; the declaration
    carries the NEW predicate, so it is kept as the full
    ``(subject, new_predicate, object)`` triple — scoring requires the new
    predicate to actually appear among the added triples of that pair, plus
    a removal on the same pair (see :func:`transition_quality`).  Label
    resolution mirrors :func:`_triples` via the frame's nodes.
    """
    frame = frame or {}
    id2label = {}
    for node in frame.get("nodes", []) or []:
        if isinstance(node, dict):
            id2label[_norm(node.get("id"))] = _norm(node.get("label"))

    def _t(d: Dict[str, Any]) -> Optional[Tuple[str, str, str]]:
        subj = id2label.get(_norm(d.get("subject")), _norm(d.get("subject")))
        obj = id2label.get(_norm(d.get("object")), _norm(d.get("object")))
        pred = _norm(d.get("predicate"))
        return (subj, pred, obj) if subj and pred and obj else None

    added, removed, changed_decls = set(), set(), set()
    deltas = frame.get("edge_deltas")
    for d in (deltas if isinstance(deltas, list) else []):
        if not isinstance(d, dict):
            continue
        trip = _t(d)
        if trip is None:
            continue
        change = _norm(d.get("change"))
        if change == "added":
            added.add(trip)
        elif change == "removed":
            removed.add(trip)
        elif change == "changed":
            changed_decls.add(trip)
        else:  # unknown op → treat as arriving structure (validator rejects
            added.add(trip)  # these upstream; tolerated here for GT/legacy)
    return added, removed, changed_decls


def transition_quality(frames_seq: Sequence[Dict[str, Any]]) -> Optional[float]:
    """How well each frame's declared ``edge_deltas`` match the actual diffs.

    For each consecutive pair ``(prev, cur)``: the actual **directional**
    differences (``actual_added = cur − prev``, ``actual_removed = prev −
    cur``) are compared with ``cur``'s declared deltas via an F1 score.
    Direction matters: an ``added`` declaration only matches an actually
    ADDED triple, ``removed`` only an actually REMOVED one — an edge that
    disappeared but was declared "added" earns nothing.

    A ``changed`` declaration ``(s, new_pred, o)`` is valid only when its NEW
    predicate actually appears among the added triples and one old triple is
    removed on the same ``(s, o)`` pair.  Changed declarations and removals
    are matched one-to-one: one declaration cannot explain several removed
    predicates.  A correct predicate replacement declared as one ``changed``
    entry scores 1.0 (identical to explicit removed+added); a declaration
    with the wrong new predicate earns no credit.

    A pair with no actual change and no declared change scores 1.0.  This
    penalizes temporal mode collapse dressed up with fake deltas, real
    changes left undeclared, AND mislabeled/misdescribed operations.
    Returns ``None`` for sequences shorter than two frames or when no frame
    carries graph structure.
    """
    pairs: List[float] = []
    for prev, cur in zip(frames_seq, frames_seq[1:]):
        prev_t, cur_t = _triples(prev or {}), _triples(cur or {})
        if not prev_t and not cur_t:
            continue
        actual_added = cur_t - prev_t
        actual_removed = prev_t - cur_t
        n_actual = len(actual_added) + len(actual_removed)
        added, removed, changed_decls = _declared_deltas(cur or {})
        n_declared = len(added) + len(removed) + len(changed_decls)
        if not n_actual and not n_declared:
            pairs.append(1.0)
            continue

        # Match each correctly named new predicate to at most one removed
        # triple on the same endpoint pair.  The schema does not carry the old
        # predicate, so any one removal on that pair is the strongest
        # defensible match; consuming it prevents a single declaration from
        # explaining multiple removals.
        unmatched_removed = set(actual_removed)
        valid_changed = set()
        changed_covered_removed = set()
        for decl in sorted(changed_decls):
            if decl not in actual_added:
                continue
            candidate = next((
                old for old in sorted(unmatched_removed)
                if (old[0], old[2]) == (decl[0], decl[2])
            ), None)
            if candidate is None:
                continue
            valid_changed.add(decl)
            changed_covered_removed.add(candidate)
            unmatched_removed.remove(candidate)

        exact_added = added & actual_added
        exact_removed = removed & actual_removed
        matched_declared = (
            len(exact_added) + len(exact_removed) + len(valid_changed)
        )
        covered_added = exact_added | valid_changed
        covered_removed = exact_removed | changed_covered_removed
        matched_actual = len(covered_added) + len(covered_removed)
        prec = matched_declared / n_declared if n_declared else 0.0
        rec = matched_actual / n_actual if n_actual else 0.0
        pairs.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return round(sum(pairs) / len(pairs), 6) if pairs else None


def is_static_sequence(frames_seq: Sequence[Dict[str, Any]]) -> bool:
    """True when a rollout of ≥3 frames is completely frozen.

    Frozen = every consecutive pair has identical node-label sets AND
    identical triple sets, and no frame after the first declares any delta.
    Used by the sequence aggregation to discount the consistency regularizer:
    this benchmark's premise is that an anticipated failure *unfolds*, so a
    trajectory in which literally nothing ever changes is more likely
    temporal mode collapse than a prediction.
    """
    if len(frames_seq) < 3:
        return False
    saw_structure = False
    for prev, cur in zip(frames_seq, frames_seq[1:]):
        prev, cur = prev or {}, cur or {}
        if _node_labels(prev) or _node_labels(cur) or _triples(prev) or _triples(cur):
            saw_structure = True
        if _node_labels(prev) != _node_labels(cur):
            return False
        if _triples(prev) != _triples(cur):
            return False
        added, removed, changed_pairs = _declared_deltas(cur)
        if added or removed or changed_pairs:
            return False
    return saw_structure


def aggregate_sequence_confidence(
    step_scores: Sequence[Optional[float]],
    valid_flags: Sequence[bool],
    k: int,
    consistency: Optional[float] = None,
    transition: Optional[float] = None,
    signals_enabled: bool = True,
    w_steps: float = 0.75,
    w_consistency: float = 0.25,
    consistency_tau: float = 0.5,
    static_sequence: bool = False,
    static_discount: float = 0.5,
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Coverage-aware sequence confidence for a K-step temporal rollout.

    Returns ``(sequence_confidence, detail)``.

    Missing values are **penalized, not excluded**: when confidence signals
    are enabled, a step whose score is ``None`` (signal unavailable) or whose
    content is invalid contributes 0 to the base mean over **all K steps** —
    so one confident step plus nine unscored ones scores ~0.1, not ~1.0.

    The consistency term is a **churn penalty, not a persistence reward**:
    the raw persistence value is transformed as ``min(c, τ)/τ`` (τ =
    ``consistency_tau``), so any persistence ≥ τ maps to 1.0 — a frozen
    rollout and one with a correctly declared relation change score the SAME
    regularizer, and only excessive churn (< τ) is penalized.  On top of
    that, a completely frozen sequence (``static_sequence=True``, see
    :func:`is_static_sequence`) has its consistency term multiplied by
    ``static_discount`` — an anticipated failure that never changes anything
    is more likely temporal mode collapse than a prediction.  The whole term
    is blended at a deliberately low weight (``w_consistency``).

    When both grounded signals are disabled (``signals_enabled=False``, i.e.
    ``refine.verify: false`` and ``confidence.sampling: false``) there is no
    per-step evidence at all; the base is ``None`` and the sequence score
    falls back to the consistency term scaled by content coverage.
    """
    k = max(int(k), 0)
    n_valid = sum(1 for v in valid_flags if v)
    n_scored = sum(1 for s in step_scores if s is not None)
    content_coverage = (n_valid / k) if k else 0.0
    signal_coverage = (n_scored / k) if k else 0.0

    cons_eff: Optional[float] = None
    if consistency is not None:
        cons_eff = (min(consistency, consistency_tau) / consistency_tau
                    if consistency_tau > 0 else 1.0)
    cons_parts = [x for x in (cons_eff, transition) if x is not None]
    cons_term = sum(cons_parts) / len(cons_parts) if cons_parts else None
    if cons_term is not None and static_sequence:
        cons_term *= static_discount

    base: Optional[float] = None
    if k and signals_enabled:
        base = sum((s or 0.0) for s in step_scores) / k

    if base is not None and cons_term is not None:
        wsum = w_steps + w_consistency
        seq = (w_steps * base + w_consistency * cons_term) / wsum if wsum else base
    elif base is not None:
        seq = base
    elif cons_term is not None:
        seq = cons_term * content_coverage
    else:
        seq = None

    detail = {
        "base": None if base is None else round(base, 6),
        "consistency": consistency,
        "consistency_effective": None if cons_term is None else round(cons_term, 6),
        "transition": transition,
        "static_sequence": bool(static_sequence),
        "content_coverage": round(content_coverage, 6),
        "signal_coverage": round(signal_coverage, 6),
        "valid_frames": n_valid,
        "scored_frames": n_scored,
        "K": k,
    }
    return (round(seq, 6) if seq is not None else None), detail


_INTERACTION_SLOTS_LOCAL = (
    "verb", "primary_object", "tool_object",
    "destination", "state_change_type", "final_state",
)


def _tuple_similarity(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    """Slot-level similarity of two interaction tuples in ``[0, 1]``.

    The fraction of matching (normalized) slots among the slots that at
    least one side fills — so two sparse-but-agreeing tuples score high and
    a contradicted slot counts against, while slots both sides leave empty
    are ignored.
    """
    considered = [s for s in _INTERACTION_SLOTS_LOCAL
                  if _norm(a.get(s)) or _norm(b.get(s))]
    if not considered:
        return 0.0
    return sum(1 for s in considered
               if _norm(a.get(s)) == _norm(b.get(s))) / len(considered)


def _interaction_set_f1(
    p_tuples: Sequence[Dict[str, Any]],
    s_tuples: Sequence[Dict[str, Any]],
) -> Optional[float]:
    """Soft-set F1 between two interaction-tuple sets (greedy best match).

    Mirrors the symmetric scene-graph Jaccard: the FULL tuple sets are
    compared, so a sample that agrees on the primary interaction but
    contradicts (or drops) a concurrent spill/collision no longer scores
    1.0.  Tuples are greedily paired by highest slot similarity; the summed
    matched similarity is normalized as precision (vs the sample set) and
    recall (vs the primary set) → F1.
    """
    if not p_tuples and not s_tuples:
        return None
    if not p_tuples or not s_tuples:
        return 0.0
    sims = [(_tuple_similarity(p, s), pi, si)
            for pi, p in enumerate(p_tuples)
            for si, s in enumerate(s_tuples)]
    sims.sort(key=lambda x: -x[0])
    used_p: set = set()
    used_s: set = set()
    matched = 0.0
    for sim, pi, si in sims:
        if pi in used_p or si in used_s:
            continue
        used_p.add(pi)
        used_s.add(si)
        matched += sim
    prec = matched / len(s_tuples)
    rec = matched / len(p_tuples)
    return 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0


def _tuples_of(sub: Dict[str, Any]) -> List[Dict[str, Any]]:
    inters = sub.get("interactions")
    if isinstance(inters, list):
        return [t for t in inters if isinstance(t, dict)]
    return []


def sampling_confidence(
    primary: Dict[str, Any],
    samples: Sequence[Dict[str, Any]],
    subobj_keys: Sequence[str],
    requested_k: Optional[int] = None,
) -> Dict[str, Dict[str, Any]]:
    """Per-field distribution-grounded confidence from ``K`` sampled predictions.

    ``samples`` are parsed prediction dicts (same schema as ``primary``).
    Each sample's sub-object is **schema-validated** first (the same
    validator as the primary path), and the structure-matched agreement is
    computed over the valid samples then **scaled by
    ``valid_samples / requested_k``** — invalid or missing generations count
    against the score instead of silently vanishing (one agreeing valid
    sample out of five requested → ~0.2, not 1.0).  When every sample is
    invalid but the primary is valid, agreement is 0.0 (maximal instability
    evidence), never ``None``.

    ``requested_k`` is the number of samples that were *requested* from the
    backend; it defaults to ``len(samples)`` for backward compatibility.
    Returns ``{key: {"agreement", "k", "valid_samples", "requested", ...}}``.
    """
    out: Dict[str, Dict[str, Any]] = {}
    k = len(samples)
    requested = int(requested_k) if requested_k else k

    for key in subobj_keys:
        p_sub = _as_dict(primary.get(key))
        s_subs = [_as_dict(s.get(key)) for s in samples]
        level = _KEY_TO_LEVEL.get(key)
        if level is not None:
            valid_subs = [s for s in s_subs if validate_estimate(level, s)[0]]
            primary_ok = validate_estimate(level, p_sub)[0]
        else:
            valid_subs = s_subs
            primary_ok = bool(p_sub)
        n_valid = len(valid_subs)
        entry: Dict[str, Any] = {"agreement": None, "k": k,
                                 "valid_samples": n_valid,
                                 "requested": requested}

        raw: Optional[float] = None
        if key == "event_prediction":
            raw = _text_agreement(
                p_sub.get("event", ""), [s.get("event", "") for s in valid_subs]
            )

        elif key == "interaction_anticipation":
            p_tuples = _tuples_of(p_sub)
            raw_vals = [
                f for s in valid_subs
                if (f := _interaction_set_f1(p_tuples, _tuples_of(s))) is not None
            ]
            raw = round(sum(raw_vals) / len(raw_vals), 6) if raw_vals else None
            # Per-slot breakdown of the PRIMARY tuple, kept for diagnostics.
            p_prim = p_tuples[0] if p_tuples else {}
            s_prims = [(_tuples_of(s) or [{}])[0] for s in valid_subs]
            per_slot: Dict[str, Optional[float]] = {}
            for slot in _INTERACTION_SLOTS_LOCAL:
                if not _norm(p_prim.get(slot)):
                    continue
                per_slot[slot] = _vote_fraction(
                    p_prim.get(slot), [s.get(slot, "") for s in s_prims]
                )
            entry["per_slot"] = per_slot

        elif key == "scene_graph_anticipation":
            raw = _scene_graph_agreement(p_sub, valid_subs)

        elif key == "mishap":
            # Binary will_fail vote — a usable vote IS this key's validity.
            p_fail = p_sub.get("will_fail")
            votes = [v for v in (s.get("will_fail") for s in s_subs)
                     if v is not None]
            n_valid = len(votes)
            entry["valid_samples"] = n_valid
            if p_fail is not None and votes:
                raw = round(
                    sum(1 for v in votes if bool(v) == bool(p_fail)) / len(votes), 6
                )
            primary_ok = p_fail is not None

        elif key == "boundary":
            cues = [c for c in (s.get("boundary_cue", "") for s in s_subs)
                    if _norm(c)]
            n_valid = len(cues)
            entry["valid_samples"] = n_valid
            raw = _text_agreement(p_sub.get("boundary_cue", ""), cues)
            primary_ok = bool(_norm(p_sub.get("boundary_cue", "")))

        # Coverage scaling: agreement over the valid samples, discounted by
        # how many of the REQUESTED generations were actually valid.
        if requested > 0 and primary_ok:
            if raw is not None:
                entry["agreement"] = round(raw * n_valid / requested, 6)
            elif n_valid == 0:
                entry["agreement"] = 0.0
        out[key] = entry
    return out


# ──────────────────────────────────────────────────────────────────────
# Combination
# ──────────────────────────────────────────────────────────────────────


def _combine(
    logit: Optional[float],
    sampling: Optional[float],
    verbalized: Optional[float],
    w_logit: float,
    w_sampling: float,
) -> Optional[float]:
    """Weighted mean of the available grounded signals.

    Verbalized self-report is a last-resort fallback only (used when neither
    grounded signal is available) — never blended in, since it is the
    uncalibrated quantity we are trying to replace.
    """
    parts: List[Tuple[float, float]] = []
    if logit is not None:
        parts.append((w_logit, logit))
    if sampling is not None:
        parts.append((w_sampling, sampling))
    if parts:
        wsum = sum(w for w, _ in parts)
        return round(sum(w * v for w, v in parts) / wsum, 6) if wsum > 0 else None
    return verbalized


def combine_signals(
    logit: Optional[float],
    sampling: Optional[float],
    verbalized: Optional[float] = None,
    w_logit: float = 0.5,
    w_sampling: float = 0.5,
) -> Optional[float]:
    """Public wrapper over the signal-combination rule (see :func:`_combine`).

    Used by the staged iterative loop, where the logit signal is a P(True)
    self-verification probability rather than a token-logprob aggregate.
    """
    return _combine(logit, sampling, verbalized, w_logit, w_sampling)


def compute_confidence(
    parsed: Dict[str, Any],
    token_info: Optional[TokenInfo],
    samples: Optional[Sequence[Dict[str, Any]]],
    subobj_keys: Sequence[str],
    w_logit: float = 0.5,
    w_sampling: float = 0.5,
    requested_k: Optional[int] = None,
) -> Dict[str, Dict[str, Any]]:
    """Full per-field confidence breakdown.

    ``requested_k`` is the number of samples requested from the backend —
    passed through to :func:`sampling_confidence` so invalid/missing
    generations count against the sampling agreement (coverage scaling).

    Returns ``{subobj_key: {logit, sampling, verbalized, combined, detail}}``.
    The caller writes ``combined`` into the sub-object's ``confidence`` float
    and stores the whole breakdown under ``stage_context['confidence']``.
    """
    logit_scores = logit_confidence(parsed, token_info, subobj_keys)
    sampling_scores = (
        sampling_confidence(parsed, samples, subobj_keys,
                            requested_k=requested_k)
        if samples else {k: {"agreement": None} for k in subobj_keys}
    )

    breakdown: Dict[str, Dict[str, Any]] = {}
    for key in subobj_keys:
        sub = _as_dict(parsed.get(key))
        verbalized = sub.get("confidence")
        try:
            verbalized = float(verbalized) if verbalized is not None else None
        except (TypeError, ValueError):
            verbalized = None

        logit_val = logit_scores.get(key, {}).get("geo_mean")
        sampling_val = sampling_scores.get(key, {}).get("agreement")
        combined = _combine(
            logit_val, sampling_val, verbalized, w_logit, w_sampling
        )

        breakdown[key] = {
            "combined": combined,
            "logit": logit_val,
            "sampling": sampling_val,
            "verbalized": verbalized,
            "detail": {
                "logit": logit_scores.get(key, {}),
                "sampling": sampling_scores.get(key, {}),
            },
        }
    return breakdown
