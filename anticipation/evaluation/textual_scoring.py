"""
Textual-Anticipation scoring — prediction ↔ ground-truth similarity.

Both predictions and ground truth are ``GlobalPrediction`` JSONs
(anticipation/common/schema/global_schema.py), so scoring is a
field-by-field comparison of the three textual sub-objects:

    event_prediction          free-form text        → embedding similarity
    interaction_anticipation  temporal slot tuples  → Hungarian slot matching
    scene_graph_anticipation  temporal graphs       → Hungarian node/triplet F1

Metric design
-------------
* **Event** (one free-form sentence): cosine similarity of sentence
  embeddings (SBERT).  Free text has no structure to exploit, so embeddings
  are the right tool here.
* **Interactions / scene graphs** are *structured*: embedding a serialized
  tuple would let a correct verb compensate for a wrong object.  Instead,
  each slot (verb, primary_object, …) / triplet part (subject, predicate,
  object) is compared individually — exact string match scores 1.0,
  otherwise the *slot text* embedding similarity — and tuples are aligned
  with an optimal (Hungarian) assignment.  A pair counts as a true positive
  when its weighted similarity ≥ ``threshold``, giving set precision /
  recall / F1 per timestamp, averaged over the rollout (macro over frames).
Eval settings (``score_pair(eval_setting=...)``)
------------------------------------------------
* ``direct`` — frames align **by index** (predictions and GT share the frozen
  timestamp spec, so index i refers to the same post-PNR timestamp).  The
  interaction/scene-graph tasks report per-frame F1 macro-averaged over the
  rollout; ``coverage`` reports how much of the GT rollout the prediction spans.
* ``dtw`` — frames align by optimal **Dynamic Time Warping** (see dtw.py), so a
  prediction produced at a different *speed* than the GT matches one-to-many.
  Per-frame matched-mean similarity drives the warp cost; reports
  ``dtw_similarity`` (path-mean), ``aligned_f1``, and ``warp_amount``.
The **event** task is identical in both settings (single sentence).

Backends
--------
``sbert``    sentence-transformers (embeds on demand; used for cache building).
``cached``   embeddings preloaded from ``.npz`` shards (build_embedding_cache.py)
             — no model, no GPU; misses fall back to lexical.  Used for scoring.
``lexical``  dependency-free fallback: max(SequenceMatcher ratio, token Jaccard).
``auto``     sbert when sentence-transformers imports, else lexical.

All heavy imports are lazy so the module stays importable everywhere.
"""

from __future__ import annotations

import difflib
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from anticipation.common.schema import (
    GlobalPrediction,
    INTERACTION_SLOTS,
)

# ── Matching weights ──────────────────────────────────────────────────
# Slot weights for one interaction tuple (must sum to 1).  Verb + primary
# object carry most of the semantics; the outcome slots share the rest.
INTERACTION_SLOT_WEIGHTS: Dict[str, float] = {
    "verb": 0.30,
    "primary_object": 0.25,
    "tool_object": 0.10,
    "destination": 0.10,
    "state_change_type": 0.10,
    "final_state": 0.15,
}

# Part weights for one scene-graph edge triplet (subject, predicate, object).
TRIPLET_WEIGHTS: Tuple[float, float, float] = (0.30, 0.40, 0.30)

#: Node label keys tried in order when a scene-graph node is a dict.
_NODE_LABEL_KEYS = ("name", "label", "object", "category", "class", "id")

#: Edge part keys tried in order: (subject, predicate, object) variants.
_EDGE_SUBJECT_KEYS = ("subject", "from", "source", "subj")
_EDGE_PREDICATE_KEYS = ("predicate", "relation", "rel", "pred")
_EDGE_OBJECT_KEYS = ("object", "to", "target", "obj")


def _norm(text: Any) -> str:
    """Normalized comparison form of a slot/label string."""
    return " ".join(str(text or "").strip().lower().split())


def save_embedding_shard(path: str, text_to_vec: Dict[str, Any]) -> None:
    """Persist a ``{normalized_text: vector}`` map as a compact ``.npz`` shard.

    ``texts`` is stored as a native unicode array (no pickle) and ``vecs`` as
    float16.  Loaded back by :meth:`TextSimilarity.load_shard`.
    """
    import numpy as np
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    texts = list(text_to_vec.keys())
    if texts:
        vecs = np.asarray([text_to_vec[t] for t in texts], dtype=np.float16)
    else:
        vecs = np.zeros((0, 0), dtype=np.float16)
    np.savez(path, texts=np.array(texts), vecs=vecs)


# ──────────────────────────────────────────────────────────────────────
# Text similarity backends
# ──────────────────────────────────────────────────────────────────────


class TextSimilarity:
    """Cached text-pair similarity in [0, 1].

    ``backend``:
        "auto"    → sbert when sentence-transformers imports, else lexical
        "sbert"   → sentence embeddings (raises if unavailable)
        "cached"  → embeddings preloaded from shard files (no model, no GPU);
                    misses fall back to lexical
        "lexical" → SequenceMatcher / token-Jaccard fallback
    """

    def __init__(self, backend: str = "auto",
                 st_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 device: Optional[str] = None,
                 strict_cache: bool = False):
        self.st_model_name = st_model
        self.device = device
        self._model = None
        self._emb: Dict[str, Any] = {}
        self._np = None
        # cache-miss accounting (bug #4): count silent lexical fallbacks; when
        # strict_cache is set, a miss is fatal for official scoring instead.
        self.strict_cache = strict_cache
        self.cache_misses = 0
        self.missed_texts: set = set()

        if backend not in ("auto", "sbert", "lexical", "cached"):
            raise ValueError(f"Unknown backend '{backend}'")
        if backend == "cached":
            import numpy as np
            self._np = np
            self.backend = "cached"
        elif backend == "lexical":
            self.backend = "lexical"
        else:
            try:
                self._load_sbert()
                self.backend = "sbert"
            except ImportError:
                if backend == "sbert":
                    raise
                print("NOTE: sentence-transformers not available — falling "
                      "back to the lexical similarity backend. Install "
                      "sentence-transformers for embedding-based scoring.")
                self.backend = "lexical"

    # ---- cached embedding shards (embed-once, score-many) ----

    @classmethod
    def from_shards(cls, shard_paths: Iterable[str]) -> "TextSimilarity":
        """Build a cached-backend instance from precomputed embedding shards."""
        ts = cls(backend="cached")
        n = 0
        for p in shard_paths:
            n += ts.load_shard(p)
        print(f"Loaded {len(ts._emb)} unique embeddings from "
              f"{len(list(shard_paths)) if not hasattr(shard_paths, '__len__') else len(shard_paths)} "
              f"shard(s).")
        return ts

    def load_shard(self, path: str) -> int:
        """Merge one ``.npz`` embedding shard (``texts`` + ``vecs``) in-place.

        Keys are the normalized strings produced by :func:`_norm`; returns the
        number of rows loaded.
        """
        import numpy as np
        if self._np is None:
            self._np = np
        with np.load(path, allow_pickle=False) as d:
            texts = d["texts"].tolist()
            vecs = d["vecs"].astype(np.float32)
        for t, v in zip(texts, vecs):
            self._emb[t] = v
        return len(texts)

    # ---- sbert ----

    def _load_sbert(self):
        import numpy as np  # noqa: F401 — required by encode()
        from sentence_transformers import SentenceTransformer
        self._np = np
        # trust_remote_code + native-dtype loading so newer/larger checkpoints
        # (Qwen3-Embedding, gte, nomic, …) load without code changes; harmless
        # for plain-BERT models.  Fall back gracefully on older ST versions.
        st_kwargs = {"trust_remote_code": True,
                     "model_kwargs": {"torch_dtype": "auto"}}
        if self.device:
            st_kwargs["device"] = self.device
        try:
            self._model = SentenceTransformer(self.st_model_name, **st_kwargs)
        except TypeError:
            st_kwargs.pop("model_kwargs", None)
            st_kwargs.pop("trust_remote_code", None)
            self._model = SentenceTransformer(self.st_model_name, **st_kwargs)

    def precompute(self, texts: Iterable[Any]) -> None:
        """Batch-encode all uncached texts (no-op on the lexical backend)."""
        if self.backend != "sbert":
            return
        todo = sorted({_norm(t) for t in texts if _norm(t)} - set(self._emb))
        if not todo:
            return
        vecs = self._model.encode(
            todo, batch_size=256, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=False,
        )
        self._emb.update(zip(todo, vecs))

    # ---- similarity ----

    def sim(self, a: Any, b: Any) -> float:
        """Similarity of two strings in [0, 1]; exact match short-circuits."""
        na, nb = _norm(a), _norm(b)
        if not na and not nb:
            return 1.0
        if not na or not nb:
            return 0.0
        if na == nb:
            return 1.0
        if self.backend in ("sbert", "cached"):
            va = self._emb.get(na)
            vb = self._emb.get(nb)
            if va is None or vb is None:
                if self.backend == "sbert":
                    self.precompute([na, nb])
                    va, vb = self._emb[na], self._emb[nb]
                else:
                    # cached miss: record it; fatal under strict scoring,
                    # else fall back to lexical (bug #4).
                    self.cache_misses += 1
                    for t in (na, nb):
                        if t not in self._emb:
                            self.missed_texts.add(t)
                    if self.strict_cache:
                        raise RuntimeError(
                            f"Embedding cache miss for {na!r} or {nb!r} under "
                            f"strict scoring — rebuild the cache to cover all "
                            f"strings.")
                    return self._lexical(na, nb)
            return float(max(0.0, min(1.0, float(self._np.dot(va, vb)))))
        return self._lexical(na, nb)

    @staticmethod
    def _lexical(na: str, nb: str) -> float:
        ratio = difflib.SequenceMatcher(None, na, nb).ratio()
        ta, tb = set(na.split()), set(nb.split())
        jacc = len(ta & tb) / len(ta | tb) if (ta | tb) else 0.0
        return max(ratio, jacc)


# ──────────────────────────────────────────────────────────────────────
# Optimal set matching (Hungarian with greedy fallback)
# ──────────────────────────────────────────────────────────────────────


def _assign(sim_matrix: List[List[float]],
            threshold: Optional[float] = None) -> List[Tuple[int, int]]:
    """One-to-one assignment over a dense similarity matrix.

    When ``threshold`` is given, the objective is **maximum-cardinality of
    valid matches** (pairs with sim ≥ threshold), with total similarity as a
    tie-breaker — so the matcher never strands two threshold-passing items to
    grab one very-high pair (bug #9).  When ``threshold`` is None it maximizes
    total similarity (used where the raw magnitude matters).

    Uses scipy's Hungarian solver when available, else a greedy fallback that
    fills valid pairs first, then by similarity.
    """
    if not sim_matrix or not sim_matrix[0]:
        return []
    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        M = np.asarray(sim_matrix, dtype=float)
        # Weight valid pairs by a large constant so cardinality dominates and
        # similarity only breaks ties (M ∈ [0,1] << 1000).
        score = ((M >= threshold).astype(float) * 1000.0 + M) if threshold is not None else M
        rows, cols = linear_sum_assignment(-score)
        return list(zip(rows.tolist(), cols.tolist()))
    except ImportError:
        m, n = len(sim_matrix), len(sim_matrix[0])
        chosen_i, chosen_j, out = set(), set(), []
        if threshold is not None:
            # True maximum-cardinality matching over the valid (≥ threshold)
            # bipartite graph via Kuhn's augmenting paths — so we never strand
            # two threshold-valid pairs to grab a single high-similarity one.
            adj = [[j for j in range(n) if sim_matrix[i][j] >= threshold]
                   for i in range(m)]
            match_col = [-1] * n

            def _augment(u, seen):
                for v in adj[u]:
                    if not seen[v]:
                        seen[v] = True
                        if match_col[v] == -1 or _augment(match_col[v], seen):
                            match_col[v] = u
                            return True
                return False

            for u in range(m):
                _augment(u, [False] * n)
            for v in range(n):
                if match_col[v] != -1:
                    out.append((match_col[v], v))
                    chosen_i.add(match_col[v])
                    chosen_j.add(v)
        # Fill the leftover rows/cols greedily by similarity (these are below
        # threshold anyway; kept only for matched-similarity accounting).
        rest = sorted(((i, j) for i in range(m) for j in range(n)
                       if i not in chosen_i and j not in chosen_j),
                      key=lambda ij: -sim_matrix[ij[0]][ij[1]])
        for i, j in rest:
            if i in chosen_i or j in chosen_j:
                continue
            chosen_i.add(i)
            chosen_j.add(j)
            out.append((i, j))
        return out


def soft_set_f1(
    preds: Sequence[Any],
    gts: Sequence[Any],
    pair_sim: Callable[[Any, Any], float],
    threshold: float,
) -> Dict[str, Any]:
    """Match two item sets and return set-level precision/recall/F1.

    Matching maximizes the number of valid (sim ≥ ``threshold``) pairs; each
    such pair is a true positive.  ``matches`` holds every assigned
    (pred_idx, gt_idx, sim).
    """
    if not preds and not gts:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "matches": []}
    if not preds or not gts:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "matches": []}

    sim_matrix = [[pair_sim(p, g) for g in gts] for p in preds]
    matches = [(i, j, sim_matrix[i][j]) for i, j in _assign(sim_matrix, threshold=threshold)]
    tp = sum(1 for _, _, s in matches if s >= threshold)
    precision = tp / len(preds)
    recall = tp / len(gts)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "matches": matches}


def _soft_f1_cell(p_items: Sequence[Any], g_items: Sequence[Any],
                  pair_sim: Callable[[Any, Any], float]) -> float:
    """Cardinality-aware soft-F1 for one DTW cell (bug #2).

    ``2 · Σ(matched similarity) / (n_pred + n_gt)`` — unmatched (extra or
    missing) items dilute the score, so 1 correct + 20 hallucinated items no
    longer scores 1.0.  Continuous (no hard threshold) so the DTW cost keeps a
    smooth gradient.  Both empty → 1.0; exactly one empty → 0.0.
    """
    if not p_items and not g_items:
        return 1.0
    if not p_items or not g_items:
        return 0.0
    sim_matrix = [[pair_sim(p, g) for g in g_items] for p in p_items]
    matched = sum(sim_matrix[i][j] for i, j in _assign(sim_matrix))
    return 2.0 * matched / (len(p_items) + len(g_items))


def _mean(vals: Sequence[float]) -> Optional[float]:
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


# ──────────────────────────────────────────────────────────────────────
# Task 2 — Event prediction (free text)
# ──────────────────────────────────────────────────────────────────────


def score_event(pred: GlobalPrediction, gt: GlobalPrediction,
                ts: TextSimilarity) -> Dict[str, Any]:
    pred_text = pred.event_prediction.event
    gt_text = gt.event_prediction.event
    if not _norm(gt_text):
        return {"skipped": "empty ground-truth event", "similarity": None}
    return {
        "pred": pred_text,
        "gt": gt_text,
        "similarity": ts.sim(pred_text, gt_text),
    }


# ──────────────────────────────────────────────────────────────────────
# Task 3 — Interaction anticipation (temporal slot tuples)
# ──────────────────────────────────────────────────────────────────────


def interaction_tuple_sim(p: Dict[str, Any], g: Dict[str, Any],
                          ts: TextSimilarity, gate: float = 0.0) -> float:
    """Weighted slot-wise similarity of two interaction tuples.

    Slots empty on *both* sides are excluded (weights renormalized) so
    sparsely filled tuples aren't rewarded for shared absence.

    When ``gate`` > 0, **every slot the GT specifies** (verb, primary_object,
    and any non-empty outcome slot — tool_object, destination, state_change,
    final_state) must reach the gate, or the tuple similarity collapses to 0.
    This stops a correct verb+object from carrying wrong outcome fields over
    the threshold (bug #8 + outcome-compensation finding).
    """
    total_w, acc = 0.0, 0.0
    gate_fail = False
    for slot, w in INTERACTION_SLOT_WEIGHTS.items():
        pv, gv = _norm(p.get(slot)), _norm(g.get(slot))
        if not pv and not gv:
            continue
        s = ts.sim(pv, gv)
        total_w += w
        acc += w * s
        if gate > 0.0 and gv and s < gate:      # gate every GT-specified slot
            gate_fail = True
    if gate_fail:
        return 0.0
    return acc / total_w if total_w else 1.0


def score_interactions(pred: GlobalPrediction, gt: GlobalPrediction,
                       ts: TextSimilarity, threshold: float,
                       gate: float = 0.0) -> Dict[str, Any]:
    pred_frames = pred.interaction_anticipation.frames or []
    gt_frames = gt.interaction_anticipation.frames or []
    n_pred, n_gt = len(pred_frames), len(gt_frames)
    # Score over the FULL frame universe (bug #10): a missing pred frame is an
    # empty set (0 recall), an extra pred frame is empty-GT (0 precision), so
    # under/over-coverage lands in the headline F1.  Jointly-empty frames are
    # skipped as uninformative.
    n_universe = max(n_pred, n_gt)
    zero = 0.0 if (gt_frames and not pred_frames) else None

    frame_f1s: List[float] = []
    frame_precisions: List[float] = []
    frame_recalls: List[float] = []
    matched_sims: List[float] = []
    slot_sims: Dict[str, List[float]] = {s: [] for s in INTERACTION_SLOTS}
    ts_drift: List[float] = []

    for i in range(n_universe):
        pf = pred_frames[i] if i < n_pred else {}
        gf = gt_frames[i] if i < n_gt else {}
        p_tuples = _interaction_items(pf)
        g_tuples = _interaction_items(gf)
        if not p_tuples and not g_tuples:
            continue  # agreement on "nothing happens" — uninformative
        res = soft_set_f1(
            p_tuples, g_tuples,
            lambda p, g: interaction_tuple_sim(p, g, ts, gate), threshold,
        )
        frame_f1s.append(res["f1"])
        frame_precisions.append(res["precision"])
        frame_recalls.append(res["recall"])
        for pi, gi, s in res["matches"]:
            matched_sims.append(s)
            for slot in INTERACTION_SLOTS:
                pv, gv = _norm(p_tuples[pi].get(slot)), _norm(g_tuples[gi].get(slot))
                if pv or gv:
                    slot_sims[slot].append(ts.sim(pv, gv))
        if i < n_pred and i < n_gt:
            ts_drift.append(abs(
                float(pf.get("timestamp_sec") or 0.0)
                - float(gf.get("timestamp_sec") or 0.0)))

    return {
        "n_frames_pred": n_pred,
        "n_frames_gt": n_gt,
        "n_frames_scored": len(frame_f1s),
        "coverage": (min(n_pred, n_gt) / n_gt) if gt_frames else None,
        "tuple_precision": _mean(frame_precisions) if zero is None else zero,
        "tuple_recall": _mean(frame_recalls) if zero is None else zero,
        "tuple_f1": _mean(frame_f1s) if zero is None else zero,
        "mean_matched_similarity": _mean(matched_sims),
        "per_slot_similarity": {s: _mean(v) for s, v in slot_sims.items()},
        "mean_timestamp_drift_sec": _mean(ts_drift),
    }


# ──────────────────────────────────────────────────────────────────────
# Task 4 — Scene-graph anticipation (temporal graphs)
# ──────────────────────────────────────────────────────────────────────


def node_label(node: Any) -> str:
    """Best-effort label of one scene-graph node (dict or bare string)."""
    if isinstance(node, str):
        return node
    if isinstance(node, dict):
        for k in _NODE_LABEL_KEYS:
            v = node.get(k)
            if v:
                return str(v)
    return ""


def node_id_map(frame: Dict[str, Any]) -> Dict[str, str]:
    """Map each scene-graph node's ``id`` → its label, for one frame.

    Edges/deltas reference these local ids (``o1``, ``o2``, …); resolving them
    to labels before comparison is what makes scene-graph scoring semantic
    rather than an ID-string coincidence (bug #1).
    """
    m: Dict[str, str] = {}
    for n in frame.get("nodes") or []:
        if isinstance(n, dict):
            nid, lab = n.get("id"), node_label(n)
            if nid is not None and lab:
                m[str(nid)] = lab
    return m


def _resolve_ep(tok: Any, id2label: Optional[Dict[str, str]]) -> str:
    """Resolve an edge endpoint token to a node label when it is a known id.

    If the graph uses ids and the token isn't one of them (dangling
    reference), it is left as-is so it cannot spuriously match a real label.
    """
    s = str(tok or "")
    return id2label.get(s, s) if id2label else s


def edge_triplet(edge: Any,
                 id2label: Optional[Dict[str, str]] = None) -> Tuple[str, str, str]:
    """(subject_label, predicate, object_label) of one edge.

    Endpoints are resolved through *id2label* (the frame's node map) so the
    comparison is over entity labels, not local ids.
    """
    if isinstance(edge, dict):
        def pick(keys):
            for k in keys:
                v = edge.get(k)
                if v:
                    return str(v)
            return ""
        s, p, o = (pick(_EDGE_SUBJECT_KEYS), pick(_EDGE_PREDICATE_KEYS),
                   pick(_EDGE_OBJECT_KEYS))
    elif isinstance(edge, (list, tuple)) and len(edge) >= 3:
        s, p, o = str(edge[0]), str(edge[1]), str(edge[2])
    else:
        return ("", "", "")
    return (_resolve_ep(s, id2label), p, _resolve_ep(o, id2label))


def edge_delta_tuple(delta: Any,
                     id2label: Optional[Dict[str, str]] = None) -> Tuple[str, str, str, str]:
    """(change, subject_label, predicate, object_label) of one edge delta.

    ``edge_deltas`` are the explicitly-anticipated relation transitions
    (``added`` / ``removed`` / ``changed``) — scored separately (bug #3).
    """
    if not isinstance(delta, dict):
        return ("", "", "", "")
    change = str(delta.get("change") or delta.get("op") or "")
    def pick(keys):
        for k in keys:
            v = delta.get(k)
            if v:
                return str(v)
        return ""
    s = _resolve_ep(pick(_EDGE_SUBJECT_KEYS), id2label)
    p = pick(_EDGE_PREDICATE_KEYS)
    o = _resolve_ep(pick(_EDGE_OBJECT_KEYS), id2label)
    return (change, s, p, o)


def triplet_sim(p: Tuple[str, str, str], g: Tuple[str, str, str],
                ts: TextSimilarity, gate: float = 0.0) -> float:
    """Weighted (subject, predicate, object) similarity.

    When ``gate`` > 0, subject, predicate and object must each clear the gate
    — especially the predicate — or the triplet similarity collapses to 0, so
    correct endpoints can't carry a wrong relation over threshold (bug #8).
    """
    ws, wp, wo = TRIPLET_WEIGHTS
    ss, sp, so = ts.sim(p[0], g[0]), ts.sim(p[1], g[1]), ts.sim(p[2], g[2])
    if gate > 0.0 and (ss < gate or sp < gate or so < gate):
        return 0.0
    return ws * ss + wp * sp + wo * so


def delta_sim(p: Tuple[str, str, str, str], g: Tuple[str, str, str, str],
              ts: TextSimilarity, gate: float = 0.0) -> float:
    """Similarity of two edge deltas.

    The ``change`` op (added / removed / changed) is an **unconditional
    exact-match requirement** — an ``added`` predicted against a ``removed`` is
    the opposite transition and can never be a match, regardless of ``gate``.
    """
    if _norm(p[0]) != _norm(g[0]):
        return 0.0
    return 0.25 + 0.75 * triplet_sim(p[1:], g[1:], ts, gate=gate)


def score_scene_graphs(pred: GlobalPrediction, gt: GlobalPrediction,
                       ts: TextSimilarity, threshold: float,
                       gate: float = 0.0) -> Dict[str, Any]:
    pred_frames = pred.scene_graph_anticipation.frames or []
    gt_frames = gt.scene_graph_anticipation.frames or []
    n_pred, n_gt = len(pred_frames), len(gt_frames)
    n_universe = max(n_pred, n_gt)          # full-universe frames (bug #10)
    zero = 0.0 if (gt_frames and not pred_frames) else None

    node_f1s: List[float] = []; node_ps: List[float] = []
    node_rs: List[float] = []; node_sims: List[float] = []
    trip_f1s: List[float] = []; trip_ps: List[float] = []
    trip_rs: List[float] = []; trip_sims: List[float] = []
    delta_f1s: List[float] = []; delta_ps: List[float] = []; delta_rs: List[float] = []

    for i in range(n_universe):
        pf = pred_frames[i] if i < n_pred else {}
        gf = gt_frames[i] if i < n_gt else {}
        p_idm, g_idm = node_id_map(pf), node_id_map(gf)   # id→label (bug #1)

        p_nodes = _sg_node_items(pf)
        g_nodes = _sg_node_items(gf)
        if p_nodes or g_nodes:
            res = soft_set_f1(p_nodes, g_nodes, ts.sim, threshold)
            node_f1s.append(res["f1"]); node_ps.append(res["precision"])
            node_rs.append(res["recall"])
            node_sims.extend(s for _, _, s in res["matches"])

        p_edges = [t for t in (edge_triplet(e, p_idm) for e in (pf.get("edges") or [])) if any(t)]
        g_edges = [t for t in (edge_triplet(e, g_idm) for e in (gf.get("edges") or [])) if any(t)]
        if p_edges or g_edges:
            res = soft_set_f1(p_edges, g_edges,
                              lambda p, g: triplet_sim(p, g, ts, gate), threshold)
            trip_f1s.append(res["f1"]); trip_ps.append(res["precision"])
            trip_rs.append(res["recall"])
            trip_sims.extend(s for _, _, s in res["matches"])

        # edge_deltas — the anticipated relation transitions (bug #3)
        p_del = [t for t in (edge_delta_tuple(d, p_idm) for d in (pf.get("edge_deltas") or [])) if any(t)]
        g_del = [t for t in (edge_delta_tuple(d, g_idm) for d in (gf.get("edge_deltas") or [])) if any(t)]
        if p_del or g_del:
            res = soft_set_f1(p_del, g_del,
                              lambda p, g: delta_sim(p, g, ts, gate), threshold)
            delta_f1s.append(res["f1"]); delta_ps.append(res["precision"])
            delta_rs.append(res["recall"])

    return {
        "n_frames_pred": n_pred,
        "n_frames_gt": n_gt,
        "coverage": (min(n_pred, n_gt) / n_gt) if gt_frames else None,
        "node_precision": _mean(node_ps) if zero is None else zero,
        "node_recall": _mean(node_rs) if zero is None else zero,
        "node_f1": _mean(node_f1s) if zero is None else zero,
        "node_mean_matched_similarity": _mean(node_sims),
        "triplet_precision": _mean(trip_ps) if zero is None else zero,
        "triplet_recall": _mean(trip_rs) if zero is None else zero,
        "triplet_f1": _mean(trip_f1s) if zero is None else zero,
        "triplet_mean_matched_similarity": _mean(trip_sims),
        "n_frames_with_deltas": len(delta_f1s),
        "delta_precision": _mean(delta_ps),
        "delta_recall": _mean(delta_rs),
        "delta_f1": _mean(delta_f1s),
    }


# ──────────────────────────────────────────────────────────────────────
# DTW setting — align rollouts by optimal time-warp instead of by index
# ──────────────────────────────────────────────────────────────────────


def _interaction_items(frame: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [t for t in (frame.get("interactions") or []) if isinstance(t, dict)]


def _sg_node_items(frame: Dict[str, Any]) -> List[str]:
    return [n for n in map(node_label, frame.get("nodes") or []) if n]


def _sg_edge_items(frame: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    idm = node_id_map(frame)   # resolve ids → labels (bug #1)
    return [t for t in (edge_triplet(e, idm) for e in (frame.get("edges") or [])) if any(t)]


def _sg_delta_items(frame: Dict[str, Any]) -> List[Tuple[str, str, str, str]]:
    idm = node_id_map(frame)
    return [t for t in (edge_delta_tuple(d, idm) for d in (frame.get("edge_deltas") or [])) if any(t)]


def _dtw_over_frames(
    pred_frames: Sequence[Dict[str, Any]],
    gt_frames: Sequence[Dict[str, Any]],
    items_fn: Callable[[Dict[str, Any]], Sequence[Any]],
    pair_sim: Callable[[Any, Any], float],
    threshold: float,
) -> Optional[Dict[str, Any]]:
    """DTW-align two rollouts on a per-frame cardinality-aware soft-F1 matrix.

    Cells use :func:`_soft_f1_cell` (bug #2), and jointly-empty frame pairs are
    marked non-informative so the DTW headline can't be padded by empty↔empty
    alignments (bug #7).
    """
    m, n = len(pred_frames), len(gt_frames)
    if n == 0:
        return None  # no GT rollout → skip (mirrors direct mode)
    if m == 0:
        # GT exists, prediction produced nothing → hard zero.
        return {"dtw_similarity": 0.0, "dtw_distance": 1.0,
                "aligned_precision": 0.0, "aligned_recall": 0.0,
                "aligned_f1": 0.0, "warp_amount": None, "path_len": 0,
                "n_frames_pred": 0, "n_frames_gt": n}
    from anticipation.evaluation import dtw as _dtw
    P = [items_fn(f) for f in pred_frames]
    G = [items_fn(f) for f in gt_frames]
    if not any(P) and not any(G):
        # Sparse channel (e.g. edge_deltas) entirely absent on both sides →
        # excluded, exactly as direct mode returns None.  Otherwise every cell
        # is empty↔empty = 1.0 and the channel spuriously scores 1.0.
        return None
    S = [[_soft_f1_cell(P[i], G[j], pair_sim) for j in range(n)]
         for i in range(m)]
    return _dtw.dtw_path_scores(
        S, threshold,
        p_nonempty=[bool(x) for x in P],
        g_nonempty=[bool(x) for x in G])


def score_interactions_dtw(pred: GlobalPrediction, gt: GlobalPrediction,
                           ts: TextSimilarity, threshold: float,
                           gate: float = 0.0) -> Optional[Dict[str, Any]]:
    return _dtw_over_frames(
        pred.interaction_anticipation.frames or [],
        gt.interaction_anticipation.frames or [],
        _interaction_items,
        lambda p, g: interaction_tuple_sim(p, g, ts, gate),
        threshold,
    )


def score_scene_graphs_dtw(pred: GlobalPrediction, gt: GlobalPrediction,
                           ts: TextSimilarity, threshold: float,
                           gate: float = 0.0) -> Dict[str, Any]:
    pred_frames = pred.scene_graph_anticipation.frames or []
    gt_frames = gt.scene_graph_anticipation.frames or []
    return {
        "node": _dtw_over_frames(pred_frames, gt_frames, _sg_node_items,
                                 ts.sim, threshold),
        "triplet": _dtw_over_frames(pred_frames, gt_frames, _sg_edge_items,
                                    lambda p, g: triplet_sim(p, g, ts, gate), threshold),
        "delta": _dtw_over_frames(pred_frames, gt_frames, _sg_delta_items,
                                  lambda p, g: delta_sim(p, g, ts, gate), threshold),
    }


# ──────────────────────────────────────────────────────────────────────
# Combined per-segment scoring
# ──────────────────────────────────────────────────────────────────────

TASKS = ("event", "interaction", "scene_graph")
EVAL_SETTINGS = ("direct", "dtw")
#: Scoring contract version — bump on any change that alters numbers.
#: 2.1: safe-by-default gating (all GT slots), delta in the scene-graph
#: headline + change exact-match, max-cardinality no-scipy fallback.
#: 2.2: DTW excludes a fully-absent sparse channel (no phantom delta=1.0);
#: aggregation groups by horizon so multi-horizon can't exceed 1.0.
SCORER_VERSION = "2.2"


def _gather_texts(gp: GlobalPrediction) -> List[str]:
    """Every string this scorer may embed for one GlobalPrediction.

    Edge/delta endpoints are resolved to labels first, so the cache holds the
    labels actually compared (not the raw ``o1`` ids).
    """
    out: List[str] = [gp.event_prediction.event]
    for fr in gp.interaction_anticipation.frames or []:
        for t in fr.get("interactions") or []:
            if isinstance(t, dict):
                out.extend(t.get(s) for s in INTERACTION_SLOTS)
    for fr in gp.scene_graph_anticipation.frames or []:
        idm = node_id_map(fr)
        out.extend(node_label(n) for n in fr.get("nodes") or [])
        for e in fr.get("edges") or []:
            out.extend(edge_triplet(e, idm))
        for d in fr.get("edge_deltas") or []:
            out.extend(edge_delta_tuple(d, idm)[1:])   # subject, predicate, object
    return [t for t in out if _norm(t)]


def score_pair(
    pred_dict: Dict[str, Any],
    gt_dict: Dict[str, Any],
    ts: TextSimilarity,
    threshold: float = 0.5,
    tasks: Sequence[str] = TASKS,
    eval_setting: str = "direct",
    gate: float = 0.0,
) -> Dict[str, Any]:
    """Score one prediction JSON against its ground-truth JSON.

    Both dicts are normalized through ``GlobalPrediction.from_dict`` first,
    so tolerant coercion (bare-string events, missing slots, …) matches the
    rest of the pipeline.

    ``eval_setting``:
      * ``direct`` — frames aligned by index; interaction/scene-graph report
        per-frame F1 (macro over the rollout).
      * ``dtw`` — frames aligned by optimal time-warp; interaction/scene-graph
        report path-mean similarity + aligned-F1.
    The **event** task is identical in both settings (single sentence).
    ``overall`` is the unweighted mean of event similarity, the interaction
    headline, and the scene-graph headline (F1 for direct, dtw_similarity for
    dtw).
    """
    if eval_setting not in EVAL_SETTINGS:
        raise ValueError(f"Unknown eval_setting '{eval_setting}'")
    pred = GlobalPrediction.from_dict(pred_dict)
    gt = GlobalPrediction.from_dict(gt_dict)

    # One batched embedding pass over everything this pair can compare
    # (no-op on cached/lexical backends).
    ts.precompute(_gather_texts(pred) + _gather_texts(gt))

    out: Dict[str, Any] = {
        "video_id": pred.video_id or gt.video_id,
        "segment_id": pred.segment_id,
        "dataset": pred.dataset or gt.dataset,
        "mode": pred.mode,
        "vlm_model": pred.vlm_model,
        "threshold": threshold,
        "gate": gate,
        "eval_setting": eval_setting,
        "similarity_backend": ts.backend,
        "scorer_version": SCORER_VERSION,
    }
    overall_parts: List[float] = []

    if "event" in tasks:
        ev = score_event(pred, gt, ts)
        out["event"] = ev
        if ev.get("similarity") is not None:
            overall_parts.append(ev["similarity"])

    if "interaction" in tasks:
        if eval_setting == "dtw":
            ia = score_interactions_dtw(pred, gt, ts, threshold, gate)
            out["interaction"] = ia
            if ia and ia.get("dtw_similarity") is not None:
                overall_parts.append(ia["dtw_similarity"])
        else:
            ia = score_interactions(pred, gt, ts, threshold, gate)
            out["interaction"] = ia
            if ia.get("tuple_f1") is not None:
                overall_parts.append(ia["tuple_f1"])

    if "scene_graph" in tasks:
        if eval_setting == "dtw":
            sg = score_scene_graphs_dtw(pred, gt, ts, threshold, gate)
            out["scene_graph"] = sg
            # node + triplet + delta (delta only when the segment has any).
            sg_parts = [d["dtw_similarity"]
                        for d in (sg.get("node"), sg.get("triplet"), sg.get("delta"))
                        if d and d.get("dtw_similarity") is not None]
            if sg_parts:
                overall_parts.append(sum(sg_parts) / len(sg_parts))
        else:
            sg = score_scene_graphs(pred, gt, ts, threshold, gate)
            out["scene_graph"] = sg
            sg_parts = [v for v in (sg.get("node_f1"), sg.get("triplet_f1"),
                                    sg.get("delta_f1")) if v is not None]
            if sg_parts:
                overall_parts.append(sum(sg_parts) / len(sg_parts))

    out["overall"] = _mean(overall_parts)
    return out
