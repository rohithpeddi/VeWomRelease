"""
Global Prediction Schema — unified per-segment output for the anticipation
benchmark.

A single ``GlobalPrediction`` object is produced by **both** evaluation modes
(``zero_shot`` and ``model_tools``) and covers **all tasks**:

    Early Detection
        1. Mishap Recognition      → ``mishap``
    Textual Anticipation
        2. Event Prediction        → ``event_prediction``
        3. Interaction Anticipation→ ``interaction_anticipation``
        4. Scene Graph Anticipation→ ``scene_graph_anticipation``

The **ground-truth annotation files use the identical schema** (the sub-objects
are stored under ``annotations[segment_key]``), so prediction ↔ GT scoring is a
field-by-field comparison.  The canonical empty template is mirrored as a JSON
file at ``configs/templates/global_prediction_template.json`` (kept in sync via
:func:`global_template`).

Each task evaluator simply reads its sub-object, e.g. ``pred.mishap`` or
``pred.scene_graph_anticipation``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


def _coerce_bool(val: Any) -> Optional[bool]:
    """Safely coerce a value to ``bool`` or ``None``.

    VLM JSON outputs may return ``"false"``, ``"true"``, ``0``, ``1``, or
    ``None`` for boolean fields.  ``bool("false") == True`` in Python, which
    silently produces wrong predictions.  This helper normalises all common
    representations.
    """
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "yes", "1"):
            return True
        if low in ("false", "no", "0", ""):
            return False
    # Unknown type — fall back to Python truthiness with a warning.
    return bool(val)


def _coerce_float(val: Any, default: float = 0.0) -> float:
    """Safely coerce a value to ``float``.

    VLM JSON outputs may return numbers, numeric strings (``"0.8"``),
    percentages (``"80%"``), or qualitative words (``"high"``).  A bare
    ``float(val)`` raises ``ValueError`` on the latter and kills the whole
    segment, so parse tolerantly and fall back to *default*.
    """
    if val is None:
        return default
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        s = val.strip().lower()
        is_pct = s.endswith("%")
        s = s.rstrip("%").strip()
        try:
            f = float(s)
        except ValueError:
            return {
                "very high": 0.95, "high": 0.9, "medium": 0.5,
                "moderate": 0.5, "low": 0.25, "very low": 0.1,
            }.get(s, default)
        return f / 100.0 if is_pct else f
    return default


# ──────────────────────────────────────────────────────────────────────
# Task 1 — Mishap Recognition  (Early Detection)
# ──────────────────────────────────────────────────────────────────────


@dataclass
class MishapPrediction:
    """Anticipated mishap/error.

    ``mishap_description`` is intentionally rich free-form text so it can be
    reused by downstream tasks (e.g. conditioning a generator or an event
    prediction).  ``will_fail`` is the binary head used for recognition
    accuracy; ``mishap_type`` is a coarse category (open-vocabulary, or drawn
    from a dataset taxonomy such as CaptainCook error tags).
    """

    will_fail: Optional[bool] = None
    mishap_type: str = ""
    mishap_description: str = ""
    confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "MishapPrediction":
        d = d or {}
        return cls(
            will_fail=_coerce_bool(d.get("will_fail")),
            mishap_type=d.get("mishap_type") or "",
            mishap_description=d.get("mishap_description") or "",
            confidence=_coerce_float(d.get("confidence")),
        )



# ──────────────────────────────────────────────────────────────────────
# Task 2 — Event Prediction  (activity level)
# ──────────────────────────────────────────────────────────────────────


@dataclass
class EventPrediction:
    """Activity-level natural-language event description (cf. ``EventLabel``)."""

    event: str = ""
    time_horizon: str = "after PNR"
    confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "EventPrediction":
        # Some VLMs (e.g. Kimi) return the event prediction as a bare string
        # instead of an object — accept it as the event text rather than
        # failing the whole segment on `.get()`.
        if isinstance(d, str):
            return cls(event=d.strip())
        d = d or {}
        return cls(
            event=d.get("event", ""),
            time_horizon=d.get("time_horizon", "after PNR"),
            confidence=_coerce_float(d.get("confidence")),
        )


#: Geometry keys stripped from ANTICIPATED scene-graph nodes.  Future frames
#: cannot be localized, so predicted bboxes are noise — they bloat the VLM
#: response (max_tokens truncation risk) and the autoregressive prev-graph
#: context.  Only objects + relations are scored.  Ground-truth graphs (the
#: hosted model sees the real frames) keep their bboxes.
NODE_GEOMETRY_KEYS = frozenset((
    "bbox", "box", "bboxes", "xyxy", "xywh", "polygon", "mask",
    "position", "coordinates",
))


def strip_node_geometry(nodes: Any) -> List[Any]:
    """Scene-graph nodes with geometry keys removed (see NODE_GEOMETRY_KEYS)."""
    if not isinstance(nodes, list):
        return []
    return [
        {k: v for k, v in n.items() if k not in NODE_GEOMETRY_KEYS}
        if isinstance(n, dict) else n
        for n in nodes
    ]


# ──────────────────────────────────────────────────────────────────────
# Task 4 — Interaction Anticipation  (atomic action, temporal)
# ──────────────────────────────────────────────────────────────────────

#: The slots of one atomic interaction tuple.
INTERACTION_SLOTS = (
    "verb", "primary_object", "tool_object",
    "destination", "state_change_type", "final_state",
)


def normalize_interaction(d: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """Coerce one interaction tuple to exactly the ``INTERACTION_SLOTS``."""
    d = d or {}
    return {s: str(d.get(s) or "").strip() for s in INTERACTION_SLOTS}


def compact_interaction_view(
    interaction: Optional[Dict[str, Any]], max_tuples: int = 12,
) -> Dict[str, Any]:
    """Prompt-sized view of a (possibly K-frame temporal) interaction result.

    The full temporal result serializes EVERY rollout frame — hundreds for
    long segments — which alone can overflow the model context window when a
    downstream prompt conditions on it (L3 conditions on L2; observed: 32k+
    token prompts).  This view keeps what the downstream level actually
    needs: the trajectory endpoints and the deduped set of distinct
    interaction tuples.

    Non-temporal shapes (no ``frames`` list) are already small and returned
    unchanged.
    """
    interaction = interaction or {}
    frames = interaction.get("frames")
    if not isinstance(frames, list) or not frames:
        return interaction

    def _tuples(fr: Any) -> List[Dict[str, Any]]:
        v = fr.get("interactions") if isinstance(fr, dict) else None
        return [t for t in v if isinstance(t, dict)] if isinstance(v, list) else []

    seen: Dict[str, Dict[str, Any]] = {}
    for fr in frames:
        for tup in _tuples(fr):
            key = "|".join(str(tup.get(k, "")) for k in INTERACTION_SLOTS[:4])
            seen.setdefault(key, tup)
    distinct = list(seen.values())
    view: Dict[str, Any] = {
        "fps": interaction.get("fps"),
        "n_frames": interaction.get("n_frames"),
        "interactions_at_start": _tuples(frames[0]),
        "interactions_at_end": _tuples(frames[-1]),
        "distinct_interactions": distinct[:max_tuples],
    }
    if len(distinct) > max_tuples:
        view["distinct_interactions_omitted"] = len(distinct) - max_tuples
    return view


def normalize_interactions(d: Optional[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Extract the interaction list from a frame dict.

    The only recognized shape is the multi-interaction one:
    ``{"interactions": [{verb, ...}, ...], ...}`` — the first entry is the
    primary/most salient interaction.  Flat tuples without an
    ``interactions`` list are NOT accepted; empty tuples (all slots blank)
    are dropped.
    """
    d = d or {}
    raw = d.get("interactions")
    if not isinstance(raw, list):
        return []
    out = [normalize_interaction(x) for x in raw if isinstance(x, dict)]
    return [x for x in out if any(x.values())]


@dataclass
class TemporalInteraction:
    """One interaction snapshot at a specific future timestamp.

    ``timestamp_sec`` is the offset **after the decision point** (e.g. 0.333
    for the first frame at 3 fps).  ``interactions`` holds ALL interactions
    at that moment — the first entry is the primary/most salient one, and
    additional entries capture concurrent (often unintended) interactions
    such as a substance spilling while the container is lifted.  The flat
    fields mirror ``interactions[0]`` so single-tuple scoring and older
    consumers keep working unchanged.
    """

    frame_index: int = 0
    timestamp_sec: float = 0.0
    interactions: List[Dict[str, Any]] = field(default_factory=list)
    # Flat mirror of interactions[0] — DERIVED, never read from input.
    verb: str = ""
    primary_object: str = ""
    tool_object: str = ""
    destination: str = ""
    state_change_type: str = ""
    final_state: str = ""
    confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "TemporalInteraction":
        d = d or {}
        inters = normalize_interactions(d)
        first = inters[0] if inters else {s: "" for s in INTERACTION_SLOTS}
        return cls(
            frame_index=int(_coerce_float(d.get("frame_index"))),
            timestamp_sec=_coerce_float(d.get("timestamp_sec")),
            interactions=inters,
            verb=first["verb"],
            primary_object=first["primary_object"],
            tool_object=first["tool_object"],
            destination=first["destination"],
            state_change_type=first["state_change_type"],
            final_state=first["final_state"],
            confidence=_coerce_float(d.get("confidence")),
        )


@dataclass
class InteractionPrediction:
    """Anticipated interaction — **temporal** (a future rollout at ``fps``).

    ``frames`` is the timestamped sequence of interaction snapshots from the
    decision point to the event end (length ``n_frames`` == K, at ``fps``).
    Each frame carries an ``interactions`` list (primary first, plus any
    concurrent/unintended interactions such as spills).  Top-level fields
    (``interactions``, ``verb``, ``primary_object``, …) mirror ``frames[0]``
    so single-step scoring and backward-compatible evaluation still work;
    ``confidence`` is the sequence-level aggregate.
    """

    fps: float = 3.0
    n_frames: int = 0
    frames: List[Dict[str, Any]] = field(default_factory=list)
    # DERIVED mirror of frames[0] for single-step scoring (never read from input)
    interactions: List[Dict[str, Any]] = field(default_factory=list)
    verb: str = ""
    primary_object: str = ""
    tool_object: str = ""
    destination: str = ""
    state_change_type: str = ""
    final_state: str = ""
    confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "InteractionPrediction":
        d = d or {}
        frames = [
            TemporalInteraction.from_dict(f).to_dict()
            for f in (d.get("frames", []) or [])
        ]
        # Top-level fields are a DERIVED mirror of frames[0] (never read from
        # the input dict) so they can't disagree with the frames sequence.
        first = frames[0] if frames else {}
        return cls(
            fps=_coerce_float(d.get("fps"), 3.0),
            n_frames=int(d.get("n_frames", len(frames)) or len(frames)),
            frames=frames,
            interactions=list(first.get("interactions", []) or []),
            verb=first.get("verb", ""),
            primary_object=first.get("primary_object", ""),
            tool_object=first.get("tool_object", ""),
            destination=first.get("destination", ""),
            state_change_type=first.get("state_change_type", ""),
            final_state=first.get("final_state", ""),
            confidence=_coerce_float(d.get("confidence")),
        )


# ──────────────────────────────────────────────────────────────────────
# Task 5 — Scene Graph Anticipation  (grounded)
# ──────────────────────────────────────────────────────────────────────


@dataclass
class TemporalSceneGraph:
    """One grounded scene graph at a specific future timestamp.

    ``timestamp_sec`` is the offset **after the PNR** (e.g. 0.333 for the first
    frame at 3 fps).  ``edge_deltas`` records relations that change relative to
    the previous timestep: ``{"change": "added|removed|changed", "subject",
    "predicate", "object"}``.
    """

    frame_index: int = 0
    timestamp_sec: float = 0.0
    nodes: List[Dict[str, Any]] = field(default_factory=list)
    edges: List[Dict[str, Any]] = field(default_factory=list)
    edge_deltas: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "TemporalSceneGraph":
        d = d or {}
        return cls(
            frame_index=int(_coerce_float(d.get("frame_index"))),
            timestamp_sec=_coerce_float(d.get("timestamp_sec")),
            nodes=list(d.get("nodes", []) or []),
            edges=list(d.get("edges", []) or []),
            edge_deltas=list(d.get("edge_deltas", []) or []),
            confidence=_coerce_float(d.get("confidence")),
        )


@dataclass
class SceneGraphPrediction:
    """Anticipated grounded scene graph — **temporal** (a 3-fps future rollout).

    ``frames`` is the timestamped sequence of graphs from PNR to event end
    (length ``n_frames`` == K, given by the dataset's future extent at ``fps``).
    ``nodes``/``edges`` mirror ``frames[0]`` so single-graph scoring/GT still
    work; ``confidence`` is the sequence-level aggregate.
    """

    fps: float = 3.0
    n_frames: int = 0
    frames: List[Dict[str, Any]] = field(default_factory=list)
    nodes: List[Dict[str, Any]] = field(default_factory=list)
    edges: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "SceneGraphPrediction":
        d = d or {}
        frames = [
            TemporalSceneGraph.from_dict(f).to_dict()
            for f in (d.get("frames", []) or [])
        ]
        # Mirror the first future frame into nodes/edges for single-graph scoring.
        first = frames[0] if frames else {}
        nodes = list(d.get("nodes", first.get("nodes", [])) or [])
        edges = list(d.get("edges", first.get("edges", [])) or [])
        return cls(
            fps=_coerce_float(d.get("fps"), 3.0),
            n_frames=int(d.get("n_frames", len(frames)) or len(frames)),
            frames=frames,
            nodes=nodes,
            edges=edges,
            confidence=_coerce_float(d.get("confidence")),
        )


# ──────────────────────────────────────────────────────────────────────
# Combined global object
# ──────────────────────────────────────────────────────────────────────


@dataclass
class GlobalPrediction:
    """Unified per-segment prediction (or ground-truth) object.

    Provenance fields (``mode``, ``tools_used``, ``stage_context``,
    ``reasoning``, ``raw_response``) are populated only where relevant; for
    ground-truth files they are typically left empty.
    """

    # Identity
    video_id: str = ""
    segment_id: int = 0
    dataset: str = ""
    horizon: str = ""

    # Provenance
    mode: str = ""            # "zero_shot" | "model_tools" | "" (for GT)
    vlm_model: str = ""

    # Task sub-objects
    mishap: MishapPrediction = field(default_factory=MishapPrediction)
    event_prediction: EventPrediction = field(default_factory=EventPrediction)
    interaction_anticipation: InteractionPrediction = field(
        default_factory=InteractionPrediction
    )
    scene_graph_anticipation: SceneGraphPrediction = field(
        default_factory=SceneGraphPrediction
    )

    # Optional reasoning / tool trace
    reasoning: str = ""
    tools_used: List[str] = field(default_factory=list)
    stage_context: Dict[str, Any] = field(default_factory=dict)
    raw_response: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "video_id": self.video_id,
            "segment_id": self.segment_id,
            "dataset": self.dataset,
            "horizon": self.horizon,
            "mode": self.mode,
            "vlm_model": self.vlm_model,
            "mishap": self.mishap.to_dict(),
            "event_prediction": self.event_prediction.to_dict(),
            "interaction_anticipation": self.interaction_anticipation.to_dict(),
            "scene_graph_anticipation": self.scene_graph_anticipation.to_dict(),
            "reasoning": self.reasoning,
            "tools_used": self.tools_used,
            "stage_context": self.stage_context,
            "raw_response": self.raw_response,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GlobalPrediction":
        d = d or {}
        return cls(
            video_id=d.get("video_id", ""),
            segment_id=int(d.get("segment_id", 0) or 0),
            dataset=d.get("dataset", ""),
            horizon=d.get("horizon", ""),
            mode=d.get("mode", ""),
            vlm_model=d.get("vlm_model", ""),
            mishap=MishapPrediction.from_dict(d.get("mishap")),
            event_prediction=EventPrediction.from_dict(
                d.get("event_prediction")
            ),
            interaction_anticipation=InteractionPrediction.from_dict(
                d.get("interaction_anticipation")
            ),
            scene_graph_anticipation=SceneGraphPrediction.from_dict(
                d.get("scene_graph_anticipation")
            ),
            reasoning=d.get("reasoning", ""),
            tools_used=list(d.get("tools_used", []) or []),
            stage_context=dict(d.get("stage_context", {}) or {}),
            raw_response=d.get("raw_response", ""),
        )


# ──────────────────────────────────────────────────────────────────────
# Template helpers
# ──────────────────────────────────────────────────────────────────────

#: Ordered list of the five task sub-object keys.
TASK_KEYS: List[str] = [
    "mishap",
    "event_prediction",
    "interaction_anticipation",
    "scene_graph_anticipation",
]

#: Mapping from a benchmark task name to its global sub-object key.
TASK_NAME_TO_KEY: Dict[str, str] = {
    "mishap": "mishap",
    "event": "event_prediction",
    "interaction": "interaction_anticipation",
    "scene_graph": "scene_graph_anticipation",
}


def global_template() -> Dict[str, Any]:
    """Return the canonical empty ``GlobalPrediction`` as a plain dict.

    This is the single source of truth for
    ``configs/templates/global_prediction_template.json``.
    """
    return GlobalPrediction().to_dict()


def extract_task(pred: Dict[str, Any], task_name: str) -> Dict[str, Any]:
    """Extract one task's sub-object from a global prediction dict.

    Parameters
    ----------
    pred : dict
        A serialized ``GlobalPrediction``.
    task_name : str
        One of ``mishap``, ``event``, ``interaction``,
        ``scene_graph``.
    """
    key = TASK_NAME_TO_KEY.get(task_name)
    if key is None:
        raise ValueError(
            f"Unknown task '{task_name}'. "
            f"Available: {list(TASK_NAME_TO_KEY)}"
        )
    return pred.get(key, {})
