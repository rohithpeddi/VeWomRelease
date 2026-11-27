"""
Anticipation pipeline configuration.

Thin, typed accessor over the ``scripts.anticipation`` block of the active
benchmark config (see ``configs/anticipation/config_pragya.yaml``).  Every
path and parameter used by the staged + zero-shot pipelines is resolved here,
so **no path is hardcoded in pipeline code**.

Usage::

    from configs import set_config_path
    from anticipation.config import AnticipationConfig

    set_config_path("configs/anticipation/config_pragya.yaml")
    cfg = AnticipationConfig.load()

    cfg.vlm_models            # list[str]
    cfg.frames.pre_pnr_fps    # float
    cfg.pnr_annotations("oops")
    cfg.output_root()         # Path
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from configs import load_base_config, get_output_dir


def _coerce_cfg_bool(val: Any, default: bool = False) -> bool:
    """Coerce a YAML config value to ``bool`` safely.

    ``bool("false")`` is ``True`` in Python, which silently mis-parses YAML
    string values.  This helper normalises ``"false"``/``"true"`` strings.
    """
    if val is None:
        return default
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
    return default

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_path(p: str) -> Path:
    """Resolve *p* against the project root unless absolute; expand ``~``."""
    path = Path(p).expanduser()
    if not path.is_absolute():
        path = _PROJECT_ROOT / path
    return path


@dataclass
class FrameConfig:
    """Frame sampling configuration for VideoContext clips.

    Input videos are pre-PNR trimmed (context clips), so the sampling
    strategy is: uniform spread across the first part of the video,
    dense near the end (where the decision point is).

    Frame count is **uncapped** — driven purely by ``dense_tail_fraction ×
    duration × pre_pnr_fps``, with only ``pre_pnr_min_frames`` as a floor.
    All sampled frames are used by the pipeline.

    When total frames exceed ``max_frames_per_query``, the pipeline processes
    earlier batches via VLM summarization and passes only the last batch
    (containing the decision-point frames) + accumulated text summaries
    to the main detection/anticipation query.
    """
    uniform_fraction: float = 0.3        # fraction of total for uniform region
    dense_tail_fraction: float = 0.3     # last N% of video gets dense sampling
    pre_pnr_min_frames: int = 4          # minimum frame count floor
    pre_pnr_fps: float = 10.0            # fps for the dense region → drives frame count
    max_edge: int = 384                  # max pixel dimension for extracted frames
    max_frames_per_query: int = 16       # batch threshold (vLLM image limit per prompt)
    sampling_fps: Optional[float] = 5.0  # Optional FPS override for uniform sampling

    def __post_init__(self) -> None:
        """Validate and clamp parameters to safe ranges."""
        # uniform_fraction ∈ (0, 1) — avoids division by zero in
        # sample_timestamps: n_raw = round(n / (1 - uniform_fraction)).
        if self.uniform_fraction <= 0.0 or self.uniform_fraction >= 1.0:
            import logging
            logging.getLogger(__name__).warning(
                "FrameConfig.uniform_fraction=%.3f out of (0,1), clamping to 0.3",
                self.uniform_fraction,
            )
            object.__setattr__(self, "uniform_fraction", 0.3)
        # dense_tail_fraction ∈ (0, 1).
        if self.dense_tail_fraction <= 0.0 or self.dense_tail_fraction >= 1.0:
            import logging
            logging.getLogger(__name__).warning(
                "FrameConfig.dense_tail_fraction=%.3f out of (0,1), clamping to 0.3",
                self.dense_tail_fraction,
            )
            object.__setattr__(self, "dense_tail_fraction", 0.3)
        # At least 1 frame per query.
        if self.max_frames_per_query < 1:
            object.__setattr__(self, "max_frames_per_query", 1)
        # Floor is meaningful only if >= 1.
        if self.pre_pnr_min_frames < 1:
            object.__setattr__(self, "pre_pnr_min_frames", 1)
        # Validate sampling_fps if set.
        if self.sampling_fps is not None and self.sampling_fps <= 0.0:
            import logging
            logging.getLogger(__name__).warning(
                "FrameConfig.sampling_fps=%.3f must be > 0, setting to None",
                self.sampling_fps,
            )
            object.__setattr__(self, "sampling_fps", None)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FrameConfig":
        d = d or {}
        if "sampling_fps" in d:
            val = d["sampling_fps"]
            sampling_fps = float(val) if val is not None else None
        else:
            sampling_fps = 3.0

        return cls(
            uniform_fraction=float(d.get("uniform_fraction", 0.3)),
            dense_tail_fraction=float(d.get("dense_tail_fraction", 0.3)),
            pre_pnr_min_frames=int(d.get("pre_pnr_min_frames", 4)),
            pre_pnr_fps=float(d.get("pre_pnr_fps", 10.0)),
            max_edge=int(d.get("max_edge", 384)),
            max_frames_per_query=int(d.get("max_frames_per_query", 16)),
            sampling_fps=sampling_fps,
        )


@dataclass
class DetectionConfig:
    """Early Detection (Part 1) staged-pipeline controls (s0–s3)."""

    stages: List[str] = field(default_factory=lambda: ["s1", "s2", "s3"])
    reflection_confidence_threshold: float = 0.5
    reflection_trigger_statuses: List[str] = field(
        default_factory=lambda: ["Normal", "Insufficient"]
    )
    tool_target_frames_back: int = 6
    # "all"      → stage-3 reflection receives EVERY precomputed tool's summary
    #              (no tool-selection VLM call — one query saved per segment).
    # "selected" → legacy behaviour: the model picks 1-2 tools first.
    tool_scope: str = "all"
    # Cap on the serialized tool_data injected into the reflection prompt.
    tool_data_max_chars: int = 6000
    # Deprecated: stage 3 now derives the decision-point frame index from the
    # context clip's own frame count + native fps (see
    # detection_pipeline / tools_io.end_target_frames), so no fixed fps is
    # assumed. Kept for config back-compat; no longer read.
    tool_assumed_fps: float = 30.0

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DetectionConfig":
        d = d or {}
        return cls(
            stages=list(d.get("stages", ["s1", "s2", "s3"])),
            reflection_confidence_threshold=float(
                d.get("reflection_confidence_threshold", 0.5)
            ),
            reflection_trigger_statuses=list(
                d.get("reflection_trigger_statuses", ["Normal", "Insufficient"])
            ),
            tool_target_frames_back=int(d.get("tool_target_frames_back", 6)),
            tool_assumed_fps=float(d.get("tool_assumed_fps", 30.0)),
            tool_scope=str(d.get("tool_scope", "all")),
            tool_data_max_chars=int(d.get("tool_data_max_chars", 6000)),
        )


@dataclass
class TemporalRolloutConfig:
    """Temporal rollout controls for interaction (L2) and scene-graph (L3).

    Both L2 and L3 predict autoregressive sequences at ``fps`` from the
    decision point to the event end.  ``K`` (the number of steps) is an
    **input**, not a prediction: derived from the segment's future extent
    (``k_source``), capped at ``max_graphs``.  ``default_horizon_sec`` is the
    fallback extent when the segment end is unknown (e.g. annotation
    ``end == -1``).
    """

    enabled: bool = True
    fps: float = 3.0
    k_source: str = "video_duration"   # video_duration | fixed
    max_graphs: int = 30
    default_horizon_sec: float = 1.0
    fixed_k: int = 3                    # used when k_source == "fixed"
    rollout: str = "autoregressive"    # only autoregressive is implemented
    temporal_consistency_check: bool = True

    def __post_init__(self) -> None:
        """Validate ranges and reject dead option values loudly.

        ``rollout: joint`` and ``k_source: gt_graph_count`` were parsed but
        never implemented — silently accepting them made the config lie about
        behaviour.  They now warn and normalize to the implemented values.
        """
        import logging
        log = logging.getLogger(__name__)
        if self.fps <= 0.0:
            log.warning("temporal.fps=%.3f must be > 0 — using 3.0.", self.fps)
            object.__setattr__(self, "fps", 3.0)
        if self.max_graphs < 1:
            log.warning("temporal.max_graphs=%d must be >= 1 — using 1.",
                        self.max_graphs)
            object.__setattr__(self, "max_graphs", 1)
        if self.fixed_k < 1:
            object.__setattr__(self, "fixed_k", 1)
        if self.rollout != "autoregressive":
            log.warning("temporal.rollout=%r is not implemented — only "
                        "'autoregressive' exists; using it.", self.rollout)
            object.__setattr__(self, "rollout", "autoregressive")
        if self.k_source not in ("video_duration", "fixed"):
            log.warning("temporal.k_source=%r is not implemented "
                        "('gt_graph_count' never was) — using "
                        "'video_duration'.", self.k_source)
            object.__setattr__(self, "k_source", "video_duration")

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TemporalRolloutConfig":
        d = d or {}
        return cls(
            enabled=_coerce_cfg_bool(d.get("enabled", True), default=True),
            fps=float(d.get("fps", 3.0)),
            k_source=str(d.get("k_source", "video_duration")),
            max_graphs=int(d.get("max_graphs", 30)),
            default_horizon_sec=float(d.get("default_horizon_sec", 1.0)),
            fixed_k=int(d.get("fixed_k", 3)),
            rollout=str(d.get("rollout", "autoregressive")),
            temporal_consistency_check=_coerce_cfg_bool(d.get("temporal_consistency_check", True), default=True),
        )


# Backward-compat alias
SceneGraphTemporalConfig = TemporalRolloutConfig


@dataclass
class ForecastConfig:
    """Anticipation (Part 2) hierarchical-forecast controls.

    ``levels`` runs coarse→fine; drop one to skip it. ``require_detection`` /
    ``run_detection_if_missing`` govern the dependency on the detection cache.
    ``temporal`` holds the shared temporal-rollout settings for L2 and L3.
    """

    levels: List[str] = field(
        default_factory=lambda: ["event", "interaction", "scene_graph"]
    )
    require_detection: bool = True
    run_detection_if_missing: bool = False
    temporal: TemporalRolloutConfig = field(
        default_factory=TemporalRolloutConfig
    )
    # Feed ALL precomputed perception-tool summaries (from the PNR-truncated
    # context tool cache) + the tool-usage guide into every level's context.
    use_tool_context: bool = True
    tool_frames_back: int = 6      # frames back from the decision point to summarize
    # Cap on the serialized evidence injected per query.  Oversized tool
    # summaries are truncated — unbounded evidence bloats every prompt and
    # degrades small VLMs' JSON-format compliance.
    tool_evidence_max_chars: int = 4000
    # Agentic drill-down: after seeing the distilled overview, the model may
    # request the COMPLETE summaries for the tools it deems decision-critical
    # (one extra VLM call per segment).  The requested tools' full data is
    # then injected alongside the distilled overview into every level query.
    tool_detail_enabled: bool = True
    tool_detail_max_tools: int = 3
    tool_detail_max_chars: int = 8000

    @property
    def scene_graph(self) -> TemporalRolloutConfig:
        """Deprecated alias — use ``temporal`` instead."""
        return self.temporal

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ForecastConfig":
        d = d or {}
        # Accept both 'temporal' and the legacy 'scene_graph' key.
        temporal_d = d.get("temporal", d.get("scene_graph", {}))
        return cls(
            levels=list(d.get("levels", ["event", "interaction", "scene_graph"])),
            require_detection=_coerce_cfg_bool(d.get("require_detection", True), default=True),
            run_detection_if_missing=_coerce_cfg_bool(d.get("run_detection_if_missing", False), default=False),
            temporal=TemporalRolloutConfig.from_dict(temporal_d),
            use_tool_context=_coerce_cfg_bool(d.get("use_tool_context", True), default=True),
            tool_frames_back=int(d.get("tool_frames_back", 6)),
            tool_evidence_max_chars=int(d.get("tool_evidence_max_chars", 4000)),
            tool_detail_enabled=_coerce_cfg_bool(d.get("tool_detail_enabled", True), default=True),
            tool_detail_max_tools=max(0, int(d.get("tool_detail_max_tools", 3))),
            tool_detail_max_chars=int(d.get("tool_detail_max_chars", 8000)),
        )



@dataclass
class TimestampsConfig:
    """Shared post-PNR timestamp-spec settings.

    Governs how ``scripts/build_timestamp_spec.py`` derives the frozen
    per-segment timestamps and where the spec files live. When ``use`` is
    True, the forecast predictors and ground-truth generator prefer the spec
    file (over on-the-fly derivation) so their outputs share identical
    timestamps.
    """

    spec_dir: Optional[str] = None
    fps: float = 3.0
    extent_source: str = "auto"        # auto | annotation_end | video_end | fixed
    default_horizon_sec: float = 1.0
    fixed_horizon_sec: float = 3.0
    max_horizon_sec: Optional[float] = None   # None → full window (no clamp)
    max_frames: Optional[int] = None          # None → full window (no cap)
    use: bool = True

    @staticmethod
    def _opt_float(v: Any) -> Optional[float]:
        return None if v is None else float(v)

    @staticmethod
    def _opt_int(v: Any) -> Optional[int]:
        return None if v is None else int(v)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TimestampsConfig":
        d = d or {}
        return cls(
            spec_dir=d.get("spec_dir"),
            fps=float(d.get("fps", 3.0)),
            extent_source=str(d.get("extent_source", "auto")),
            default_horizon_sec=float(d.get("default_horizon_sec", 1.0)),
            fixed_horizon_sec=float(d.get("fixed_horizon_sec", 3.0)),
            max_horizon_sec=cls._opt_float(d.get("max_horizon_sec")),
            max_frames=cls._opt_int(d.get("max_frames")),
            use=_coerce_cfg_bool(d.get("use", True), default=True),
        )


@dataclass
class CacheConfig:
    """ThinkingCache settings (the per-video reasoning blackboard)."""

    enabled: bool = True
    root: Optional[str] = None       # None → beside tool_cache_root
    persist: bool = True

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CacheConfig":
        d = d or {}
        return cls(
            enabled=_coerce_cfg_bool(d.get("enabled", True), default=True),
            root=d.get("root"),
            persist=_coerce_cfg_bool(d.get("persist", True), default=True),
        )


@dataclass
class ConfidenceConfig:
    """Grounded confidence-estimation settings for the zero-shot pipeline.

    ``logit`` adds per-field confidence from the canonical generation's token
    logprobs (cheap — one extra ``logprobs`` flag).  ``sampling`` adds
    self-consistency confidence from ``k`` extra generations (``k``× cost).
    ``w_logit`` / ``w_sampling`` weight the two when both are present.
    """

    logit: bool = False
    sampling: bool = False
    k: int = 5
    temperature: float = 0.7
    top_p: float = 0.95
    w_logit: float = 0.5
    w_sampling: float = 0.5
    override_field_confidence: bool = True  # write combined into sub-object .confidence

    def __post_init__(self) -> None:
        """Clamp parameters to sane ranges (warn on out-of-range values)."""
        import logging
        log = logging.getLogger(__name__)
        if self.k < 1:
            log.warning("confidence.k=%d must be >= 1 — using 1.", self.k)
            object.__setattr__(self, "k", 1)
        if not (0.0 < self.temperature <= 2.0):
            log.warning("confidence.temperature=%.3f out of (0, 2] — using 0.7.",
                        self.temperature)
            object.__setattr__(self, "temperature", 0.7)
        if not (0.0 < self.top_p <= 1.0):
            log.warning("confidence.top_p=%.3f out of (0, 1] — using 0.95.",
                        self.top_p)
            object.__setattr__(self, "top_p", 0.95)
        if self.w_logit < 0.0 or self.w_sampling < 0.0:
            log.warning("confidence weights must be >= 0 (w_logit=%.3f, "
                        "w_sampling=%.3f) — using 0.5/0.5.",
                        self.w_logit, self.w_sampling)
            object.__setattr__(self, "w_logit", 0.5)
            object.__setattr__(self, "w_sampling", 0.5)
        elif self.w_logit == 0.0 and self.w_sampling == 0.0:
            log.warning("confidence weights are both 0 — using 0.5/0.5.")
            object.__setattr__(self, "w_logit", 0.5)
            object.__setattr__(self, "w_sampling", 0.5)

    @property
    def enabled(self) -> bool:
        return self.logit or self.sampling

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ConfidenceConfig":
        d = d or {}
        return cls(
            logit=_coerce_cfg_bool(d.get("logit", False)),
            sampling=_coerce_cfg_bool(d.get("sampling", False)),
            k=int(d.get("k", 5)),
            temperature=float(d.get("temperature", 0.7)),
            top_p=float(d.get("top_p", 0.95)),
            w_logit=float(d.get("w_logit", 0.5)),
            w_sampling=float(d.get("w_sampling", 0.5)),
            override_field_confidence=_coerce_cfg_bool(d.get("override_field_confidence", True), default=True),
        )


@dataclass
class SinglePassConfig:
    """Zero-Shot single-pass anticipation controls (singlepass_pipeline.py).

    One prompt asks for the complete prediction in one JSON generation; the
    rollout is emitted in ``window``-sized timestamp windows so long
    captaincook rollouts fit the generation budget.  ``max_new_tokens``
    overrides the runner's global budget while this mode runs.
    """

    window: int = 24
    max_new_tokens: int = 8192
    max_windows: int = 32

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SinglePassConfig":
        d = d or {}
        return cls(
            window=max(1, int(d.get("window", 24))),
            max_new_tokens=int(d.get("max_new_tokens", 8192)),
            max_windows=max(1, int(d.get("max_windows", 32))),
        )


@dataclass
class RefineConfig:
    """Iterative estimate→verify→refine loop for the staged textual tasks (s4).

    Each task is estimated, then its confidence is measured (a P(True)
    self-verification probe for the logit signal, plus optional sampling
    agreement).  If confidence is below ``threshold`` the model is re-prompted
    with its own previous answer and a critique, up to ``max_iters`` times; the
    highest-confidence estimate across iterations is kept.
    """

    enabled: bool = False               # loop >1 iteration; if False, single pass
    max_iters: int = 3
    threshold: float = 0.6
    verify: bool = True                 # P(True) probe → logit-grounded signal
    critique: bool = True               # ask the model what to fix before refining
    replan: bool = True                 # REPLAN: revise the plan after a critique
    tasks: List[str] = field(
        default_factory=lambda: ["event", "interaction", "scene_graph"]
    )

    def __post_init__(self) -> None:
        """Clamp parameters to sane ranges (warn on out-of-range values)."""
        import logging
        log = logging.getLogger(__name__)
        if self.max_iters < 1:
            log.warning("refine.max_iters=%d must be >= 1 — using 1.",
                        self.max_iters)
            object.__setattr__(self, "max_iters", 1)
        if not (0.0 <= self.threshold <= 1.0):
            log.warning("refine.threshold=%.3f out of [0, 1] — using 0.6.",
                        self.threshold)
            object.__setattr__(self, "threshold", 0.6)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RefineConfig":
        d = d or {}
        return cls(
            enabled=_coerce_cfg_bool(d.get("enabled", False)),
            max_iters=int(d.get("max_iters", 3)),
            threshold=float(d.get("threshold", 0.6)),
            verify=_coerce_cfg_bool(d.get("verify", True), default=True),
            critique=_coerce_cfg_bool(d.get("critique", True), default=True),
            replan=_coerce_cfg_bool(d.get("replan", True), default=True),
            tasks=list(d.get("tasks", ["event", "interaction", "scene_graph"])),
        )


@dataclass
class ParallelConfig:
    """Concurrent segment processing over one shared vLLM engine.

    ``num_workers > 1`` runs that many segments concurrently; their VLM
    queries are coalesced by the :class:`~anticipation.common.batch_gateway.
    BatchGateway` into batched vLLM calls (continuous batching), which is
    where the speedup comes from.  Only effective on the vLLM backend —
    transformers models fall back to sequential processing.
    """

    num_workers: int = 1
    batch_window_ms: int = 30   # wait for concurrent requests to join a batch
    max_batch: int = 16         # max requests per batched backend call

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ParallelConfig":
        d = d or {}
        return cls(
            num_workers=max(1, int(d.get("num_workers", 1))),
            batch_window_ms=max(0, int(d.get("batch_window_ms", 30))),
            max_batch=max(1, int(d.get("max_batch", 16))),
        )


@dataclass
class AnticipationConfig:
    """Resolved configuration for the anticipation pipelines."""

    modes: List[str]
    datasets: List[str]
    tasks: List[str]
    horizons: List[str]
    vlm_models: List[str]
    vlm_device: str
    max_new_tokens: int
    skip_existing: bool
    # "exists"      → skip any existing output file (legacy opt-out).
    # "fingerprint" → additionally require the stored provenance fingerprint
    #                 to match the current prompts+config; mismatching or
    #                 pre-fingerprint files are REGENERATED. Also enabled by
    #                 the --regenerate-stale CLI flag.
    skip_existing_policy: str
    max_segments: Optional[int]
    shard: Optional[str]
    dry_run: bool
    frames: FrameConfig
    detection: DetectionConfig
    forecast: ForecastConfig
    timestamps: TimestampsConfig
    cache: CacheConfig
    confidence: ConfidenceConfig
    refine: RefineConfig
    parallel: ParallelConfig
    single_pass: SinglePassConfig
    # Machine-specific VLM engine overrides, keyed by model key (plus the
    # special "_all" key applied to every model).  Each value has the shape
    # of a perception.yaml model entry ({engine, vllm_kwargs, sampling}) and
    # is deep-merged over it at load time — so per-GPU tuning
    # (gpu_memory_utilization, max_model_len, limit_mm_per_prompt, …) lives
    # in the system config (config_utd vs config_pragya), never in code and
    # never in the shared perception.yaml.
    vlm_overrides: Dict[str, Any]
    _paths: Dict[str, Any]

    # ── Construction ─────────────────────────────────────────────────
    @classmethod
    def load(cls) -> "AnticipationConfig":
        """Load from the active base config's ``scripts.anticipation`` block."""
        base = load_base_config()
        block = base.get("scripts", {}).get("anticipation", {})
        if not block:
            raise KeyError(
                "No 'scripts.anticipation' block in the active config. "
                "Pass --config configs/anticipation/config_pragya.yaml "
                "(or a child of it)."
            )
        return cls(
            modes=list(block.get("modes", ["zero_shot", "agent"])),
            datasets=list(block.get("datasets", [])),
            tasks=list(block.get("tasks", [])),
            horizons=list(block.get("horizons", ["early"])),
            vlm_models=list(block.get("vlm_models", [])),
            vlm_device=str(block.get("vlm_device", "cuda:0")),
            max_new_tokens=int(block.get("max_new_tokens", 2048)),
            skip_existing=_coerce_cfg_bool(block.get("skip_existing", True), default=True),
            skip_existing_policy=cls._validated_skip_policy(
                block.get("skip_existing_policy", "fingerprint")),
            max_segments=block.get("max_segments"),
            shard=block.get("shard"),
            dry_run=_coerce_cfg_bool(block.get("dry_run", False)),
            frames=FrameConfig.from_dict(block.get("frames", {})),
            detection=DetectionConfig.from_dict(
                # accept the legacy `staged:` key as a fallback
                block.get("detection", block.get("staged", {}))
            ),
            forecast=ForecastConfig.from_dict(block.get("forecast", {})),
            timestamps=TimestampsConfig.from_dict(block.get("timestamps", {})),
            cache=CacheConfig.from_dict(block.get("cache", {})),
            confidence=ConfidenceConfig.from_dict(block.get("confidence", {})),
            refine=RefineConfig.from_dict(block.get("refine", {})),
            parallel=ParallelConfig.from_dict(block.get("parallel", {})),
            single_pass=SinglePassConfig.from_dict(block.get("single_pass", {})),
            vlm_overrides=dict(block.get("vlm_overrides", {}) or {}),
            _paths=dict(block.get("paths", {}) or {}),
        )

    @staticmethod
    def _validated_skip_policy(val: Any) -> str:
        policy = str(val or "fingerprint").strip().lower()
        if policy not in ("exists", "fingerprint"):
            import logging
            logging.getLogger(__name__).warning(
                "skip_existing_policy=%r unknown — using 'fingerprint'.", val)
            policy = "fingerprint"
        return policy

    def vlm_overrides_for(self, model: str) -> Dict[str, Any]:
        """Merged engine overrides for *model*: ``_all`` first, then the
        model-specific block on top.  Empty dict when nothing is configured."""
        from configs import deep_merge
        common = self.vlm_overrides.get("_all", {}) or {}
        specific = self.vlm_overrides.get(model, {}) or {}
        return deep_merge(common, specific)

    # ── Path accessors ───────────────────────────────────────────────
    def context_root(self, dataset: str) -> Path:
        """Directory of VideoContext clips (pre-PNR trimmed) for *dataset*.

        ``paths.context_root`` may be a single shared path (str) or a
        per-dataset mapping (dict).
        """
        cr = self._paths.get("context_root")
        if cr is None:
            raise KeyError(
                "No context_root configured. Set "
                "scripts.anticipation.paths.context_root in the config."
            )
        if isinstance(cr, dict):
            if dataset not in cr:
                raise KeyError(
                    f"No context_root for dataset '{dataset}' in config "
                    f"(scripts.anticipation.paths.context_root)."
                )
            return _resolve_path(cr[dataset])
        return _resolve_path(cr)

    def segments_root(self, dataset: str) -> Path:
        """Directory of segment videos for *dataset*.

        .. deprecated::
            Use :meth:`context_root` for anticipation/generation pipelines.
            ``segments_root`` is retained for the evaluation pipeline only.
        """
        sr = self._paths.get("segments_root")
        if sr is None:
            raise KeyError(
                "No segments_root configured.  For anticipation, use context_root."
            )
        if isinstance(sr, dict):
            if dataset not in sr:
                raise KeyError(
                    f"No segments_root for dataset '{dataset}' in config "
                    f"(scripts.anticipation.paths.segments_root)."
                )
            return _resolve_path(sr[dataset])
        return _resolve_path(sr)

    def tool_cache_root(self) -> Path:
        return _resolve_path(
            self._paths.get("tool_cache_root", "~/.cache/video_eval")
        )

    def context_tool_cache_root(self) -> Path:
        """Root of the **PNR-truncated** tool cache used by agent-mode s3.

        Built by ``scripts/create_context_tool_cache.py`` from
        :meth:`tool_cache_root`; each tool file holds only the frames up to
        the PNR (the context window), so reflection can never read post-PNR
        evidence.

        Raises
        ------
        ValueError
            When ``scripts.anticipation.paths.context_tool_cache_root`` is not
            configured.  We deliberately do **not** fall back to
            :meth:`tool_cache_root`: that root holds the full, non-truncated
            cache, so silently using it would leak post-PNR frames (the ground
            truth) into detection and anticipation.  Configure the path
            explicitly (point it at your ``VideoWorldOODContextCache``).
        """
        p = self._paths.get("context_tool_cache_root")
        if not p:
            raise ValueError(
                "scripts.anticipation.paths.context_tool_cache_root is not set. "
                "Refusing to fall back to tool_cache_root, which would leak "
                "post-PNR frames into detection/anticipation. Point "
                "context_tool_cache_root at your VideoWorldOODContextCache path "
                "(build it with scripts/create_context_tool_cache.py)."
            )
        return _resolve_path(p)

    def pnr_annotations(self, dataset: str) -> Path:
        ann = self._paths.get("pnr_annotations", {}) or {}
        if dataset not in ann:
            raise KeyError(
                f"No pnr_annotations path for dataset '{dataset}' in config "
                f"(scripts.anticipation.paths.pnr_annotations)."
            )
        return _resolve_path(ann[dataset])

    def output_root(self) -> Path:
        """Root for predictions: configured path or ``<output_dir>/anticipation``."""
        explicit = self._paths.get("output_dir")
        if explicit:
            return _resolve_path(explicit)
        return get_output_dir() / "anticipation"

    def timestamp_spec_dir(self) -> Path:
        """Directory holding the per-dataset timestamp-spec JSON files.

        Uses ``timestamps.spec_dir`` when set; otherwise
        ``<output_root>/timestamp_specs`` so specs live beside predictions.
        """
        if self.timestamps.spec_dir:
            return _resolve_path(self.timestamps.spec_dir)
        return self.output_root() / "timestamp_specs"

    def cache_root(self) -> Optional[Path]:
        """Resolved ThinkingCache root, or ``None`` when caching is disabled.

        Uses ``cache.root`` when set; otherwise defaults to the output directory
        so thinking caches live alongside prediction outputs.
        """
        if not self.cache.enabled:
            return None
        if self.cache.root:
            return _resolve_path(self.cache.root)
        return self.output_root()


    def shard_tuple(self) -> Optional[tuple]:
        """Parse ``shard`` ('id/total') into ``(id, total)`` or None."""
        if not self.shard:
            return None
        sid, total = str(self.shard).split("/")
        return int(sid), int(total)
