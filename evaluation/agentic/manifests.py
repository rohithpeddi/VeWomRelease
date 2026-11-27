"""
Vocabulary, phenomena, always_on and calibration manifests (§3.4, §5.1, Appendix A).

The YAML files under ``configs/evaluation/agentic_*.yaml`` are the single
source of what the Planner may name. This module loads them, exposes typed
specs, renders the prompt-facing manifests, and computes the manifest part
of ``evaluator_version`` (§6.3).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

import yaml

from evaluation.agentic.schema import CA, CONSTRUCTS, PP, RF, VQ, norm_construct

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs" / "evaluation"
PROMPT_DIR = REPO_ROOT / "configs" / "prompts" / "agentic"

VOCABULARY_FILE = "agentic_vocabulary.yaml"
PHENOMENA_FILE = "agentic_phenomena.yaml"
ALWAYS_ON_FILE = "agentic_always_on.yaml"
CALIBRATION_FILE = "agentic_calibration.yaml"
VALIDATION_FILE = "agentic_validation.yaml"
V4_FILE = "agentic_v4.yaml"                     # r4.0 reliability layer (§5a)
BANK_FILE = "agentic_calibration_bank.yaml"     # §5a.3
OUTCOME_FILE = "agentic_outcome_vocabulary.yaml"  # §5a.4
MANIFEST_FILES = (VOCABULARY_FILE, PHENOMENA_FILE, ALWAYS_ON_FILE, CALIBRATION_FILE, VALIDATION_FILE,
                  V4_FILE, BANK_FILE, OUTCOME_FILE)


@dataclass
class MetricSpec:
    name: str
    axis: str
    construct: Optional[str]
    sides: str = "both"
    scope: str = "global"
    temporal_support: str = "window"
    context_before_s: float = 0.0
    context_after_s: float = 0.0
    min_samples: int = 4
    alignment_policy: str = "frame"
    reports_timing: bool = False
    dependency_group_key: str = ""
    needs: List[str] = field(default_factory=list)
    flat_by_default: bool = False
    plannable: bool = True
    calibration: str = "anchored"
    presence_check: bool = False
    # §5a.2: the metric names the FOCAL ACTOR, so an unresolved or ambiguous identity is
    # missing evidence for it rather than a number computed over whichever track was largest
    requires_actor: bool = False
    sample_unit: str = "frames"           # frames | events | windows | objects | clip (review-2 finding 3)
    level: str = "dynamics"               # semantic | dynamics | appearance (§5.6): authoritative
    note: str = ""

    @property
    def whole_clip(self) -> bool:
        return self.temporal_support == "whole_clip"

    def manifest_line(self) -> str:
        flags = []
        if self.flat_by_default:
            flags.append("flat-by-default")
        if self.presence_check:
            flags.append("presence-check")
        if self.calibration == "deferred":
            flags.append("deferred")
        return (
            f"- {self.name} [axis {self.axis}, {self.construct}, level {self.level}] sides={self.sides} scope={self.scope} "
            f"support={self.temporal_support} ctx=({self.context_before_s},{self.context_after_s})s "
            f"min_samples={self.min_samples} {self.sample_unit} align={self.alignment_policy} needs={','.join(self.needs)}"
            + (f" ({'; '.join(flags)})" if flags else "")
            + (f" — {self.note}" if self.note else "")
        )


@dataclass
class SkillSpec:
    name: str
    status: str
    v1: bool
    reads: List[str] = field(default_factory=list)
    params: List[str] = field(default_factory=list)
    modes: List[str] = field(default_factory=list)
    reason: str = ""
    note: str = ""

    def manifest_line(self) -> str:
        if not self.v1:
            return f"- {self.name}: UNAVAILABLE ({self.status}: {self.reason})"
        return (
            f"- {self.name}: reads={','.join(self.reads)} params={','.join(self.params)} "
            f"modes={','.join(self.modes)}" + (f" — {self.note}" if self.note else "")
        )


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Manifests:
    """All agentic configuration, loaded once."""

    def __init__(self, config_dir: Optional[Path] = None, prompt_dir: Optional[Path] = None):
        self.config_dir = Path(config_dir) if config_dir else CONFIG_DIR
        self.prompt_dir = Path(prompt_dir) if prompt_dir else PROMPT_DIR
        self.vocabulary = _load_yaml(self.config_dir / VOCABULARY_FILE)
        self.phenomena = _load_yaml(self.config_dir / PHENOMENA_FILE)
        self.always_on = _load_yaml(self.config_dir / ALWAYS_ON_FILE)
        self.calibration = _load_yaml(self.config_dir / CALIBRATION_FILE)
        self.validation = _load_yaml(self.config_dir / VALIDATION_FILE)
        v4_path = self.config_dir / V4_FILE
        self.v4 = _load_yaml(v4_path) if v4_path.exists() else {}

        self.caches: Set[str] = set(self.vocabulary.get("caches", []))
        self.aliases: Dict[str, str] = dict(self.vocabulary.get("aliases", {}))
        self.no_cache_tools: Set[str] = set(self.vocabulary.get("no_cache_tools", []))
        self.vlm_session_caches: Set[str] = set(self.vocabulary.get("vlm_session_caches", []))

        defaults = dict(self.vocabulary.get("metric_defaults", {}))
        self.metrics: Dict[str, MetricSpec] = {}
        for name, raw in (self.vocabulary.get("metrics") or {}).items():
            merged = {**defaults, **(raw or {})}
            construct = merged.pop("construct", None)
            construct = None if construct in (None, "none") else norm_construct(construct)
            self.metrics[name] = MetricSpec(name=name, construct=construct, **{
                k: v for k, v in merged.items() if k in MetricSpec.__dataclass_fields__
            })
        self.skills: Dict[str, SkillSpec] = {}
        for name, raw in (self.vocabulary.get("skills") or {}).items():
            raw = raw or {}
            self.skills[name] = SkillSpec(
                name=name, status=raw.get("status", "excluded"), v1=bool(raw.get("v1", False)),
                reads=list(raw.get("reads", [])), params=list(raw.get("params", [])),
                modes=list(raw.get("modes", [])), reason=raw.get("reason", ""),
                note=raw.get("note", ""),
            )

    # -- lookups ------------------------------------------------------------
    def metric(self, name: str) -> Optional[MetricSpec]:
        return self.metrics.get(name)

    def skill(self, name: str) -> Optional[SkillSpec]:
        return self.skills.get(name)

    def plannable_metrics(self) -> List[MetricSpec]:
        return [m for m in self.metrics.values() if m.plannable and m.construct is not None]

    def v1_skills(self) -> List[SkillSpec]:
        return [s for s in self.skills.values() if s.v1]

    def resolve_cache(self, name: str) -> Optional[str]:
        """Prompt-facing tool / cache name -> cache name (None when unknown)."""
        if name in self.caches:
            return name
        alias = self.aliases.get(name)
        if alias in self.caches:
            return alias
        return None

    def phenomenon_types(self) -> List[str]:
        return list((self.phenomena.get("phenomena") or {}).keys())

    def phenomenon_defaults(self, ptype: str) -> Optional[Dict[str, Any]]:
        table = self.phenomena.get("phenomena") or {}
        if ptype in table:
            return table[ptype]
        for name, entry in table.items():
            if ptype in (entry or {}).get("aliases", []):
                return entry
        return None

    def always_on_construct(self, construct: str) -> Dict[str, Any]:
        return (self.always_on.get("constructs") or {}).get(construct, {}) or {}

    def floors_for(self, construct: str) -> List[Dict[str, Any]]:
        floors = (self.calibration.get("floors") or {}).get(construct)
        if not isinstance(floors, list):
            return []
        return floors

    def floors_available(self, construct: str) -> bool:
        return any(bool(f.get("exists")) for f in self.floors_for(construct))

    def calibration_corruptions(self) -> Set[str]:
        return set(self.calibration.get("corruptions", []))

    def semantic_cfg(self) -> Dict[str, Any]:
        """Semantic-verdict thresholds (§5.6.1); defaults are the design placeholders."""
        from evaluation.agentic.semantic import SEMANTIC_RULES_VERSION

        return {"rules_version": SEMANTIC_RULES_VERSION, "tau_same": 0.6, "tau_diff": 0.3, "min_agree": 0.6,
                "min_s_checks": 2, "min_sources": 2, "floor_margin": 0.05, "same_fraction": 0.5,
                "min_same_band": 0.2, **(self.calibration.get("semantic") or {})}

    def tempo_cfg(self) -> Dict[str, Any]:
        """Tempo-estimate bounds (§5.6.2)."""
        return {"max_ratio": 3.0, "max_cost": 0.5, "band_fraction": 1.0, "knot_spacing_s": 0.25, "knot_tolerance_s": 0.06,
                "min_span_s": 0.5, "source": "clip_extractor", **(self.calibration.get("tempo") or {})}

    def validation_corruptions(self) -> Set[str]:
        return set(self.validation.get("corruptions", []))

    # -- r4.0 reliability layer (§5a) ----------------------------------------
    def v4_section(self, name: str) -> Dict[str, Any]:
        return dict((self.v4.get(name) or {}))

    def timeline_cfg(self) -> Dict[str, Any]:
        """§5a.1: clip the alignment to the real clip, and the minimum scorable future."""
        from evaluation.scoring.timeline import EXTENT_TOOLS

        return {"clip_alignment": True, "require_trusted": False, "min_future_s": 0.0,
                "extent_tools": list(EXTENT_TOOLS), **self.v4_section("timeline")}

    def identity_cfg(self) -> Dict[str, Any]:
        """§5a.2: focal-actor selection and cross-video matching."""
        from evaluation.agentic.identity import DEFAULTS as ID_DEFAULTS

        return {**ID_DEFAULTS, "require_vocabulary": True, "default_focal": ["person", "hand"],
                **self.v4_section("identity")}

    def outcome_cfg(self) -> Dict[str, Any]:
        """§5a.4: the outcome representation (descriptive in r4.0)."""
        return {"enabled": True, "end_state_fraction": 0.25, "min_contact_frames": 3,
                "scored": False, "allow_planner_predicates": True, **self.v4_section("outcome")}

    def artefact_params(self) -> Dict[str, Any]:
        """§5a.5: corroboration policy handed to axis M through the metric parameters."""
        from evaluation.scoring.artefact_corroboration import DEFAULTS as CORR_DEFAULTS

        return {**CORR_DEFAULTS, **self.v4_section("artefacts")}

    def bank_cfg(self) -> Dict[str, Any]:
        """§5a.3: where a mismatch partner's caches come from, and whether anchors are required."""
        return {"mismatch_source": "original", "require_anchors": False, **self.v4_section("calibration")}

    def benchmark_cfg(self) -> Dict[str, Any]:
        """§5a.7: the development segments, the locked set's strata and the four systems."""
        return {"development_segments": [], "stratify_by": [], "min_segments_per_stratum": 3,
                "target_segments": 0, "holdouts": ["source_video", "generator"], "systems": [],
                **self.v4_section("benchmark")}

    # -- prompt-facing manifests -------------------------------------------
    def render_metric_manifest(self) -> str:
        return "\n".join(m.manifest_line() for m in self.plannable_metrics())

    def render_skill_manifest(self) -> str:
        return "\n".join(s.manifest_line() for s in self.skills.values())

    def render_tool_manifest(self) -> str:
        lines = [f"- {c}" for c in sorted(self.caches)]
        for k, v in sorted(self.aliases.items()):
            lines.append(f"- {k} (alias of {v})")
        return "\n".join(lines)

    def render_phenomena_table(self) -> str:
        lines = []
        for ptype, entry in (self.phenomena.get("phenomena") or {}).items():
            entry = entry or {}
            checks = []
            for c in entry.get("checks", []):
                if c.get("kind") == "skill":
                    checks.append(f"skill:{c['skill']}({c.get('skill_mode', '')})[{c.get('construct')}]")
                else:
                    checks.append(f"{c['metric']}[{c.get('construct')}]")
            lines.append(
                f"- {ptype} (triggers: {', '.join(entry.get('triggers', []))}): "
                f"{' · '.join(checks)}; caches={','.join(entry.get('caches', []))}"
            )
        return "\n".join(lines)

    # -- versioning -----------------------------------------------------------
    def manifest_sha256(self) -> str:
        h = hashlib.sha256()
        for name in MANIFEST_FILES:
            p = self.config_dir / name
            if p.exists():
                h.update(name.encode()); h.update(p.read_bytes())
        for p in sorted(self.prompt_dir.glob("*.yaml")) if self.prompt_dir.exists() else []:
            h.update(p.name.encode()); h.update(p.read_bytes())
        return h.hexdigest()


def load_manifests(config_dir: Optional[Path] = None, prompt_dir: Optional[Path] = None) -> Manifests:
    return Manifests(config_dir, prompt_dir)
