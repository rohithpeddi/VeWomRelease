"""
Skills — deterministic logical validators, one per evaluation task.

Each skill receives structured facts (from tools) and template parameters
(from the orchestrator) and applies deterministic logic to produce a verdict.
"""

from evaluation.skills.base_skill import BaseSkill, SkillInput, SkillResult
from evaluation.skills.rcc8_consistency import RCC8ConsistencySkill
from evaluation.skills.rcc8_transitive_closure import RCC8TransitiveClosureSkill
from evaluation.skills.topological_forecasting import TopologicalForecastingSkill
from evaluation.skills.viewpoint_disambiguation import ViewpointDisambiguationSkill
from evaluation.skills.depth_ordering import DepthOrderingSkill
from evaluation.skills.solidity_violation import SolidityViolationSkill
from evaluation.skills.size_constancy import SizeConstancySkill
from evaluation.skills.object_permanence import ObjectPermanenceSkill
from evaluation.skills.spatiotemporal_continuity import SpatiotemporalContinuitySkill
from evaluation.skills.container_affordance import ContainerAffordanceSkill
from evaluation.skills.allocentric_spatial import AllocentricSpatialSkill
from evaluation.skills.tunnel_effect import TunnelEffectSkill
from evaluation.skills.shell_game import ShellGameSkill
from evaluation.skills.invisible_displacement import InvisibleDisplacementSkill
from evaluation.skills.support_relation import SupportRelationSkill
from evaluation.skills.efficiency import EfficiencySkill
from evaluation.skills.material_consistency import MaterialConsistencySkill

ALL_SKILLS = [
    RCC8ConsistencySkill,
    RCC8TransitiveClosureSkill,
    TopologicalForecastingSkill,
    ViewpointDisambiguationSkill,
    DepthOrderingSkill,
    SolidityViolationSkill,
    SizeConstancySkill,
    ObjectPermanenceSkill,
    SpatiotemporalContinuitySkill,
    ContainerAffordanceSkill,
    AllocentricSpatialSkill,
    TunnelEffectSkill,
    ShellGameSkill,
    InvisibleDisplacementSkill,
    SupportRelationSkill,
    EfficiencySkill,
    MaterialConsistencySkill,
]

__all__ = [
    "BaseSkill",
    "SkillInput",
    "SkillResult",
    "ALL_SKILLS",
    "RCC8ConsistencySkill",
    "RCC8TransitiveClosureSkill",
    "TopologicalForecastingSkill",
    "ViewpointDisambiguationSkill",
    "DepthOrderingSkill",
    "SolidityViolationSkill",
    "SizeConstancySkill",
    "ObjectPermanenceSkill",
    "SpatiotemporalContinuitySkill",
    "ContainerAffordanceSkill",
    "AllocentricSpatialSkill",
    "TunnelEffectSkill",
    "ShellGameSkill",
    "InvisibleDisplacementSkill",
    "SupportRelationSkill",
    "EfficiencySkill",
    "MaterialConsistencySkill",
]
