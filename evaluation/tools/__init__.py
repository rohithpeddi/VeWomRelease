"""
Perception Tools — precomputed per-video fact extractors.

Each tool wraps a vision/language model and extracts structured facts
from video frames, caching results to ``evaluation/data/<video_id>/``.

Imports are lazy to avoid pulling in heavy dependencies (decord, SAM3,
etc.) when only specific tools/backends are needed (e.g. VLMBackend
for generation pipelines).
"""

from evaluation.tools.base_tool import BaseTool, ToolResult


def _lazy_import(tool_module: str, tool_class: str):
    """Return a lazy-loading proxy that imports on first access."""
    import importlib
    return importlib.import_module(f"evaluation.tools.{tool_module}").__dict__[tool_class]


def get_all_tools():
    """Return all tool classes (imports them on demand)."""
    return [
        _lazy_import("object_detector", "ObjectDetectorTool"),
        _lazy_import("depth_estimator", "DepthEstimatorTool"),
        _lazy_import("spatial_relation", "SpatialRelationTool"),
        _lazy_import("object_tracker", "ObjectTrackerTool"),
        _lazy_import("pose_estimator", "PoseEstimatorTool"),
        _lazy_import("motion_estimator", "MotionEstimatorTool"),
        _lazy_import("contact_detector", "ContactDetectorTool"),
        _lazy_import("material_classifier", "MaterialClassifierTool"),
        _lazy_import("scene_graph_builder", "SceneGraphBuilderTool"),
        _lazy_import("segmentation", "SegmentationTool"),
        _lazy_import("geometry", "GeometryTool"),
        _lazy_import("point_tracker", "PointTrackerTool"),
        _lazy_import("optical_flow_estimator", "OpticalFlowEstimatorTool"),
        _lazy_import("scene_flow_estimator", "SceneFlowEstimatorTool"),
        _lazy_import("clip_extractor", "CLIPExtractorTool"),
    ]


# Lazy __getattr__ for backwards-compatible attribute access
# (e.g. ``from evaluation.tools import ObjectDetectorTool``)
_TOOL_MAP = {
    "ObjectDetectorTool": ("object_detector", "ObjectDetectorTool"),
    "DepthEstimatorTool": ("depth_estimator", "DepthEstimatorTool"),
    "SpatialRelationTool": ("spatial_relation", "SpatialRelationTool"),
    "ObjectTrackerTool": ("object_tracker", "ObjectTrackerTool"),
    "PoseEstimatorTool": ("pose_estimator", "PoseEstimatorTool"),
    "MotionEstimatorTool": ("motion_estimator", "MotionEstimatorTool"),
    "ContactDetectorTool": ("contact_detector", "ContactDetectorTool"),
    "MaterialClassifierTool": ("material_classifier", "MaterialClassifierTool"),
    "SceneGraphBuilderTool": ("scene_graph_builder", "SceneGraphBuilderTool"),
    "SegmentationTool": ("segmentation", "SegmentationTool"),
    "GeometryTool": ("geometry", "GeometryTool"),
    "PointTrackerTool": ("point_tracker", "PointTrackerTool"),
    "OpticalFlowEstimatorTool": ("optical_flow_estimator", "OpticalFlowEstimatorTool"),
    "SceneFlowEstimatorTool": ("scene_flow_estimator", "SceneFlowEstimatorTool"),
    "CLIPExtractorTool": ("clip_extractor", "CLIPExtractorTool"),
}


def __getattr__(name):
    if name == "ALL_TOOLS":
        return get_all_tools()
    if name in _TOOL_MAP:
        module_name, class_name = _TOOL_MAP[name]
        return _lazy_import(module_name, class_name)
    raise AttributeError(f"module 'evaluation.tools' has no attribute {name!r}")


__all__ = [
    "BaseTool",
    "ToolResult",
    "ALL_TOOLS",
    "get_all_tools",
    *_TOOL_MAP.keys(),
]
