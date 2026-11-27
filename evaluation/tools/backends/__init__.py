"""
Backend model wrappers for perception tools.

Each backend isolates model loading, inference, and device management.
Backends support explicit load/unload lifecycle for sequential batch
processing (one model on GPU at a time).

Imports are lazy to avoid pulling in heavy dependencies (decord, SAM3,
etc.) when only specific backends are needed.
"""


def __getattr__(name):
    """Lazy-import backends on first attribute access."""
    import importlib
    _BACKEND_MAP = {
        "VLMBackend": "vlm_backend",
        "SAM3Backend": "sam3_backend",
        "track_videos_parallel": "sam3_backend",
        "DepthAnythingV3Backend": "depth_backend",
        "BoxerNetBackend": "boxer_backend",
        "VitPoseBackend": "vitpose_backend",
        "CoTrackerBackend": "cotracker_backend",
        "MEMFOFBackend": "memfof_backend",
        "SceneFlowBackend": "sceneflow_backend",
        "CLIPBackend": "clip_backend",
    }
    if name in _BACKEND_MAP:
        mod = importlib.import_module(
            f"evaluation.tools.backends.{_BACKEND_MAP[name]}"
        )
        return getattr(mod, name)
    raise AttributeError(
        f"module 'evaluation.tools.backends' has no attribute {name!r}"
    )


__all__ = [
    "VLMBackend",
    "SAM3Backend",
    "track_videos_parallel",
    "DepthAnythingV3Backend",
    "BoxerNetBackend",
    "VitPoseBackend",
    "CoTrackerBackend",
    "MEMFOFBackend",
    "SceneFlowBackend",
    "CLIPBackend",
]
