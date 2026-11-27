"""
VideoWorldModelsOOD — Direct GPU Model Loading.

Each model is loaded onto GPU(s) at class initialization and exposes
generate() methods for inference. No API servers needed.

Imports are lazy — each model class is loaded only when accessed,
so a missing dependency for one model won't break the others.

Backend abstraction:
    The ``create_backend`` factory and ``VideoGenerationBackend`` ABC
    provide a unified interface that works with both direct-GPU
    inference (``NativeBackend``) and vLLM-Omni serving
    (``VLLMOmniBackend``).

Usage:
    # Direct model access (unchanged)
    from models import LTX23Model
    model = LTX23Model()
    output = model.generate_video(prompt="...")

    # Backend abstraction (new)
    from models.vid_gen.backend import create_backend
    backend = create_backend("ltx23", backend_type="vllm-omni")
    backend.generate_i2v(image=pil_img, prompt="...", ...)
"""

import importlib

__all__ = [
    # Model classes
    "Qwen36Model",
    "Wan22I2VModel",
    "Wan22VACEModel",
    "Cosmos3SuperModel",
    "Flux2Model",
    "CogView4Model",
    "QwenImageEditModel",
    "LTX23Model",
    "LTX23V2VModel",
    "LTX25Model",
    "LTX25V2VModel",
    "Qwen25VLOrchestrator",
    # Context compression (anticipation pipeline)
    "KeyframeSelector",
    "StateMemory",
    "VLMStateMemory",
    # Backend abstraction
    "VideoGenerationBackend",
    "NativeBackend",
    "VLLMOmniBackend",
    "create_backend",
]

# Map class names to their modules for lazy loading
_MODEL_MAP = {
    # Video generation models (models/vid_gen/)
    "Wan22I2VModel": "models.vid_gen.wan22_i2v",
    "Wan22VACEModel": "models.vid_gen.wan22_vace",
    "Cosmos3SuperModel": "models.vid_gen.cosmos3_super",
    "Flux2Model": "models.vid_gen.flux2",
    "CogView4Model": "models.vid_gen.cogview4",
    "QwenImageEditModel": "models.vid_gen.qwen_image_edit",
    "LTX23Model": "models.vid_gen.ltx23",
    "LTX23V2VModel": "models.vid_gen.ltx23_v2v",
    "LTX25Model": "models.vid_gen.ltx25",
    "LTX25V2VModel": "models.vid_gen.ltx25_v2v",
    # VLMs (models/vlms/)
    "Qwen36Model": "models.vlms.qwen36",
    "Qwen25VLOrchestrator": "models.vlms.qwen25_vl_orchestrator",
    # Context compression (anticipation pipeline — models/vlms/)
    "KeyframeSelector": "models.vlms.context_compressor",
    "StateMemory": "models.vlms.context_compressor",
    "VLMStateMemory": "models.vlms.context_compressor",
    # Backend classes (models/vid_gen/)
    "VideoGenerationBackend": "models.vid_gen.backend",
    "NativeBackend": "models.vid_gen.native_backend",
    "VLLMOmniBackend": "models.vid_gen.vllm_omni_backend",
    "create_backend": "models.vid_gen.backend",
}


def __getattr__(name):
    if name in _MODEL_MAP:
        module = importlib.import_module(_MODEL_MAP[name])
        cls = getattr(module, name)
        # Cache on the module so future accesses are fast
        globals()[name] = cls
        return cls
    raise AttributeError(f"module 'models' has no attribute {name!r}")
