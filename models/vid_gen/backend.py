"""
Video Generation Backend — Abstract Interface.

Provides a unified interface for video generation backends, allowing
the pipeline to switch between direct GPU inference (native) and
vLLM-Omni serving without changing orchestration logic.

Two concrete implementations:
    - :class:`NativeBackend`    → wraps existing model wrappers (default)
    - :class:`VLLMOmniBackend`  → wraps ``vllm.omni.Omni`` engine

Usage::

    from models.vid_gen.backend import create_backend

    # Native (default — uses existing model wrappers)
    backend = create_backend("ltx23", backend_type="native")

    # vLLM-Omni (optimised DiT serving)
    backend = create_backend("ltx23", backend_type="vllm-omni",
                             tensor_parallel_size=2)

    # Unified I2V / V2V interface
    backend.generate_i2v(image=pil_img, prompt="...", ...)
    backend.generate_v2v(context_frames=[...], prompt="...", ...)

    backend.unload()
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from PIL import Image


class VideoGenerationBackend(ABC):
    """Abstract base class for video generation backends.

    Every backend must support both Image-to-Video (I2V) and
    Video-to-Video (V2V) generation, or raise ``NotImplementedError``
    for unsupported modes.
    """

    @abstractmethod
    def generate_i2v(
        self,
        image: Image.Image,
        prompt: str,
        num_frames: int,
        width: int,
        height: int,
        output_path: str,
        fps: int = 24,
        num_inference_steps: int = 30,
        guidance_scale: float = 3.0,
        seed: int = 42,
    ) -> str:
        """Generate video from a single conditioning image.

        Parameters
        ----------
        image : PIL.Image.Image
            Conditioning image (already resized to model resolution).
        prompt : str
            Text description for generation.
        num_frames : int
            Total number of frames to generate (must be 8k+1).
        width, height : int
            Output resolution.
        output_path : str
            Where to save the output ``.mp4``.
        fps : int
            Output video frame rate.
        num_inference_steps : int
            Denoising steps.
        guidance_scale : float
            Classifier-free guidance scale.
        seed : int
            Random seed.

        Returns
        -------
        str
            Path to the saved video.
        """
        ...

    @abstractmethod
    def generate_v2v(
        self,
        context_frames: List[Image.Image],
        prompt: str,
        num_gen_frames: int,
        width: int,
        height: int,
        output_path: str,
        fps: int = 24,
        num_inference_steps: int = 30,
        guidance_scale: float = 3.0,
        conditioning_strength: float = 1.0,
        seed: int = 42,
    ) -> str:
        """Generate video continuation from multiple context frames.

        Parameters
        ----------
        context_frames : list of PIL.Image.Image
            Pre-PNR frames (frame 0 through PNR inclusive).
        prompt : str
            Text description for generation.
        num_gen_frames : int
            Number of post-PNR frames to generate.
        width, height : int
            Output resolution.
        output_path : str
            Where to save the output ``.mp4``.
        fps : int
            Output video frame rate.
        num_inference_steps : int
            Denoising steps.
        guidance_scale : float
            Classifier-free guidance scale.
        conditioning_strength : float
            Strength of image conditioning (1.0 = exact).
        seed : int
            Random seed.

        Returns
        -------
        str
            Path to the saved video.
        """
        ...

    @abstractmethod
    def unload(self) -> None:
        """Release GPU memory held by this backend."""
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the model name this backend was initialized with."""
        ...

    @property
    @abstractmethod
    def backend_type(self) -> str:
        """Return the backend type identifier ('native' or 'vllm-omni')."""
        ...


def create_backend(
    model_name: str,
    backend_type: str = "native",
    tensor_parallel_size: int = 1,
    vllm_omni_config: Optional[Dict[str, Any]] = None,
) -> VideoGenerationBackend:
    """Factory function to create a video generation backend.

    Parameters
    ----------
    model_name : str
        Model identifier (e.g. ``"ltx23"``, ``"wan22"``, ``"wan22_vace"``).
    backend_type : str
        ``"native"`` for direct GPU inference (default),
        ``"vllm-omni"`` for vLLM-Omni optimised serving.
    tensor_parallel_size : int
        Number of GPUs for tensor parallelism (vLLM-Omni only).
    vllm_omni_config : dict, optional
        Additional vLLM-Omni configuration (cache_dit, cfg_parallel, etc.).

    Returns
    -------
    VideoGenerationBackend
        An initialised backend ready for generation.

    Raises
    ------
    ValueError
        If *backend_type* or *model_name* is unsupported.
    """
    if backend_type == "native":
        from models.vid_gen.native_backend import NativeBackend
        return NativeBackend(model_name)
    elif backend_type == "vllm-omni":
        from models.vid_gen.vllm_omni_backend import VLLMOmniBackend
        return VLLMOmniBackend(
            model_name,
            tensor_parallel_size=tensor_parallel_size,
            extra_config=vllm_omni_config or {},
        )
    else:
        raise ValueError(
            f"Unknown backend type {backend_type!r}. "
            f"Supported: 'native', 'vllm-omni'."
        )
