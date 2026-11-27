"""
Native Backend — Direct GPU Inference.

Wraps the existing model classes (:class:`LTX23Model`,
:class:`LTX23V2VModel`, :class:`Wan22I2VModel`, :class:`Wan22VACEModel`)
behind the :class:`VideoGenerationBackend` interface.

This backend preserves the current behaviour exactly — no changes to
model loading, inference, or output format. It exists purely to
provide a unified interface alongside the vLLM-Omni backend.
"""

import gc
from typing import Any, Dict, List, Optional

import torch
from PIL import Image

from models.vid_gen.backend import VideoGenerationBackend


# Explicit per-model capability declarations — the runner consults
# these instead of signature-sniffing (a model may ACCEPT a kwarg it
# only warns about, e.g. LTX reference_images). Keys:
#   raw_frame_return: generate_v2v(return_frames=True) yields
#       never-compressed frames suitable for lossless chunk handoff
#       and driver-side single-encode finalization
#   reference_images: a persistent identity anchor is actually USED
#   negative_prompt: caller negative prompts are honored
#   per_frame_strength: how per-frame conditioning strengths are
#       supported. False = uniform only. "config_policy" = the
#       model's own yaml strength policy applies (uniform baseline /
#       labelled ramp arm); caller-provided strength LISTS are NOT
#       forwarded through this backend (generate_v2v has no
#       conditioning_strengths param) — do not claim True until the
#       standardized API actually carries them.
#   plugins: plugin names with a working port on this model
#   generated_audio: output carries generated audio (ltx25 discards
#       audio by recorded policy)
#   contiguous_chunk_context: rolling-chunk context keeps the exact
#       input cadence (no uniform subsampling inside chunks)
#   raw_handoff_no_encode: generate_v2v(encode_output=False,
#       return_frames=True) drains the pipeline WITHOUT the
#       intermediate per-chunk H.264 encode (the driver's finalizer
#       produces the only mp4)
MODEL_CAPABILITIES = {
    "wan22_vace": {
        "raw_frame_return": True,
        "reference_images": True,
        "negative_prompt": True,
        "per_frame_strength": False,
        "plugins": ["riflex", "tedio", "bachvid", "intent_align",
                    "ug_future", "memalign", "mix_experts"],
        "generated_audio": False,
        "contiguous_chunk_context": True,
        "raw_handoff_no_encode": False,
    },
    "cosmos3_super": {
        "raw_frame_return": True,
        "reference_images": False,
        "negative_prompt": True,
        "per_frame_strength": False,
        "plugins": ["tedio", "bachvid", "memalign"],
        "generated_audio": False,
        "contiguous_chunk_context": True,
        "raw_handoff_no_encode": False,
    },
    "ltx25": {
        "raw_frame_return": True,
        "reference_images": False,
        "negative_prompt": True,
        "per_frame_strength": "config_policy",
        "plugins": ["bachvid"],
        "generated_audio": False,   # discarded by recorded policy
        "contiguous_chunk_context": True,
        "raw_handoff_no_encode": True,
    },
    "ltx23": {
        "raw_frame_return": False,  # frames re-read from the MP4
        "reference_images": False,
        "negative_prompt": False,   # always uses the repo default
        "per_frame_strength": "config_policy",
        "plugins": [],
        "generated_audio": False,
        "contiguous_chunk_context": True,
        "raw_handoff_no_encode": False,
    },
}


class NativeBackend(VideoGenerationBackend):
    """Direct GPU inference using the existing model wrappers.

    Parameters
    ----------
    model_name : str
        ``"ltx23"``, ``"wan22"``, ``"wan22_vace"``, or
        ``"cosmos3_super"``.
    """

    # Models that support I2V
    _I2V_MODELS = {"ltx23", "ltx25", "wan22"}
    # Models that support V2V
    _V2V_MODELS = {"ltx23", "ltx25", "wan22_vace", "cosmos3_super"}

    def __init__(self, model_name: str):
        self.capabilities = dict(
            MODEL_CAPABILITIES.get(model_name, {}))
        self._model_name = model_name
        self._i2v_model = None
        self._v2v_model = None

        if model_name not in (self._I2V_MODELS | self._V2V_MODELS):
            raise ValueError(
                f"Unknown model {model_name!r} for NativeBackend. "
                f"Supported: {sorted(self._I2V_MODELS | self._V2V_MODELS)}"
            )

    # ------------------------------------------------------------------
    # Lazy loading
    # ------------------------------------------------------------------

    def _ensure_i2v(self):
        """Lazy-load the I2V model on first use."""
        if self._i2v_model is not None:
            return
        if self._model_name not in self._I2V_MODELS:
            raise NotImplementedError(
                f"Model {self._model_name!r} does not support I2V generation."
            )
        if self._model_name == "ltx23":
            from models.vid_gen.ltx23 import LTX23Model
            self._i2v_model = LTX23Model()
        elif self._model_name == "ltx25":
            from models.vid_gen.ltx25 import LTX25Model
            self._i2v_model = LTX25Model()
        elif self._model_name == "wan22":
            from models.vid_gen.wan22_i2v import Wan22I2VModel
            self._i2v_model = Wan22I2VModel()

    def _ensure_v2v(self):
        """Lazy-load the V2V model on first use."""
        if self._v2v_model is not None:
            return
        if self._model_name not in self._V2V_MODELS:
            raise NotImplementedError(
                f"Model {self._model_name!r} does not support V2V generation."
            )
        if self._model_name == "ltx23":
            from models.vid_gen.ltx23_v2v import LTX23V2VModel
            self._v2v_model = LTX23V2VModel()
        elif self._model_name == "ltx25":
            from models.vid_gen.ltx25_v2v import LTX25V2VModel
            self._v2v_model = LTX25V2VModel()
        elif self._model_name == "wan22_vace":
            from models.vid_gen.wan22_vace import Wan22VACEModel
            self._v2v_model = Wan22VACEModel()
        elif self._model_name == "cosmos3_super":
            from models.vid_gen.cosmos3_super import Cosmos3SuperModel
            self._v2v_model = Cosmos3SuperModel()

    # ------------------------------------------------------------------
    # VideoGenerationBackend interface
    # ------------------------------------------------------------------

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
        self._ensure_i2v()

        if self._model_name in ("ltx23", "ltx25"):
            return self._i2v_model.generate_video(
                prompt=prompt,
                image=image,
                width=width,
                height=height,
                num_frames=num_frames,
                output_path=output_path,
                fps=float(fps),
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                seed=seed,
            )
        elif self._model_name == "wan22":
            return self._i2v_model.generate(
                image=image,
                prompt=prompt,
                num_frames=num_frames,
                height=height,
                width=width,
                output_path=output_path,
                fps=fps,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                seed=seed,
            )

    def generate_v2v(
        self,
        context_frames: List[Image.Image],
        prompt: str,
        num_gen_frames: int,
        width: int,
        height: int,
        output_path: str,
        fps: int = 24,
        num_inference_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        conditioning_strength: float = 1.0,
        seed: int = 42,
        subsample: bool = True,
        reference_images: Optional[List[Image.Image]] = None,
        negative_prompt: Optional[str] = None,
        plugin_config: Optional[Dict[str, Any]] = None,
        chunk_idx: int = 0,
        return_frames: bool = False,
        encode_output: bool = True,
        intent_events: Optional[List[Dict[str, Any]]] = None,
    ):
        """Generate a V2V continuation.

        ``guidance_scale=None`` and ``num_inference_steps=None``
        (defaults) let each model use its own tuned defaults
        (Wan VACE: 5.0 / 30 steps, LTX: 3.0 / 30 steps, Cosmos3:
        6.0 / 35 steps — the official baselines) instead of forcing a
        shared value.  With ``return_frames=True`` the return value is
        ``(path, frames)`` instead of ``path``.
        """
        self._ensure_v2v()

        # Only pass guidance/steps when explicitly requested, so each
        # model's tuned defaults apply otherwise.
        extra = {}
        if guidance_scale is not None:
            extra["guidance_scale"] = guidance_scale
        if num_inference_steps is not None:
            extra["num_inference_steps"] = num_inference_steps

        if self._model_name in ("ltx23", "ltx25"):
            kwargs = dict(
                context_frames=context_frames,
                prompt=prompt,
                num_gen_frames=num_gen_frames,
                width=width,
                height=height,
                output_path=output_path,
                fps=fps,
                conditioning_strength=conditioning_strength,
                seed=seed,
            )
            if self._model_name == "ltx25":
                # LTX-2.5 accepts the full option set (ltx23 does not):
                # plugin lifecycle + caller negative prompt +
                # reference_images (warned-unsupported by the wrapper,
                # never silently dropped here) + LOSSLESS in-memory
                # frame handoff (return_frames from the wrapper's
                # iterator tee — never H.264 round-tripped).
                kwargs.update(
                    plugin_config=plugin_config,
                    chunk_idx=chunk_idx,
                    intent_events=intent_events,
                    negative_prompt=negative_prompt,
                    reference_images=reference_images,
                    return_frames=return_frames,
                    # raw_handoff_no_encode capability: skip the
                    # intermediate chunk H.264 encode entirely.
                    encode_output=encode_output,
                )
            result = self._v2v_model.generate_continuation(
                **kwargs, **extra,
            )
            if isinstance(result, tuple):
                return result  # (path, raw frames) from the wrapper
            if return_frames:
                # ltx23 legacy: frames re-read from the encoded MP4.
                return result, self._read_video_frames(result)
            return result
        elif self._model_name in ("wan22_vace", "cosmos3_super"):
            # Both wrappers share the full generate_continuation
            # signature (plugin_config, chunk_idx, intent_events, ...).
            return self._v2v_model.generate_continuation(
                context_frames=context_frames,
                prompt=prompt,
                num_gen_frames=num_gen_frames,
                width=width,
                height=height,
                output_path=output_path,
                fps=fps,
                seed=seed,
                subsample=subsample,
                reference_images=reference_images,
                negative_prompt=negative_prompt,
                plugin_config=plugin_config,
                chunk_idx=chunk_idx,
                return_frames=return_frames,
                intent_events=intent_events,
                **extra,
            )

    @staticmethod
    def _read_video_frames(video_path: str) -> List[Image.Image]:
        """Read all frames of a video file as PIL images."""
        import imageio

        reader = imageio.get_reader(video_path)
        frames = [Image.fromarray(f) for f in reader]
        reader.close()
        return frames

    def unload(self) -> None:
        if self._i2v_model is not None:
            del self._i2v_model
            self._i2v_model = None
        if self._v2v_model is not None:
            del self._v2v_model
            self._v2v_model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def backend_type(self) -> str:
        return "native"
