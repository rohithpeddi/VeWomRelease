"""
LTX-2.5 — Audio-Video DiT (I2V wrapper + shared 2.5 helpers).

LTX-2.5 (Lightricks/LTX-2.5, 22B dev transformer) runs on the SAME
``ltx_pipelines`` stack as LTX-2.3 but with a materially different
contract, VERIFIED against upstream commit fd4ded7f (2026-08-14):

* split component pack loaded via ``ModelPaths.from_split``
  (transformer + bundled Gemma-4-12B with-proj encoder + video/audio
  VAEs — no separate gated google/gemma download);
* ``TI2VidOneStagePipeline.__call__`` returns a TRIPLE
  ``(video_iterator, audio, tiling_config)`` — the 2.3-era pair unpack
  crashes, so the generation bodies here are 2.5-specific (only the
  frame-budget helpers are inherited);
* ltx-core requires ``transformers>=5.8,<5.15`` (Gemma-4; 5.15+
  documented broken) — the vewom_ltx25 env pins accordingly;
* dtype is hardcoded bf16 upstream; the real memory knob is the
  constructor's ``quantization`` policy (not exposed yet — 80 GB-class
  GPU required as-is).

Output policy (recorded, deliberate): these are VISUAL-ONLY
experiments — the synchronized audio track is explicitly discarded
(``audio=None`` at encode). Conditioning-frame stripping happens by
slicing the video iterator BEFORE the single encode: no second lossy
re-encode, no audio corruption.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Union

import torch
from PIL import Image

from configs import resolve_model_path, validate_model_path
from models.vid_gen.ltx23 import LTX23Model

logger = logging.getLogger(__name__)

# Component files of the dev pack (relative to the ltx25 weights dir).
# Mirrors the `weights:` list in configs/all_models/ltx25.yaml and the
# selective download in setup/download_models.sh — a contract test
# keeps them in sync.
LTX25_COMPONENTS = {
    "transformer_path":
        "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors",
    "text_encoder_path":
        "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
    "video_vae_path": "vae/ltx-2.5-video-vae-bf16.safetensors",
    "audio_vae_path": "vae/ltx-2.5-audio-vae-bf16.safetensors",
}

# Minimum plausible byte sizes — a truncated/interrupted download must
# fail at load, not at denoise step 0 (or worse, silently).
LTX25_COMPONENT_MIN_BYTES = {
    "transformer_path": 40_000_000_000,   # ~44 GB bf16
    "text_encoder_path": 20_000_000_000,  # ~24 GB Gemma-4-12B
    "video_vae_path": 200_000_000,
    "audio_vae_path": 20_000_000,
}

# Guider defaults carried from the 2.3 integration — kept as the
# baseline but read from configs/all_models/ltx25.yaml (inference.
# guiders) so a quality sweep against upstream 2.5 defaults is a
# config change, not a code change.
_DEFAULT_GUIDERS = {
    "video": {"cfg_scale": None,  # None -> per-call guidance_scale
              "stg_scale": 0.0, "rescale_scale": 0.7,
              "modality_scale": 3.0, "skip_step": 0, "stg_blocks": []},
    "audio": {"cfg_scale": 7.0, "stg_scale": 0.0, "rescale_scale": 0.7,
              "modality_scale": 3.0, "skip_step": 0, "stg_blocks": []},
}


def load_ltx25_yaml() -> Dict[str, Any]:
    """configs/all_models/ltx25.yaml (guarded; {} on failure)."""
    try:
        import yaml
        path = (Path(__file__).resolve().parents[2] / "configs"
                / "all_models" / "ltx25.yaml")
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as e:  # noqa: BLE001
        logger.warning("ltx25: could not read ltx25.yaml (%s).", e)
        return {}


def resolve_ltx25_components(model_dir: Optional[str] = None) -> Dict[str, str]:
    """Resolve + fail-closed-validate the split component paths.

    Validates existence AND byte size (no checkpoint globbing; a
    truncated safetensors must not pass local resolution).
    """
    if model_dir is None:
        model_dir = resolve_model_path("ltx25")
    validate_model_path(model_dir)
    root = Path(model_dir)

    paths = {k: root / rel for k, rel in LTX25_COMPONENTS.items()}
    problems = []
    for key, p in paths.items():
        if not p.is_file():
            problems.append(f"MISSING: {p}")
            continue
        size = p.stat().st_size
        if size < LTX25_COMPONENT_MIN_BYTES[key]:
            problems.append(
                f"TRUNCATED: {p} is {size / 1e9:.1f} GB, expected >= "
                f"{LTX25_COMPONENT_MIN_BYTES[key] / 1e9:.1f} GB "
                f"(interrupted download? rerun setup/download_models.sh "
                f"— resumable)")
    if problems:
        raise FileNotFoundError(
            "LTX-2.5 component validation failed:\n  "
            + "\n  ".join(problems)
            + "\n(gated repo — accept the LTX-2 Community License and "
            "export HF_TOKEN before downloading)"
        )
    return {k: str(p) for k, p in paths.items()}


def build_ltx25_pipeline(components: Dict[str, str], device: str):
    """Construct the LTX-2.5 conditioning pipeline from split parts.

    Fails closed when the installed ltx-pipelines predates 2.5 (no
    ``model_paths=`` constructor) — that means the wrong env
    (vewom_ltx instead of vewom_ltx25) or an unpinned checkout.
    """
    from ltx_pipelines import TI2VidOneStagePipeline
    from ltx_pipelines.utils.model_paths import ModelPaths

    model_paths = ModelPaths.from_split(**components)

    params = inspect.signature(TI2VidOneStagePipeline.__init__).parameters
    if "model_paths" not in params:
        raise RuntimeError(
            "Installed ltx-pipelines does not accept model_paths= — it "
            "predates LTX-2.5. Activate the vewom_ltx25 env (pinned "
            "LTX-2 checkout, see setup/requirements_ltx25.txt) and run "
            "scripts/inspect_ltx25_api.py --strict."
        )
    kwargs: Dict[str, Any] = dict(
        model_paths=model_paths,
        device=torch.device(device),
    )
    if "loras" in params:
        kwargs["loras"] = []
    return TI2VidOneStagePipeline(**kwargs)


def unpack_pipeline_result(result):
    """Return the verified (video_iterator, audio, tiling) triple.

    Anything else — including a 2.3-style PAIR — is REJECTED: a pair
    means the environment is running an old ltx-pipelines, and results
    generated on the wrong stack must never silently enter experiments.
    """
    if not isinstance(result, tuple) or len(result) != 3:
        got = (f"{len(result)}-tuple" if isinstance(result, tuple)
               else type(result).__name__)
        raise RuntimeError(
            f"ltx25: pipeline returned {got}, expected the verified "
            f"(video, audio, tiling) TRIPLE. A 2-tuple means a "
            f"2.3-era ltx-pipelines (wrong env). Run "
            f"scripts/inspect_ltx25_api.py --strict."
        )
    return result


def tee_frames_to_pil(video_iter: Iterator, sink: list) -> Iterator:
    """Yield chunks unchanged while appending uint8 PIL frames to sink.

    The lossless handoff: the SAME decoded frames feed the encoder and
    the caller — chunk N+1 conditions on never-compressed frames
    instead of an H.264 round-trip. Float chunks (the pipeline's
    native output) are clamped [0, 1] and scaled; uint8 passes through.
    """
    import numpy as np

    for chunk in video_iter:
        try:
            arr = chunk
            if torch.is_tensor(arr):
                arr = arr.detach()
                if arr.is_floating_point():
                    arr = (arr.clamp(0, 1) * 255).to(torch.uint8)
                arr = arr.cpu().numpy()
            if isinstance(arr, np.ndarray):
                if arr.ndim == 3:
                    arr = arr[None]
                for f in arr:
                    if f.dtype != np.uint8:
                        f = (np.clip(f, 0.0, 1.0) * 255).astype(
                            np.uint8)
                    sink.append(Image.fromarray(f))
        except Exception as e:  # noqa: BLE001 — tee must not kill encode
            logger.warning("ltx25: frame tee failed on a chunk (%s) — "
                           "in-memory handoff incomplete.", e)
        yield chunk


# Known-good sha256 of the contract-bearing installed files at the
# pinned revision (fd4ded7f), captured from the VALIDATED Cluster
# vewom_ltx25 install (2026-08-14, ltx-pipelines 1.2.0 editable,
# strict gate PASS). installed_source_proof() VERIFIES against these
# — a mismatch means the running code is not the reviewed code, and
# the strict inspector gate fails on it.
LTX25_APPROVED_SOURCE_HASHES = {
    "ti2vid_one_stage.py":
        "638b8afaf91c4a9b0964b9779fbf84f008975da950328f8e32a4692af3581ea3",
    "utils/blocks.py":
        "fe7f341e51ad8717ae6a240dc92d1bfb9850f39f3358175189f3aa8415dda162",
}


def installed_source_proof() -> Dict[str, Any]:
    """PROOF of the installed ltx source, verified not just recorded:
    sha256 of the key installed files, compared against the approved
    hashes for the pinned revision (``matches_approved``)."""
    import hashlib

    proof: Dict[str, Any] = {}
    try:
        import ltx_pipelines
        root = Path(ltx_pipelines.__file__).parent
        for rel in ("ti2vid_one_stage.py", "utils/blocks.py"):
            p = root / rel
            if p.is_file():
                proof[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
        proof["ltx_pipelines_version"] = getattr(
            ltx_pipelines, "__version__", "?")
        proof["ltx_pipelines_path"] = str(root)
        proof["matches_approved"] = all(
            proof.get(rel) == want
            for rel, want in LTX25_APPROVED_SOURCE_HASHES.items()
        )
    except Exception as e:  # noqa: BLE001
        proof["error"] = str(e)
        proof["matches_approved"] = False
    return proof


def repo_dirty() -> Optional[bool]:
    """Experiment-repo dirty state, or None when undeterminable.

    Uses the git binary when present (dev machines); cluster login
    nodes have no git, so runs there record None — an honest unknown,
    never a false clean."""
    import subprocess

    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True, text=True, timeout=30,
        )
        if out.returncode != 0:
            return None
        return bool(out.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None


def repo_head() -> Optional[str]:
    """Experiment-repo HEAD read from .git files (no git binary on
    cluster login nodes)."""
    try:
        git = Path(__file__).resolve().parents[2] / ".git"
        head = (git / "HEAD").read_text().strip()
        if head.startswith("ref:"):
            ref = head.split(None, 1)[1]
            ref_file = git / ref
            if ref_file.is_file():
                return ref_file.read_text().strip()
            packed = git / "packed-refs"
            if packed.is_file():
                for line in packed.read_text().splitlines():
                    if line.endswith(" " + ref):
                        return line.split()[0]
            return head
        return head
    except OSError:
        return None


def take_frames(video_iter: Iterator, n: int) -> Iterator:
    """Cap a chunked video iterator to exactly *n* frames.

    Combined with strip_leading_frames this delivers exactly
    ``num_gen_frames`` from the wrapper, so the runner never has to
    trim by decode-and-rewrite (a second lossy H.264 generation).
    """
    remaining = n
    for chunk in video_iter:
        if remaining <= 0:
            return
        size = chunk.shape[0] if hasattr(chunk, "shape") and \
            getattr(chunk, "ndim", 0) >= 1 else 1
        if size <= remaining:
            remaining -= size
            yield chunk
        else:
            yield chunk[:remaining]
            remaining = 0


def strip_leading_frames(video_iter: Iterator, n: int) -> Iterator:
    """Drop the first *n* frames from a chunked video iterator.

    The pipeline yields tensors whose LEADING dim is frames (chunked
    decode) — stripping happens here, BEFORE the single encode, so
    there is no second lossy re-encode and no container rewriting.
    """
    remaining = n
    for chunk in video_iter:
        if remaining <= 0:
            yield chunk
            continue
        size = chunk.shape[0] if hasattr(chunk, "shape") and \
            getattr(chunk, "ndim", 0) >= 1 else 1
        if size <= remaining:
            remaining -= size
            continue
        yield chunk[remaining:]
        remaining = 0


def encode_video_25(video_iter, fps: float, output_path: str,
                    tiling_config=None,
                    num_frames: Optional[int] = None) -> None:
    """Single encode, audio explicitly discarded.

    ``video_chunks_number`` follows the upstream convention —
    ``get_video_chunks_number(num_frames, tiling_config)`` (verified:
    that value is the encoder's PROGRESS-BAR total only, so the
    chunk(s) fully consumed by conditioning-frame stripping merely
    shorten the bar; nothing structural depends on it).
    """
    from ltx_pipelines.utils.media_io import encode_video

    chunks = 1
    if num_frames:
        try:
            from ltx_core.model.video_vae import get_video_chunks_number
            chunks = int(get_video_chunks_number(num_frames,
                                                 tiling_config))
        except Exception as e:  # noqa: BLE001 — progress cosmetics only
            logger.debug("ltx25: get_video_chunks_number failed (%s) — "
                         "progress total falls back to 1.", e)

    params = inspect.signature(encode_video).parameters
    kwargs: Dict[str, Any] = dict(
        video=video_iter,
        fps=float(fps),
        output_path=output_path,
    )
    if "audio" in params:
        kwargs["audio"] = None  # visual-only experiments (recorded)
    if "video_chunks_number" in params:
        kwargs["video_chunks_number"] = chunks
    encode_video(**kwargs)


def build_guiders(guidance_scale: float):
    """Video/audio MultiModalGuiderParams from the yaml guiders section
    (falling back to the 2.3-carryover defaults)."""
    from ltx_core.components.guiders import MultiModalGuiderParams

    cfg = (load_ltx25_yaml().get("inference", {}) or {}).get(
        "guiders", {}) or {}
    accepted = set(
        inspect.signature(MultiModalGuiderParams).parameters)
    guiders = {}
    for stream in ("video", "audio"):
        merged = dict(_DEFAULT_GUIDERS[stream])
        merged.update(cfg.get(stream, {}) or {})
        if merged.get("cfg_scale") is None:
            merged["cfg_scale"] = guidance_scale
        unknown = sorted(k for k in merged if k not in accepted)
        if unknown:
            # Scientific configuration must never silently degrade: a
            # typo'd guider key would run a different experiment than
            # the config claims.
            raise ValueError(
                f"ltx25: guider config keys {unknown} are not accepted "
                f"by this MultiModalGuiderParams "
                f"(ltx25.yaml inference.guiders.{stream}). "
                f"Accepted: {sorted(accepted - {'self'})}")
        guiders[stream] = MultiModalGuiderParams(**merged)
    return guiders["video"], guiders["audio"]


# The exact upstream commit the wrapper contract was verified against
# and the environment source is pinned to (tarball install — no .git).
LTX25_PINNED_SHA = "fd4ded7f2d88d3da713abcdd4ad41ecc4a9314ca"


def write_run_fingerprint(output_path: str, payload: Dict[str, Any]):
    """Sidecar manifest: `<output>.run.json` (guarded, never fatal).

    Records the LITERAL pinned SHA (the tarball install has no .git),
    package versions, component sizes, and a completion marker the
    driver's skip_existing can require.
    """
    try:
        import transformers
        payload = dict(payload)
        payload["ltx_pinned_sha"] = LTX25_PINNED_SHA
        payload["installed_source"] = installed_source_proof()
        payload["repo_head"] = repo_head()
        payload["repo_dirty"] = repo_dirty()
        payload["transformers"] = transformers.__version__
        payload["torch"] = torch.__version__
        # Two-state completion: the WRAPPER only certifies generation;
        # the DRIVER flips final_output_complete after assembly,
        # postprocessing, and media validation. skip_existing requires
        # the final flag.
        payload["generation_complete"] = True
        payload.setdefault("final_output_complete", False)
        Path(str(output_path) + ".run.json").write_text(
            json.dumps(payload, indent=1, default=str))
    except Exception as e:  # noqa: BLE001
        logger.warning("ltx25: fingerprint sidecar failed: %s", e)


class LTX25Model(LTX23Model):
    """Image/Text-to-Video via LTX-2.5 (split component pack).

    Inherits only path-independent helpers from :class:`LTX23Model`;
    loading AND generation are 2.5-specific (triple-return contract).
    """

    MAX_FRAMES = 121  # 8*15+1 — VERIFY at the 1-segment checkpoint

    def __init__(
        self,
        model_dir: Optional[str] = None,
        gemma_root: Optional[str] = None,   # unused: encoder is bundled
        device: str = "cuda",
        max_frames: int = 121,
    ):
        # No super().__init__ — the 2.3 init globs checkpoints and
        # searches gemma candidates, both wrong for the split pack.
        # (No torch_dtype param: upstream hardcodes bf16; the real
        # knob is the constructor's quantization policy, unexposed.)
        components = resolve_ltx25_components(model_dir)
        self.model_dir = Path(model_dir or resolve_model_path("ltx25"))
        self.components = components
        self.device = device
        self.max_frames = max_frames
        self._pipeline = None
        self.checkpoint_path = components["transformer_path"]
        self.gemma_root = components["text_encoder_path"]

        print("LTX-2.5 Model wrapper initialized.")
        for k, v in components.items():
            print(f"  {k}: {v}")
        print(f"  device={device}, max_frames={max_frames} "
              f"(dtype: bf16, hardcoded upstream)")

        self._check_prerequisites()

    def _load_pipeline(self):
        if self._pipeline is not None:
            return
        print("Loading LTX-2.5 pipeline (split component pack)...")
        self._pipeline = build_ltx25_pipeline(self.components, self.device)
        print("  Pipeline loaded.")

    @torch.inference_mode()
    def generate_video(
        self,
        prompt: str,
        image: Optional[Union[str, Path, Image.Image]] = None,
        width: int = 768,
        height: int = 512,
        num_frames: int = 97,
        num_inference_steps: int = 30,
        seed: int = 42,
        output_path: str = "outputs/ltx25_output.mp4",
        fps: float = 24.0,
        guidance_scale: float = 3.0,
    ) -> str:
        """2.5-contract generation: triple unpack, iterator-slice frame
        stripping, single encode, audio discarded, tempdir in finally,
        temp-file + atomic rename."""
        from ltx_pipelines.utils.args import ImageConditioningInput

        assert width % 32 == 0 and height % 32 == 0, \
            f"dims must be divisible by 32, got {width}x{height}"
        assert (num_frames - 1) % 8 == 0, \
            f"num_frames must be 8k+1, got {num_frames}"

        self._load_pipeline()

        tmpdir = None
        image_conds = []
        try:
            if image is not None:
                if isinstance(image, (str, Path)):
                    image = Image.open(str(image)).convert("RGB")
                tmpdir = tempfile.mkdtemp(prefix="ltx25_i2v_")
                tmp_path = os.path.join(tmpdir, "input_frame.png")
                image.resize((width, height), Image.LANCZOS).save(tmp_path)
                image_conds.append(ImageConditioningInput(
                    path=tmp_path, frame_idx=0, strength=1.0))

            print(f"Generating video (LTX-2.5): {width}x{height}, "
                  f"{num_frames} frames, {num_inference_steps} steps "
                  f"(audio discarded — visual-only)")

            video_guider, audio_guider = build_guiders(guidance_scale)
            from configs.prompts import get_negative_prompt
            negative_prompt = get_negative_prompt()

            result = self._pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                seed=seed,
                height=height,
                width=width,
                num_frames=num_frames,
                frame_rate=float(fps),
                num_inference_steps=num_inference_steps,
                video_guider_params=video_guider,
                audio_guider_params=audio_guider,
                images=image_conds,
            )
            video_iter, _audio, tiling = unpack_pipeline_result(result)

            # Strip the conditioned frame 0 BEFORE encoding.
            n_strip = 1 if image_conds else 0
            if n_strip:
                video_iter = strip_leading_frames(video_iter, n_strip)

            os.makedirs(os.path.dirname(output_path) or ".",
                        exist_ok=True)
            tmp_out = f"{output_path}.tmp.{os.getpid()}.mp4"
            encode_video_25(video_iter, fps, tmp_out, tiling,
                            num_frames=num_frames)
            os.replace(tmp_out, output_path)
        finally:
            if tmpdir:
                import shutil
                shutil.rmtree(tmpdir, ignore_errors=True)

        write_run_fingerprint(output_path, dict(
            model="ltx25", mode="i2v" if image_conds else "t2v",
            prompt=prompt, seed=seed, width=width, height=height,
            num_frames=num_frames, fps=fps,
            steps=num_inference_steps, guidance=guidance_scale,
            stripped_leading=n_strip, audio="discarded",
        ))
        print(f"  Video saved to: {output_path}")
        return output_path
