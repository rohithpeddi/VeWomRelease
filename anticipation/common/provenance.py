"""
Prompt + config provenance fingerprint for prediction files.

Every pipeline stamps ``stage_context["provenance"]`` with hashes of the
behaviour-shaping prompts and source modules, the effective run/model config,
and a compact ``fingerprint`` over all of it.  The driver can then gate
``skip_existing`` on that fingerprint (``skip_existing_policy: fingerprint``
or ``--regenerate-stale``): an existing file whose fingerprint mismatches the
current run's — or that predates fingerprinting entirely — is regenerated
instead of silently preserved from an older pipeline generation.

Dependency-light (stdlib only) so the driver can read fingerprints cheaply.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: Prompt files that shape prediction behaviour across the three settings.
#: One shared list on purpose: a change to any of them invalidates every
#: mode's outputs under the fingerprint policy (slightly over-invalidating,
#: never under-invalidating).
_FINGERPRINT_PROMPTS = (
    "configs/prompts/anticipation/level1_event.yaml",
    "configs/prompts/anticipation/level2_interaction.yaml",
    "configs/prompts/anticipation/level3_scenegraph.yaml",
    "configs/prompts/anticipation/tool_guide.yaml",
    "configs/prompts/anticipation/tool_detail.yaml",
    "configs/prompts/anticipation/zeroshot/anticipation.yaml",
    "configs/prompts/anticipation/zeroshot/single_pass.yaml",
    "configs/prompts/anticipation/zeroshot/detection.yaml",
)

#: Behaviour-critical source modules — hashed into the fingerprint so code
#: changes to the generation/validation/confidence logic invalidate outputs
#: automatically, without whole-repo commit-level over-invalidation (an
#: unrelated commit elsewhere in the monorepo does not churn fingerprints).
_FINGERPRINT_CODE = (
    "anticipation/config.py",
    "anticipation/common/provenance.py",
    "anticipation/common/driver.py",
    "anticipation/common/frames.py",
    "anticipation/common/timestamp_spec.py",
    "anticipation/common/validation.py",
    "anticipation/common/confidence.py",
    "anticipation/common/tools_io.py",
    "anticipation/common/vlm_runner.py",
    "anticipation/common/zeroshot_pipeline.py",
    "anticipation/common/singlepass_pipeline.py",
    "anticipation/forecast/pipeline/loop.py",
    "anticipation/forecast/pipeline/anticipation_pipeline.py",
    "anticipation/detection/pipeline/detection_pipeline.py",
    "anticipation/api_based/api_config.py",
    "anticipation/api_based/api_driver.py",
    "anticipation/api_based/api_runner.py",
    "scripts/run_anticipation.py",
    "scripts/run_early_detection.py",
    "scripts/run_api_anticipation.py",
    "scripts/run_api_early_detection.py",
)


def _sha_files(rel_paths: Any, prefix_parent: bool = False) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for rel in rel_paths:
        p = _PROJECT_ROOT / rel
        key = (f"{p.parent.name}_{p.stem}" if prefix_parent and
               p.parent.name == "zeroshot" else p.stem)
        try:
            out[key] = hashlib.sha1(p.read_bytes()).hexdigest()[:12]
        except OSError:
            out[key] = "unreadable"
    return out


def file_sha1(path: Any) -> Optional[str]:
    """SHA-1 of an arbitrary file (e.g. a timestamp-spec JSON), or None."""
    try:
        return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]
    except (OSError, TypeError):
        return None


_MODEL_METADATA_FILES = {
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
}
_MODEL_WEIGHT_SUFFIXES = {".bin", ".gguf", ".pt", ".pth", ".safetensors"}
_MODEL_SAMPLE_BYTES = 64 * 1024


def model_artifact_sha1(path: Any) -> Optional[str]:
    """Best-effort content signature for a local model directory.

    Metadata files are hashed completely.  Large weight shards contribute
    their relative path, size, and first/last 64 KiB, which detects replaced
    checkpoints without reading hundreds of gigabytes on every run.
    """
    try:
        root = Path(path)
        if not root.is_dir():
            return None
        files = sorted(
            p for p in root.rglob("*")
            if p.is_file() and (
                p.name in _MODEL_METADATA_FILES
                or p.suffix.lower() in _MODEL_WEIGHT_SUFFIXES
            )
        )
    except (OSError, TypeError):
        return None
    if not files:
        return None

    digest = hashlib.sha1()
    for item in files:
        try:
            stat = item.stat()
            rel = item.relative_to(root).as_posix()
            digest.update(f"{rel}\0{stat.st_size}\0".encode("utf-8"))
            with item.open("rb") as stream:
                if (item.name in _MODEL_METADATA_FILES
                        or stat.st_size <= 2 * _MODEL_SAMPLE_BYTES):
                    digest.update(stream.read())
                else:
                    digest.update(stream.read(_MODEL_SAMPLE_BYTES))
                    stream.seek(-_MODEL_SAMPLE_BYTES, 2)
                    digest.update(stream.read(_MODEL_SAMPLE_BYTES))
        except OSError:
            digest.update(f"{item.name}\0unreadable\0".encode("utf-8"))
    return digest.hexdigest()[:12]


def build_provenance(cfg: Any, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Provenance block for ``stage_context`` (incl. ``fingerprint``).

    ``cfg`` is an :class:`~anticipation.config.AnticipationConfig`.  The
    fingerprint covers the **complete behaviour configuration** — frame
    sampling, detection stages, the full forecast block (levels, temporal,
    tool-context settings), timestamps config, single-pass windowing,
    refine/confidence, and the generation budget — plus the prompt files and
    the behaviour-critical source modules.  Parallelism and filesystem roots
    are excluded; the driver supplies the effective model configuration,
    including VLM overrides, as run-scoped provenance.

    ``extra`` merges additional run-scoped entries into the block BEFORE the
    fingerprint is computed.  Drivers use it for the active horizon, model
    configuration/revision, and per-dataset timestamp-spec content hash.
    """
    prov: Dict[str, Any] = {
        "prompt_sha1": _sha_files(_FINGERPRINT_PROMPTS, prefix_parent=True),
        "code_sha1": _sha_files(_FINGERPRINT_CODE),
        "config_sha1": _sha_files(("configs/all_models/perception.yaml",)),
        "tasks": list(getattr(cfg, "tasks", []) or []),
        "horizons": list(getattr(cfg, "horizons", []) or []),
        "frames": dataclasses.asdict(cfg.frames),
        "detection": dataclasses.asdict(cfg.detection),
        "forecast": dataclasses.asdict(cfg.forecast),
        "timestamps": dataclasses.asdict(cfg.timestamps),
        "single_pass": dataclasses.asdict(cfg.single_pass),
        "refine": dataclasses.asdict(cfg.refine),
        "confidence": dataclasses.asdict(cfg.confidence),
        "max_new_tokens": int(getattr(cfg, "max_new_tokens", 0)),
    }
    if extra:
        prov.update(extra)
    prov["fingerprint"] = fingerprint_hash(prov)
    return prov


def fingerprint_hash(provenance: Dict[str, Any]) -> str:
    """Stable compact hash over a provenance block (fingerprint excluded)."""
    core = {k: v for k, v in provenance.items() if k != "fingerprint"}
    return hashlib.sha1(
        json.dumps(core, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]


def read_fingerprint(path: Any) -> Optional[str]:
    """The ``fingerprint`` stored in a prediction file, or ``None``.

    ``None`` covers every failure mode — missing file, unparseable JSON,
    or a file written before provenance stamping existed — all of which the
    fingerprint skip-policy treats as *stale*.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return (data.get("stage_context", {})
                .get("provenance", {})
                .get("fingerprint")) or None
    except (OSError, ValueError, AttributeError):
        return None
