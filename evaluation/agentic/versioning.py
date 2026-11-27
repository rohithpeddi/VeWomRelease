"""
What ``evaluator_version`` must cover (setup/AGENTIC_EVALUATION.md §5a.8, r4.0).

Until r4.0 the version hashed the effective configuration, the manifests and the named rule
versions.  It did NOT hash the code that turns caches into numbers, nor the exact model weights
the Planner and Verifier ran on.  Two consequences, both silent:

* editing a metric (or the executor, or the alignment) changed every number while the evaluator
  identity stayed the same, so two incompatible tables could be merged without a refusal;
* a "rule version" is a promise about behaviour that only its author keeps — ``semantic_rules_v2``
  named a rule, not the code implementing it.

This module supplies the two missing components:

``implementation_sha256``  a digest of the source files that produce numbers: the ``agentic``
                           package, the scoring modules and skills it calls, and — since the
                           r4.0 review — ``models/vlms/``, the LOADER.  The r3.16 defect was a
                           loader that instantiated a text-only class: every observation changed
                           while the configuration, the prompts and the weights stayed identical,
                           so nothing downstream could notice.  Any edit is a new evaluator
                           version, and a stale frozen agenda is rebuilt instead of reused.
``model_revision``         an identifier for the checkpoint actually on disk.  Marker files alone
                           are NOT one: two fine-tunes of a base model ship byte-identical
                           ``config.json`` and tokenizer files, so a marker digest gives different
                           weights the same name.  The ladder is: an immutable snapshot / recorded
                           revision id, else a digest of the WEIGHT MANIFEST (every shard's path
                           and byte size) with the markers, else — with ``verify=True`` — a digest
                           of the weight CONTENTS, else an explicit ``@markers:`` / ``@unknown``.

Everything but ``verify=True`` is cheap (one ``stat`` per shard; small JSON files) and is computed
once per process.
"""

from __future__ import annotations

import hashlib
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

VERSIONING_VERSION = "versioning_v1"

REPO_ROOT = Path(__file__).resolve().parents[2]

#: every directory whose python files decide a number; ``glob`` patterns relative to the repo root.
#: ``models/vlms`` is here because the LOADER decides what the Planner and Verifier actually are —
#: the r3.16 defect was a loader that instantiated a text-only class, which changed every
#: observation while leaving the configuration, the prompts and the weights identical.
IMPLEMENTATION_GLOBS: Tuple[str, ...] = (
    "evaluation/agentic/*.py",
    "evaluation/scoring/*.py",
    "evaluation/skills/*.py",
    "evaluation/run_agentic_scoring.py",
    "models/vlms/*.py",
)

#: small files that identify a checkpoint's CONFIGURATION (never its weights)
MODEL_MARKER_FILES: Tuple[str, ...] = (
    "config.json", "generation_config.json", "preprocessor_config.json",
    "processor_config.json", "tokenizer_config.json", "model.safetensors.index.json",
)

#: weight files: their names and sizes are the manifest; their contents only under ``verify``
WEIGHT_SUFFIXES: Tuple[str, ...] = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".npz")

#: files that carry an IMMUTABLE checkpoint id when the download tooling wrote one
REVISION_FILES: Tuple[str, ...] = ("revision.txt", "REVISION", ".revision")


def _digest_files(paths: Sequence[Path], *, content: bool) -> str:
    h = hashlib.sha256()
    for p in paths:
        try:
            rel = p.relative_to(REPO_ROOT)
        except ValueError:
            rel = p
        h.update(str(rel).replace("\\", "/").encode("utf-8"))
        try:
            if content:
                h.update(p.read_bytes())
            else:
                st = p.stat()
                h.update(f"|{st.st_size}|{st.st_mtime_ns}".encode())
        except OSError as e:                       # a file that cannot be read is part of the state
            h.update(f"|unreadable:{type(e).__name__}".encode())
    return h.hexdigest()


def implementation_files(root: Optional[Path] = None) -> List[Path]:
    root = Path(root or REPO_ROOT)
    out: List[Path] = []
    for pattern in IMPLEMENTATION_GLOBS:
        out.extend(sorted(p for p in root.glob(pattern) if p.is_file() and "__pycache__" not in p.parts))
    return sorted(set(out))


@lru_cache(maxsize=4)
def implementation_sha256(root: Optional[str] = None) -> str:
    """Content digest of the code that produces numbers (16 hex chars)."""
    files = implementation_files(Path(root) if root else None)
    if not files:
        logger.warning("no implementation files found under %s: the version cannot cover the code", root or REPO_ROOT)
        return "none"
    return _digest_files(files, content=True)[:16]


def implementation_manifest(root: Optional[Path] = None) -> Dict[str, str]:
    """Per-file digests — what to diff when two runs disagree about the evaluator version."""
    out: Dict[str, str] = {}
    for p in implementation_files(root):
        try:
            rel = str(p.relative_to(Path(root or REPO_ROOT))).replace("\\", "/")
        except ValueError:
            rel = p.name
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
    return out


def _checkpoint_dir(model_key: str, model_dir: Optional[str]) -> Optional[Path]:
    key = str(model_key or "unknown")
    if model_dir:
        p = Path(model_dir)
        if p.name == key and p.exists():
            return p
        if (p / key).exists():
            return p / key
        # a path given directly to the checkpoint (an HF snapshot directory is named by its sha,
        # never by the model key), recognised by what is in it
        if p.exists() and (any((p / n).exists() for n in MODEL_MARKER_FILES) or weight_manifest(p)):
            return p
        return None
    try:
        from configs import get_model_dir

        cand = Path(get_model_dir()) / key
        return cand if cand.exists() else None
    except Exception:                               # noqa: BLE001 — no site config is not an error here
        return None


def _immutable_revision(path: Path) -> Optional[str]:
    """An id that cannot be reused for different bytes, when the download left one behind.

    A Hugging Face snapshot directory is ``.../snapshots/<commit sha>/``; ``hf download`` and the
    aria2c workflow both produce that layout, and the sha is the strongest identifier available
    without hashing gigabytes.
    """
    parts = list(Path(path).resolve().parts)
    for i, part in enumerate(parts[:-1]):
        if part == "snapshots" and i + 1 < len(parts):
            sha = parts[i + 1]
            if len(sha) >= 7 and all(c in "0123456789abcdef" for c in sha.lower()):
                return f"hf:{sha[:12]}"
    for name in REVISION_FILES:
        f = Path(path) / name
        if f.exists():
            try:
                text = f.read_text(encoding="utf-8").strip().split()[0]
            except (OSError, IndexError):
                continue
            if text:
                return f"rev:{text[:40]}"
    return None


def weight_manifest(path: Path) -> List[Tuple[str, int]]:
    """``(name, size)`` of every weight shard, sorted — the checkpoint's shape on disk."""
    out: List[Tuple[str, int]] = []
    for p in sorted(Path(path).rglob("*")):
        if p.is_file() and p.suffix.lower() in WEIGHT_SUFFIXES:
            try:
                out.append((str(p.relative_to(path)).replace("\\", "/"), p.stat().st_size))
            except OSError:
                continue
    return out


@lru_cache(maxsize=8)
def model_revision(model_key: str, model_dir: Optional[str] = None, verify: bool = False) -> str:
    """An identifier for the checkpoint actually on disk.

    Marker files alone are NOT an identity: two fine-tunes of one base model ship byte-identical
    `config.json` / tokenizer files, so hashing only those gives different weights the same name
    — the failure this function exists to prevent.  In order of strength:

    ``<key>@hf:<sha>``     an immutable snapshot / recorded revision id;
    ``<key>@w<digest>``    a digest of the WEIGHT MANIFEST (every shard's path and byte size) and
                           the marker files — different weights of the same architecture differ in
                           shard sizes in practice, and a manifest costs one ``stat`` per shard;
    ``<key>@wv<digest>``   with ``verify=True``, a digest of the weight CONTENTS (minutes, and
                           tens of GB of reads: for a release run, not for every invocation);
    ``<key>@markers:...``  weights present but unreadable / absent, stated as such;
    ``<key>@unknown``      no checkpoint at that path.
    """
    key = str(model_key or "unknown")
    path = _checkpoint_dir(key, model_dir)
    if path is None:
        return f"{key}@unknown"
    rev = _immutable_revision(path)
    if rev is not None:
        return f"{key}@{rev}"
    markers = [Path(path) / n for n in MODEL_MARKER_FILES if (Path(path) / n).exists()]
    shards = weight_manifest(path)
    if not shards:
        if not markers:
            return f"{key}@nomarkers"
        # configuration without weights identifies an architecture, not a checkpoint: say so
        return f"{key}@markers:{_digest_files(sorted(markers), content=True)[:12]}"
    if verify:
        weight_paths = [Path(path) / name for name, _ in shards]
        return f"{key}@wv{_digest_files(sorted(weight_paths) + sorted(markers), content=True)[:12]}"
    h = hashlib.sha256()
    for name, size in shards:
        h.update(f"{name}|{size}\n".encode("utf-8"))
    if markers:
        h.update(_digest_files(sorted(markers), content=True).encode())
    return f"{key}@w{h.hexdigest()[:12]}"


def component_versions() -> Dict[str, str]:
    """Every named rule version the evaluator runs under, collected in one place (§5a.8)."""
    from evaluation.agentic.calibration_bank import BANK_VERSION
    from evaluation.agentic.identity import IDENTITY_VERSION
    from evaluation.agentic.outcome import OUTCOME_VERSION
    from evaluation.agentic.schema import SCHEMA_VERSION
    from evaluation.agentic.semantic import SEMANTIC_RULES_VERSION
    from evaluation.agentic.status_rules import STATUS_RULES_VERSION
    from evaluation.agentic.tempo import TEMPO_VERSION
    from evaluation.scoring.artefact_corroboration import CORROBORATION_VERSION
    from evaluation.scoring.cache_keys import CACHE_KEYS_VERSION
    from evaluation.scoring.timeline import TIMELINE_VERSION

    return {"schema": SCHEMA_VERSION, "status_rules": STATUS_RULES_VERSION,
            "semantic_rules": SEMANTIC_RULES_VERSION, "tempo": TEMPO_VERSION,
            "cache_keys": CACHE_KEYS_VERSION, "timeline": TIMELINE_VERSION,
            "identity": IDENTITY_VERSION, "outcome": OUTCOME_VERSION,
            "calibration_bank": BANK_VERSION, "artefact_corroboration": CORROBORATION_VERSION,
            "versioning": VERSIONING_VERSION}
