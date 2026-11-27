"""
VBench prompt resolution (Phase 0).

The prompt-conditioned VBench dimensions (color, scene, appearance style,
overall consistency, object class, multiple objects, human action, spatial
relationship) need the text prompt each video was generated from. Generation
records that text in the manifests written next to the outputs:

- ``generation_manifest.json``        (I2V)
- ``v2v_generation_manifest.json``    (V2V)
- ``anticipation_manifest.json``      (anticipation)

Each manifest is a JSON array of entries with at least ``output_path`` and
``prompt`` (see GENERATION.md). This module builds a stem→prompt index from any
manifests it can find and resolves a prompt for a given evaluation video by
matching filename stems.

**D5 note:** for anticipation outputs the recorded ``prompt`` is the VLM
state-faithful prompt. If the team later decides alignment should be scored
against the GT step description instead, point :class:`VBenchPromptResolver` at
an explicit prompt file (``{stem: prompt}`` JSON) via ``prompt_file=``.

A resolver instance also caches a small JSON ``prompt_used`` so each video's
``vbench.json`` records exactly which prompt produced its alignment scores.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

_MANIFEST_GLOBS = (
    "generation_manifest.json",
    "v2v_generation_manifest.json",
    "anticipation_manifest.json",
)


class VBenchPromptResolver:
    """Resolve a generation prompt for an evaluation video by filename stem.

    Parameters
    ----------
    output_dir : Path or None
        Generation output root to scan for manifests. ``None`` → resolved from
        the active config via ``get_output_dir()``.
    prompt_file : Path or None
        Optional explicit ``{stem: prompt}`` JSON mapping that takes precedence
        over the manifests (use this to override D5 with GT descriptions).
    """

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        prompt_file: Optional[Path] = None,
    ):
        self._index: Dict[str, str] = {}
        self._loaded = False
        self._output_dir = output_dir
        self._prompt_file = prompt_file

    # -- index construction ----------------------------------------------

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True

        out_dir = self._output_dir
        if out_dir is None:
            from configs import get_output_dir
            out_dir = get_output_dir()

        self._index.update(self._scan_manifests(Path(out_dir)))

        # Explicit prompt file overrides manifest entries.
        if self._prompt_file is not None:
            pf = Path(self._prompt_file)
            if not pf.exists():
                raise FileNotFoundError(f"prompt_file not found: {pf}")
            with open(pf, "r", encoding="utf-8") as f:
                mapping = json.load(f)
            for k, v in mapping.items():
                self._index[Path(k).stem] = str(v)
            logger.info("VBenchPromptResolver: loaded %d prompt overrides from %s",
                        len(mapping), pf)

        logger.info("VBenchPromptResolver: indexed %d generation prompts.",
                    len(self._index))

    @staticmethod
    def _scan_manifests(out_dir: Path) -> Dict[str, str]:
        index: Dict[str, str] = {}
        if not out_dir.exists():
            logger.info(
                "VBenchPromptResolver: output dir %s not found — no prompts "
                "available (expected for original/non-generated videos).", out_dir,
            )
            return index
        files: List[Path] = []
        for name in _MANIFEST_GLOBS:
            files.extend(out_dir.glob(name))
            files.extend(out_dir.glob(f"**/{name}"))
        for mf in sorted(set(files)):
            with open(mf, "r", encoding="utf-8") as f:
                entries = json.load(f)
            if not isinstance(entries, list):
                raise ValueError(f"Manifest {mf} is not a JSON array.")
            for entry in entries:
                out_path = entry.get("output_path")
                prompt = entry.get("prompt")
                if out_path and prompt:
                    index[Path(out_path).stem] = str(prompt)
        return index

    # -- resolution -------------------------------------------------------

    def resolve(self, video_path: str) -> Optional[str]:
        """Return the prompt for *video_path*, or ``None`` if unknown."""
        self._ensure_loaded()
        stem = Path(video_path).stem
        if stem in self._index:
            return self._index[stem]
        # Tolerate post-processing suffixes (e.g. "_final", "_concat").
        for known_stem, prompt in self._index.items():
            if stem.startswith(known_stem) or known_stem.startswith(stem):
                return prompt
        return None
