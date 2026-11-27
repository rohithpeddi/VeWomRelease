"""
Loader for compiled anticipation/detection prompt context.

Reads the per-dataset prompt mappings produced by
``scripts/compile_closed_prompts.py``::

    <root>/<source>/<dataset>_prompts.json   {"<video_id>_seg<N>": "text", ...}

and resolves a clip's ``(dataset, video_id, segment)`` to its compiled prompt
text.  ``source`` is one of ``"detection"`` / ``"anticipation"``.

Kept dependency-free (stdlib only) so it can be imported by both RunningHub
runners without pulling in torch / requests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

#: Horizon suffixes tolerated on compiled keys (multi-horizon compile runs).
_HORIZON_SUFFIXES = ("_early", "_mid", "_late")


def segment_key(video_id: str, segment_id: int) -> str:
    """The compiled-prompt key for a segment: ``{video_id}_seg{N}``."""
    return f"{video_id}_seg{int(segment_id)}"


class PromptContext:
    """Lazily-loaded ``{key: text}`` tables, one per dataset.

    Parameters
    ----------
    root : Path
        Directory holding the ``<source>/<dataset>_prompts.json`` tree
        (the compile step's ``out_dir``).
    source : str
        ``"detection"`` or ``"anticipation"`` — selects the subfolder.
    """

    def __init__(self, root: Path, source: str):
        self.root = Path(root)
        self.source = source
        self._by_dataset: Dict[str, Dict[str, str]] = {}

    def _table(self, dataset: str) -> Dict[str, str]:
        if dataset not in self._by_dataset:
            path = self.root / self.source / f"{dataset}_prompts.json"
            table: Dict[str, str] = {}
            if path.exists():
                try:
                    table = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    table = {}
            self._by_dataset[dataset] = table
        return self._by_dataset[dataset]

    def prompts_file(self, dataset: str) -> Path:
        """Path of the compiled prompts JSON for a dataset (may not exist)."""
        return self.root / self.source / f"{dataset}_prompts.json"

    def lookup(
        self, dataset: Optional[str], video_id: Optional[str],
        segment_id: Optional[int],
    ) -> Tuple[Optional[str], Optional[str]]:
        """Return ``(text, matched_key)`` for a segment, or ``(None, key)``.

        Tries the exact ``{video_id}_seg{N}`` key first, then the
        horizon-suffixed variants (``_early``/``_mid``/``_late``) in order.
        """
        if not dataset or not video_id or segment_id is None:
            return None, None
        table = self._table(dataset)
        base = segment_key(video_id, segment_id)
        if base in table:
            return table[base], base
        for suf in _HORIZON_SUFFIXES:
            if base + suf in table:
                return table[base + suf], base + suf
        return None, base

    def dataset_count(self, dataset: str) -> int:
        """Number of compiled keys available for a dataset."""
        return len(self._table(dataset))
