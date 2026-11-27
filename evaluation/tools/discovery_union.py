"""Discovery-vocabulary union for generated videos (review 11).

Step 1 discovers each video's object vocabulary on that video alone, so a generation in which the
VLM did not name the person (OOPS 8714, wan2.7: ``bottle, cooler, cup, flag, hand, table, truck``)
is never even searched for one, and every person-level comparison against the original then reads
"missing" -- indistinguishable from the person having vanished. Reference fidelity asks whether the
ORIGINAL's entities behave the same, so the original's vocabulary must be queried on the generation.

``run_tools --discovery-union-root <original cache root>`` enables it: step 2 detects each generated
video with the union of its own discovered objects and the paired original's (matched on the
``{video}_seg{N}`` base). A prompt whose canonical class the generation already searches for is not
duplicated (``man`` beside ``people`` would double-detect). Kept free of model imports so it can be
unit-tested without the perception stack.

The union can only carry over what the ORIGINAL's own discovery named, and on four of the five
pilot segments it named no person either (6369 `barbell, floor, glass window`; 2447 `basket`;
cc 112 `package`; cc 190 `sink, faucet, spatula`) although a person is the subject of every OOPS
clip and hands are the subject of every CaptainCook one. ``--always-prompts person,hand`` therefore
adds a standing vocabulary to EVERY video of a run, original or generated, under the same canonical
de-duplication. It is a run-level decision, not a per-video one: adding a class changes what the
detector looks for, so a cache built with it is not comparable to one built without.
"""

from __future__ import annotations

import functools
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

from evaluation.scoring.cache_io import seg_base_of
from evaluation.scoring.common import canonical_label

logger = logging.getLogger(__name__)

DISCOVERY_UNION_ENV = "VEWOM_DISCOVERY_UNION_ROOT"
ALWAYS_PROMPTS_ENV = "VEWOM_ALWAYS_PROMPTS"


@functools.lru_cache(maxsize=None)
def discovery_index(root: str) -> Dict[str, Path]:
    """``{seg_base: vlm_discovery.json}`` for every cached video under ``root`` (one or two levels deep)."""
    index: Dict[str, Path] = {}
    base = Path(root)
    for pattern in ("*/vlm_discovery.json", "*/*/vlm_discovery.json"):
        for f in sorted(base.glob(pattern)):
            index.setdefault(seg_base_of(f.parent.name), f)
    return index


def union_paired_discovery(video_path: Path, prompts: List[str]) -> List[str]:
    """``prompts`` plus the paired original's discovered objects (new canonical classes only)."""
    root = os.environ.get(DISCOVERY_UNION_ENV)
    if not root:
        return list(prompts)
    disc = discovery_index(root).get(seg_base_of(video_path.stem))
    if disc is None:
        logger.warning("  discovery union: no original cache for '%s' under %s", video_path.stem, root)
        return list(prompts)
    with open(disc) as f:
        wrapper = json.load(f)
    data = wrapper.get("data", wrapper) if isinstance(wrapper, dict) else {}
    have = {canonical_label(p) for p in prompts}
    added: List[str] = []
    for obj in (data.get("objects", []) if isinstance(data, dict) else []) or []:
        c = canonical_label(obj)
        if c and c not in have:
            have.add(c)
            added.append(str(obj))
    if added:
        logger.info("  discovery union for '%s': +%s (from %s)", video_path.stem, added, disc.parent.name)
    return list(prompts) + added


def always_prompts(prompts: List[str], video_path: Optional[Path] = None) -> List[str]:
    """``prompts`` plus the run's standing vocabulary (``--always-prompts``), canonically de-duplicated."""
    raw = os.environ.get(ALWAYS_PROMPTS_ENV) or ""
    wanted = [w.strip() for w in raw.split(",") if w.strip()]
    if not wanted:
        return list(prompts)
    have = {canonical_label(p) for p in prompts}
    added: List[str] = []
    for w in wanted:
        c = canonical_label(w)
        if c and c not in have:
            have.add(c)
            added.append(w)
    if added:
        logger.info("  always-prompts for '%s': +%s", getattr(video_path, "stem", "?"), added)
    return list(prompts) + added


def augment_prompts(video_path: Path, prompts: List[str]) -> List[str]:
    """Step 2's full prompt list: discovered + the paired original's + the run's standing vocabulary."""
    return always_prompts(union_paired_discovery(video_path, prompts), video_path)
