"""The prompt (§3), versioned and hashed.

The SAME prompt serves the zero-shot base model and every fine-tuned arm.  If they differed,
E1 would compare two prompts and call the difference a model difference.  ``prompt_version()``
is the digest of both prompt files and is stamped into every prediction file.

The prompt never carries the generator, the caption, the scene id or the split (§3).
:func:`assert_blind` is called on every rendered prompt in the data build, because "we would
never put the generator in the prompt" is exactly the kind of thing that is true until someone
adds a debugging field.
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path
from string import Template
from typing import Any, Dict, List, Optional, Sequence

import yaml

from training.physics.contracts import CATEGORIES, load_contract, load_mechanisms
from training.physics.rows import Row

REPO_ROOT = Path(__file__).resolve().parents[2]
SYSTEM_FILE = REPO_ROOT / "configs" / "prompts" / "physics" / "system.yaml"
SCHEMA_PROMPT_FILE = REPO_ROOT / "configs" / "prompts" / "physics" / "schemas.yaml"
PRO_TAXONOMY_FILE = REPO_ROOT / "configs" / "evaluation" / "agentic_pro_taxonomy.yaml"


@lru_cache(maxsize=2)
def _load(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=1)
def prompt_version() -> str:
    h = hashlib.sha256()
    for p in (SYSTEM_FILE, SCHEMA_PROMPT_FILE):
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


@lru_cache(maxsize=1)
def taxonomy_table() -> str:
    """C1–C8 verbatim from the PRO taxonomy (§3).  Rendered by PRO itself where PRO is
    importable, so the two systems cannot show annotators and the model different definitions."""
    try:
        from evaluation.agentic_pro.taxonomy import load_taxonomy   # noqa: PLC0415
        return load_taxonomy().render_table()
    except Exception:                                               # pragma: no cover - fallback
        with open(PRO_TAXONOMY_FILE, "r", encoding="utf-8") as f:
            tax = yaml.safe_load(f) or {}
        rows: List[str] = []
        for cid in CATEGORIES:
            spec = (tax.get("categories") or {}).get(cid) or {}
            mechs = ", ".join(load_mechanisms().get(cid, ())) or "(free text, at most 12 words)"
            rows.append("%s %s: %s\n    not: %s\n    mechanisms: %s"
                        % (cid, spec.get("name", ""), str(spec.get("definition", "")).strip(),
                           spec.get("exclusion", "-"), mechs))
        return "\n".join(rows)


def sampling_fps(duration_s: float, contract: Optional[Dict[str, Any]] = None) -> int:
    """``f_s = min(8, floor(64 / duration))`` (§2.7) — 8 fps on every Physion clip."""
    c = contract or load_contract()
    s = c.get("sampling") or {}
    cap = int(s.get("fps_cap", 8))
    budget = int(s.get("frame_budget", 64))
    if duration_s <= 0:
        return cap
    return max(1, min(cap, int(budget // duration_s)))


def build_system(duration_s: float, *, fps: Optional[int] = None, two_clip: bool = False,
                 window: Optional[Sequence[float]] = None,
                 contract: Optional[Dict[str, Any]] = None) -> str:
    c = contract or load_contract()
    cfg = _load(str(SYSTEM_FILE))
    alternatives = ", ".join(c.get("alternatives") or [])
    text = Template(cfg["system"]).safe_substitute(
        duration_s=("%.1f" % float(duration_s)),
        fps=str(fps if fps is not None else sampling_fps(duration_s, c)),
        taxonomy_table=taxonomy_table(),
        alternatives=alternatives)
    if two_clip:
        text += Template(cfg.get("two_clip", "")).safe_substitute()
    if window is not None:
        text += Template(cfg.get("window", "")).safe_substitute(
            window_start_s=("%.1f" % float(window[0])),
            window_end_s=("%.1f" % float(window[1])))
    return text


def build_user(row: Row, contract: Optional[Dict[str, Any]] = None) -> str:
    """The §1.2 phrasing for the row's schema, with its placeholders filled from
    ``row.prompt_args``.  The phrasing is part of the contract: supervision is only meaningful
    under the question that was asked."""
    cfg = _load(str(SCHEMA_PROMPT_FILE))
    spec = cfg.get(row.schema_id)
    if spec is None:
        raise KeyError("no prompt for schema %r" % row.schema_id)
    args = dict(row.prompt_args or {})
    if row.schema_id == "region_one":
        key = "scope_entity" if args.get("entity") else "scope_time"
        args["scope"] = Template(spec[key]).safe_substitute(**_fmt(args))
    return Template(spec["text"]).safe_substitute(**_fmt(args)).strip()


def _fmt(args: Dict[str, Any]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for k, v in args.items():
        out[k] = ("%.1f" % v) if isinstance(v, float) else str(v)
    return out


FORBIDDEN_DEFAULT = ("generator", "scene_id", "split", "has_glitches", "glitch_severity")


def assert_blind(text: str, row: Optional[Row] = None,
                 forbidden_values: Sequence[str] = ()) -> None:
    """Raise if a rendered prompt leaks what the model must not see (§3).

    The generator is the one that matters most: clip length is already a per-generator constant
    (§2.1), so the model has one leak too many already and the prompt must not add a second.
    """
    low = text.lower()
    values = list(forbidden_values)
    if row is not None:
        values += [row.generator, row.scene_id, row.split, row.cell]
        caption = (getattr(row, "caption", None) or "").strip()
        if caption:
            # The captioning prompt names its OUTPUT key "caption"; what must never appear is
            # the caption TEXT, which would hand the model its own target.
            values.append(caption[:48])
    for v in values:
        v = str(v or "").strip().lower()
        if len(v) >= 4 and v in low:
            raise ValueError("prompt leaks %r" % v)
    # The FIELD, not the word: the system prompt legitimately says the video came from a video
    # generator (§0 — synthetic provenance is given), so a bare-word match would reject the
    # correct prompt.  What must never appear is the field being *stated*: "generator: kling25".
    for key in FORBIDDEN_DEFAULT:
        if re.search(r"(\"%s\"|\b%s\s*[:=])" % (re.escape(key), re.escape(key)), low):
            raise ValueError("prompt states the forbidden field %r" % key)


__all__ = ["assert_blind", "build_system", "build_user", "prompt_version", "sampling_fps",
           "taxonomy_table"]
