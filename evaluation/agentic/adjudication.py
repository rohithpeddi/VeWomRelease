"""
Frozen adjudication decisions (§3.3, §6.2).

An adjudication may change a check's STATUS between ``observed`` and
``unresolved`` — never its value. Decisions are stored per evaluator
version, hashed into the compat key, and applied identically on re-runs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

from evaluation.agentic.schema import ST_OBSERVED, ST_UNRESOLVED, CheckResult
from evaluation.agentic.status_rules import verdict_from_score

ALLOWED = (ST_OBSERVED, ST_UNRESOLVED)


def load_adjudications(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not Path(path).exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f) or {}


def adjudications_sha256(path: Optional[Path]) -> Optional[str]:
    if path is None or not Path(path).exists():
        return None
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def apply_adjudications(results: Dict[str, CheckResult], adjudications: Dict[str, Any],
                        segment: str, gen_video_id: str) -> int:
    """Apply frozen decisions for (segment, candidate). Returns the count applied."""
    decisions = ((adjudications.get(segment) or {}).get(gen_video_id) or {})
    n = 0
    for check_id, decision in decisions.items():
        r = results.get(check_id)
        if r is None or not isinstance(decision, dict):
            continue
        new_status = decision.get("status")
        if new_status not in ALLOWED:
            continue
        if new_status == ST_OBSERVED and r.score is None:
            continue                      # cannot observe without a value
        r.status = new_status
        r.reason = f"adjudicated:{decision.get('reason', '')}"
        r.verdict = verdict_from_score(r.score) if new_status == ST_OBSERVED else ""
        r.adjudicated = True
        n += 1
    return n
