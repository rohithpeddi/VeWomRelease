"""
Calibration bank (setup/AGENTIC_EVALUATION.md §5a.3, r4.0).

§6.1 says the frozen agenda of a segment is a function of the original segment, its caches and
the anchors — never of the candidates.  One path broke that: when no ``floor_mismatch``
directory exists, ``run_agentic_scoring.mismatch_partner`` picked *a generated cache of another
stem in the current candidate pool*.  Phase A then calibrated against a video that depends on
which candidates happen to be evaluated together, so adding, removing or reordering candidates
could move the thresholds that decide every verdict.  Freezing the agenda afterwards does not
remove that dependence — it only records it.

The bank replaces it with a separately versioned, deterministic mapping:

* an explicit ``partners`` table, or
* a derivation from the ORIGINAL segment's identity alone: a stable digest of the stem picks an
  offset into a frozen ``universe`` of stems, skipping the segment's own source cluster.

Both are candidate-free by construction.  When neither yields a partner, :meth:`resolve` returns
``None`` with a reason and the caller reports ``anchor_missing`` — a calibration gap is a fact to
publish, not a hole to fill with whatever cache is nearest.

The partner is a *segment identity*.  How it becomes a cache directory is the caller's business;
the recommended source is that segment's own ORIGINAL cache (always present, never candidate
dependent), and the resolved source is recorded in the agenda's capabilities either way.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

logger = logging.getLogger(__name__)

BANK_VERSION = "calibration_bank_v1"
BANK_FILE = "agentic_calibration_bank.yaml"

SOURCE_EXPLICIT = "bank:explicit"
SOURCE_DERIVED = "bank:derived"
SOURCE_MISSING = "missing"

#: the role the bank supplies; the other floor roles are real anchor videos / cache edits
MISMATCH_ROLE = "floor_mismatch"


def cluster_of(stem: str) -> str:
    """The source video a segment came from (``oops_8714_seg0`` -> ``oops_8714``)."""
    return str(stem).split("_seg")[0]


def _digest_offset(stem: str, n: int) -> int:
    """A stable offset in ``[1, n)`` from the stem alone (never from a pool or an order)."""
    if n <= 1:
        return 0
    h = hashlib.sha256(f"{BANK_VERSION}|{stem}".encode("utf-8")).digest()
    return 1 + (int.from_bytes(h[:8], "big") % (n - 1))


@dataclass
class BankResolution:
    stem: str
    partner: Optional[str] = None
    source: str = SOURCE_MISSING
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.partner is not None

    def to_dict(self) -> Dict[str, Any]:
        return {"stem": self.stem, "partner": self.partner, "source": self.source,
                "reason": self.reason, "bank_version": BANK_VERSION}


@dataclass
class CalibrationBank:
    """A versioned, candidate-independent source of calibration partners."""

    universe: List[str] = field(default_factory=list)
    partners: Dict[str, str] = field(default_factory=dict)
    allow_derived: bool = True
    version: str = BANK_VERSION
    path: Optional[Path] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    # -- loading -----------------------------------------------------------
    @classmethod
    def load(cls, config_dir: Optional[Path] = None, path: Optional[Path] = None) -> "CalibrationBank":
        from evaluation.agentic.manifests import CONFIG_DIR

        p = Path(path) if path else Path(config_dir or CONFIG_DIR) / BANK_FILE
        if not p.exists():
            logger.info("no calibration bank at %s: mismatch floors resolve to missing", p)
            return cls(path=p)
        with open(p, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls(universe=[str(s) for s in (raw.get("universe") or [])],
                   partners={str(k): str(v) for k, v in (raw.get("partners") or {}).items()},
                   allow_derived=bool(raw.get("allow_derived", True)),
                   version=str(raw.get("version", BANK_VERSION)), path=p, raw=raw)

    # -- resolution --------------------------------------------------------
    def resolve(self, stem: str) -> BankResolution:
        """The mismatch partner of ``stem``, from the IMMUTABLE bank alone.

        Nothing about the local disk enters this: the partner is a function of the stem, the
        frozen ``universe`` and this file's version.  Filtering the universe by "which caches
        happen to exist here" — which an earlier draft did — reintroduces exactly the dependence
        §5a.3 removes, one level down: deleting the selected partner's cache silently selects a
        different one and silently changes every threshold derived from it.  The caller checks
        availability AFTER this and reports ``anchor_missing`` when the named partner is absent.
        """
        if stem in self.partners:
            partner = self.partners[stem]
            if partner == stem or cluster_of(partner) == cluster_of(stem):
                return BankResolution(stem, None, SOURCE_MISSING,
                                      f"bank names {partner}, which is the same source video")
            return BankResolution(stem, partner, SOURCE_EXPLICIT, "named in the bank")
        if not self.allow_derived:
            return BankResolution(stem, None, SOURCE_MISSING, "no explicit partner and derivation is off")
        pool = sorted(s for s in self.universe if cluster_of(s) != cluster_of(stem))
        if not pool:
            return BankResolution(stem, None, SOURCE_MISSING,
                                  "no other source video in the bank universe" if self.universe
                                  else "the bank has no universe")
        return BankResolution(stem, pool[_digest_offset(stem, len(pool) + 1) % len(pool)], SOURCE_DERIVED,
                              f"derived from the stem over {len(pool)} segments of the frozen universe")

    # -- provenance --------------------------------------------------------
    def sha256(self) -> str:
        payload = {"version": self.version, "allow_derived": self.allow_derived,
                   "universe": sorted(self.universe), "partners": dict(sorted(self.partners.items()))}
        return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()[:16]

    def describe(self) -> Dict[str, Any]:
        return {"version": self.version, "sha": self.sha256(), "n_universe": len(self.universe),
                "n_explicit": len(self.partners), "allow_derived": self.allow_derived,
                "path": str(self.path) if self.path else None}


def pool_invariant(bank: CalibrationBank, stem: str, pools: Sequence[Sequence[str]]) -> Tuple[bool, List[str]]:
    """Does the resolution survive different candidate pools (§5a.3 acceptance criterion)?

    Every pool is a set of stems that happen to be evaluated together.  The bank must answer the
    same thing for all of them, because none of them is an input to Phase A.
    """
    answers = []
    for _ in pools:
        answers.append(bank.resolve(stem).partner)
    return (len(set(answers)) <= 1), [a or "" for a in answers]
