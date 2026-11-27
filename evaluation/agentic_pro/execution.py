"""
The execution profile: caps, sampling, seeds, and the ``omitted`` bookkeeping (§9.3).

r4.0 keeps execution options outside ``evaluator_version`` so a frozen agenda can be reused
across runs.  PRO keeps that rule and adds the thing it was missing: **the caps decide WHICH
failures get examined**, so two runs with different caps are not the same measurement.  A run
with ``l1.max_candidates: 4`` looked at a third of the candidates a run with 12 looked at; the
numbers are not comparable, and before r0.2 nothing in the report said so.

So every run computes an ``execution_profile`` hash over the effective caps, the sampling
settings, the MLLM seeds and decoding parameters, and the timeline source.  The hash rides on
every cache key and in every report, and every cap that fired is listed per video with the count
of ``omitted`` entries it produced.

**Two kinds of table.**  A *benchmark* table requires profile equality — the aggregator refuses
to put two profiles in one.  An *ablation* table is DECLARED with the settings it varies; the
aggregator requires equality of the hash computed over every field NOT named in ``varied``,
prints the varied settings as columns, and stamps the table ``ablation`` so it can never be
mistaken for, or merged into, a benchmark table.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

logger = logging.getLogger(__name__)

EXECUTION_VERSION = "agentic_pro_execution_v1"

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs" / "evaluation"
EXECUTION_FILE = "agentic_pro_execution.yaml"

LAYERS: Tuple[str, ...] = ("L1", "L2", "L3", "L4", "L5")

#: the fields the profile hash covers, as dotted paths into the effective settings. Anything not
#: named here is NOT part of the profile — and if it changes a number, it belongs in
#: `evaluator_version` instead, not here.
PROFILE_FIELDS: Tuple[str, ...] = (
    "caps.l1.max_candidates", "caps.l1.max_looks",
    # r0.8: tool skeletons per L2 window prompt, after repeats collapse (None = all, pre-r0.8)
    "caps.l2.max_skeletons",
    "caps.l4.max_rubrics", "caps.l4.max_new_candidates",
    "caps.l5.max_explanations",
    "layers",
    "sampling.frames_per_grid", "sampling.crop_px", "sampling.decode_backend",
    "sampling.frame_interval",
    "model.seed", "model.temperature", "model.top_p", "model.top_k",
    "model.repetition_penalty", "model.max_new_tokens",
    "model.enable_thinking", "model.looks_seeds",
    # Batch size and composition change the numerics of a SAMPLED row: one batch shares one RNG
    # stream, so a row's tokens depend on which rows accompanied it.  A batched cell and a
    # sequential cell are therefore not the same measurement, and without this field they would
    # hash to the same `execution_profile` and be tabulated together.
    "model.batch_size",
    "timeline.source",
    # Which cache ROOTS the evidence was read from. An overlay root makes tools resolvable that
    # the primary does not hold, so rules that were `unobservable` start firing and categories
    # that were unscorable become scorable. Records written with and without one are therefore
    # different measurements, and — because Phase 0 and the original's records are frozen on disk
    # and REUSED (§9.1) — they must not land on the same path. Hashing the roots is what stops a
    # re-run from silently inheriting thresholds computed when half the caches were invisible.
    "inputs.cache_overlays",
    # WHICH cache tree the evidence came from. `ClosedVideoWorldOODCache` and
    # `ClosedVideoWorldOODCache_fs3` hold the same 2318 generated segments under the SAME
    # directory names and differ only inside the files: frame_interval 3 vs 4 (frame_skip 2 vs 3).
    # A cell read from one and a cell read from the other are two sampling densities, so pooling
    # them into one table would average two instruments — and nothing in the directory name says
    # so. Naming the tree here makes the two hash apart instead of silently merging.
    "inputs.original_root", "inputs.generated_root",
    # WHETHER THE L1 MLLM WINDOW SCAN RAN.  It is proposer 2 of §3.4, and the reason it exists is
    # that the tool rules "cannot propose what no cache measures, and cannot see an object the
    # detector never tracked".  Turning it off therefore narrows what the evaluator is ABLE to
    # find, not merely how fast it finds it — a run without it is blind to exactly the defect
    # class the scan was added for, and its zero for those categories means "nobody looked".
    # Measured on job 72160 it raised `raised_mllm: 0` in all 7 videos while costing 52-286 calls
    # per cell, which is why it is switchable at all; a switch that silently pooled with the
    # switched-on runs would hide the difference in capability.
    "proposers.l1_scan",
    # WHICH ENGINE ran the judge. transformers (`hf`) and vLLM (`vllm`) load the same checkpoint
    # but differ in kernels, batching and seeding: vLLM seeds every request on its own, so a
    # row's sample no longer depends on the rows it travelled with, while `hf` shares one RNG
    # stream per batch. Same weights, different numerics -> different measurement.
    "model.backend",
    # WHERE the §3.6 noise floor comes from. `segment` (r0.7) re-derives thresholds and
    # re-annotates the bank for every segment, with the segment's participants matched into the
    # bank videos; `global` measures one bank per dataset ONCE, each bank video under its own
    # participants, and every segment inherits it. Different floors, so different profiles.
    "calibration.bank_scope", "calibration.n_bank",
    # How many generated videos of one segment are judged concurrently in one process. Their
    # calls share batches, so under `hf` it changes batch composition; it is recorded either way.
    "runner.parallel_videos",
)


def _get(d: Dict[str, Any], path: str) -> Any:
    cur: Any = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _set(d: Dict[str, Any], path: str, value: Any) -> None:
    cur = d
    parts = path.split(".")
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value


@dataclass
class ExecutionProfile:
    """The effective execution settings of one run, plus the hash they reduce to."""

    settings: Dict[str, Any] = field(default_factory=dict)
    source: str = EXECUTION_FILE

    # -- construction -------------------------------------------------------------------------
    @classmethod
    def load(cls, config_dir: Optional[Path] = None, path: Optional[Path] = None,
             overrides: Optional[Dict[str, Any]] = None) -> "ExecutionProfile":
        p = Path(path) if path else Path(config_dir or CONFIG_DIR) / EXECUTION_FILE
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        prof = cls(settings=data, source=str(p.name))
        for k, v in (overrides or {}).items():
            prof.override(k, v)
        return prof

    def override(self, path: str, value: Any) -> None:
        """A CLI override.  It changes the hash, which is the whole point: a run with different
        caps is a different measurement and must not be tabulated beside the default one."""
        if path not in PROFILE_FIELDS and not path.startswith("caps."):
            logger.warning("override %s is outside the execution profile: it will not change the hash", path)
        _set(self.settings, path, value)

    # -- accessors ----------------------------------------------------------------------------
    def get(self, path: str, default: Any = None) -> Any:
        v = _get(self.settings, path)
        return default if v is None else v

    @property
    def layers(self) -> List[str]:
        raw = self.get("layers", list(LAYERS))
        return [str(x).upper() for x in raw if str(x).upper() in LAYERS]

    def runs_layer(self, layer: str) -> bool:
        """``--layers`` runs any PREFIX: L3 without L2 is not a configuration, it is a bug."""
        want = str(layer).upper()
        active = self.layers
        return want in active and all(l in active for l in LAYERS[:LAYERS.index(want)])

    def cap(self, path: str, default: int) -> int:
        v = self.get(f"caps.{path}", default)
        try:
            return max(0, int(v))
        except (TypeError, ValueError):
            return default

    @property
    def scan_enabled(self) -> bool:
        """Does proposer 2 (the L1 MLLM window scan, §3.4) run in this profile?

        Default TRUE.  The measured zero yield is evidence the scan is not working as
        implemented, not proof the capability is unwanted, so the default keeps it and the fast
        profile turns it off explicitly.  Either way `proposers.l1_scan` is in the hash, so the
        two cannot be tabulated together.
        """
        v = self.get("proposers.l1_scan", True)
        if isinstance(v, str):
            return v.strip().lower() not in ("0", "false", "no", "off", "never")
        return bool(v)

    def look_seed(self, i: int) -> int:
        seeds = self.get("model.looks_seeds") or [self.get("model.seed", 0)]
        return int(seeds[i % len(seeds)])

    # -- the hash -----------------------------------------------------------------------------
    def fields(self, exclude: Sequence[str] = ()) -> Dict[str, Any]:
        skip = set(exclude)
        return {f: _get(self.settings, f) for f in PROFILE_FIELDS if f not in skip}

    def sha256(self, exclude: Sequence[str] = ()) -> str:
        payload = json.dumps(self.fields(exclude), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    @property
    def profile_hash(self) -> str:
        return self.sha256()

    def describe(self) -> Dict[str, Any]:
        return {"execution_profile": self.profile_hash, "version": EXECUTION_VERSION,
                "source": self.source, "fields": self.fields()}


# ------------------------------------------------------------------------------------------
# Caps and `omitted` bookkeeping
# ------------------------------------------------------------------------------------------


@dataclass
class CapLedger:
    """Which caps fired, and how much work each one stopped.

    Every ``omitted`` entry is a piece of evidence the run CHOSE not to gather, so it enters the
    optimistic bound only and the cap that produced it is named in the report.  A cap that never
    fired is still listed (with zero) so a reader can tell "we looked at everything" from "we
    looked at everything we allowed ourselves to look at".
    """

    fired: Dict[str, int] = field(default_factory=dict)
    considered: Dict[str, int] = field(default_factory=dict)
    #: several videos of one segment may be judged on threads sharing this ledger
    #: (`runner.parallel_videos`); a read-modify-write on a dict is not atomic across them
    _lock: Any = field(default_factory=threading.RLock, repr=False, compare=False)

    def take(self, name: str, items: Sequence[Any], limit: int) -> Tuple[List[Any], List[Any]]:
        """``(kept, omitted)`` — and the ledger records both counts under ``name``."""
        with self._lock:
            self.considered[name] = self.considered.get(name, 0) + len(items)
            self.fired.setdefault(name, 0)
            if limit is None or limit < 0 or len(items) <= limit:
                return list(items), []
            kept, dropped = list(items[:limit]), list(items[limit:])
            self.fired[name] = self.fired.get(name, 0) + len(dropped)
        logger.info("cap %s fired: %d of %d entries omitted", name, len(dropped), len(items))
        return kept, dropped

    def note(self, name: str, n_omitted: int = 1, n_considered: Optional[int] = None) -> None:
        """A cap that fired somewhere the ledger did not do the cutting itself.

        The omitted work was, by definition, work the run CONSIDERED doing, so it must enter
        ``considered`` too.  ``setdefault(name, 0)`` left it at zero and produced the arithmetic
        that cannot be true — ``caps_fired: {"l5.max_explanations": 7}`` against
        ``caps_considered: {"l5.max_explanations": 0}`` on a live CaptainCook cell: seven pieces of
        evidence omitted out of none.  A caller that knows the full population passes
        ``n_considered`` (kept + omitted); one that does not gets the floor, ``n_omitted``, which
        under-counts the population but can never break ``fired <= considered``.
        """
        n_omitted = max(0, int(n_omitted))
        n_considered = n_omitted if n_considered is None else max(n_omitted, int(n_considered))
        with self._lock:
            self.fired[name] = self.fired.get(name, 0) + n_omitted
            self.considered[name] = self.considered.get(name, 0) + n_considered

    @property
    def any_fired(self) -> bool:
        return any(v > 0 for v in self.fired.values())

    @property
    def overcounted(self) -> Dict[str, Tuple[int, int]]:
        """Caps whose ledger says more work was omitted than was ever considered.

        It must always be empty: ``fired`` counts a subset of ``considered``.  It is computed
        rather than asserted so that a future accounting error is REPORTED (in the log and in the
        report) instead of being clamped out of sight.
        """
        return {k: (v, self.considered.get(k, 0)) for k, v in self.fired.items()
                if v > self.considered.get(k, 0)}

    def to_dict(self) -> Dict[str, Any]:
        bad = self.overcounted
        for name, (fired, considered) in sorted(bad.items()):
            logger.error("cap ledger %s: %d omitted of %d considered — fired cannot exceed "
                         "considered; the accounting is wrong", name, fired, considered)
        return {"caps_fired": {k: v for k, v in sorted(self.fired.items()) if v > 0},
                "caps_considered": dict(sorted(self.considered.items())),
                "any_cap_fired": self.any_fired,
                "caps_overcounted": {k: list(v) for k, v in sorted(bad.items())}}


# ------------------------------------------------------------------------------------------
# Table compatibility (§9.3)
# ------------------------------------------------------------------------------------------

TABLE_BENCHMARK = "benchmark"
TABLE_ABLATION = "ablation"


class ProfileMismatch(ValueError):
    """Two rows that are not the same measurement.  The aggregator refuses rather than averaging."""


def require_same_profile(profiles: Iterable[str], *, table: str = TABLE_BENCHMARK) -> str:
    """A BENCHMARK table requires profile equality.  There is no merge, no majority, no warning
    that a reader can miss: the aggregator raises."""
    seen = sorted(set(str(p) for p in profiles if p))
    if not seen:
        raise ProfileMismatch("no execution profile recorded on any row")
    if len(seen) > 1:
        raise ProfileMismatch(
            f"{table} table spans {len(seen)} execution profiles ({', '.join(seen)}): the caps decide "
            f"which failures were examined, so these rows are not the same measurement. Declare an "
            f"ablation table with `varied` if that is what this is.")
    return seen[0]


def ablation_key(profile: ExecutionProfile, varied: Sequence[str]) -> str:
    """The hash an ABLATION table compares on: every profile field EXCEPT the declared ones.

    Rows of an ablation table must therefore be identical in everything they do not claim to
    vary — otherwise the column the table prints is not the thing that changed.
    """
    unknown = [v for v in varied if v not in PROFILE_FIELDS]
    if unknown:
        raise ProfileMismatch(f"ablation varies fields outside the execution profile: {unknown}")
    return profile.sha256(exclude=varied)


def check_ablation(rows: Sequence[Dict[str, Any]], varied: Sequence[str]) -> Dict[str, Any]:
    """Validate a declared ablation table and return its stamp.

    ``rows`` carry ``execution_profile`` and ``ablation_key``.  Every row must share the ablation
    key (equal on everything not varied) and the rows must actually DIFFER in the varied fields —
    an "ablation" whose rows are all the same run is a mislabelled benchmark table.
    """
    keys = sorted({str(r.get("ablation_key", "")) for r in rows})
    if len(keys) != 1 or not keys[0]:
        raise ProfileMismatch(f"ablation rows differ outside `varied` {list(varied)}: keys {keys}")
    profiles = sorted({str(r.get("execution_profile", "")) for r in rows})
    if len(profiles) < 2:
        logger.warning("ablation table has one execution profile: nothing was varied")
    return {"table": TABLE_ABLATION, "varied": list(varied), "ablation_key": keys[0],
            "execution_profiles": profiles}
