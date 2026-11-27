"""
The prompt manifest: a two-pass, fully batchable execution architecture (method **M4**).

Why this exists
---------------
Today one segment costs ~6 GPU-minutes because the evaluator interleaves CPU work (running the
physical rules, rendering evidence grids to JPEG) with GPU work (one sequential 27B call at a
time, 60-90 calls per video at 4-6 s each).  The interleaving is not a data dependency.  It is an
accident of control flow: :meth:`ProRunner._candidate_bundles` renders **every** grid to disk
*before* :func:`annotation.confirm` issues its first call, so within a phase the calls are already
independent — the evidence is materialised, the prompt is pure text, the image is a path.

The dependencies are all ACROSS phases: the L1 scan proposes candidates, the candidates decide
which grids are rendered, the confirmation looks decide which interactions reach the L4 rubric,
and the rubric verdicts decide what L5 is asked to explain.  So this is not one batch per segment;
it is **four manifest/response round trips**, and the phase order is
:data:`PHASES`.

Three passes per round trip
---------------------------
======  ======  ==========================================================================
Pass A  CPU     run rules, render grids, and emit a **manifest**: a JSONL file where each row
                fully determines one model call.  No GPU, no model, no network.
Pass B  GPU     read the manifest, issue every call in large batches, write a **response file**
                keyed by ``call_id``.  A PURE FUNCTION of the manifest — it imports nothing from
                this repo's evidence or scoring code, so it is trivially re-runnable, shardable
                across nodes, and resumable.
Pass C  CPU     :func:`join` the responses back onto the manifest, apply them to records, settle
                and score.
======  ======  ==========================================================================

The decisive advantage over batching inside one video is that Pass A can be run for MANY segments
before Pass B runs once: prompts pool across segments, so a batch fills even for a short clip that
only produces ~60 prompts.  That is why the manifest is a run-level file keyed by phase, not a
per-segment one, and why the ``route`` on every row carries the ``stem`` and ``video_id`` it came
from.

The two properties the join must have
-------------------------------------
**Total.**  :func:`join` iterates the MANIFEST, never the responses.  Every ``call_id`` in the
manifest therefore gets an outcome, and a ``call_id`` with no response becomes
:data:`ANSWER_MISSING` — an empty payload and a recorded error, byte for byte the state
:meth:`ProModel.call` produces from a malformed answer today.  It is never a guess and never
silently clean: downstream, an empty payload is a reading outside the closed list, which
:func:`annotation._settle` turns into ``unresolved``, and the four-status algebra of
:mod:`records` then routes that mass into the optimistic bound only.  A response present in the
file but ABSENT from the manifest is reported and never applied — it belongs to some other run.

**Idempotent.**  :func:`join` is a pure function, so applying it twice yields the same object.
The mutating half, :func:`apply`, is gated by a :class:`ResponseLedger` of the ``call_id``\\ s
already delivered; a second application of the same response file delivers nothing and reports
``n_skipped``.  The ledger is serialisable, so idempotency survives a crash and a restart, and a
partially-consumed response file can be finished without re-applying what already landed.

Checksums
---------
A response file names the ``manifest_sha256`` it was produced from.  Loading it against a
different manifest raises :class:`ManifestMismatch`, so a response file from the wrong shard,
the wrong phase or a stale prompt template cannot be joined onto records at all.  The digest is
computed over the CANONICAL call payload (sorted-key JSON of the row list), not over the file
bytes, so it is invariant to line endings and to how the file was shipped.

``call_id`` stability
---------------------
``call_id`` is content-addressed: ``sha256`` over ``(phase, prompt_file, prompt_key, system,
user, image, seed, route)``.  Two consequences that are both wanted.  Editing a prompt template
changes every ``call_id`` it produces, so a stale response file cannot be silently reused for a
different question.  And running Pass A twice on the same inputs produces the same ids, so Pass B
output is reusable across reruns — which is what makes a 580-segment campaign resumable.

Image paths enter the id RELATIVE to the manifest root when they live under it, so the same tree
staged at a different absolute path on a GPU node yields the same ids.

The ``route`` disambiguates calls that are otherwise identical.  It must, because they exist: the
third confirmation look uses ``seeds[2:] or seeds``, so with two configured seeds it re-asks the
same prompt about the same grid with the SAME seed, and without an ordinal the two looks would
collide onto one id.  :class:`ManifestBuilder` assigns that ordinal (``slot``) deterministically
as the count of previous calls sharing the same route-and-prompt.

Nothing here imports torch, and nothing here is wired into the runner: see
``integration`` in this module's docstring tail for what adoption still needs.

Adoption sketch (not done here, deliberately)
---------------------------------------------
:class:`RecordingModel` and :class:`ReplayModel` SUBCLASS
:class:`~evaluation.agentic_pro.mllm.ProModel` and override only ``call``, so ``looks``,
``looks_many`` and the closed-list discard rule are inherited verbatim rather than copied.  Pass A
runs the existing runner with a :class:`RecordingModel`, which files each prompt and returns ``{}``
— so the runner walks its normal control flow and every ``{}`` becomes an unresolved record that
Pass C overwrites.  Pass C re-runs the same code with a :class:`ReplayModel` backed by the joined
answers.

Two things adoption still needs and this module cannot supply.  **The route**: a prompt's text does
not identify the record it came from, so every call site in ``runner``, ``annotation``,
``plausibility`` and ``comparison`` has to be wrapped in :meth:`RecordingModel.route`.  And **a
phase-shaped runner**: the runner currently walks all five layers of one segment in one call, so
running it four times over a segment set requires the per-phase records to be cached and reloaded
between passes — the §10 layout already stores them, but nothing reads them back mid-pipeline.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from contextlib import contextmanager
from pathlib import Path
from typing import (Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple)

from evaluation.agentic.parser import ParseError, extract_json
from evaluation.agentic_pro.mllm import CallRecord, ProModel, load_prompts, render
from evaluation.agentic_pro.records import UNOBSERVABLE, UNRESOLVED

logger = logging.getLogger(__name__)

MANIFEST_VERSION = "agentic_pro_manifest_v1"
RESPONSES_VERSION = "agentic_pro_responses_v1"

KIND_MANIFEST = "agentic_pro_manifest"
KIND_RESPONSES = "agentic_pro_responses"

# -- the four round trips ----------------------------------------------------------------------
#
# One entry per GPU pass.  The order is a hard dependency chain: each phase's prompts are a
# function of the previous phase's answers, so they cannot be pooled into one manifest.  They CAN
# be pooled across segments, which is the point.
PHASE_L1_SCAN = "l1_scan"
PHASE_L1_CONFIRM = "l1_confirm"
PHASE_L4_RUBRIC = "l4_rubric"
PHASE_L5_EXPLANATION = "l5_explanation"
PHASES: Tuple[str, ...] = (PHASE_L1_SCAN, PHASE_L1_CONFIRM, PHASE_L4_RUBRIC, PHASE_L5_EXPLANATION)

#: L2/L3 prompts (``l2_window``, ``l3_event``) ride in the ``l1_confirm`` round trip: they depend
#: on the candidate set, not on the confirmation verdicts, so nothing is serialised by pooling
#: them there.  A phase is a GPU pass, not a layer.
PHASE_PROMPTS: Dict[str, Tuple[str, ...]] = {
    PHASE_L1_SCAN: ("l1_scan",),
    PHASE_L1_CONFIRM: ("l1_confirm", "l2_window", "l3_event"),
    PHASE_L4_RUBRIC: ("l4_rubric",),
    PHASE_L5_EXPLANATION: ("l5_explanation",),
}


def phase_of(prompt_file: str) -> str:
    """Which GPU pass a prompt belongs to.  An unknown prompt file is an error, not a default:
    silently pooling it into the first phase would issue it before its inputs exist."""
    for phase, files in PHASE_PROMPTS.items():
        if prompt_file in files:
            return phase
    raise ManifestError(f"prompt file {prompt_file!r} belongs to no phase; known: "
                        f"{sorted(f for fs in PHASE_PROMPTS.values() for f in fs)}")


def next_phase(phase: str) -> Optional[str]:
    i = PHASES.index(str(phase))
    return PHASES[i + 1] if i + 1 < len(PHASES) else None


# -- answer statuses ---------------------------------------------------------------------------
#
# Exactly one of these is attached to every manifest row by `join`.  Only ANSWER_OK carries a
# payload; the other three carry `{}` and an error string, which is what `ProModel.call` records
# today when a response is unparseable.
ANSWER_OK = "ok"
ANSWER_MISSING = "missing"        # in the manifest, absent from the responses: never asked, or lost
ANSWER_FAILED = "failed"          # Pass B reported a failure (OOM, timeout, refusal)
ANSWER_MALFORMED = "malformed"    # answered, but not parseable as a JSON object
ANSWER_STATUSES = (ANSWER_OK, ANSWER_MISSING, ANSWER_FAILED, ANSWER_MALFORMED)

#: what the four-status algebra of :mod:`records` should charge each outcome with, if the caller
#: wants a hint rather than deciding for itself.  ``malformed`` means the channel LOOKED and did
#: not settle (``unresolved``); ``missing`` and ``failed`` mean it never looked (``unobservable``).
#: This module never applies it — :mod:`records` and :mod:`scores` own that decision.
EVIDENCE_HINT: Dict[str, str] = {
    ANSWER_MALFORMED: UNRESOLVED,
    ANSWER_MISSING: UNOBSERVABLE,
    ANSWER_FAILED: UNOBSERVABLE,
}


class ManifestError(ValueError):
    """A manifest or response file that cannot be trusted to mean what it says."""


class ManifestMismatch(ManifestError):
    """A response file that does not belong to this manifest.  Never joined, never merged."""


# ------------------------------------------------------------------------------------------
# canonical hashing
# ------------------------------------------------------------------------------------------


def _canon(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str,
                      ensure_ascii=False)


def _sha(payload: Any) -> str:
    return hashlib.sha256(_canon(payload).encode("utf-8")).hexdigest()


def rel_image(root: Optional[Path], image: Any) -> str:
    """The form an image path takes in a manifest: POSIX, and relative to ``root`` when under it.

    A grid rendered at ``D:/caches/...`` on the CPU box and staged at ``/scratch/...`` on the GPU
    node is the same evidence, and must produce the same ``call_id`` — otherwise Pass B output
    cannot be reused across machines and the campaign is not resumable.
    """
    if image in (None, ""):
        return ""
    p = Path(str(image))
    if root is not None:
        try:
            return Path(p).resolve().relative_to(Path(root).resolve()).as_posix()
        except (ValueError, OSError):
            pass
    return p.as_posix()


# ------------------------------------------------------------------------------------------
# the manifest row
# ------------------------------------------------------------------------------------------


@dataclass
class PromptCall:
    """One row of a manifest: everything Pass B needs, and nothing it does not.

    The system prompt is NOT on the row — it is identical for every row of a prompt file, and at
    ~580 segments x 60-90 calls duplicating it would dominate the file.  It lives once in the
    header's ``systems`` map, which keeps Pass B self-contained: header plus row is a complete
    call.  ``system_sha256`` on the row proves the row was rendered against the system text the
    header carries.

    ``route`` is the join key's payload: whatever Pass C needs to put the answer back on the right
    record.  By convention ``stem`` / ``video_id`` / ``layer`` / ``record_id`` / ``field`` /
    ``slot``, but it is an open dict because the layers disagree about what a record is — an L1
    look keys on ``anomaly_id``, an L4 rubric on an interaction id, an L5 explanation on a diff
    entry.
    """

    prompt_file: str
    prompt_key: str
    user: str
    image: str = ""
    seed: Optional[int] = None
    route: Dict[str, Any] = field(default_factory=dict)
    system_sha256: str = ""
    call_id: str = ""
    phase: str = ""

    def __post_init__(self) -> None:
        self.prompt_file = str(self.prompt_file)
        self.prompt_key = str(self.prompt_key)
        self.user = str(self.user)
        self.image = str(self.image or "")
        self.phase = str(self.phase or phase_of(self.prompt_file))
        self.route = dict(self.route or {})
        if not self.call_id:
            self.call_id = self.identity()

    # -- identity ---------------------------------------------------------------------------
    def identity(self) -> str:
        """The content address of this call.

        Everything that could change the answer is in here: the phase, the prompt file and key,
        the system digest, the rendered user text, the image, the seed, and the route (which
        disambiguates two calls that are otherwise byte-identical — see the module docstring on
        the third confirmation look).
        """
        return _sha({"phase": self.phase, "prompt_file": self.prompt_file,
                     "prompt_key": self.prompt_key, "system": self.system_sha256,
                     "user": self.user, "image": self.image,
                     "seed": None if self.seed is None else int(self.seed),
                     "route": self.route})[:32]

    @property
    def prompt_sha256(self) -> str:
        return _sha({"system": self.system_sha256, "user": self.user})[:32]

    # -- IO ---------------------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {"call_id": self.call_id, "phase": self.phase, "prompt_file": self.prompt_file,
                "prompt_key": self.prompt_key, "user": self.user, "image": self.image,
                "seed": self.seed, "route": dict(self.route),
                "system_sha256": self.system_sha256, "prompt_sha256": self.prompt_sha256}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PromptCall":
        return cls(prompt_file=str(d.get("prompt_file", "")), prompt_key=str(d.get("prompt_key", "")),
                   user=str(d.get("user", "")), image=str(d.get("image", "") or ""),
                   seed=d.get("seed"), route=dict(d.get("route") or {}),
                   system_sha256=str(d.get("system_sha256", "")),
                   call_id=str(d.get("call_id", "")), phase=str(d.get("phase", "") or ""))


@dataclass
class ManifestHeader:
    """The first line of a manifest file: what these calls are, and what proves they are these.

    ``sha256`` is over the canonical row list, so it is invariant to line endings and to the order
    a shard was written in... no: it is over the rows IN ORDER, because order is part of the
    manifest (a shard is a contiguous slice and must be able to prove which one).  ``created`` is
    deliberately OUTSIDE the digest and outside ``manifest_id``, so re-emitting the same calls
    tomorrow produces the same identity.
    """

    phase: str
    sha256: str = ""
    n_calls: int = 0
    systems: Dict[str, str] = field(default_factory=dict)
    decode: Dict[str, Any] = field(default_factory=dict)
    evaluator_version: str = ""
    execution_profile: str = ""
    model_key: str = ""
    root: str = ""
    shard: str = ""
    created: float = 0.0
    schema_version: str = MANIFEST_VERSION

    @property
    def manifest_id(self) -> str:
        """Stable across runs: phase + digest + the two version stamps that make a call mean
        something.  Two manifests with the same id ARE the same manifest."""
        return f"{self.phase}-{_sha({'p': self.phase, 's': self.sha256, 'e': self.evaluator_version, 'x': self.execution_profile, 'k': self.model_key, 'd': self.decode})[:16]}"

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": KIND_MANIFEST, "schema_version": self.schema_version,
                "manifest_id": self.manifest_id, "phase": self.phase, "sha256": self.sha256,
                "n_calls": self.n_calls, "systems": dict(self.systems), "decode": dict(self.decode),
                "evaluator_version": self.evaluator_version,
                "execution_profile": self.execution_profile, "model_key": self.model_key,
                "root": self.root, "shard": self.shard, "created": self.created}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ManifestHeader":
        if str(d.get("kind")) != KIND_MANIFEST:
            raise ManifestError(f"not a manifest header: kind={d.get('kind')!r}")
        if str(d.get("schema_version")) != MANIFEST_VERSION:
            raise ManifestError(f"manifest schema {d.get('schema_version')!r} is not "
                                f"{MANIFEST_VERSION}: refusing to guess the row layout")
        return cls(phase=str(d.get("phase", "")), sha256=str(d.get("sha256", "")),
                   n_calls=int(d.get("n_calls") or 0), systems=dict(d.get("systems") or {}),
                   decode=dict(d.get("decode") or {}),
                   evaluator_version=str(d.get("evaluator_version", "")),
                   execution_profile=str(d.get("execution_profile", "")),
                   model_key=str(d.get("model_key", "")), root=str(d.get("root", "")),
                   shard=str(d.get("shard", "")), created=float(d.get("created") or 0.0),
                   schema_version=str(d.get("schema_version", MANIFEST_VERSION)))


@dataclass
class Manifest:
    """A header plus its calls, with the digest checked on load."""

    header: ManifestHeader
    calls: List[PromptCall] = field(default_factory=list)
    path: Optional[Path] = None

    # -- construction -----------------------------------------------------------------------
    @classmethod
    def build(cls, phase: str, calls: Sequence[PromptCall], *, systems: Optional[Dict[str, str]] = None,
              decode: Optional[Dict[str, Any]] = None, evaluator_version: str = "",
              execution_profile: str = "", model_key: str = "", root: Any = "",
              shard: str = "") -> "Manifest":
        rows = list(calls)
        _require_unique(rows)
        header = ManifestHeader(phase=str(phase), sha256=digest_of(rows), n_calls=len(rows),
                               systems=dict(systems or {}), decode=dict(decode or {}),
                               evaluator_version=str(evaluator_version),
                               execution_profile=str(execution_profile), model_key=str(model_key),
                               root=Path(str(root)).as_posix() if root else "", shard=str(shard),
                               created=time.time())
        return cls(header=header, calls=rows)

    # -- accessors --------------------------------------------------------------------------
    @property
    def manifest_id(self) -> str:
        return self.header.manifest_id

    @property
    def sha256(self) -> str:
        return self.header.sha256

    @property
    def phase(self) -> str:
        return self.header.phase

    def __len__(self) -> int:
        return len(self.calls)

    def __iter__(self) -> Iterator[PromptCall]:
        return iter(self.calls)

    @property
    def call_ids(self) -> List[str]:
        return [c.call_id for c in self.calls]

    def by_id(self) -> Dict[str, PromptCall]:
        return {c.call_id: c for c in self.calls}

    def system_for(self, call: PromptCall) -> str:
        return str(self.header.systems.get(call.prompt_file, ""))

    def verify(self) -> None:
        """The digest must match the rows, and every row must agree with its own content address.

        A row whose ``call_id`` is not its identity is a hand-edited manifest, which would break
        both the join key and the stale-prompt guarantee, so it is refused rather than repaired.
        """
        got = digest_of(self.calls)
        if self.header.sha256 and got != self.header.sha256:
            raise ManifestError(f"manifest digest mismatch: header says {self.header.sha256[:12]}, "
                                f"rows hash to {got[:12]}")
        if self.header.n_calls and self.header.n_calls != len(self.calls):
            raise ManifestError(f"manifest says {self.header.n_calls} calls, file has {len(self.calls)}")
        bad = [c.call_id for c in self.calls if c.call_id != c.identity()]
        if bad:
            raise ManifestError(f"{len(bad)} row(s) carry a call_id that is not their content "
                                f"address (first: {bad[0]}): the file was edited by hand")
        _require_unique(self.calls)

    # -- sharding ---------------------------------------------------------------------------
    def shards(self, n: int) -> List["Manifest"]:
        """``n`` contiguous slices, each a complete manifest of its own.

        Each shard re-derives its own digest, so a shard's response file can only be joined onto
        that shard.  The union of the shards' calls is this manifest's calls, in order, which is
        what makes "run shard 3 on node B" a safe statement.
        """
        n = max(1, int(n))
        size = (len(self.calls) + n - 1) // n if self.calls else 0
        out: List[Manifest] = []
        for i in range(n):
            part = self.calls[i * size:(i + 1) * size] if size else []
            h = self.header
            out.append(Manifest.build(self.phase, part, systems=h.systems, decode=h.decode,
                                      evaluator_version=h.evaluator_version,
                                      execution_profile=h.execution_profile,
                                      model_key=h.model_key, root=h.root,
                                      shard=f"{i}of{n}"))
        return out

    def describe(self) -> Dict[str, Any]:
        by_prompt: Dict[str, int] = {}
        by_stem: Dict[str, int] = {}
        for c in self.calls:
            by_prompt[f"{c.prompt_file}/{c.prompt_key}"] = by_prompt.get(f"{c.prompt_file}/{c.prompt_key}", 0) + 1
            stem = str(c.route.get("stem", ""))
            by_stem[stem] = by_stem.get(stem, 0) + 1
        return {"manifest_id": self.manifest_id, "phase": self.phase, "sha256": self.sha256,
                "n_calls": len(self.calls), "n_with_image": sum(1 for c in self.calls if c.image),
                "n_segments": len([s for s in by_stem if s]), "by_prompt": by_prompt,
                "shard": self.header.shard, "version": MANIFEST_VERSION}


def digest_of(calls: Sequence[PromptCall]) -> str:
    """The manifest digest: over the canonical rows, in order.  Not over the file bytes — a
    manifest that crossed a Windows/Linux boundary is still the same manifest."""
    return _sha([c.to_dict() for c in calls])


def _require_unique(calls: Sequence[PromptCall]) -> None:
    seen: Dict[str, int] = {}
    for c in calls:
        seen[c.call_id] = seen.get(c.call_id, 0) + 1
    dupes = sorted(k for k, v in seen.items() if v > 1)
    if dupes:
        raise ManifestError(
            f"{len(dupes)} duplicate call_id(s) in one manifest (first: {dupes[0]}). Two calls "
            f"with one id cannot be routed back to two records; give them distinct `route.slot`.")


# ------------------------------------------------------------------------------------------
# the response row
# ------------------------------------------------------------------------------------------


@dataclass
class CallResponse:
    """What Pass B produces for one ``call_id``: the RAW text and nothing interpreted.

    Parsing lives in Pass C on purpose.  If Pass B parsed, it would need this repo's parser and
    taxonomy, and it would stop being a pure function of the manifest — a prompt-schema fix would
    then mean re-running the GPU.  As it is, a parser change is a Pass C re-run at zero GPU cost.
    """

    call_id: str
    raw: str = ""
    ok: bool = True
    error: str = ""
    elapsed_s: float = 0.0
    finish_reason: str = ""
    #: did the backend actually APPLY this row's seed?  Only Pass B can know, and a replayed
    #: record that claimed a seed the sampler ignored would be fiction, so the fact travels here.
    seed_applied: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {"call_id": self.call_id, "raw": self.raw, "ok": bool(self.ok),
                "error": self.error, "elapsed_s": round(float(self.elapsed_s), 4),
                "finish_reason": self.finish_reason, "seed_applied": bool(self.seed_applied)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CallResponse":
        return cls(call_id=str(d.get("call_id", "")), raw=str(d.get("raw", "") or ""),
                   ok=bool(d.get("ok", True)) and not d.get("error"),
                   error=str(d.get("error", "") or ""),
                   elapsed_s=float(d.get("elapsed_s") or 0.0),
                   finish_reason=str(d.get("finish_reason", "") or ""),
                   seed_applied=bool(d.get("seed_applied", False)))


@dataclass
class ResponseHeader:
    """The first line of a response file: which manifest it answers, proven by digest."""

    manifest_id: str
    manifest_sha256: str
    phase: str = ""
    n_responses: int = 0
    model_revision: str = ""
    runtime: str = ""
    seed_honored: bool = False
    created: float = 0.0
    schema_version: str = RESPONSES_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": KIND_RESPONSES, "schema_version": self.schema_version,
                "manifest_id": self.manifest_id, "manifest_sha256": self.manifest_sha256,
                "phase": self.phase, "n_responses": self.n_responses,
                "model_revision": self.model_revision, "runtime": self.runtime,
                "seed_honored": bool(self.seed_honored), "created": self.created}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ResponseHeader":
        if str(d.get("kind")) != KIND_RESPONSES:
            raise ManifestError(f"not a response header: kind={d.get('kind')!r}")
        if str(d.get("schema_version")) != RESPONSES_VERSION:
            raise ManifestError(f"response schema {d.get('schema_version')!r} is not "
                                f"{RESPONSES_VERSION}")
        return cls(manifest_id=str(d.get("manifest_id", "")),
                   manifest_sha256=str(d.get("manifest_sha256", "")),
                   phase=str(d.get("phase", "")), n_responses=int(d.get("n_responses") or 0),
                   model_revision=str(d.get("model_revision", "")),
                   runtime=str(d.get("runtime", "")),
                   seed_honored=bool(d.get("seed_honored", False)),
                   created=float(d.get("created") or 0.0),
                   schema_version=str(d.get("schema_version", RESPONSES_VERSION)))


@dataclass
class ResponseFile:
    """A header plus responses, de-duplicated on load.

    Two response files for one manifest (a retry, or overlapping shards) can be concatenated or
    merged: :meth:`merge` keeps the FIRST response for a ``call_id`` and counts the rest. First,
    not last, because "first wins" is order-deterministic given the file order the caller passed,
    and a retry that disagrees is recorded in :attr:`conflicts` rather than quietly replacing an
    answer that records were already settled from.
    """

    header: ResponseHeader
    responses: Dict[str, CallResponse] = field(default_factory=dict)
    duplicates: int = 0
    conflicts: List[str] = field(default_factory=list)
    path: Optional[Path] = None

    @classmethod
    def build(cls, manifest: Manifest, responses: Sequence[CallResponse], *,
              model_revision: str = "", runtime: str = "", seed_honored: bool = False
              ) -> "ResponseFile":
        header = ResponseHeader(manifest_id=manifest.manifest_id, manifest_sha256=manifest.sha256,
                               phase=manifest.phase, n_responses=len(responses),
                               model_revision=str(model_revision), runtime=str(runtime),
                               seed_honored=bool(seed_honored), created=time.time())
        out = cls(header=header)
        out.add_all(responses)
        out.header.n_responses = len(out.responses)
        return out

    def add_all(self, responses: Iterable[CallResponse]) -> None:
        for r in responses:
            if not r.call_id:
                raise ManifestError("a response row with no call_id cannot be routed")
            prev = self.responses.get(r.call_id)
            if prev is None:
                self.responses[r.call_id] = r
                continue
            self.duplicates += 1
            if prev.raw != r.raw or prev.ok != r.ok:
                self.conflicts.append(r.call_id)
                logger.warning("call %s answered twice with different text: keeping the first",
                               r.call_id)

    def merge(self, other: "ResponseFile") -> "ResponseFile":
        if other.header.manifest_sha256 != self.header.manifest_sha256:
            raise ManifestMismatch(
                f"cannot merge response files from different manifests: "
                f"{self.header.manifest_sha256[:12]} vs {other.header.manifest_sha256[:12]}")
        self.add_all(other.responses.values())
        self.duplicates += other.duplicates
        self.conflicts.extend(other.conflicts)
        self.header.n_responses = len(self.responses)
        return self

    def require_manifest(self, manifest: Manifest) -> None:
        """The checksum gate.  A response file may only be joined onto the manifest it names."""
        if self.header.manifest_sha256 != manifest.sha256:
            raise ManifestMismatch(
                f"response file answers manifest {self.header.manifest_id} "
                f"(sha {self.header.manifest_sha256[:12]}) but was joined against "
                f"{manifest.manifest_id} (sha {manifest.sha256[:12]}): these are different "
                f"questions, so the answers cannot be applied.")
        if self.header.manifest_id != manifest.manifest_id:
            raise ManifestMismatch(
                f"response file names manifest_id {self.header.manifest_id}, manifest is "
                f"{manifest.manifest_id}")

    def __len__(self) -> int:
        return len(self.responses)


# ------------------------------------------------------------------------------------------
# emit / load
# ------------------------------------------------------------------------------------------


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(_canon(row) + "\n")
    tmp.replace(path)
    return path


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise ManifestError(f"no such file: {path}")
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ManifestError(f"{path}:{i + 1} is not JSON: {e}") from e
    if not out:
        raise ManifestError(f"{path} is empty: a file with no header is not a manifest")
    return out


def emit_manifest(path: Path, manifest: Manifest) -> Path:
    """Write header line + one line per call.  Atomic, LF-terminated, canonical JSON."""
    manifest.path = _write_jsonl(path, [manifest.header.to_dict()] + [c.to_dict() for c in manifest.calls])
    logger.info("manifest %s: %d calls -> %s", manifest.manifest_id, len(manifest.calls), path)
    return manifest.path


def load_manifest(path: Path, *, verify: bool = True) -> Manifest:
    rows = _read_jsonl(path)
    header = ManifestHeader.from_dict(rows[0])
    calls = [PromptCall.from_dict(r) for r in rows[1:]]
    m = Manifest(header=header, calls=calls, path=Path(path))
    if verify:
        m.verify()
    return m


def emit_responses(path: Path, responses: ResponseFile) -> Path:
    rows = [responses.header.to_dict()]
    rows += [r.to_dict() for r in sorted(responses.responses.values(), key=lambda r: r.call_id)]
    responses.path = _write_jsonl(path, rows)
    return responses.path


def load_responses(path: Path, manifest: Optional[Manifest] = None) -> ResponseFile:
    """Load, de-duplicate, and — when a manifest is given — refuse a file that is not its answer."""
    rows = _read_jsonl(path)
    header = ResponseHeader.from_dict(rows[0])
    rf = ResponseFile(header=header, path=Path(path))
    rf.add_all(CallResponse.from_dict(r) for r in rows[1:])
    if manifest is not None:
        rf.require_manifest(manifest)
    return rf


def load_all_responses(paths: Sequence[Path], manifest: Optional[Manifest] = None) -> ResponseFile:
    """Merge the response files of several Pass B workers into one, checksum-checked."""
    if not paths:
        raise ManifestError("no response files given")
    first = load_responses(paths[0], manifest)
    for p in paths[1:]:
        first.merge(load_responses(p, manifest))
    return first


# ------------------------------------------------------------------------------------------
# the builder (Pass A)
# ------------------------------------------------------------------------------------------


class ManifestBuilder:
    """Accumulates calls during Pass A and emits one manifest per phase.

    Two jobs beyond accumulation.  It renders the prompt exactly as
    :meth:`ProModel.call` does — same ``load_prompts``, same ``render`` — so a manifest row is the
    call ``ProModel`` would have made and Pass C can replay it without a second template path.
    And it assigns ``route.slot`` deterministically: the count of previous calls sharing the same
    ``(route-without-slot, prompt_file, prompt_key)``.  That is what keeps the third confirmation
    look, which may reuse seed 0, from colliding with the first.
    """

    def __init__(self, *, prompt_dir: Optional[Path] = None, root: Any = None,
                 decode: Optional[Dict[str, Any]] = None, evaluator_version: str = "",
                 execution_profile: str = "", model_key: str = ""):
        self.prompts: Dict[str, Dict[str, str]] = {}
        self.prompt_dir = Path(prompt_dir) if prompt_dir else None
        self.root = Path(root) if root else None
        self.decode = dict(decode or {})
        self.evaluator_version = str(evaluator_version)
        self.execution_profile = str(execution_profile)
        self.model_key = str(model_key)
        self.calls: List[PromptCall] = []
        self._slots: Dict[str, int] = {}

    # -- prompts ----------------------------------------------------------------------------
    def _block(self, prompt_file: str) -> Dict[str, str]:
        if prompt_file not in self.prompts:
            self.prompts[prompt_file] = load_prompts(prompt_file, self.prompt_dir)
        return self.prompts[prompt_file]

    def systems(self, phase: Optional[str] = None) -> Dict[str, str]:
        files = set(PHASE_PROMPTS.get(str(phase), ())) if phase else set(self.prompts)
        return {f: str(self._block(f).get("system", "")) for f in sorted(self.prompts)
                if not files or f in files}

    # -- adding a call ----------------------------------------------------------------------
    def add(self, prompt_file: str, key: str, *, image: Any = None, seed: Optional[int] = None,
            route: Optional[Dict[str, Any]] = None, **kw: Any) -> PromptCall:
        """The Pass A analogue of ``ProModel.call``: render and file, do not ask."""
        block = self._block(prompt_file)
        system = str(block.get("system", ""))
        user = render(str(block.get(key, "")), **kw)
        rt = dict(route or {})
        if "slot" not in rt:
            rt["slot"] = self._next_slot(prompt_file, key, rt)
        call = PromptCall(prompt_file=prompt_file, prompt_key=key, user=user,
                          image=rel_image(self.root, image), seed=seed, route=rt,
                          system_sha256=_sha(system)[:32])
        self.calls.append(call)
        return call

    def _next_slot(self, prompt_file: str, key: str, route: Dict[str, Any]) -> int:
        bucket = _sha({"f": prompt_file, "k": key,
                       "r": {k: v for k, v in route.items() if k != "slot"}})
        n = self._slots.get(bucket, 0)
        self._slots[bucket] = n + 1
        return n

    # -- emitting ---------------------------------------------------------------------------
    def phase_calls(self, phase: str) -> List[PromptCall]:
        return [c for c in self.calls if c.phase == str(phase)]

    def manifest(self, phase: str, *, shard: str = "") -> Manifest:
        rows = self.phase_calls(phase)
        return Manifest.build(phase, rows, systems=self.systems(phase), decode=self.decode,
                              evaluator_version=self.evaluator_version,
                              execution_profile=self.execution_profile, model_key=self.model_key,
                              root=self.root or "", shard=shard)

    def emit(self, path_for: Callable[[str], Path], *, phases: Sequence[str] = PHASES
             ) -> Dict[str, Path]:
        """Emit one manifest per NON-EMPTY phase.  An empty phase writes nothing: an empty
        manifest and a phase that was never reached are different states, and a Pass B that finds
        a zero-call manifest cannot tell them apart."""
        out: Dict[str, Path] = {}
        for phase in phases:
            m = self.manifest(phase)
            if not len(m):
                continue
            out[phase] = emit_manifest(path_for(phase), m)
        return out

    def reset(self) -> None:
        self.calls.clear()
        self._slots.clear()


# ------------------------------------------------------------------------------------------
# the join (Pass C)
# ------------------------------------------------------------------------------------------


@dataclass
class Answer:
    """One manifest row joined to its response, parsed.

    ``payload`` is ``{}`` for every non-``ok`` status, which is exactly what
    :meth:`ProModel.call` returns on a parse failure — so a record settled from an ``Answer``
    lands in the same state as one settled from a live malformed call, and no downstream code
    needs to learn a new failure mode.
    """

    call: PromptCall
    status: str = ANSWER_MISSING
    payload: Dict[str, Any] = field(default_factory=dict)
    error: str = ""
    raw_chars: int = 0
    elapsed_s: float = 0.0
    seed_applied: bool = False

    @property
    def call_id(self) -> str:
        return self.call.call_id

    @property
    def ok(self) -> bool:
        return self.status == ANSWER_OK

    @property
    def route(self) -> Dict[str, Any]:
        return self.call.route

    @property
    def evidence_hint(self) -> str:
        """What :mod:`records` should charge this outcome with, if it wants the hint.  ``""`` when
        the call succeeded — a successful call's status is the layer's business, not this module's."""
        return EVIDENCE_HINT.get(self.status, "")

    def to_call_record(self) -> CallRecord:
        """The same accounting row a live call would have produced, so ``ProModel.usage()``-style
        reporting (n_calls, by_layer, n_failed) is identical whether the run was live or replayed."""
        return CallRecord(layer=self.call.prompt_file, prompt=self.call.prompt_key,
                          seed=self.call.seed, image=self.call.image, ok=self.ok,
                          error=self.error, raw_chars=self.raw_chars)

    def to_dict(self) -> Dict[str, Any]:
        return {"call_id": self.call_id, "status": self.status, "ok": self.ok,
                "error": self.error, "route": dict(self.route), "raw_chars": self.raw_chars,
                "prompt": f"{self.call.prompt_file}/{self.call.prompt_key}",
                "evidence_hint": self.evidence_hint}


@dataclass
class JoinResult:
    """Every manifest row, answered or accounted for.

    TOTALITY is structural: :attr:`answers` is built by walking the manifest, so
    ``len(answers) == len(manifest)`` always, and :attr:`n_missing` is a count the report can
    print rather than a silence a reader has to notice.
    """

    manifest_id: str
    phase: str
    answers: Dict[str, Answer] = field(default_factory=dict)
    unexpected: List[str] = field(default_factory=list)
    duplicates: int = 0
    conflicts: List[str] = field(default_factory=list)
    #: what Pass B declared about per-call seeds; see :meth:`ReplayModel.seed_honored`
    seed_honored: bool = False

    def __len__(self) -> int:
        return len(self.answers)

    def __iter__(self) -> Iterator[Answer]:
        return iter(self.answers.values())

    def get(self, call_id: str) -> Optional[Answer]:
        return self.answers.get(str(call_id))

    def payload(self, call_id: str) -> Dict[str, Any]:
        """The payload for one call — ``{}`` for a missing, failed or malformed one, which is the
        state ``ProModel.call`` returns.  A caller that only wants the dict never has to branch."""
        a = self.answers.get(str(call_id))
        return dict(a.payload) if a and a.ok else {}

    def counts(self) -> Dict[str, int]:
        out = {s: 0 for s in ANSWER_STATUSES}
        for a in self.answers.values():
            out[a.status] = out.get(a.status, 0) + 1
        return out

    @property
    def n_missing(self) -> int:
        return self.counts()[ANSWER_MISSING]

    @property
    def complete(self) -> bool:
        return self.n_missing == 0

    def route_index(self, *keys: str) -> Dict[Tuple[Any, ...], List[Answer]]:
        """Group answers by selected route fields — how Pass C finds "every look of candidate X"."""
        out: Dict[Tuple[Any, ...], List[Answer]] = {}
        for a in self.answers.values():
            out.setdefault(tuple(a.route.get(k) for k in keys), []).append(a)
        for v in out.values():
            v.sort(key=lambda a: (a.route.get("slot") or 0, a.call_id))
        return out

    def to_dict(self) -> Dict[str, Any]:
        c = self.counts()
        return {"manifest_id": self.manifest_id, "phase": self.phase, "n": len(self.answers),
                "counts": c, "n_unexpected": len(self.unexpected),
                "duplicate_responses": self.duplicates, "conflicts": list(self.conflicts),
                "complete": self.complete, "version": MANIFEST_VERSION}


def join(manifest: Manifest, responses: ResponseFile) -> JoinResult:
    """Manifest x responses -> an answer for EVERY ``call_id``.  Pure, total, checksum-gated.

    The three failure modes are kept apart because they mean different things to the bounds: a
    ``malformed`` answer is a channel that looked and did not settle, while ``missing`` and
    ``failed`` are a channel that never looked.  None of them is clean, and none of them is a
    guess — the payload is empty in all three cases.
    """
    responses.require_manifest(manifest)
    out = JoinResult(manifest_id=manifest.manifest_id, phase=manifest.phase,
                     duplicates=responses.duplicates, conflicts=list(responses.conflicts),
                     seed_honored=bool(responses.header.seed_honored))
    for call in manifest.calls:
        out.answers[call.call_id] = _answer_for(call, responses.responses.get(call.call_id))
    known = set(out.answers)
    out.unexpected = sorted(cid for cid in responses.responses if cid not in known)
    if out.unexpected:
        logger.warning("%d response(s) are not in manifest %s and were NOT applied (first: %s)",
                       len(out.unexpected), manifest.manifest_id, out.unexpected[0])
    if out.n_missing:
        logger.warning("manifest %s: %d of %d calls have no response; each is a recorded failure",
                       manifest.manifest_id, out.n_missing, len(manifest.calls))
    return out


def _answer_for(call: PromptCall, resp: Optional[CallResponse]) -> Answer:
    if resp is None:
        return Answer(call=call, status=ANSWER_MISSING,
                      error="missing: no response for this call_id in the response file")
    if not resp.ok:
        return Answer(call=call, status=ANSWER_FAILED, error=resp.error or "failed",
                      raw_chars=len(resp.raw or ""), elapsed_s=resp.elapsed_s)
    try:
        payload = extract_json(resp.raw)
    except ParseError as e:
        return Answer(call=call, status=ANSWER_MALFORMED, error=f"parse: {e}",
                      raw_chars=len(resp.raw or ""), elapsed_s=resp.elapsed_s)
    except Exception as e:                        # noqa: BLE001 — a bad answer is data, not a crash
        return Answer(call=call, status=ANSWER_MALFORMED, error=f"{type(e).__name__}: {e}",
                      raw_chars=len(resp.raw or ""), elapsed_s=resp.elapsed_s)
    return Answer(call=call, status=ANSWER_OK, payload=payload, raw_chars=len(resp.raw or ""),
                  elapsed_s=resp.elapsed_s, seed_applied=bool(resp.seed_applied))


# ------------------------------------------------------------------------------------------
# idempotent application
# ------------------------------------------------------------------------------------------


@dataclass
class ResponseLedger:
    """Which ``call_id``\\ s have already been delivered to records.

    :func:`join` is pure and therefore idempotent for free; :func:`apply` is not, because the sink
    mutates records.  The ledger makes it idempotent at the only granularity that matters — a
    ``call_id`` is delivered at most once — and it serialises, so a crash between two phases does
    not turn a resume into a double-count.
    """

    manifest_id: str = ""
    manifest_sha256: str = ""
    applied: Dict[str, str] = field(default_factory=dict)   # call_id -> status it was applied with

    def is_applied(self, call_id: str) -> bool:
        return str(call_id) in self.applied

    def mark(self, call_id: str, status: str = ANSWER_OK) -> None:
        self.applied[str(call_id)] = str(status)

    def bind(self, manifest: Manifest) -> None:
        """A ledger belongs to one manifest.  Reusing it across manifests would let a ``call_id``
        that collided by luck suppress a real answer, so the binding is checked, not assumed."""
        if self.manifest_sha256 and self.manifest_sha256 != manifest.sha256:
            raise ManifestMismatch(
                f"ledger belongs to manifest {self.manifest_id} (sha "
                f"{self.manifest_sha256[:12]}), not {manifest.manifest_id} "
                f"(sha {manifest.sha256[:12]})")
        self.manifest_id, self.manifest_sha256 = manifest.manifest_id, manifest.sha256

    def to_dict(self) -> Dict[str, Any]:
        return {"manifest_id": self.manifest_id, "manifest_sha256": self.manifest_sha256,
                "n_applied": len(self.applied), "applied": dict(self.applied),
                "version": MANIFEST_VERSION}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ResponseLedger":
        return cls(manifest_id=str((d or {}).get("manifest_id", "")),
                   manifest_sha256=str((d or {}).get("manifest_sha256", "")),
                   applied={str(k): str(v) for k, v in ((d or {}).get("applied") or {}).items()})

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=True)
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: Path) -> "ResponseLedger":
        p = Path(path)
        if not p.exists():
            return cls()
        with open(p, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


@dataclass
class ApplyReport:
    """What one :func:`apply` did — and, on a second run, did not do."""

    manifest_id: str = ""
    phase: str = ""
    n_applied: int = 0
    n_skipped: int = 0
    n_sink_errors: int = 0
    by_status: Dict[str, int] = field(default_factory=dict)
    sink_errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"manifest_id": self.manifest_id, "phase": self.phase,
                "n_applied": self.n_applied, "n_skipped": self.n_skipped,
                "by_status": dict(self.by_status), "n_sink_errors": self.n_sink_errors,
                "sink_errors": self.sink_errors[:10], "version": MANIFEST_VERSION}


def apply(result: JoinResult, sink: Callable[[Answer], Any], *,
          ledger: Optional[ResponseLedger] = None) -> ApplyReport:
    """Deliver every answer to ``sink`` exactly once, failures included.

    Two invariants.  **Idempotent**: an answer whose ``call_id`` the ledger already holds is
    skipped, so applying the same responses twice changes nothing and is reported as
    ``n_skipped``.  **Total**: the loop is over the JOIN, which is over the manifest, so a missing
    response reaches the sink as an :data:`ANSWER_MISSING` answer with an empty payload. The sink
    is called for failures precisely so that nothing is left in its default state by omission — a
    record that was never touched is indistinguishable from a clean one.

    A sink that raises is counted and the run continues: one bad record must not abandon the
    other ten thousand answers of a pooled manifest.  The ``call_id`` is NOT marked applied in
    that case, so a re-run retries it.
    """
    led = ledger if ledger is not None else ResponseLedger()
    report = ApplyReport(manifest_id=result.manifest_id, phase=result.phase)
    for call_id in sorted(result.answers):
        answer = result.answers[call_id]
        if led.is_applied(call_id):
            report.n_skipped += 1
            continue
        try:
            sink(answer)
        except Exception as e:                    # noqa: BLE001
            report.n_sink_errors += 1
            report.sink_errors.append(f"{call_id}: {type(e).__name__}: {e}")
            logger.exception("sink failed on %s; not marked applied, so a re-run retries it", call_id)
            continue
        led.mark(call_id, answer.status)
        report.n_applied += 1
        report.by_status[answer.status] = report.by_status.get(answer.status, 0) + 1
    return report


# ------------------------------------------------------------------------------------------
# recording / replay stand-ins for ProModel
# ------------------------------------------------------------------------------------------


class _ManifestModel(ProModel):
    """The shared half of the Pass A / Pass C stand-ins.

    Both SUBCLASS :class:`ProModel` and override only :meth:`call`.  That is deliberate: every
    protocol built on top of ``call`` — ``looks``, ``looks_many``, ``_look_kw``, the closed-list
    discard of a reading outside the taxonomy — is then inherited verbatim, so a recorded prompt is
    the prompt the live evaluator sends and a replayed :class:`Look` is the ``Look`` the live
    evaluator builds.  A hand-rolled copy of ``looks`` would be a second place for the closed-list
    rule to live, and the two would drift.

    The backend is ``None``, which ``ProModel`` already supports (it is its replay mode), so
    nothing here touches a GPU.
    """

    def __init__(self, builder: ManifestBuilder, *, prompt_dir: Optional[Path] = None):
        super().__init__(None, prompt_dir=prompt_dir)
        self.builder = builder
        self.calls = []
        self._route: Dict[str, Any] = {}

    # -- route context ----------------------------------------------------------------------
    @contextmanager
    def route(self, **fields: Any) -> Iterator[None]:
        """Set the route fields every ``call`` inside the block inherits.

        This is the one hook the runner must grow: a prompt's text does not identify the record it
        came from, so Pass A has to be told.  Nested blocks merge, inner wins, and ``None`` values
        are ignored so a caller can pass an optional id unconditionally.
        """
        prev = dict(self._route)
        self._route.update({k: v for k, v in fields.items() if v is not None})
        try:
            yield
        finally:
            self._route = prev

    def _file(self, prompt_file: str, key: str, image: Optional[Path], seed: Optional[int],
              kw: Dict[str, Any]) -> PromptCall:
        route = dict(self._route)
        route.update({k: v for k, v in (kw.pop("_route", None) or {}).items()})
        return self.builder.add(prompt_file, key, image=image, seed=seed, route=route, **kw)


class RecordingModel(_ManifestModel):
    """A ``ProModel`` that FILES prompts instead of asking them (Pass A).

    Every ``call`` returns ``{}``, which is what a failed live call returns, so the runner takes
    its existing "nothing came back" path: candidates end ``unresolved``, rubrics
    ``undetermined``.  Pass A's records are therefore a legitimate, fully-unknown evaluation — not
    a half-built one — and Pass C replaces the unknowns with answers.  No new failure path is
    introduced anywhere in the runner, which is the cheapest possible adoption.
    """

    def call(self, prompt_file: str, key: str, *, image: Optional[Path] = None,
             seed: Optional[int] = None, **kw: Any) -> Dict[str, Any]:
        c = self._file(prompt_file, key, image, seed, kw)
        self.calls.append(CallRecord(prompt_file, key, seed, c.image, ok=False,
                                     error="recorded (pass A): no answer yet"))
        return {}

    def usage(self) -> Dict[str, Any]:
        by_layer: Dict[str, int] = {}
        for c in self.calls:
            by_layer[c.layer] = by_layer.get(c.layer, 0) + 1
        return {"n_calls": len(self.calls), "by_layer": by_layer, "n_recorded": len(self.calls),
                "mode": "record", "version": MANIFEST_VERSION}


class ReplayModel(_ManifestModel):
    """A ``ProModel`` that answers from a :class:`JoinResult` (Pass C).

    It recomputes the ``call_id`` from the prompt it is handed, exactly as Pass A did, and looks it
    up.  A lookup that misses is the SAME state a missing response is — empty payload, recorded
    error — because a Pass C that asked a question Pass A never filed has diverged from the
    manifest, and guessing would hide that.  :attr:`misses` counts them so a caller can assert
    zero before trusting a report.

    :meth:`seed_honored` is overridden because at replay time the backend is gone: whether a
    per-call seed was actually applied is a fact only Pass B knows, so it travels in the response
    file and is answered from there rather than probed from a ``None`` model — otherwise every
    replayed ``Look`` would record ``seed=None`` and a reader would conclude the seeds were never
    used.
    """

    def __init__(self, result: JoinResult, builder: ManifestBuilder, *,
                 prompt_dir: Optional[Path] = None):
        super().__init__(builder, prompt_dir=prompt_dir)
        self.result = result
        self.misses: List[str] = []

    def seed_honored(self, path: str = "generate_from_image") -> bool:
        return bool(self.result.seed_honored)

    def call(self, prompt_file: str, key: str, *, image: Optional[Path] = None,
             seed: Optional[int] = None, **kw: Any) -> Dict[str, Any]:
        c = self._file(prompt_file, key, image, seed, kw)
        answer = self.result.get(c.call_id)
        if answer is None:
            self.misses.append(c.call_id)
            self.calls.append(CallRecord(prompt_file, key, seed, c.image, ok=False,
                                         error="replay: this call is not in the manifest"))
            return {}
        self.calls.append(answer.to_call_record())
        return dict(answer.payload)

    def usage(self) -> Dict[str, Any]:
        by_layer: Dict[str, int] = {}
        for c in self.calls:
            by_layer[c.layer] = by_layer.get(c.layer, 0) + 1
        return {"n_calls": len(self.calls), "by_layer": by_layer,
                "n_failed": sum(1 for c in self.calls if not c.ok), "n_misses": len(self.misses),
                "mode": "replay", "version": MANIFEST_VERSION}


# ------------------------------------------------------------------------------------------
# Pass B reference driver
# ------------------------------------------------------------------------------------------


def run_pass_b(manifest: Manifest, generate: Callable[[List[PromptCall], Manifest], List[str]], *,
               batch_size: int = 32, model_revision: str = "", runtime: str = "",
               seed_honored: bool = False) -> ResponseFile:
    """The reference Pass B: manifest in, responses out, nothing else touched.

    ``generate`` is handed a batch of rows and the manifest (for the system text and the decoding
    parameters) and returns one raw string per row, in order.  That is the whole contract — a
    vLLM engine, an HTTP endpoint or a fake all satisfy it, and none of them needs this repo's
    evidence, taxonomy or scoring code.  A batch that raises becomes a per-row ``ok=False``
    response rather than a dead run, so one OOM costs one batch and not a campaign.
    """
    out: List[CallResponse] = []
    rows = list(manifest.calls)
    size = max(1, int(batch_size))
    for i in range(0, len(rows), size):
        batch = rows[i:i + size]
        t0 = time.time()
        try:
            raws = list(generate(batch, manifest))
        except Exception as e:                    # noqa: BLE001
            logger.exception("pass B batch %d failed", i // size)
            out.extend(CallResponse(c.call_id, ok=False, error=f"{type(e).__name__}: {e}")
                       for c in batch)
            continue
        if len(raws) != len(batch):
            raise ManifestError(f"pass B returned {len(raws)} answers for {len(batch)} prompts: "
                                f"the batch order is the only thing that binds them")
        dt = (time.time() - t0) / max(1, len(batch))
        out.extend(CallResponse(c.call_id, raw=str(r), elapsed_s=dt,
                                seed_applied=bool(seed_honored) and c.seed is not None)
                   for c, r in zip(batch, raws))
    return ResponseFile.build(manifest, out, model_revision=model_revision, runtime=runtime,
                              seed_honored=seed_honored)
