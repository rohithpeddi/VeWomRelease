"""
The MLLM client: prompts, blinding, looks, and what the model is never allowed to do (§11).

One multimodal LLM (Qwen3.8-27B by default) writes annotations, tuples, event descriptions,
rubric answers and explanations.  It never produces a score, never sees a number, never sees a
role, and never sees which video is the original.  Everything it says is parsed against a closed
vocabulary and grounded against a track inventory before it enters a record.

**Two looks are a consistency check on one judge** (§0.2 rule 3, §3.5).  They are sampled with
different seeds and compared; two agreeing looks establish that the judge is stable on this grid
and nothing more.  They are never counted as two votes, and a second *model* would not change
that — it would be a different consistency check (§15 q7).

**The sampling this client sends is the sampling the profile records.**  ``temperature`` and
``top_p`` are passed to the backend explicitly rather than left to the backend's own preset, and a
``seed`` is only recorded as applied when the backend actually accepts one — probed once with
``inspect`` instead of discovered by catching ``TypeError``, because a silent retry without the
kwarg is exactly how a run comes to record a seed it never used.  ``effective_sampling()`` returns
what is sent, so a test (and the run record) can compare it against the execution profile.

A consequence worth stating plainly: ``temperature <= 0`` is greedy decoding, and greedy looks at
one grid are BITWISE IDENTICAL.  The n looks then cost n times the GPU and their agreement carries
no information.  The client warns rather than pretending, and ``looks_can_differ`` rides in
``usage()`` so a report cannot quietly present a vacuous agreement check as a real one.
"""

from __future__ import annotations

import inspect
import json
import logging
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from string import Template
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import yaml

from evaluation.agentic import evidence as ev
from evaluation.agentic.parser import ParseError, extract_json
from evaluation.agentic_pro.records import Look

logger = logging.getLogger(__name__)

MLLM_VERSION = "agentic_pro_mllm_v1"

REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPT_DIR = REPO_ROOT / "configs" / "prompts" / "agentic_pro"

PROMPT_FILES = ("l1_scan", "l1_confirm", "l2_window", "l3_event", "l4_rubric", "l5_explanation")

#: decoding kwargs this client will send to a backend that accepts them.  `top_k` and
#: `repetition_penalty` default to None, meaning "leave the backend's preset alone" — they are NOT
#: in `PROFILE_FIELDS`, so a run that leaves them unset is recording less than it is using.
SAMPLING_KWARGS: Tuple[str, ...] = ("temperature", "top_p", "top_k", "repetition_penalty", "seed")


def load_prompts(name: str, prompt_dir: Optional[Path] = None) -> Dict[str, str]:
    path = (Path(prompt_dir) if prompt_dir else PROMPT_DIR) / f"{name}.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def render(template: str, **kw: Any) -> str:
    return Template(template).safe_substitute({k: ("" if v is None else v) for k, v in kw.items()})


@dataclass
class CallRecord:
    """What one model call cost and produced — the raw material of the GPU-minutes column."""

    layer: str
    prompt: str
    seed: Optional[int] = None
    image: str = ""
    ok: bool = True
    error: str = ""
    raw_chars: int = 0
    #: False when the backend does not accept a `seed`, so `seed` above is what was ASKED for and
    #: not what acted.  A record that cannot say this is a record that claims reproducibility.
    seed_applied: bool = False
    #: how this call travelled.  A batched call shares one RNG stream with its batch, so the batch
    #: composition is part of what reproduces it.
    batch_size: int = 1
    batch_index: int = 0
    #: wall seconds of the backend call this record travelled in (the whole batch's, for a batched
    #: row) — the measured GPU-time column; `usage()` divides by `batch_size` so a batch counts once
    elapsed_s: float = 0.0


@dataclass
class CallSpec:
    """One call of a batch: the same arguments ``call`` takes, as data."""

    prompt_file: str
    key: str
    image: Optional[Path] = None
    seed: Optional[int] = None
    kw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LookRequest:
    """One candidate's confirmation question, so N candidates can be looked at in one batch."""

    grid: Optional[Path]
    mechanism_family: str
    mechanisms: Sequence[str]
    entity: str
    facts: str
    span_s: float
    n_frames: int
    shown: Set[str] = field(default_factory=set)


class ProModel:
    """A thin, injectable wrapper.  Any object exposing ``generate_text`` (and optionally
    ``generate_from_image``) works — the same contract the r3/r4 Planner and Verifier use, so the
    loader is shared and ``model_revision`` identifies the same checkpoint."""

    def __init__(self, model: Any, *, prompt_dir: Optional[Path] = None, seed: int = 0,
                 max_new_tokens: int = 1024, temperature: float = 0.0, top_p: float = 1.0,
                 top_k: Optional[int] = None, repetition_penalty: Optional[float] = None,
                 enable_thinking: bool = False, max_batch: int = 32):
        self.model = model
        self.prompts: Dict[str, Dict[str, str]] = {n: load_prompts(n, prompt_dir) for n in PROMPT_FILES}
        self.rng = random.Random(seed)
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = None if top_k is None else int(top_k)
        self.repetition_penalty = None if repetition_penalty is None else float(repetition_penalty)
        self.enable_thinking = bool(enable_thinking)
        #: the widest group `call_many` will send to the backend in one `generate_batch`.
        #:
        #: Measured on one A100-80GB with the REAL confirmation prompt and REAL evidence grids
        #: (`bench_vllm.py`, job 72127, vLLM 0.25.1, Qwen3.8-27B, one image per prompt):
        #: batch 1 = 9.342 s/call, 4 = 2.573, 8 = 1.672, 16 = 0.984, 32 = 0.550 — 17.0x at 32.
        #: 32 is therefore the measured knee, not a guess; it is also the widest size that was
        #: tested, which is why the cap exists at all.  A group WIDER than this is split into
        #: consecutive chunks rather than sent whole, because a batch that OOMs fails as a batch
        #: and every member of it is recorded as an error (`call_many`).
        self.max_batch = max(1, int(max_batch))
        self.calls: List[CallRecord] = []

        # what this particular backend will accept, probed ONCE (see the module docstring)
        self._accepts: Dict[str, Set[str]] = {
            name: _accepted_kwargs(getattr(model, name, None), SAMPLING_KWARGS)
            for name in ("generate_text", "generate_from_image", "generate_batch")}
        self.supports_batch = callable(getattr(model, "generate_batch", None))
        if self.greedy:
            logger.warning(
                "temperature=%.3f is GREEDY decoding: repeated looks at one grid will be identical, "
                "so the confirmation protocol's agreement check carries no information. Set "
                "model.temperature > 0 in the execution profile to make the looks independent.",
                self.temperature)
        for name, wanted in (("generate_text", "seed"), ("generate_from_image", "seed")):
            if getattr(model, name, None) is not None and wanted not in self._accepts[name]:
                logger.warning(
                    "%s.%s does not accept `%s`: per-call seeds will NOT be applied and are recorded "
                    "as unapplied rather than claimed.", type(model).__name__, name, wanted)

    # -- what is actually sent -------------------------------------------------------------------
    @property
    def greedy(self) -> bool:
        """``temperature <= 0`` selects greedy decoding, whatever else is set."""
        return self.temperature <= 0.0

    def seed_honored(self, path: str = "generate_from_image") -> bool:
        return "seed" in self._accepts.get(path, set())

    def effective_sampling(self) -> Dict[str, Any]:
        """The decoding configuration this client SENDS — the thing a profile must match.

        ``top_k``/``repetition_penalty`` of ``None`` mean the backend's own preset decides, which
        is a gap: neither is an execution-profile field, so a run pinning only temperature and
        top_p is not pinning the whole sampler.
        """
        return {"temperature": self.temperature, "top_p": self.top_p, "top_k": self.top_k,
                "repetition_penalty": self.repetition_penalty,
                "max_new_tokens": self.max_new_tokens, "enable_thinking": self.enable_thinking,
                "greedy": self.greedy, "looks_can_differ": not self.greedy,
                "sampling_honored": self._sampling_honored(),
                "seed_honored": {k: ("seed" in v) for k, v in sorted(self._accepts.items())},
                "batch_supported": self.supports_batch}

    def _sampling_honored(self) -> Dict[str, bool]:
        return {k: ({"temperature", "top_p"} <= v) for k, v in sorted(self._accepts.items())}

    def _sampling_for(self, path: str, seed: Optional[int]) -> Tuple[Dict[str, Any], bool]:
        """``(kwargs, seed_applied)`` for one backend entry point."""
        ok = self._accepts.get(path, set())
        out: Dict[str, Any] = {}
        if "temperature" in ok:
            out["temperature"] = self.temperature
        if "top_p" in ok:
            out["top_p"] = self.top_p
        if self.top_k is not None and "top_k" in ok:
            out["top_k"] = self.top_k
        if self.repetition_penalty is not None and "repetition_penalty" in ok:
            out["repetition_penalty"] = self.repetition_penalty
        applied = seed is not None and "seed" in ok
        if applied:
            out["seed"] = int(seed)
        return out, applied

    # -- one call ------------------------------------------------------------------------------
    def call(self, prompt_file: str, key: str, *, image: Optional[Path] = None,
             seed: Optional[int] = None, **kw: Any) -> Dict[str, Any]:
        """Render, call, parse.  A malformed response is an empty dict and a recorded error —
        never a guess, and never a retry loop that would make the call count unreproducible."""
        block = self.prompts.get(prompt_file) or {}
        system = str(block.get("system", ""))
        user = render(str(block.get(key, "")), **kw)
        rec = CallRecord(prompt_file, key, seed, str(image) if image else "")
        if self.model is None:
            rec.ok, rec.error = False, "no model (replay mode)"
            self.calls.append(rec)
            return {}
        t0 = time.perf_counter()
        try:
            raw = self._generate(system, user, image, seed, rec)
            rec.elapsed_s = time.perf_counter() - t0
            rec.raw_chars = len(str(raw))
            out = extract_json(raw)
        except ParseError as e:
            rec.ok, rec.error = False, f"parse: {e}"
            self.calls.append(rec)
            logger.warning("%s/%s: unparseable response (%s)", prompt_file, key, e)
            return {}
        except Exception as e:                    # noqa: BLE001 — a model failure is data, not a crash
            rec.ok, rec.error = False, f"{type(e).__name__}: {e}"
            self.calls.append(rec)
            logger.exception("%s/%s failed", prompt_file, key)
            return {}
        self.calls.append(rec)
        return out

    def _use_image(self, image: Optional[Path]) -> bool:
        return (image is not None and Path(image).exists()
                and hasattr(self.model, "generate_from_image"))

    def _generate(self, system: str, user: str, image: Optional[Path], seed: Optional[int],
                  rec: Optional[CallRecord] = None) -> str:
        """One backend call.  The sampling is sent explicitly and no kwarg is retried away: a
        backend that cannot take one was found out at construction, and anything else is a real
        failure that belongs in the record."""
        path = "generate_from_image" if self._use_image(image) else "generate_text"
        sampling, applied = self._sampling_for(path, seed)
        kwargs: Dict[str, Any] = {"system_prompt": system, "max_new_tokens": self.max_new_tokens,
                                  "enable_thinking": self.enable_thinking, **sampling}
        if rec is not None:
            rec.seed_applied = applied
        if path == "generate_from_image":
            return self.model.generate_from_image(str(image), user, **kwargs)
        return self.model.generate_text(user, **kwargs)

    # -- many calls in one batch -----------------------------------------------------------------
    def call_many(self, specs: Sequence[CallSpec]) -> List[Dict[str, Any]]:
        """``call`` for a list of specs, in ONE backend batch per compatible group.

        Everything ``call`` guarantees holds per element: one ``CallRecord`` each (appended in
        INPUT order, so the ledger is deterministic), ``extract_json`` per response, and a
        malformed response becoming an empty dict and a recorded error — never a guess, and never a
        retry that would make the call count unreproducible.  A batch that raises fails as a batch:
        every member gets the error, and the count is still one call per spec.

        Grouping is by ``(seed, has_image)``.  A batch shares one RNG stream, so members must share
        a seed or the recorded per-call seeds would be fiction; and a batch mixing image with
        text-only rows is left ungrouped because image-token alignment across a padded batch is the
        backend's most fragile assumption, not something to discover in a campaign.

        Without a ``generate_batch`` on the backend this degrades to sequential ``call``, which
        loses the speedup and nothing else.
        """
        items = list(specs)
        if not items:
            return []
        if self.model is None or not self.supports_batch or len(items) == 1:
            return [self.call(s.prompt_file, s.key, image=s.image, seed=s.seed, **s.kw)
                    for s in items]

        prepared: List[Tuple[CallSpec, str, str, Optional[Path]]] = []
        for s in items:
            block = self.prompts.get(s.prompt_file) or {}
            prepared.append((s, str(block.get("system", "")),
                             render(str(block.get(s.key, "")), **s.kw),
                             s.image if self._use_image(s.image) else None))

        groups: Dict[Tuple[Any, bool], List[int]] = {}
        for i, (s, _system, _user, img) in enumerate(prepared):
            groups.setdefault((s.seed, img is not None), []).append(i)

        # A group wider than `max_batch` is CHUNKED, not sent whole.  Chunks keep the group's
        # seed, so every member's recorded seed stays true; what changes is `batch_size`, which
        # is what a reader needs to reproduce the composition.
        chunked: List[Tuple[Tuple[Any, bool], List[int]]] = []
        for gkey in sorted(groups, key=lambda k: (str(k[0]), k[1])):
            idxs = groups[gkey]
            for off in range(0, len(idxs), self.max_batch):
                chunked.append((gkey, idxs[off:off + self.max_batch]))

        out: List[Dict[str, Any]] = [{} for _ in items]
        recs: List[CallRecord] = [
            CallRecord(s.prompt_file, s.key, s.seed, str(s.image) if s.image else "")
            for s, _sys, _user, _img in prepared]
        for gkey, idxs in chunked:
            seed = gkey[0]
            members = [prepared[i] for i in idxs]
            for n, i in enumerate(idxs):
                recs[i].batch_size, recs[i].batch_index = len(idxs), n
            t0 = time.perf_counter()
            try:
                raws, applied = self._generate_batch(members, seed)
            except Exception as e:                # noqa: BLE001 — a batch failure is data too
                for i in idxs:
                    recs[i].ok, recs[i].error = False, f"batch {type(e).__name__}: {e}"
                    recs[i].elapsed_s = time.perf_counter() - t0
                logger.exception("batched call of %d prompts failed", len(idxs))
                continue
            dt = time.perf_counter() - t0
            for n, i in enumerate(idxs):
                recs[i].elapsed_s = dt
                recs[i].seed_applied = applied
                raw = raws[n]
                recs[i].raw_chars = len(str(raw))
                try:
                    out[i] = extract_json(raw)
                except ParseError as e:
                    recs[i].ok, recs[i].error = False, f"parse: {e}"
                    logger.warning("%s/%s: unparseable response (%s)",
                                   recs[i].layer, recs[i].prompt, e)
                except Exception as e:            # noqa: BLE001
                    recs[i].ok, recs[i].error = False, f"{type(e).__name__}: {e}"
        self.calls.extend(recs)
        return out

    def _generate_batch(self, members: Sequence[Tuple[CallSpec, str, str, Optional[Path]]],
                        seed: Optional[int]) -> Tuple[List[str], bool]:
        sampling, applied = self._sampling_for("generate_batch", seed)
        pairs = [(str(img) if img is not None else None, user) for _s, _sys, user, img in members]
        kwargs: Dict[str, Any] = {"system_prompts": [sysp for _s, sysp, _u, _i in members],
                                  "max_new_tokens": self.max_new_tokens,
                                  "enable_thinking": self.enable_thinking, **sampling}
        raws = list(self.model.generate_batch(pairs, **kwargs))
        if len(raws) != len(members):
            raise ValueError(f"generate_batch returned {len(raws)} responses for {len(members)} prompts")
        return raws, applied

    # -- the confirmation protocol ---------------------------------------------------------------
    def looks(self, n: int, seeds: Sequence[int], *, grid: Optional[Path], mechanism_family: str,
              mechanisms: Sequence[str], entity: str, facts: str, span_s: float,
              n_frames: int, shown: Set[str]) -> List[Look]:
        """``n`` independently sampled looks at one candidate (§3.5).

        Each look answers with the mechanism it sees from the closed list (or ``none``), the
        entities and a confidence.  A reading outside the closed list is discarded rather than
        coerced: coercing it would let the model file an anomaly the taxonomy does not contain.
        """
        req = LookRequest(grid, mechanism_family, list(mechanisms), entity, facts, span_s,
                          n_frames, set(shown))
        out: List[Look] = []
        for i in range(max(0, int(n))):
            seed = int(seeds[i % len(seeds)]) if seeds else None
            payload = self.call("l1_confirm", "look", image=grid, seed=seed, **_look_kw(req))
            out.append(self._look_from(payload, req, seed, i))
        return out

    def looks_many(self, n: int, seeds: Sequence[int],
                   requests: Sequence[LookRequest]) -> List[List[Look]]:
        """``looks`` for many candidates at once: one batch per LOOK INDEX.

        The loop is look-major, not candidate-major, because one batched ``generate`` has one RNG
        stream and therefore one seed — so the batchable axis is "every candidate's look *i*", and
        the per-look seeds of §3.5 survive.  Returns one list of looks per request, aligned with
        ``requests``; ``looks()`` is unchanged and still the sequential single-candidate path.

        Two honest caveats.  The recorded call order is look-major here and candidate-major in
        ``looks()`` — the same calls with the same seeds, in a different order.  And a sampled row
        of a batch draws from a stream shared with its neighbours, so a batched look reproduces
        under the same batch composition but is not expected to equal the sequential look token for
        token; ``CallRecord.batch_size`` records what it travelled with.
        """
        reqs = list(requests)
        out: List[List[Look]] = [[] for _ in reqs]
        if not reqs:
            return out
        for i in range(max(0, int(n))):
            seed = int(seeds[i % len(seeds)]) if seeds else None
            payloads = self.call_many([CallSpec("l1_confirm", "look", image=r.grid, seed=seed,
                                                kw=_look_kw(r)) for r in reqs])
            for j, (r, payload) in enumerate(zip(reqs, payloads)):
                out[j].append(self._look_from(payload, r, seed, i))
        return out

    def _look_from(self, payload: Dict[str, Any], req: LookRequest, seed: Optional[int],
                   i: int = 0) -> Look:
        """The one place a payload becomes a ``Look``, so the sequential and batched paths cannot
        disagree about what a look means."""
        allowed = {str(m).lower() for m in req.mechanisms} | {"none"}
        reading = str(payload.get("mechanism") or "").strip().lower().replace(" ", "_")
        if reading not in allowed:
            logger.debug("look %d returned %r, outside the closed list: discarded", i, reading)
            reading = ""
        cites = [str(c) for c in payload.get("cites") or [] if str(c) in req.shown]
        # a seed the backend never accepted is not this look's seed: record None rather than a claim
        recorded = seed if (seed is None or self.seed_honored(
            "generate_from_image" if self._use_image(req.grid) else "generate_text")) else None
        return Look(grid=str(req.grid) if req.grid else "", reading=reading,
                    entities=[str(x) for x in payload.get("entities") or []],
                    confidence=_conf(payload.get("confidence")), seed=recorded,
                    observation=str(payload.get("observation") or ""), cites=cites)

    # -- accounting ------------------------------------------------------------------------------
    def usage(self) -> Dict[str, Any]:
        by_layer: Dict[str, int] = {}
        for c in self.calls:
            by_layer[c.layer] = by_layer.get(c.layer, 0) + 1
        wall: Dict[str, float] = {}
        for c in self.calls:
            wall[c.layer] = wall.get(c.layer, 0.0) + c.elapsed_s / max(1, c.batch_size)
        return {"n_calls": len(self.calls), "by_layer": by_layer,
                # seconds the judge spent per layer (a batch counted once, split over its rows)
                "wall_s_by_layer": {k: round(v, 2) for k, v in sorted(wall.items())},
                "wall_s": round(sum(wall.values()), 2),
                "n_failed": sum(1 for c in self.calls if not c.ok),
                "n_batched": sum(1 for c in self.calls if c.batch_size > 1),
                "n_seeded": sum(1 for c in self.calls if c.seed_applied),
                "sampling": self.effective_sampling(),
                "version": MLLM_VERSION}


def _look_kw(req: LookRequest) -> Dict[str, Any]:
    """The template variables of one confirmation look (the image rides separately)."""
    return {"n": req.n_frames, "span_s": f"{req.span_s:.2f}",
            "entity": req.entity, "facts": req.facts,
            "mechanism_family": req.mechanism_family,
            "mechanisms_of_family": ", ".join(req.mechanisms)}


def _accepted_kwargs(fn: Any, names: Sequence[str]) -> Set[str]:
    """Which of ``names`` this callable will accept, decided ONCE by signature.

    Probed rather than discovered by catching ``TypeError``, because the retry-without-the-kwarg
    that a ``TypeError`` invites is invisible in the record: the run keeps reporting the seed and
    the temperature it asked for while sending neither.  An unintrospectable callable is assumed to
    accept everything, and a genuine ``TypeError`` is then RECORDED as a failed call.
    """
    if fn is None:
        return set()
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return set(names)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return set(names)
    have = {p.name for p in params}
    return {n for n in names if n in have}


def _conf(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, v))


# ------------------------------------------------------------------------------------------
# Blinding
# ------------------------------------------------------------------------------------------


def blind_pair(records_orig: Sequence[ev.EvidenceRecord], records_gen: Sequence[ev.EvidenceRecord],
               rng: Optional[random.Random] = None
               ) -> Tuple[List[ev.EvidenceRecord], List[ev.EvidenceRecord], Dict[str, str], str]:
    """A/B lettering in random order, reusing the r3 blinding so the two evaluators letter the
    same way and a human reading both reports is not comparing different conventions."""
    order = ev.random_display_order(rng)
    a, b, mapping = ev.blind(records_orig, records_gen, order)
    return a, b, mapping, order


def side_facts(records: Sequence[ev.EvidenceRecord], max_chars: int = 4000) -> str:
    return ev.render_records(records, max_chars)


def blind_single(records: Sequence[ev.EvidenceRecord], letter: str = "B"
                 ) -> Tuple[List[ev.EvidenceRecord], Set[str]]:
    """L1-L4 run on ONE video, so there is no side to randomise; the eids still carry a letter so
    a citation can be validated the same way, and the model still learns nothing from it."""
    out = [r.blinded(letter) for r in records]
    return out, ev.shown_eids(out)


# ------------------------------------------------------------------------------------------
# Paraphrase validation (§7.3)
# ------------------------------------------------------------------------------------------


def paraphrase_is_complete(text: str, must_mention: Sequence[str]) -> bool:
    """A paraphrase that drops a failed predicate or an implausible verdict id is not a
    paraphrase of this comparison.  Checked by code; one regeneration, then the code composition
    stands — the model does not get to decide what the account omits."""
    low = str(text or "").lower()
    return all(str(m).lower() in low for m in must_mention if str(m).strip())


def strip_numbers(text: str) -> str:
    """Belt and braces: the model is told never to state a score, and any bare fraction that
    slips through is removed before the string is stored beside numbers it did not compute."""
    return re.sub(r"\b\d+\.\d{2,}\b", "<number removed>", str(text or ""))
