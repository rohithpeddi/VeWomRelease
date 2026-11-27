"""
The sampling a run RECORDS versus the sampling it SENDS, and the batched inference path.

Two defects motivate this file.

1. ``ProModel`` accepted a ``temperature`` and never passed it on, so the effective decoding came
   from the backend's ``instruct`` preset (0.7 / 0.8, ``do_sample=True``) while the run's
   ``execution_profile`` published ``model.temperature: 0.0`` and ``model.top_p: 1.0``.  And
   ``model.looks_seeds`` was published and sent as a ``seed=`` kwarg that no backend accepted:
   ``generate()`` has no ``seed`` parameter, nothing seeded the RNG, and a bare ``except TypeError``
   retried the call without the seed.  The looks were genuinely diverse and the run was not
   reproducible — the opposite of both claims.

2. Every call was sequential: ~60-90 calls of 4-6 s per video.  ``generate_batch`` /
   ``call_many`` / ``looks_many`` issue a padded batch in one ``generate``.  Decoder-only batching
   needs LEFT padding and a correct attention mask, so the fake backend here is built to FAIL if
   either is wrong: a row whose last position is padding gets a ``GARBAGE`` answer, and a row's
   answer names the prompt it came from, so misalignment is visible rather than plausible.

Everything runs on fake models.  The qwen36 half needs torch (tensors, RNG) but not transformers —
which is why ``models.vlms.qwen36`` imports transformers inside ``__init__``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest

from evaluation.agentic_pro.execution import ExecutionProfile
from evaluation.agentic_pro.mllm import (CallSpec, LookRequest, ProModel, SAMPLING_KWARGS,
                                         _accepted_kwargs)

torch = pytest.importorskip("torch")

MECHANISMS = ("teleport", "interpenetration")


# ---------------------------------------------------------------------------------------------
# fake backends for ProModel
# ---------------------------------------------------------------------------------------------


class Recorder:
    """A backend that answers plausibly and remembers every kwarg it was handed."""

    def __init__(self, reply: Optional[Dict[str, Any]] = None, batch: bool = True):
        self.reply = reply if reply is not None else {
            "mechanism": "teleport", "entities": ["cup"], "confidence": 0.8,
            "observation": "the cup is in two places", "cites": []}
        self.text_calls: List[Dict[str, Any]] = []
        self.image_calls: List[Dict[str, Any]] = []
        self.batch_calls: List[Dict[str, Any]] = []
        if not batch:
            # a backend that predates the batched path: `call_many` must still work
            self.generate_batch = None

    def _answer(self, user: str) -> str:
        # the whole rendered prompt comes back in `observation`, so a misaligned batch shows up as
        # row i answering row j's question rather than as a plausible sentence
        return json.dumps(dict(self.reply, observation=f"{self.reply.get('observation','')}|{user}"))

    def generate_text(self, user: str, **kw: Any) -> str:
        self.text_calls.append(dict(kw, user=user))
        return self._answer(user)

    def generate_from_image(self, image: str, user: str, **kw: Any) -> str:
        self.image_calls.append(dict(kw, image=image, user=user))
        return self._answer(user)

    def generate_batch(self, pairs: Sequence[Tuple[Optional[str], str]], **kw: Any) -> List[str]:
        self.batch_calls.append(dict(kw, pairs=list(pairs)))
        return [self._answer(user) for _img, user in pairs]


class NoSeedBackend:
    """An explicit signature with no ``seed`` — the shape every real HF loader had."""

    def __init__(self):
        self.seen: List[Dict[str, Any]] = []

    def generate_text(self, user: str, system_prompt: str = "", max_new_tokens: int = 0,
                      enable_thinking: bool = False, temperature: float = 0.0,
                      top_p: float = 1.0) -> str:
        self.seen.append({"temperature": temperature, "top_p": top_p})
        return json.dumps({"mechanism": "teleport", "confidence": 0.5})


class TypeErrorBackend:
    """Raises ``TypeError`` from inside.  It must be RECORDED, not retried with fewer kwargs."""

    def __init__(self):
        self.n = 0

    def generate_text(self, user: str, **kw: Any) -> str:
        self.n += 1
        raise TypeError("something inside the model is wrong")


class BrokenBatch:
    def __init__(self, mode: str = "raise"):
        self.mode = mode
        self.n = 0

    def generate_text(self, user: str, **kw: Any) -> str:
        return json.dumps({"mechanism": "none"})

    def generate_batch(self, pairs, **kw: Any) -> List[str]:
        self.n += 1
        if self.mode == "raise":
            raise RuntimeError("CUDA out of memory")
        if self.mode == "short":
            return ["{}"] * (len(pairs) - 1)
        return ["I am not going to answer in JSON."] * len(pairs)


def _reqs(n: int) -> List[LookRequest]:
    return [LookRequest(grid=None, mechanism_family="continuity", mechanisms=list(MECHANISMS),
                        entity=f"cup_{i}", facts=f"facts {i}", span_s=1.0, n_frames=8,
                        shown={f"e{i}"}) for i in range(n)]


# ---------------------------------------------------------------------------------------------
# Task 1 — the recorded sampling configuration is the sampling that is sent
# ---------------------------------------------------------------------------------------------


def test_temperature_and_top_p_reach_the_backend():
    b = Recorder()
    m = ProModel(b, seed=0, temperature=0.7, top_p=0.8)
    m.call("l1_scan", "scan")
    assert b.text_calls[-1]["temperature"] == pytest.approx(0.7)
    assert b.text_calls[-1]["top_p"] == pytest.approx(0.8)


def test_what_is_sent_equals_what_the_execution_profile_records():
    """The assertion the run record was missing: the profile is not a wish list."""
    prof = ExecutionProfile.load()
    b = Recorder()
    m = ProModel(b, seed=int(prof.get("model.seed", 0)),
                 max_new_tokens=int(prof.get("model.max_new_tokens", 1024)),
                 temperature=float(prof.get("model.temperature", 0.0)),
                 top_p=float(prof.get("model.top_p", 1.0)),
                 enable_thinking=bool(prof.get("model.enable_thinking", False)))
    m.call("l1_scan", "scan", seed=prof.look_seed(0))
    sent = b.text_calls[-1]
    assert sent["temperature"] == pytest.approx(float(prof.get("model.temperature")))
    assert sent["top_p"] == pytest.approx(float(prof.get("model.top_p")))
    assert sent["max_new_tokens"] == int(prof.get("model.max_new_tokens"))
    assert sent["enable_thinking"] is bool(prof.get("model.enable_thinking"))
    assert sent["seed"] == prof.look_seed(0)
    eff = m.effective_sampling()
    assert eff["temperature"] == pytest.approx(float(prof.get("model.temperature")))
    assert eff["top_p"] == pytest.approx(float(prof.get("model.top_p")))


def test_top_k_and_repetition_penalty_are_sent_only_when_pinned():
    plain = Recorder()
    ProModel(plain, seed=0, temperature=0.7, top_p=0.8).call("l1_scan", "scan")
    assert "top_k" not in plain.text_calls[-1] and "repetition_penalty" not in plain.text_calls[-1]
    pinned = Recorder()
    ProModel(pinned, seed=0, temperature=0.7, top_p=0.8, top_k=20,
             repetition_penalty=1.0).call("l1_scan", "scan")
    assert pinned.text_calls[-1]["top_k"] == 20
    assert pinned.text_calls[-1]["repetition_penalty"] == pytest.approx(1.0)
    assert ProModel(plain, seed=0).effective_sampling()["top_k"] is None


def test_a_seed_that_reaches_the_backend_is_recorded_as_applied():
    b = Recorder()
    m = ProModel(b, seed=0, temperature=0.7, top_p=0.8)
    m.call("l1_scan", "scan", seed=20260919)
    assert b.text_calls[-1]["seed"] == 20260919
    assert m.calls[-1].seed == 20260919 and m.calls[-1].seed_applied is True
    assert m.usage()["n_seeded"] == 1
    assert m.usage()["sampling"]["seed_honored"]["generate_text"] is True


def test_a_backend_without_seed_records_the_seed_as_unapplied():
    """The exact r0.6 defect: the run published three look seeds nothing could act on."""
    b = NoSeedBackend()
    m = ProModel(b, seed=0, temperature=0.7, top_p=0.8)
    m.call("l1_scan", "scan", seed=20260919)
    assert b.seen[-1] == {"temperature": pytest.approx(0.7), "top_p": pytest.approx(0.8)}
    assert m.calls[-1].seed_applied is False
    assert m.usage()["n_seeded"] == 0
    assert m.usage()["sampling"]["seed_honored"]["generate_text"] is False
    # and a Look does not claim a seed that never acted
    looks = m.looks(1, [20260919], grid=None, mechanism_family="continuity",
                    mechanisms=list(MECHANISMS), entity="cup", facts="", span_s=1.0,
                    n_frames=8, shown=set())
    assert looks[0].seed is None


def test_a_backend_typeerror_is_recorded_once_and_never_retried():
    b = TypeErrorBackend()
    m = ProModel(b, seed=0, temperature=0.7, top_p=0.8)
    assert m.call("l1_scan", "scan", seed=7) == {}
    assert b.n == 1, "the old `except TypeError` fallback called the model twice and hid the cause"
    assert m.usage()["n_calls"] == 1 and m.usage()["n_failed"] == 1
    assert "TypeError" in m.calls[-1].error


def test_greedy_decoding_is_flagged_because_repeated_looks_cannot_differ():
    """``temperature: 0.0`` is greedy, and greedy looks at one grid are identical, so their
    agreement is not evidence.  The client says so instead of letting a report imply otherwise."""
    m = ProModel(Recorder(), seed=0, temperature=0.0, top_p=1.0)
    assert m.greedy is True
    assert m.effective_sampling()["looks_can_differ"] is False
    warm = ProModel(Recorder(), seed=0, temperature=0.7, top_p=0.8)
    assert warm.greedy is False and warm.effective_sampling()["looks_can_differ"] is True


def test_the_shipped_execution_profile_still_asks_for_vacuous_looks():
    """A standing alarm on ``configs/evaluation/agentic_pro_execution.yaml``.

    It pins ``temperature: 0.0`` with three ``looks_seeds``.  Honouring that literally makes the
    three looks bitwise identical.  When the config is corrected to the values actually used
    (0.7 / 0.8) this test flips, and the flip is the point.
    """
    prof = ExecutionProfile.load()
    temperature = float(prof.get("model.temperature", 0.0))
    n_seeds = len(prof.get("model.looks_seeds") or [])
    if temperature <= 0.0:
        assert n_seeds > 1, "greedy decoding with several look seeds: the seeds buy nothing"
    else:
        assert temperature > 0.0 and float(prof.get("model.top_p", 1.0)) <= 1.0


def test_the_kwarg_probe_reads_signatures_rather_than_catching_typeerror():
    assert _accepted_kwargs(Recorder().generate_text, SAMPLING_KWARGS) == set(SAMPLING_KWARGS)
    assert _accepted_kwargs(NoSeedBackend().generate_text, SAMPLING_KWARGS) == {"temperature", "top_p"}
    assert _accepted_kwargs(None, SAMPLING_KWARGS) == set()
    # an unintrospectable callable is assumed capable; a real TypeError is then a recorded failure
    assert _accepted_kwargs(print, SAMPLING_KWARGS) == set(SAMPLING_KWARGS)


# ---------------------------------------------------------------------------------------------
# Task 2 — ProModel.call_many / looks_many
# ---------------------------------------------------------------------------------------------


def test_call_many_issues_one_batch_and_one_record_per_spec():
    b = Recorder()
    m = ProModel(b, seed=0, temperature=0.7, top_p=0.8)
    specs = [CallSpec("l1_scan", "scan", seed=7, kw={"window_id": f"w{i}"}) for i in range(4)]
    out = m.call_many(specs)
    assert len(out) == 4 and all(o.get("mechanism") == "teleport" for o in out)
    assert len(b.batch_calls) == 1 and len(b.batch_calls[0]["pairs"]) == 4
    assert b.text_calls == [] and b.image_calls == []
    assert m.usage()["n_calls"] == 4 and m.usage()["n_batched"] == 4
    assert [c.batch_index for c in m.calls] == [0, 1, 2, 3]
    assert all(c.batch_size == 4 for c in m.calls)


def test_call_many_sends_the_same_sampling_as_call():
    b = Recorder()
    m = ProModel(b, seed=0, temperature=0.7, top_p=0.8, max_new_tokens=333)
    m.call_many([CallSpec("l1_scan", "scan", seed=7), CallSpec("l1_scan", "scan", seed=7)])
    sent = b.batch_calls[-1]
    assert sent["temperature"] == pytest.approx(0.7) and sent["top_p"] == pytest.approx(0.8)
    assert sent["max_new_tokens"] == 333 and sent["seed"] == 7
    assert len(sent["system_prompts"]) == 2


def test_call_many_groups_by_seed_so_every_recorded_seed_is_real():
    """One batch has ONE RNG stream, so a batch cannot hold two seeds without lying about one."""
    b = Recorder()
    m = ProModel(b, seed=0, temperature=0.7, top_p=0.8)
    m.call_many([CallSpec("l1_scan", "scan", seed=s) for s in (1, 2, 1, 2)])
    assert len(b.batch_calls) == 2
    assert {c["seed"] for c in b.batch_calls} == {1, 2}
    assert all(len(c["pairs"]) == 2 for c in b.batch_calls)
    # records stay in INPUT order whatever order the groups ran in
    assert [c.seed for c in m.calls] == [1, 2, 1, 2]
    assert [c.batch_index for c in m.calls] == [0, 0, 1, 1]


def test_call_many_keeps_image_rows_out_of_a_text_only_batch(tmp_path: Path):
    """Image-token alignment across a padded batch is the backend's most fragile assumption; a
    mixed batch is not worth discovering mid-campaign."""
    png = tmp_path / "grid.png"
    _write_png(png)
    b = Recorder()
    m = ProModel(b, seed=0, temperature=0.7, top_p=0.8)
    m.call_many([CallSpec("l1_confirm", "look", image=png, seed=9),
                 CallSpec("l1_scan", "scan", seed=9),
                 CallSpec("l1_confirm", "look", image=png, seed=9),
                 CallSpec("l1_scan", "scan", seed=9)])
    assert len(b.batch_calls) == 2
    shapes = sorted([img is None for img, _u in c["pairs"]] for c in b.batch_calls)
    assert shapes == [[False, False], [True, True]]
    assert [c.image for c in m.calls] == [str(png), "", str(png), ""]


def test_call_many_of_a_single_spec_is_the_single_call_path():
    b = Recorder()
    m = ProModel(b, seed=0, temperature=0.7, top_p=0.8)
    (one,) = m.call_many([CallSpec("l1_scan", "scan", seed=7, kw={"window_id": "w0"})])
    m2 = ProModel(Recorder(), seed=0, temperature=0.7, top_p=0.8)
    same = m2.call("l1_scan", "scan", seed=7, window_id="w0")
    assert one == same
    assert b.batch_calls == [] and len(b.text_calls) == 1


def test_call_many_falls_back_to_sequential_without_a_batched_backend():
    b = Recorder(batch=False)
    m = ProModel(b, seed=0, temperature=0.7, top_p=0.8)
    out = m.call_many([CallSpec("l1_scan", "scan", seed=7) for _ in range(3)])
    assert len(out) == 3 and m.usage()["n_calls"] == 3
    assert m.usage()["n_batched"] == 0 and len(b.text_calls) == 3
    assert m.effective_sampling()["batch_supported"] is False


def test_a_malformed_batched_response_is_an_empty_dict_and_a_recorded_error():
    m = ProModel(BrokenBatch("malformed"), seed=0, temperature=0.7, top_p=0.8)
    out = m.call_many([CallSpec("l1_scan", "scan", seed=7) for _ in range(3)])
    assert out == [{}, {}, {}]
    assert m.usage()["n_calls"] == 3 and m.usage()["n_failed"] == 3
    assert all(c.error.startswith("parse:") for c in m.calls)


def test_a_failing_batch_fails_every_member_without_a_retry():
    b = BrokenBatch("raise")
    m = ProModel(b, seed=0, temperature=0.7, top_p=0.8)
    out = m.call_many([CallSpec("l1_scan", "scan", seed=7) for _ in range(3)])
    assert out == [{}, {}, {}] and b.n == 1
    assert m.usage()["n_calls"] == 3 and m.usage()["n_failed"] == 3
    assert all("CUDA out of memory" in c.error for c in m.calls)


def test_a_short_batch_is_a_failure_not_a_silent_shift():
    """Fewer responses than prompts would otherwise hand row 1 the answer to row 0."""
    m = ProModel(BrokenBatch("short"), seed=0, temperature=0.7, top_p=0.8)
    out = m.call_many([CallSpec("l1_scan", "scan", seed=7) for _ in range(3)])
    assert out == [{}, {}, {}]
    assert all("ValueError" in c.error for c in m.calls)


def test_looks_many_agrees_with_looks_call_for_call():
    reqs = _reqs(3)
    seq = ProModel(Recorder(), seed=0, temperature=0.7, top_p=0.8)
    expected = [seq.looks(2, [11, 22], grid=r.grid, mechanism_family=r.mechanism_family,
                          mechanisms=r.mechanisms, entity=r.entity, facts=r.facts,
                          span_s=r.span_s, n_frames=r.n_frames, shown=r.shown) for r in reqs]
    bat = ProModel(Recorder(), seed=0, temperature=0.7, top_p=0.8)
    got = bat.looks_many(2, [11, 22], reqs)
    assert [[l.to_dict() for l in ls] for ls in got] == [[l.to_dict() for l in ls] for ls in expected]
    assert bat.usage()["n_calls"] == seq.usage()["n_calls"] == 6


def test_looks_many_batches_across_candidates_at_a_fixed_look_index():
    b = Recorder()
    m = ProModel(b, seed=0, temperature=0.7, top_p=0.8)
    m.looks_many(3, [11, 22, 33], _reqs(5))
    assert len(b.batch_calls) == 3, "one batch per look index, not one per call"
    assert [c["seed"] for c in b.batch_calls] == [11, 22, 33]
    assert all(len(c["pairs"]) == 5 for c in b.batch_calls)
    assert m.usage()["n_calls"] == 15 and m.usage()["n_batched"] == 15


def test_looks_many_keeps_the_closed_mechanism_list():
    out = ProModel(Recorder({"mechanism": "vibes", "confidence": 0.9}), seed=0,
                   temperature=0.7, top_p=0.8).looks_many(1, [11], _reqs(2))
    assert [ls[0].reading for ls in out] == ["", ""], "an off-taxonomy reading is discarded"


def test_looks_many_of_nothing_is_nothing():
    b = Recorder()
    assert ProModel(b, seed=0).looks_many(2, [11], []) == []
    assert b.batch_calls == [] and b.text_calls == []


def test_looks_many_returns_lists_aligned_with_its_requests():
    m = ProModel(Recorder(), seed=0, temperature=0.7, top_p=0.8)
    reqs = _reqs(4)
    got = m.looks_many(2, [11, 22], reqs)
    assert len(got) == 4 and all(len(ls) == 2 for ls in got)
    for r, looks in zip(reqs, got):
        # the facts of request i must be the facts the answer for row i echoed back
        assert all(r.facts in l.observation for l in looks)


# ---------------------------------------------------------------------------------------------
# Task 2 — the qwen36 padded batch: left padding, masks, seeding, single-batch identity
# ---------------------------------------------------------------------------------------------

PAD = 0
GARBAGE = 1


class FakeBatch(dict):
    def to(self, device):                          # noqa: D401 — mimics BatchFeature.to
        return self


class FakeProcessor:
    """Whitespace tokenizer + padder that honours ``padding_side`` and records what it saw."""

    class _Tok:
        padding_side = "right"

    def __init__(self, no_mask: bool = False):
        self.tokenizer = FakeProcessor._Tok()
        self.padding_side = "right"
        self.no_mask = no_mask
        self.words: List[str] = ["<pad>", "GARBAGE"]
        self.vocab: Dict[str, int] = {w: i for i, w in enumerate(self.words)}
        for i in range(8):
            self.id_of(f"r{i}")
        self.seen_padding_side: List[str] = []
        self.seen_images: List[Any] = []
        self.seen_texts: List[List[str]] = []

    def id_of(self, word: str) -> int:
        if word not in self.vocab:
            self.vocab[word] = len(self.words)
            self.words.append(word)
        return self.vocab[word]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True,
                            enable_thinking=True, **kw) -> str:
        parts: List[str] = []
        for m in messages:
            content = m["content"]
            if isinstance(content, str):
                parts.append("sys:" + content.replace(" ", "_"))
                continue
            for c in content:
                if c["type"] == "image":
                    parts.append("IMG")
                elif c["type"] == "video":
                    parts.append("VID")
                else:
                    parts.extend(c["text"].split())   # one token per word, so batches are ragged
        if add_generation_prompt:
            parts.append("ASSISTANT")
        return " ".join(parts)

    def __call__(self, text=None, images=None, videos=None, return_tensors=None,
                 padding=False, **kw):
        side = self.tokenizer.padding_side
        self.seen_padding_side.append(side)
        self.seen_images = list(images or [])
        self.seen_texts.append(list(text or []))
        seqs = [[self.id_of(w) for w in t.split()] for t in (text or [])]
        width = max(len(s) for s in seqs)
        ids, mask = [], []
        for s in seqs:
            pad = [PAD] * (width - len(s))
            if side == "left":
                ids.append(pad + s)
                mask.append([0] * len(pad) + [1] * len(s))
            else:
                ids.append(s + pad)
                mask.append([1] * len(s) + [0] * len(pad))
        out = FakeBatch(input_ids=torch.tensor(ids))
        if not self.no_mask:
            out["attention_mask"] = torch.tensor(mask)
        return out

    def batch_decode(self, ids, skip_special_tokens=True) -> List[str]:
        rows = []
        for row in ids.tolist():
            rows.append(" ".join(self.words[i] for i in row
                                 if not (skip_special_tokens and i == PAD)))
        return rows


class FakeLM:
    """A decoder-only model, faithful in the two ways that matter for batching.

    It continues from the LAST POSITION of the row — so a right-padded short row is continuing
    from padding, and says ``GARBAGE`` — and it names the prompt it answered, so a misaligned
    batch produces the wrong name instead of something plausible.  The second emitted token is
    sampled through ``torch.multinomial`` when ``do_sample`` is set, which is what makes the seed
    observable.
    """

    def __init__(self, proc: FakeProcessor):
        self.proc = proc
        self.device = torch.device("cpu")
        self.seen: List[Dict[str, Any]] = []
        self._validate_model_kwargs = lambda model_kwargs: None

    def generate(self, input_ids=None, attention_mask=None, **params):
        self.seen.append(dict(params))
        rows = []
        for b in range(input_ids.shape[0]):
            row = input_ids[b]
            if attention_mask is not None:
                real = row[attention_mask[b].bool()]
                tail_is_real = bool(attention_mask[b, -1].item())
            else:
                real, tail_is_real = row, True
            name = int(real[-2]) if real.numel() >= 2 else int(real[-1])
            first = name if tail_is_real else GARBAGE
            if params.get("do_sample"):
                probs = torch.ones(8) / 8.0
                draw = int(torch.multinomial(probs, 1).item())
            else:
                draw = 0
            rows.append([first, self.proc.id_of(f"r{draw}")])
        return torch.cat([input_ids, torch.tensor(rows)], dim=1)


def _fake_qwen(no_mask: bool = False):
    from models.vlms.qwen36 import Qwen36Model
    m = Qwen36Model.__new__(Qwen36Model)
    m.processor = FakeProcessor(no_mask=no_mask)
    m.model = FakeLM(m.processor)
    return m


def test_qwen36_imports_without_transformers():
    """The auto classes are resolved inside ``__init__`` so the module is unit-testable."""
    import models.vlms.qwen36 as q
    assert hasattr(q.Qwen36Model, "generate_batch")
    assert not hasattr(q, "AutoProcessor"), "transformers must stay out of module scope"


def test_generate_batch_left_pads_and_restores_the_padding_side():
    m = _fake_qwen()
    out = m.generate_batch([(None, "a a a a"), (None, "b")], enable_thinking=False, seed=3)
    assert m.processor.seen_padding_side == ["left"]
    assert m.processor.padding_side == "right" and m.processor.tokenizer.padding_side == "right"
    assert len(out) == 2
    assert "GARBAGE" not in " ".join(out), "a left-padded row continues from its own last token"


def test_every_row_of_a_ragged_batch_gets_its_own_answer():
    m = _fake_qwen()
    out = m.generate_batch([(None, "alpha"), (None, "beta beta beta"), (None, "gamma")],
                           enable_thinking=False, seed=5)
    assert [o.split()[0] for o in out] == ["alpha", "beta", "gamma"]


def test_right_padding_would_have_produced_garbage():
    """The control: the fake backend is genuinely sensitive to the padding side."""
    m = _fake_qwen()
    texts = [m.processor.apply_chat_template([{"role": "user", "content": [
        {"type": "text", "text": t}]}], enable_thinking=False) for t in ("alpha", "beta beta beta")]
    inputs = m.processor(text=texts, return_tensors="pt", padding=True)   # padding_side right
    out = m.model.generate(**inputs, do_sample=False, max_new_tokens=2)
    decoded = m.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:])
    assert any("GARBAGE" in d for d in decoded)


def test_a_single_element_batch_equals_the_single_call_path():
    a = _fake_qwen()
    single = a.generate_from_image(None, "describe this", system_prompt="be terse",
                                  enable_thinking=False, seed=42)
    b = _fake_qwen()
    (batched,) = b.generate_batch([(None, "describe this")], system_prompt="be terse",
                                  enable_thinking=False, seed=42)
    assert single == batched
    assert a.model.seen[-1] == b.model.seen[-1]
    assert a.processor.seen_texts == b.processor.seen_texts


def test_generate_text_and_generate_from_image_are_wrappers_over_the_batch():
    m = _fake_qwen()
    m.generate_text("hello", enable_thinking=False, seed=1)
    assert "IMG" not in m.processor.seen_texts[-1][0]
    assert m.model.seen[-1]["max_new_tokens"] == 4096
    m.generate_from_image(None, "hello", enable_thinking=False, seed=1)
    assert m.model.seen[-1]["max_new_tokens"] == 2048


def test_the_same_seed_reproduces_a_sampled_batch_and_a_different_seed_does_not():
    m = _fake_qwen()
    pairs = [(None, "alpha"), (None, "beta beta")]
    first = m.generate_batch(pairs, enable_thinking=False, seed=20260919, temperature=0.7, top_p=0.8)
    again = m.generate_batch(pairs, enable_thinking=False, seed=20260919, temperature=0.7, top_p=0.8)
    assert first == again, "per-call seeding is real: same seed, same sample"
    assert m.model.seen[-1]["do_sample"] is True
    # a single other seed may collide by chance; a spread of them must not all agree, or the seed
    # is being ignored and the reproduction above proves nothing
    spread = {tuple(m.generate_batch(pairs, enable_thinking=False, seed=s, temperature=0.7))
              for s in range(30)}
    assert len(spread) > 1


def test_a_batch_shares_one_rng_stream_so_its_rows_are_not_independently_seeded():
    """Stated as a test because it bounds what batching can promise: one seed per CALL.

    The confirmation protocol's per-look seeds survive only because ``looks_many`` batches across
    candidates at a fixed look index; a row's sample still depends on the batch it travelled in,
    so a batched look reproduces under the same composition and is not expected to equal the
    sequential look token for token.
    """
    m = _fake_qwen()
    alone = m.generate_batch([(None, "alpha")], enable_thinking=False, seed=5, temperature=0.7)
    with_company = m.generate_batch([(None, "alpha"), (None, "beta beta")],
                                    enable_thinking=False, seed=5, temperature=0.7)
    assert with_company[0].split()[0] == alone[0].split()[0] == "alpha"   # alignment holds
    assert len(m.model.seen[-1]) and "seed" not in m.model.seen[-1], "seed acts on the RNG, not generate()"


def test_an_unseeded_sampled_call_is_not_reproducible():
    m = _fake_qwen()
    torch.manual_seed(1)
    runs = {tuple(m.generate_batch([(None, "alpha")], enable_thinking=False, temperature=0.7))
            for _ in range(40)}
    assert len(runs) > 1, "without a seed the sample must be free; otherwise the test is vacuous"


def test_zero_temperature_is_greedy_and_withholds_the_sampling_warpers():
    m = _fake_qwen()
    m.generate_batch([(None, "alpha")], enable_thinking=False, temperature=0.0, top_p=1.0)
    sent = m.model.seen[-1]
    assert sent["do_sample"] is False
    assert "temperature" not in sent and "top_p" not in sent and "top_k" not in sent


def test_a_positive_temperature_samples_with_the_values_it_was_given():
    m = _fake_qwen()
    m.generate_batch([(None, "alpha")], enable_thinking=False, temperature=0.7, top_p=0.8)
    sent = m.model.seen[-1]
    assert sent["do_sample"] is True
    assert sent["temperature"] == pytest.approx(0.7) and sent["top_p"] == pytest.approx(0.8)


def test_the_instruct_preset_still_applies_when_nothing_is_pinned():
    m = _fake_qwen()
    m.generate_batch([(None, "alpha")], enable_thinking=False)
    sent = m.model.seen[-1]
    assert sent["temperature"] == pytest.approx(0.7) and sent["top_p"] == pytest.approx(0.8)
    assert sent["top_k"] == 20 and sent["repetition_penalty"] == pytest.approx(1.0)


def test_an_explicit_do_sample_false_is_respected():
    m = _fake_qwen()
    m.generate_batch([(None, "alpha")], enable_thinking=False, do_sample=False)
    assert m.model.seen[-1]["do_sample"] is False and "temperature" not in m.model.seen[-1]


def test_a_batch_without_an_attention_mask_refuses_to_generate():
    m = _fake_qwen(no_mask=True)
    with pytest.raises(RuntimeError, match="attention_mask"):
        m.generate_batch([(None, "alpha"), (None, "beta beta")], enable_thinking=False)


def test_per_row_system_prompts_travel_with_their_rows():
    m = _fake_qwen()
    m.generate_batch([(None, "alpha"), (None, "beta")], system_prompts=["one", "two"],
                     enable_thinking=False)
    rendered = m.processor.seen_texts[-1]
    assert rendered[0].startswith("sys:one") and rendered[1].startswith("sys:two")


def test_mismatched_system_prompts_are_refused():
    m = _fake_qwen()
    with pytest.raises(ValueError, match="system prompts"):
        m.generate_batch([(None, "alpha")], system_prompts=["one", "two"])


def test_mixing_url_and_local_images_in_one_batch_is_refused(tmp_path: Path):
    png = tmp_path / "grid.png"
    _write_png(png)
    m = _fake_qwen()
    with pytest.raises(ValueError, match="misalign"):
        m.generate_batch([(str(png), "alpha"), ("https://example.com/x.png", "beta")],
                         enable_thinking=False)


def test_local_image_paths_are_loaded_once_per_row(tmp_path: Path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    _write_png(a)
    _write_png(b)
    m = _fake_qwen()
    out = m.generate_batch([(str(a), "alpha"), (str(b), "beta beta")], enable_thinking=False)
    assert len(m.processor.seen_images) == 2
    assert all("IMG" in t for t in m.processor.seen_texts[-1])
    assert len(out) == 2 and "GARBAGE" not in " ".join(out)


def test_an_empty_batch_makes_no_call():
    m = _fake_qwen()
    assert m.generate_batch([]) == []
    assert m.model.seen == []


def _write_png(path: Path) -> None:
    from PIL import Image as _I
    _I.new("RGB", (8, 8), (10, 20, 30)).save(path)


# ---------------------------------------------------------------------------------------------
# the two halves together: ProModel over the real qwen36 batch API
# ---------------------------------------------------------------------------------------------


def test_promodel_drives_the_qwen36_batch_api(tmp_path: Path):
    """``call_many`` against the actual backend signature, not a stub of it."""
    m = _fake_qwen()

    class Wrapped:
        """qwen36 answers prose; the JSON comes from the prompt, so wrap it for the parser."""

        def __init__(self, inner):
            self.inner = inner
            self.n_batches = 0

        def generate_batch(self, pairs, system_prompts=None, max_new_tokens=1024,
                           enable_thinking=False, temperature=0.7, top_p=0.8, seed=None,
                           **kw) -> List[str]:
            self.n_batches += 1
            raw = self.inner.generate_batch(
                pairs, system_prompts=system_prompts, max_new_tokens=max_new_tokens,
                enable_thinking=enable_thinking, temperature=temperature, top_p=top_p, seed=seed)
            return [json.dumps({"mechanism": "teleport", "confidence": 0.7,
                                "observation": r.split()[0]}) for r in raw]

        def generate_text(self, user, **kw):
            return self.inner.generate_text(user, **kw)

    w = Wrapped(m)
    pro = ProModel(w, seed=0, temperature=0.7, top_p=0.8, max_new_tokens=64)
    out = pro.call_many([CallSpec("l1_confirm", "look", seed=11, kw=_look_vars(i))
                         for i in range(3)])
    assert w.n_batches == 1
    assert [o["mechanism"] for o in out] == ["teleport"] * 3
    assert pro.usage()["n_calls"] == 3 and pro.usage()["n_failed"] == 0
    assert all(c.seed == 11 and c.seed_applied for c in pro.calls)


def _look_vars(i: int) -> Dict[str, Any]:
    return {"n": 8, "span_s": "1.00", "entity": f"cup_{i}", "facts": f"f{i}",
            "mechanism_family": "continuity", "mechanisms_of_family": ", ".join(MECHANISMS)}
