"""
r0.8 — throughput without changing what is measured, and the connections that could break it.

* the calibration bank is GLOBAL: measured once per dataset under each bank video's own
  participants, inherited by every segment, and never re-annotated per segment;
* the judge runs on vLLM with per-row sampling, and several videos share its batches through the
  coalescer — every caller still gets exactly its own answers, in order;
* concurrent videos cannot mix their §12 proposals;
* every one of those choices is in the execution profile, so a fast run cannot be tabulated with
  an r0.7 run;
* the implementation digest no longer depends on the checkout's line endings.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

from evaluation.agentic_pro.execution import CapLedger, ExecutionProfile
from evaluation.agentic_pro.runner import ProConfig, ProRunner, build_view
from evaluation.tests.test_agentic_pro_runner import FPS, FakeModel, make_caches


# ---------------------------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def tree(tmp_path: Path) -> Dict[str, Path]:
    root = tmp_path / "caches"
    return {"orig": make_caches(root / "original" / "seg_x"),
            "orig2": make_caches(root / "original" / "seg_y", shift=0.2),
            "gen": make_caches(root / "gen" / "g1", n=48, shift=0.5),
            "bank1": make_caches(root / "bank" / "b1"),
            "bank2": make_caches(root / "bank" / "b2", shift=0.1),
            "out": tmp_path / "out"}


class CountingModel(FakeModel):
    def __init__(self) -> None:
        super().__init__()
        self.n = 0

    def _answer(self, user: str) -> str:
        self.n += 1
        return super()._answer(user)


def runner_for(tree: Dict[str, Path], model: Any = None, **over: Any) -> ProRunner:
    overrides = {"calibration.bank_scope": "global", "calibration.n_bank": 2, **over}
    profile = ExecutionProfile.load(overrides=overrides)
    cfg = ProConfig(cache_root=tree["out"], model_key="", gen_fps=FPS, orig_fps=FPS)
    r = ProRunner(cfg, profile, model)
    r.require_grid = False
    return r


def banks(tree: Dict[str, Path], r: ProRunner) -> List[Any]:
    return [build_view(r.cfg, "bank:b1", "b1", tree["bank1"], "original", 0, 0.0),
            build_view(r.cfg, "bank:b2", "b2", tree["bank2"], "original", 0, 0.0)]


# ---------------------------------------------------------------------------------------------
# the global bank
# ---------------------------------------------------------------------------------------------


def test_the_global_bank_is_measured_once_and_written_under_the_profile_root(tree):
    model = CountingModel()
    r = runner_for(tree, model)
    views = banks(tree, r)
    key = r.global_bank_key("oops", views)
    thr = r.global_bank(key, views)
    assert r.layout.global_bank_path(key).exists()
    assert thr.n_bank == 2 and sorted(thr.bank_videos) == ["b1", "b2"]
    assert thr.calibration_coverage.get("scope") == "global"
    calls = model.n
    # a second request for the same bank reads the file: no model call at all
    again = r.global_bank(key, views)
    assert model.n == calls
    assert again.values == thr.values


def test_the_key_names_the_bank_so_two_banks_never_share_a_file(tree):
    r = runner_for(tree)
    views = banks(tree, r)
    assert r.global_bank_key("oops", views) != r.global_bank_key("oops", views[:1])
    assert r.global_bank_key("oops", views) != r.global_bank_key("captaincook", views)
    # order-independent: the same videos are the same bank
    assert r.global_bank_key("oops", views) == r.global_bank_key("oops", views[::-1])


def test_each_bank_video_is_annotated_under_its_own_participants(tree):
    """r0.7 matched the SEGMENT's participants into unrelated bank videos.  A global bank has no
    segment, so every bank video must bring its own — or participant-gated rules see nothing."""
    r = runner_for(tree, CountingModel())
    views = banks(tree, r)
    thr = r.global_bank(r.global_bank_key("oops", views), views)
    per = thr.calibration_coverage["per_category"]
    assert any(v.get("observed_exposure", 0) > 0 for v in per.values()), per


def test_a_bank_video_with_no_participants_is_still_annotated(tree, monkeypatch):
    """First GPU run: an EMPTY `ParticipantSet` is falsy, so `psets.get(id) or pset` fell through
    to None and the whole bank build raised.  A bank video nobody interacts in is a valid bank
    video — its floor is measured on its non-participant entities."""
    from evaluation.agentic_pro import runner as R
    real = R.discover_participants

    def empty_for_b2(*a, **kw):
        ps = real(*a, **kw)
        if str(kw.get("segment", "")).endswith("b2"):
            ps = type(ps).from_dict({**ps.to_dict(), "participants": []})
        return ps

    monkeypatch.setattr(R, "discover_participants", empty_for_b2)
    r = runner_for(tree, CountingModel())
    views = banks(tree, r)
    thr = r.global_bank(r.global_bank_key("oops", views), views)
    assert thr.n_bank == 2


def test_a_segment_inherits_the_global_floors_and_keeps_its_own_universe(tree):
    model = CountingModel()
    r = runner_for(tree, model)
    views = banks(tree, r)
    gthr = r.global_bank(r.global_bank_key("oops", views), views)
    calls = model.n
    orig = build_view(r.cfg, "seg_x", "original", tree["orig"], "original", 0, 0.0)
    pset, thr = r.bootstrap("seg_x", orig, [], global_thr=gthr)
    assert model.n == calls, "inheriting the bank must not call the judge"
    assert thr.segment == "seg_x"
    assert thr.values == gthr.values
    assert {c: f.rates for c, f in thr.floors.items()} == {c: f.rates for c, f in gthr.floors.items()}
    assert thr.reliability == gthr.reliability
    # the exposure universe is the ORIGINAL's, not the bank's
    assert thr.entity_weights and set(thr.entity_weights) != set()
    assert r.layout.thresholds_path("seg_x").exists()
    # the global object itself is untouched by the segment
    assert gthr.segment.startswith("global:") and not gthr.entity_weights


def test_two_segments_share_one_bank_without_recomputing_it(tree):
    model = CountingModel()
    r = runner_for(tree, model)
    views = banks(tree, r)
    gthr = r.global_bank(r.global_bank_key("oops", views), views)
    calls = model.n
    for stem, key in (("seg_x", "orig"), ("seg_y", "orig2")):
        v = build_view(r.cfg, stem, "original", tree[key], "original", 0, 0.0)
        r.bootstrap(stem, v, [], global_thr=gthr)
    assert model.n == calls


def test_the_whole_pair_runs_on_an_inherited_bank(tree):
    r = runner_for(tree, FakeModel())
    views = banks(tree, r)
    gthr = r.global_bank(r.global_bank_key("oops", views), views)
    orig = build_view(r.cfg, "seg_x", "original", tree["orig"], "original", 0, 0.0)
    pset, thr = r.bootstrap("seg_x", orig, [], global_thr=gthr)
    orec = r.process_video("seg_x", orig, pset, thr)
    r.write_video("seg_x", orec)
    gen = build_view(r.cfg, "seg_x", "g1", tree["gen"], "generated", 0, 0.0)
    rep = r.run_pair("seg_x", orec, gen, pset, thr)
    assert rep["video_id"] == "g1"
    assert rep["execution_profile_fields"]["calibration.bank_scope"] == "global"


def test_replay_refuses_to_build_a_bank(tree):
    r = runner_for(tree)
    r.cfg.replay = True
    views = banks(tree, r)
    with pytest.raises(FileNotFoundError):
        r.global_bank(r.global_bank_key("oops", views), views)


# ---------------------------------------------------------------------------------------------
# the profile
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("path,value", [("calibration.bank_scope", "global"),
                                        ("calibration.n_bank", 4),
                                        ("model.backend", "vllm"),
                                        ("runner.parallel_videos", 4)])
def test_every_throughput_choice_moves_the_profile_hash(path, value):
    base = ExecutionProfile.load()
    assert ExecutionProfile.load(overrides={path: value}).profile_hash != base.profile_hash


def test_the_defaults_are_the_r07_protocol():
    p = ExecutionProfile.load()
    assert p.get("calibration.bank_scope") == "segment"
    assert p.get("model.backend") == "hf"
    assert int(p.get("runner.parallel_videos")) == 1


# ---------------------------------------------------------------------------------------------
# concurrency
# ---------------------------------------------------------------------------------------------


def test_proposals_are_per_thread_so_one_flush_cannot_take_anothers(tree):
    r = runner_for(tree)
    seen: Dict[str, List[Dict[str, Any]]] = {}
    barrier = threading.Barrier(2)

    def work(name: str) -> None:
        r.proposals.append({"kind": "verb", "name": name})
        barrier.wait()
        seen[name] = list(r.proposals)
        r.flush_proposals("seg_x", generator=name)

    ts = [threading.Thread(target=work, args=(n,)) for n in ("a", "b")]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert seen == {"a": [{"kind": "verb", "name": "a"}], "b": [{"kind": "verb", "name": "b"}]}
    rows = [json.loads(l) for l in r.layout.proposals_path().read_text().splitlines()]
    assert sorted((x["name"], x["generator"]) for x in rows) == [("a", "a"), ("b", "b")]


def test_the_cap_ledger_counts_every_concurrent_take():
    led = CapLedger()

    def work() -> None:
        for _ in range(500):
            led.take("l1.max_candidates", [1, 2, 3], 2)

    ts = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert led.considered["l1.max_candidates"] == 4 * 500 * 3
    assert led.fired["l1.max_candidates"] == 4 * 500


class RowsBackend:
    """A per-row-sampling backend: answers `<prompt>|<seed>` so alignment is checkable."""

    backend = "fake"

    def __init__(self, delay: float = 0.05, fail_on: str = ""):
        self.delay = delay
        self.fail_on = fail_on
        self.calls: List[int] = []

    def generate_rows(self, rows: List[Any]) -> List[str]:
        time.sleep(self.delay)
        if self.fail_on and any(self.fail_on in r.prompt for r in rows):
            raise RuntimeError("engine exploded")
        self.calls.append(len(rows))
        return [f"{r.prompt}|{r.seed}|{r.temperature}" for r in rows]


def test_the_coalescer_merges_concurrent_callers_and_returns_each_its_own_answers():
    from evaluation.agentic_pro.concurrency import CoalescingBackend
    be = RowsBackend(delay=0.1)
    co = CoalescingBackend(be, max_rows=64, linger_s=0.05)
    results: Dict[int, List[str]] = {}

    def caller(i: int) -> None:
        pairs = [(None, f"v{i}-q{j}") for j in range(3)]
        results[i] = co.generate_batch(pairs, seed=100 + i, temperature=0.7)

    ts = [threading.Thread(target=caller, args=(i,)) for i in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    co.close()
    for i in range(4):
        assert results[i] == [f"v{i}-q{j}|{100 + i}|0.7" for j in range(3)]
    assert sum(be.calls) == 12
    assert len(be.calls) < 4, f"no merging happened: {be.calls}"


def test_the_coalescer_respects_max_rows():
    from evaluation.agentic_pro.concurrency import CoalescingBackend
    be = RowsBackend(delay=0.05)
    co = CoalescingBackend(be, max_rows=4, linger_s=0.05)
    out: Dict[int, List[str]] = {}
    ts = [threading.Thread(target=lambda i=i: out.__setitem__(
        i, co.generate_batch([(None, f"{i}-{j}") for j in range(3)], seed=i))) for i in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    co.close()
    assert max(be.calls) <= 4
    assert all(out[i] == [f"{i}-{j}|{i}|None" for j in range(3)] for i in range(4))


def test_an_engine_failure_reaches_every_caller_as_an_exception():
    from evaluation.agentic_pro.concurrency import CoalescingBackend
    co = CoalescingBackend(RowsBackend(delay=0.0, fail_on="boom"), linger_s=0.0)
    with pytest.raises(RuntimeError):
        co.generate_text("boom")
    assert co.generate_text("fine", seed=1) == "fine|1|None"
    co.close()


def test_the_coalescer_refuses_a_backend_that_shares_one_seed_per_batch():
    from evaluation.agentic_pro.concurrency import CoalescingBackend
    with pytest.raises(TypeError):
        CoalescingBackend(FakeModel())


def test_promodel_sees_the_same_sampling_contract_through_the_coalescer():
    """`ProModel` probes signatures to decide what it may send; the wrapper must not hide the
    seed or the sampling knobs, or every call would be recorded as unseeded."""
    from evaluation.agentic_pro.concurrency import CoalescingBackend
    from evaluation.agentic_pro.mllm import ProModel
    co = CoalescingBackend(RowsBackend(delay=0.0), linger_s=0.0)
    pm = ProModel(co, temperature=0.7, top_p=0.8, top_k=20, max_batch=32)
    assert pm.supports_batch and pm.seed_honored("generate_from_image")
    assert pm.effective_sampling()["sampling_honored"] == {
        "generate_batch": True, "generate_from_image": True, "generate_text": True}
    co.close()


# ---------------------------------------------------------------------------------------------
# the vLLM backend, with the engine faked
# ---------------------------------------------------------------------------------------------


class FakeProcessor:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True,
                            enable_thinking=False):
        user = messages[-1]["content"]
        has_img = any(c.get("type") == "image" for c in user)
        return f"[think={enable_thinking}][img={has_img}]" + user[-1]["text"]


class FakeSampling:
    def __init__(self, **kw: Any):
        self.kw = kw


class FakeOut:
    def __init__(self, text: str):
        self.outputs = [type("O", (), {"text": text})()]


class FakeLLM:
    def __init__(self, reject: str = ""):
        self.reject = reject
        self.batches: List[List[Dict[str, Any]]] = []

    def generate(self, reqs, params, use_tqdm=False):
        if self.reject and any(self.reject in r["prompt"] for r in reqs):
            raise ValueError("prompt too long")
        self.batches.append([dict(r, params=p.kw) for r, p in zip(reqs, params)])
        return [FakeOut(f"{r['prompt']}::{p.kw.get('seed')}") for r, p in zip(reqs, params)]


def vllm_model(**kw: Any):
    from models.vlms.qwen36_vllm import Qwen36VLLMModel
    return Qwen36VLLMModel("fake", llm=FakeLLM(**kw), processor=FakeProcessor(),
                           sampling_cls=FakeSampling)


def test_vllm_backend_sends_every_rows_own_sampling_in_one_engine_call(tmp_path):
    from PIL import Image
    from models.vlms.qwen36_vllm import Row
    img = tmp_path / "g.jpg"
    Image.new("RGB", (8, 8)).save(img)
    m = vllm_model()
    out = m.generate_rows([Row("a", image=img, seed=1, temperature=0.7, top_p=0.8, top_k=20),
                           Row("b", seed=2, temperature=0.0, max_new_tokens=64)])
    assert out == ["[think=False][img=True]a::1", "[think=False][img=False]b::2"]
    (batch,) = m.llm.batches
    assert batch[0]["params"] == {"max_tokens": 1024, "temperature": 0.7, "top_p": 0.8,
                                  "top_k": 20, "seed": 1}
    assert batch[1]["params"] == {"max_tokens": 64, "temperature": 0.0, "seed": 2}
    assert "multi_modal_data" in batch[0] and "multi_modal_data" not in batch[1]


def test_vllm_backend_isolates_a_rejected_row_instead_of_failing_the_batch():
    from models.vlms.qwen36_vllm import Row
    m = vllm_model(reject="HUGE")
    out = m.generate_rows([Row("ok1", seed=1), Row("HUGE", seed=2), Row("ok2", seed=3)])
    assert out[0].endswith("ok1::1") and out[1] == "" and out[2].endswith("ok2::3")


def test_vllm_backend_honours_the_qwen36_contract_for_promodel():
    from evaluation.agentic_pro.mllm import ProModel
    m = vllm_model()
    pm = ProModel(m, temperature=0.7, top_p=0.8, top_k=20, enable_thinking=False, max_batch=32)
    assert pm.supports_batch and pm.seed_honored("generate_text")
    payloads = pm.call_many([])
    assert payloads == []


# ---------------------------------------------------------------------------------------------
# accounting and the digest
# ---------------------------------------------------------------------------------------------


def test_every_call_records_its_wall_time_and_usage_sums_it_per_layer():
    from evaluation.agentic_pro.mllm import CallSpec, ProModel

    class Slow(FakeModel):
        def generate_batch(self, pairs, **kw):
            time.sleep(0.02)
            return ['{"answers": []}' for _ in pairs]

    pm = ProModel(Slow(), max_batch=8)
    pm.call_many([CallSpec("l4_rubric", "rubric", kw={}) for _ in range(4)])
    u = pm.usage()
    assert u["wall_s"] > 0 and set(u["wall_s_by_layer"]) == {"l4_rubric"}
    # one batch of four counted once, not four times
    assert u["wall_s"] < 0.02 * 4


def test_the_implementation_digest_ignores_line_endings(tmp_path):
    from evaluation.agentic_pro.runner import pro_implementation_sha256
    for eol in ("lf", "crlf"):
        root = tmp_path / eol / "evaluation" / "agentic_pro"
        root.mkdir(parents=True)
        body = "x = 1\ny = 2\n"
        (root / "m.py").write_bytes(body.replace("\n", "\r\n" if eol == "crlf" else "\n").encode())
    assert pro_implementation_sha256(tmp_path / "lf") == pro_implementation_sha256(tmp_path / "crlf")


# ---------------------------------------------------------------------------------------------
# L2 skeleton flood
# ---------------------------------------------------------------------------------------------


def _prop(kind, objs, frame, rel=""):
    from evaluation.agentic_pro.windows import ToolProposal
    return ToolProposal(kind, list(objs), frame, {"relation": rel} if rel else {})


def test_repeated_changes_collapse_to_one_entry_with_their_count():
    from evaluation.agentic_pro.windows import condense_proposals
    flicker = [_prop("relation_gained", ["a", "b"], f, "above") for f in (3, 5, 7)]
    flicker += [_prop("relation_lost", ["a", "b"], f, "above") for f in (4, 6)]
    shown, n_distinct, n_omitted = condense_proposals(flicker, set(), 32)
    assert n_distinct == 2 and n_omitted == 0
    gained = next(p for p in shown if p.kind == "relation_gained")
    assert gained.frame == 3 and gained.detail["n"] == 3


def test_participants_rank_first_and_the_cap_books_the_rest_as_omitted():
    from evaluation.agentic_pro.windows import condense_proposals
    props = [_prop("relation_gained", [f"x{i}", f"y{i}"], i, "near") for i in range(40)]
    props.append(_prop("relation_gained", ["cup", "z"], 39, "on"))      # a participant, last
    props.append(_prop("contact_onset", ["q", "r"], 20))                # a contact, mid-list
    shown, n_distinct, n_omitted = condense_proposals(props, {"cup"}, 5)
    assert n_distinct == 42 and n_omitted == 37 and len(shown) == 5
    assert shown[0].objects == ["cup", "z"]
    assert shown[1].kind == "contact_onset"


def test_the_flood_is_capped_inside_detect_interactions_and_ledgered(tree):
    """End to end through `detect_interactions`: a window that would carry thousands of skeletons
    carries at most the cap, and the ledger says how many were left out."""
    from evaluation.agentic_pro import windows as L2
    r = runner_for(tree, FakeModel(), **{"caps.l2.max_skeletons": 2})
    orig = build_view(r.cfg, "seg_x", "original", tree["orig"], "original", 0, 0.0)
    pset = r._discover(orig, "seg_x")
    from evaluation.agentic_pro.participants import build_inventory, match_participants
    m = match_participants(pset, orig.cache("object_tracker"), orig.annotatable)
    inv = build_inventory(orig.cache("object_tracker"), orig.annotatable, m)
    ctx = r._rule_ctx(orig, None, m)
    specs = r._window_specs(orig)
    raw = max(len(L2.tool_proposals(orig, ctx, s.lo, s.hi)) for s in specs)
    recs = L2.detect_interactions(None, orig, ctx, specs, inv, max_skeletons=2, ledger=r.ledger)
    assert max(len(w.tool_proposals) for w in recs) <= 2 < raw or raw <= 2
    if raw > 2:
        assert r.ledger.fired.get("l2.max_skeletons", 0) > 0


def test_the_skeleton_cap_is_in_the_profile_and_off_by_default():
    base = ExecutionProfile.load()
    assert int(base.get("caps.l2.max_skeletons")) == -1
    assert ExecutionProfile.load(overrides={"caps.l2.max_skeletons": 32}).profile_hash != base.profile_hash


# ---------------------------------------------------------------------------------------------
# the campaign driver's pure parts
# ---------------------------------------------------------------------------------------------


def test_a_worker_scores_another_dataset_while_a_bank_is_being_built(tmp_path):
    from evaluation.run_agentic_pro_segments import Worker
    w = Worker.__new__(Worker)
    w.run_dir = tmp_path
    for sub in ("claims", "done"):
        (tmp_path / sub).mkdir()
    w._failed = set()
    w.tasks = [{"tid": "cc1", "ds": "captaincook"}, {"tid": "oops1", "ds": "oops"}]
    ready = {"oops": object(), "captaincook": None}          # cc bank: another worker's lock
    w.global_bank = lambda ds, wait=True: ready[ds]
    task = w._next_task()
    assert task["tid"] == "oops1" and (tmp_path / "claims" / "oops1").exists()
    w._failed.add("cc1")
    assert w._next_task() is None


def test_a_blocked_bank_is_probed_once_per_pass_not_once_per_task(tmp_path):
    """Open t1: a probe rebuilds the bank views (~7 s); probing per task kept 14 GPUs cycling
    through 66 CaptainCook tasks for ~8 min before they reached an Oops task."""
    from evaluation.run_agentic_pro_segments import Worker
    w = Worker.__new__(Worker)
    w.run_dir = tmp_path
    for sub in ("claims", "done"):
        (tmp_path / sub).mkdir()
    w._failed = set()
    w.tasks = [{"tid": f"cc{i}", "ds": "captaincook"} for i in range(50)] + \
              [{"tid": "oops1", "ds": "oops"}]
    probes = []

    def bank(ds, wait=True):
        probes.append(ds)
        return None if ds == "captaincook" else object()

    w.global_bank = bank
    assert w._next_task()["tid"] == "oops1"
    assert probes == ["captaincook", "oops"]


def test_a_task_that_failed_for_enough_workers_is_retired(tmp_path):
    """A deterministic failure is not re-run by every worker of every job."""
    from types import SimpleNamespace
    from evaluation.run_agentic_pro_segments import Worker
    w = Worker.__new__(Worker)
    w.run_dir = tmp_path
    for sub in ("claims", "done"):
        (tmp_path / sub).mkdir()
    w._failed = set()
    w.args = SimpleNamespace(max_attempts=2)
    w.tasks = [{"tid": "bad", "ds": "oops"}, {"tid": "good", "ds": "oops"}]
    w.global_bank = lambda ds, wait=True: object()
    (tmp_path / "failed" / "bad").mkdir(parents=True)
    (tmp_path / "failed" / "bad" / "w0.1").write_text("x")
    assert w._next_task()["tid"] == "bad", "one failure still allows a retry"
    (tmp_path / "claims" / "bad").rmdir()
    (tmp_path / "failed" / "bad" / "w1.2").write_text("x")
    assert w._next_task()["tid"] == "good"
    w.args.max_attempts = 0
    (tmp_path / "claims" / "good").rmdir()
    assert w._next_task()["tid"] == "bad", "0 = retry forever"


def test_a_failed_task_is_not_retried_by_the_same_worker(tmp_path):
    from evaluation.run_agentic_pro_segments import Worker
    w = Worker.__new__(Worker)
    w.run_dir = tmp_path
    for sub in ("claims", "done"):
        (tmp_path / sub).mkdir()
    w._failed = {"t1"}
    w.tasks = [{"tid": "t1", "ds": "oops"}]
    w.global_bank = lambda ds, wait=True: object()
    assert w._next_task() is None


def test_read_tasks_parses_the_segment_queue(tmp_path):
    from evaluation.run_agentic_pro_segments import read_tasks
    p = tmp_path / "tasks.tsv"
    p.write_text("t1\toops\t29.97\tood_oops_1_seg0,ood_oops_2_seg0\ta_1,a_2\t-\tc_1\td_1\n"
                 "t2\tcaptaincook\tNone\tood_captaincook_3_seg0\t-\t-\t-\t-\n")
    t = read_tasks(p)
    assert t[0]["bases"] == ["ood_oops_1_seg0", "ood_oops_2_seg0"]
    assert t[0]["cells"] == {"detection/pixverse": ["a_1", "a_2"], "detection/wan2.7": [],
                             "zero_shot/pixverse": ["c_1"], "zero_shot/wan2.7": ["d_1"]}
    assert t[1]["orig_fps"] == 30.0 and all(v == [] for v in t[1]["cells"].values())


def test_read_tasks_accepts_a_json_cell_column(tmp_path):
    from evaluation.run_agentic_pro_segments import read_tasks
    p = tmp_path / "tasks.tsv"
    p.write_text('t1\toops\t23.98\tood_oops_1_seg0\t{"cosmos3/plugin/all": ["g1"], "wan2.2/x": []}\n')
    (t,) = read_tasks(p)
    assert t["cells"] == {"cosmos3/plugin/all": ["g1"], "wan2.2/x": []}


def _cell(align):
    from evaluation.run_agentic_pro_segments import CellSpec
    return CellSpec("c", "cosmos3", {"oops": "/c"}, {"oops": "/v"}, 24.0, align)


def test_full_video_cells_compare_whole_clips():
    from evaluation.run_agentic_pro_segments import alignment_for
    assert alignment_for(_cell("full_video"), None) == (0, 0, None)


def test_future_only_sidecars_move_both_pnrs(tmp_path):
    """Open-model videos are [copied context] + [future]: the original is read from its PNR and
    the generation from `gen_start`, never both from frame 0."""
    from evaluation.run_agentic_pro_segments import alignment_for
    v = tmp_path / "ood_oops_100_seg0_1p290_3p770.mp4"
    v.write_bytes(b"x")
    (tmp_path / "ood_oops_100_seg0_1p290_3p770.align.json").write_text(json.dumps(
        {"comparison_mode": "future_only", "gen_start": 34, "gen_fps": 24.0,
         "pnr_frame_relative": 41}))
    assert alignment_for(_cell("sidecar"), v) == (41, 34, None)


def test_a_sidecar_cell_without_its_sidecar_is_listed_not_guessed(tmp_path):
    from evaluation.run_agentic_pro_segments import alignment_for
    v = tmp_path / "x.mp4"
    v.write_bytes(b"x")
    o, g, why = alignment_for(_cell("sidecar"), v)
    assert why and "sidecar" in why
    assert alignment_for(_cell("sidecar"), None)[2]


def test_run_segment_scores_full_video_cells_and_lists_unalignable_ones(tree, tmp_path):
    """The segment loop end to end on real fixture caches: a full-video cell is scored against
    the shared original, a sidecar cell whose video has no sidecar is LISTED as skipped."""
    import argparse
    from evaluation.run_agentic_pro_segments import CellSpec, Worker
    orig_root = tmp_path / "orig"
    (orig_root / "oops").mkdir(parents=True)
    import shutil
    shutil.copytree(tree["orig"], orig_root / "oops" / "ood_oops_7_seg0_0p000_2p000_aaaaaaaa_original")
    gen_root = tmp_path / "gen" / "oops"
    gen_root.mkdir(parents=True)
    gid = "ood_oops_7_seg0_0p000_2p000__ext4s_bbbbbbbb"
    shutil.copytree(tree["gen"], gen_root / gid)
    vids = tmp_path / "vids"
    vids.mkdir()
    (vids / "ood_oops_7_seg0_0p000_2p000__ext4s.mp4").write_bytes(b"not a video")

    w = Worker.__new__(Worker)
    w.args = argparse.Namespace(original_root=orig_root, video_root=tmp_path / "none",
                                parallel_videos=2, worker_id="t")
    w.runner = runner_for(tree, FakeModel())
    w.settings = w.runner.settings
    w.coalescer = None
    w._overlay_lock = threading.Lock()
    w.cells = {"full": CellSpec("full", "m1", {"oops": str(gen_root)}, {"oops": str(tmp_path / "none")},
                                FPS, "full_video"),
               "side": CellSpec("side", "m2", {"oops": str(gen_root)}, {"oops": str(vids)},
                                FPS, "sidecar")}
    views = banks(tree, w.runner)
    w._global = {"oops": w.runner.global_bank(w.runner.global_bank_key("oops", views), views)}
    w._pairs = {}
    seg = w.run_segment({"tid": "t1", "ds": "oops", "orig_fps": FPS,
                         "cells": {"full": [gid], "side": [gid]}}, "ood_oops_7_seg0")
    by_cell = {v["cell"]: v for v in seg["videos"]}
    assert "semantic_fidelity" in by_cell["full"] and not by_cell["full"].get("error"), by_cell["full"]
    assert "sidecar" in by_cell["side"]["skipped"]
    assert w.runner.layout.report_path("ood_oops_7_seg0_0p000_2p000__ext4s", gid).exists()


def test_closed_cells_keep_the_legacy_order_and_rates():
    from evaluation.run_agentic_pro_segments import closed_cells
    cs = closed_cells(Path("/g"), Path("/v"))
    assert [c.id for c in cs] == ["detection/pixverse", "detection/wan2.7",
                                  "zero_shot/pixverse", "zero_shot/wan2.7"]
    assert [c.fps for c in cs] == [24.0, 30.0, 24.0, 30.0]
    assert cs[0].videos["oops"].replace("\\", "/").endswith("detection/pixverse/OOPS")
    assert all(c.align == "full_video" for c in cs)


def test_the_bank_never_contains_a_segment_under_evaluation(tmp_path):
    from evaluation.run_agentic_pro_segments import BANK_REQUIRED, pick_bank
    orig, vids = tmp_path / "orig" / "oops", tmp_path / "vids" / "oops"
    vids.mkdir(parents=True)
    for n in (1, 2, 3, 4):
        d = orig / f"ood_oops_{n}_seg0_0p000_2p000_abcdef{n:02d}_original"
        d.mkdir(parents=True)
        for t in BANK_REQUIRED:
            (d / f"{t}.json").write_text("{}")
        (vids / f"ood_oops_{n}_seg0_0p000_2p000.mp4").write_bytes(b"x")
    # no mp4 -> not bankable (no grids could be rendered for it)
    (vids / "ood_oops_4_seg0_0p000_2p000.mp4").unlink()
    got = pick_bank(tmp_path / "orig", "oops", tmp_path / "vids", {"ood_oops_1_seg0"}, 4)
    names = [g.name.split("_seg0")[0] for g in got]
    assert names == ["ood_oops_2", "ood_oops_3"]
