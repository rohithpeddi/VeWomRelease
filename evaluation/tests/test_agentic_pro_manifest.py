"""
The prompt manifest (M4): schemas, the total-and-idempotent join, and the checksum gate.

Every test here asserts a property that decides whether a batched campaign can be trusted at all.
The expensive failure mode is not a crash — it is a 580-segment run whose missing answers were
silently read as "the model looked and saw nothing clean", or whose answers were applied twice.
So the tests are about the three ways that can happen: a response that never arrives, a response
that arrives twice, and a response that belongs to a different set of questions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from evaluation.agentic_pro.layout import ProLayout
from evaluation.agentic_pro.manifest import (
    ANSWER_FAILED, ANSWER_MALFORMED, ANSWER_MISSING, ANSWER_OK, PHASE_L1_CONFIRM, PHASE_L1_SCAN,
    PHASE_L4_RUBRIC, PHASE_L5_EXPLANATION, PHASE_PROMPTS, PHASES, CallResponse, Manifest,
    ManifestBuilder, ManifestError, ManifestMismatch, PromptCall, RecordingModel, ReplayModel,
    ResponseFile, ResponseLedger, apply, digest_of, emit_manifest, emit_responses, join,
    load_all_responses, load_manifest, load_responses, next_phase, phase_of, rel_image,
    run_pass_b,
)
from evaluation.agentic_pro.records import UNOBSERVABLE, UNRESOLVED

LOOK_KW: Dict[str, Any] = {"n": 8, "span_s": "1.00", "entity": "bottle_1", "facts": "f0",
                           "mechanism_family": "support", "mechanisms_of_family": "hover, none"}


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


def builder(root: Optional[Path] = None) -> ManifestBuilder:
    return ManifestBuilder(root=root, decode={"temperature": 0.0, "max_new_tokens": 1024},
                           evaluator_version="ev1", execution_profile="pf1", model_key="qwen36")


def walk(model: Any, *, stem: str = "seg_x", candidates: tuple = ("A-1", "A-2"),
         seeds: tuple = (0, 0)) -> None:
    """One phase of the runner's control flow, reduced to what the manifest needs.

    ``seeds=(0, 0)`` is not a contrivance: ``annotation.confirm`` takes its third look with
    ``seeds[2:] or seeds``, so a two-seed profile re-asks the same prompt about the same grid with
    the same seed.  Two such looks are two records and must be two rows.
    """
    with model.route(stem=stem, video_id="original", layer="L1"):
        for cid in candidates:
            with model.route(record_id=cid, field="look"):
                for seed in seeds:
                    model.call("l1_confirm", "look", image=None, seed=seed, **LOOK_KW)


def one_call(**over: Any) -> PromptCall:
    kw: Dict[str, Any] = {"prompt_file": "l1_confirm", "prompt_key": "look", "user": "u",
                          "image": "", "seed": 0, "route": {"stem": "s", "slot": 0},
                          "system_sha256": "abc"}
    kw.update(over)
    return PromptCall(**kw)


def manifest_of(n: int, *, phase: str = PHASE_L1_CONFIRM, user: str = "u") -> Manifest:
    calls = [one_call(user=f"{user}{i}", route={"stem": "s", "slot": i}) for i in range(n)]
    return Manifest.build(phase, calls, systems={"l1_confirm": "sys"},
                          evaluator_version="ev1", execution_profile="pf1", model_key="qwen36")


def answered(manifest: Manifest, payloads: Dict[str, Any]) -> ResponseFile:
    """A response file that answers the ``call_id``\\ s named in ``payloads`` and nothing else."""
    rows = [CallResponse(cid, raw=json.dumps(p) if not isinstance(p, str) else p)
            for cid, p in payloads.items()]
    return ResponseFile.build(manifest, rows, model_revision="rev0", runtime="fake")


# ---------------------------------------------------------------------------------------------
# schema round trip
# ---------------------------------------------------------------------------------------------


def test_a_manifest_round_trips_through_disk_unchanged(tmp_path: Path):
    """Every field Pass B needs survives the file, and the digest still matches on the far side.

    If it did not, the checksum gate would fire on a perfectly good response file and a campaign
    would be unable to consume its own GPU output.
    """
    b = builder()
    walk(RecordingModel(b))
    m = b.manifest(PHASE_L1_CONFIRM)
    path = emit_manifest(tmp_path / "m.jsonl", m)

    back = load_manifest(path)
    assert back.manifest_id == m.manifest_id
    assert back.sha256 == m.sha256 == digest_of(back.calls)
    assert back.call_ids == m.call_ids
    assert [c.to_dict() for c in back.calls] == [c.to_dict() for c in m.calls]
    assert back.header.systems["l1_confirm"] == m.header.systems["l1_confirm"]
    assert back.header.decode == {"temperature": 0.0, "max_new_tokens": 1024}
    # the header is the first line and the rows are the rest: a Pass B that only speaks JSONL can
    # read this file without importing anything from this repo.
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + len(m)
    assert json.loads(lines[0])["kind"] == "agentic_pro_manifest"
    assert json.loads(lines[1])["call_id"] == m.calls[0].call_id


def test_a_response_file_round_trips_and_carries_the_manifest_it_answers(tmp_path: Path):
    m = manifest_of(3)
    rf = answered(m, {cid: {"mechanism": "none"} for cid in m.call_ids})
    p = emit_responses(tmp_path / "r.jsonl", rf)
    back = load_responses(p, m)
    assert len(back) == 3
    assert back.header.manifest_sha256 == m.sha256
    assert back.header.model_revision == "rev0"


def test_a_manifest_written_by_a_future_schema_is_refused_rather_than_guessed(tmp_path: Path):
    m = manifest_of(1)
    p = emit_manifest(tmp_path / "m.jsonl", m)
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
    rows[0]["schema_version"] = "agentic_pro_manifest_v9"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    with pytest.raises(ManifestError, match="schema"):
        load_manifest(p)


def test_an_empty_file_is_not_a_manifest(tmp_path: Path):
    (tmp_path / "empty.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ManifestError):
        load_manifest(tmp_path / "empty.jsonl")


# ---------------------------------------------------------------------------------------------
# call_id stability
# ---------------------------------------------------------------------------------------------


def test_call_ids_are_stable_across_runs_given_the_same_inputs():
    """Two Pass A runs over the same inputs must produce the same ids, or Pass B output cannot be
    reused after a crash and a 580-segment campaign has to restart from zero GPU."""
    a, bb = builder(), builder()
    walk(RecordingModel(a))
    walk(RecordingModel(bb))
    m1, m2 = a.manifest(PHASE_L1_CONFIRM), bb.manifest(PHASE_L1_CONFIRM)
    assert m1.call_ids == m2.call_ids
    assert m1.sha256 == m2.sha256
    assert m1.manifest_id == m2.manifest_id          # `created` is outside the identity


def test_changing_the_prompt_text_changes_the_call_id():
    """A prompt-template edit must invalidate the answers, because they answer a different
    question.  Content-addressing is what makes that automatic instead of a convention."""
    assert one_call(user="u").call_id != one_call(user="u ").call_id


def test_the_route_is_part_of_the_identity_so_two_looks_with_one_seed_do_not_collide():
    """``confirm``'s third look reuses ``seeds[0]`` when only two seeds are configured.  Without
    ``route.slot`` the two looks would share an id, and one answer would be routed to both."""
    b = builder()
    walk(RecordingModel(b), seeds=(0, 0))
    calls = b.phase_calls(PHASE_L1_CONFIRM)
    assert len(calls) == 4
    assert len({c.call_id for c in calls}) == 4
    per_candidate = [c for c in calls if c.route["record_id"] == "A-1"]
    assert [c.user for c in per_candidate] == [per_candidate[0].user] * 2   # byte-identical prompts
    assert [c.route["slot"] for c in per_candidate] == [0, 1]               # different records


def test_an_image_enters_the_id_relative_to_root_so_staging_elsewhere_reuses_answers(tmp_path: Path):
    """The same grid under a different absolute prefix (CPU box vs GPU node) is the same evidence
    and must hash the same, otherwise Pass B output is not portable."""
    cpu, gpu = tmp_path / "cpuroot", tmp_path / "gpuroot"
    for r in (cpu, gpu):
        (r / "seg_x" / "grids").mkdir(parents=True)
        (r / "seg_x" / "grids" / "A-1.jpg").write_bytes(b"x")
    ids = []
    for r in (cpu, gpu):
        b = builder(root=r)
        b.add("l1_confirm", "look", image=r / "seg_x" / "grids" / "A-1.jpg", seed=0,
              route={"stem": "seg_x", "record_id": "A-1"}, **LOOK_KW)
        ids.append(b.calls[0].call_id)
        assert b.calls[0].image == "seg_x/grids/A-1.jpg"
    assert ids[0] == ids[1]


def test_an_image_outside_the_root_keeps_its_own_path():
    assert rel_image(None, "C:/a/b.jpg") == "C:/a/b.jpg"
    assert rel_image(Path("/nowhere"), "relative/b.jpg") == "relative/b.jpg"


def test_a_manifest_with_two_identical_call_ids_is_refused():
    """One id cannot be routed back to two records.  Emitting such a manifest and discovering it
    after the GPU pass would waste the whole pass, so the builder refuses at emit time."""
    dupe = [one_call(route={"stem": "s", "slot": 0}), one_call(route={"stem": "s", "slot": 0})]
    with pytest.raises(ManifestError, match="duplicate"):
        Manifest.build(PHASE_L1_CONFIRM, dupe)


def test_a_row_whose_id_is_not_its_content_address_is_refused_even_with_a_valid_digest(tmp_path: Path):
    """The digest alone is not enough.  Someone who edits a prompt and re-digests the file would
    otherwise get a manifest whose ``call_id``\\ s answer a question the rows no longer ask, and
    the stale-prompt guarantee would be gone.  So the row's own content address is checked too.
    """
    m = manifest_of(2)
    p = emit_manifest(tmp_path / "m.jsonl", m)
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
    rows[1]["user"] = "a different question"        # same call_id, different prompt
    rows[0]["sha256"] = digest_of([PromptCall.from_dict(r) for r in rows[1:]])   # re-digested
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    with pytest.raises(ManifestError, match="content"):
        load_manifest(p)


def test_a_tampered_digest_is_refused_on_load(tmp_path: Path):
    m = manifest_of(2)
    p = emit_manifest(tmp_path / "m.jsonl", m)
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]
    rows[0]["sha256"] = "0" * 64
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    with pytest.raises(ManifestError, match="digest"):
        load_manifest(p)


# ---------------------------------------------------------------------------------------------
# totality
# ---------------------------------------------------------------------------------------------


def test_the_join_is_total_over_the_manifest_not_the_responses():
    m = manifest_of(5)
    rf = answered(m, {m.call_ids[0]: {"mechanism": "none"}})
    r = join(m, rf)
    assert len(r) == len(m) == 5
    assert set(r.answers) == set(m.call_ids)
    assert r.counts()[ANSWER_MISSING] == 4
    assert not r.complete


def test_a_missing_response_becomes_a_recorded_error_and_never_a_clean_answer():
    """The decisive property.  A call with no response must land in the same state a malformed
    answer produces today: an EMPTY payload and ``ok=False``.  Downstream, an empty payload is a
    reading outside the closed list, which ``_settle`` calls ``unresolved`` — unknown mass in the
    optimistic bound only.  A guess, or a silent ``{}`` treated as "looked and saw nothing", would
    certify unexamined footage as clean.
    """
    m = manifest_of(2)
    r = join(m, answered(m, {}))
    for a in r:
        assert a.status == ANSWER_MISSING
        assert a.payload == {}
        assert not a.ok
        assert "missing" in a.error
        assert a.evidence_hint == UNOBSERVABLE      # never looked, so not even `unresolved`
        assert r.payload(a.call_id) == {}
        assert a.to_call_record().ok is False


def test_a_failed_response_and_a_malformed_one_are_distinguished_but_both_carry_no_payload():
    """``failed`` (Pass B never got an answer) and ``malformed`` (it did, and it was prose) mean
    different things to the bounds — never looked vs looked and did not settle — so they are not
    collapsed.  Neither carries a payload."""
    m = manifest_of(3)
    ok_id, bad_id, fail_id = m.call_ids
    rf = answered(m, {ok_id: {"mechanism": "hover"},
                      bad_id: "I am not going to answer in JSON."})
    rf.add_all([CallResponse(fail_id, ok=False, error="CUDA out of memory")])
    r = join(m, rf)
    assert r.answers[ok_id].status == ANSWER_OK and r.payload(ok_id) == {"mechanism": "hover"}
    assert r.answers[bad_id].status == ANSWER_MALFORMED
    assert r.answers[bad_id].payload == {} and r.answers[bad_id].evidence_hint == UNRESOLVED
    assert r.answers[fail_id].status == ANSWER_FAILED
    assert r.answers[fail_id].payload == {} and r.answers[fail_id].evidence_hint == UNOBSERVABLE
    assert "out of memory" in r.answers[fail_id].error


def test_a_response_that_is_not_in_the_manifest_is_reported_and_never_applied():
    """A stray ``call_id`` belongs to some other run.  It is counted so a reader can see it, and it
    never reaches a record."""
    m = manifest_of(2)
    rf = answered(m, {m.call_ids[0]: {"mechanism": "none"}})
    rf.add_all([CallResponse("deadbeef" * 4, raw='{"mechanism": "hover"}')])
    r = join(m, rf)
    assert r.unexpected == ["deadbeef" * 4]
    assert len(r) == 2
    seen: List[str] = []
    apply(r, lambda a: seen.append(a.call_id))
    assert "deadbeef" * 4 not in seen and len(seen) == 2


def test_apply_reaches_the_sink_for_failures_too():
    """Totality at the sink.  A record left in its default state by omission is indistinguishable
    from a clean one, so the failure must be delivered, not skipped."""
    m = manifest_of(3)
    r = join(m, answered(m, {m.call_ids[0]: {"mechanism": "none"}}))
    got: Dict[str, str] = {}
    rep = apply(r, lambda a: got.__setitem__(a.call_id, a.status))
    assert rep.n_applied == 3
    assert sorted(got.values()) == [ANSWER_MISSING, ANSWER_MISSING, ANSWER_OK]
    assert rep.by_status == {ANSWER_OK: 1, ANSWER_MISSING: 2}


# ---------------------------------------------------------------------------------------------
# idempotency
# ---------------------------------------------------------------------------------------------


def test_the_join_is_pure_so_joining_twice_gives_the_same_answers():
    m = manifest_of(4)
    rf = answered(m, {cid: {"i": i} for i, cid in enumerate(m.call_ids)})
    a, b = join(m, rf), join(m, rf)
    assert [x.to_dict() for x in a] == [x.to_dict() for x in b]
    assert a.counts() == b.counts()


def test_applying_the_same_responses_twice_does_not_double_count():
    """The ledger is the whole guarantee: the second application delivers nothing and says so."""
    m = manifest_of(3)
    r = join(m, answered(m, {cid: {"mechanism": "none"} for cid in m.call_ids}))
    seen: List[str] = []
    led = ResponseLedger()
    led.bind(m)
    first = apply(r, lambda a: seen.append(a.call_id), ledger=led)
    second = apply(r, lambda a: seen.append(a.call_id), ledger=led)
    assert first.n_applied == 3 and first.n_skipped == 0
    assert second.n_applied == 0 and second.n_skipped == 3
    assert len(seen) == 3 == len(set(seen))


def test_the_ledger_survives_a_crash_and_still_suppresses_a_reapply(tmp_path: Path):
    m = manifest_of(3)
    r = join(m, answered(m, {cid: {"ok": True} for cid in m.call_ids}))
    led = ResponseLedger()
    led.bind(m)
    apply(r, lambda a: None, ledger=led)
    p = led.save(tmp_path / "applied.json")

    resumed = ResponseLedger.load(p)
    assert resumed.manifest_sha256 == m.sha256
    seen: List[str] = []
    rep = apply(r, lambda a: seen.append(a.call_id), ledger=resumed)
    assert rep.n_applied == 0 and rep.n_skipped == 3 and seen == []


def test_a_resumed_ledger_still_delivers_the_calls_that_had_not_landed():
    """Idempotency must not become amnesia: a partially consumed response file has to finish."""
    m = manifest_of(4)
    r = join(m, answered(m, {cid: {"i": 1} for cid in m.call_ids}))
    led = ResponseLedger()
    led.bind(m)
    led.mark(m.call_ids[0])
    led.mark(m.call_ids[1])
    seen: List[str] = []
    rep = apply(r, lambda a: seen.append(a.call_id), ledger=led)
    assert rep.n_applied == 2 and rep.n_skipped == 2
    assert set(seen) == set(m.call_ids[2:])


def test_a_sink_that_raises_leaves_the_call_unapplied_so_a_rerun_retries_it():
    """One bad record must not abandon the other ten thousand answers of a pooled manifest, and it
    must not be marked done either — otherwise the retry is a silent no-op."""
    m = manifest_of(3)
    r = join(m, answered(m, {cid: {"i": 1} for cid in m.call_ids}))
    bad = m.call_ids[1]
    led = ResponseLedger()
    led.bind(m)
    rep = apply(r, lambda a: (_ for _ in ()).throw(RuntimeError("nope")) if a.call_id == bad else None,
                ledger=led)
    assert rep.n_applied == 2 and rep.n_sink_errors == 1
    assert not led.is_applied(bad)
    seen: List[str] = []
    rep2 = apply(r, lambda a: seen.append(a.call_id), ledger=led)
    assert seen == [bad] and rep2.n_applied == 1


def test_two_response_files_for_one_call_keep_the_first_and_record_the_conflict():
    """A retried batch that answers differently must not quietly replace an answer records were
    already settled from; the disagreement is data."""
    m = manifest_of(1)
    cid = m.call_ids[0]
    rf = answered(m, {cid: {"mechanism": "none"}})
    rf.add_all([CallResponse(cid, raw='{"mechanism": "hover"}')])
    assert rf.duplicates == 1 and rf.conflicts == [cid]
    assert join(m, rf).payload(cid) == {"mechanism": "none"}


# ---------------------------------------------------------------------------------------------
# the checksum gate
# ---------------------------------------------------------------------------------------------


def test_a_response_file_from_a_different_manifest_is_rejected_by_checksum(tmp_path: Path):
    """The guarantee that a stale prompt template, the wrong phase or the wrong shard cannot be
    joined onto records at all."""
    m1, m2 = manifest_of(2, user="q"), manifest_of(2, user="different question ")
    assert m1.sha256 != m2.sha256
    rf = answered(m1, {cid: {"mechanism": "none"} for cid in m1.call_ids})
    p = emit_responses(tmp_path / "r.jsonl", rf)

    assert len(load_responses(p, m1)) == 2
    with pytest.raises(ManifestMismatch, match="different questions"):
        load_responses(p, m2)
    with pytest.raises(ManifestMismatch):
        join(m2, rf)


def test_a_ledger_bound_to_another_manifest_is_rejected():
    m1, m2 = manifest_of(1, user="a"), manifest_of(1, user="b")
    led = ResponseLedger()
    led.bind(m1)
    with pytest.raises(ManifestMismatch, match="ledger belongs"):
        led.bind(m2)


def test_a_phase_manifest_cannot_consume_another_phases_responses():
    """The four round trips are separate manifests; crossing them would answer an L5 explanation
    prompt with an L1 look."""
    scan = Manifest.build(PHASE_L1_SCAN, [one_call(prompt_file="l1_scan", prompt_key="scan")])
    look = Manifest.build(PHASE_L1_CONFIRM, [one_call()])
    rf = answered(scan, {scan.call_ids[0]: {"proposals": []}})
    with pytest.raises(ManifestMismatch):
        join(look, rf)


def test_shards_partition_the_manifest_and_each_rejects_the_others_responses(tmp_path: Path):
    """Sharding is how Pass B scales across nodes.  Each shard must be a manifest in its own right
    — own digest, own id — so a worker's output can only be joined where it belongs."""
    m = manifest_of(7)
    parts = m.shards(3)
    assert [len(p) for p in parts] == [3, 3, 1]
    assert [c.call_id for p in parts for c in p.calls] == m.call_ids
    assert len({p.sha256 for p in parts}) == 3
    rf0 = answered(parts[0], {cid: {"i": 1} for cid in parts[0].call_ids})
    assert join(parts[0], rf0).complete
    with pytest.raises(ManifestMismatch):
        join(parts[1], rf0)


def test_merging_shard_responses_requires_one_manifest(tmp_path: Path):
    m = manifest_of(4)
    half = len(m.call_ids) // 2
    a = answered(m, {cid: {"i": 1} for cid in m.call_ids[:half]})
    b = answered(m, {cid: {"i": 2} for cid in m.call_ids[half:]})
    pa, pb = emit_responses(tmp_path / "r0.jsonl", a), emit_responses(tmp_path / "r1.jsonl", b)
    merged = load_all_responses([pa, pb], m)
    assert len(merged) == 4
    assert join(m, merged).complete

    other = manifest_of(4, user="z")
    pc = emit_responses(tmp_path / "r2.jsonl",
                        answered(other, {cid: {"i": 3} for cid in other.call_ids}))
    with pytest.raises(ManifestMismatch):
        load_all_responses([pa, pc], None)


# ---------------------------------------------------------------------------------------------
# phases and layout
# ---------------------------------------------------------------------------------------------


def test_every_prompt_file_belongs_to_exactly_one_phase_and_unknown_ones_are_refused():
    from evaluation.agentic_pro.mllm import PROMPT_FILES
    for f in PROMPT_FILES:
        assert phase_of(f) in PHASES
    seen: Dict[str, str] = {}
    for phase, files in PHASE_PROMPTS.items():
        for f in files:
            assert f not in seen, f"{f} is in two phases"
            seen[f] = phase
    assert sorted(seen) == sorted(PROMPT_FILES)
    with pytest.raises(ManifestError):
        phase_of("l9_invented")


def test_the_phase_chain_is_the_dependency_order():
    assert next_phase(PHASE_L1_SCAN) == PHASE_L1_CONFIRM
    assert next_phase(PHASE_L4_RUBRIC) == PHASE_L5_EXPLANATION
    assert next_phase(PHASE_L5_EXPLANATION) is None


def test_emit_writes_one_manifest_per_non_empty_phase(tmp_path: Path):
    """An empty manifest and a phase that was never reached are different states, and a Pass B
    that finds a zero-call file cannot tell them apart."""
    lay = ProLayout(tmp_path, "ev1", "pf1")
    b = builder()
    walk(RecordingModel(b))
    b.add("l5_explanation", "explanation", route={"stem": "seg_x", "record_id": "D-1"},
          a_facts="", b_facts="", question="")
    written = b.emit(lambda ph: lay.manifest_path(ph))
    assert sorted(written) == sorted([PHASE_L1_CONFIRM, PHASE_L5_EXPLANATION])
    assert PHASE_L1_SCAN not in written and PHASE_L4_RUBRIC not in written
    assert load_manifest(written[PHASE_L1_CONFIRM]).phase == PHASE_L1_CONFIRM
    assert lay.manifest_path(PHASE_L1_CONFIRM).parent == lay.batch_dir(PHASE_L1_CONFIRM)


def test_the_layout_keeps_manifests_at_the_run_level_so_prompts_pool_across_segments(tmp_path: Path):
    """Pooling across segments is the reason this architecture beats batching inside one video: a
    60-prompt clip cannot fill a batch on its own."""
    lay = ProLayout(tmp_path, "ev1", "pf1")
    p = lay.manifest_path(PHASE_L1_CONFIRM)
    assert "batch" in p.parts and PHASE_L1_CONFIRM in p.parts
    assert lay.root in p.parents
    assert lay.manifest_path(PHASE_L1_CONFIRM, "0of4") != p
    assert lay.responses_path(PHASE_L1_CONFIRM) != p
    b = builder()
    for stem in ("seg_a", "seg_b", "seg_c"):
        walk(RecordingModel(b), stem=stem)
    m = b.manifest(PHASE_L1_CONFIRM)
    assert m.describe()["n_segments"] == 3
    assert len(m) == 12


def test_find_responses_lists_every_shard(tmp_path: Path):
    lay = ProLayout(tmp_path, "ev1", "pf1")
    m = manifest_of(2)
    for shard in ("0of2", "1of2"):
        emit_responses(lay.responses_path(PHASE_L1_CONFIRM, shard),
                       answered(m, {m.call_ids[0]: {"i": 1}}))
    assert len(lay.find_responses(PHASE_L1_CONFIRM)) == 2


# ---------------------------------------------------------------------------------------------
# record / replay and the reference Pass B
# ---------------------------------------------------------------------------------------------


def test_recording_model_files_prompts_and_returns_the_empty_dict_a_failed_call_returns():
    """Pass A must leave records in a legitimate fully-unknown state, which is what the runner's
    existing "nothing came back" path already produces — no new code path to audit."""
    b = builder()
    rec = RecordingModel(b)
    walk(rec)
    assert len(b.calls) == 4
    assert all(c.route["stem"] == "seg_x" and c.route["layer"] == "L1" for c in b.calls)
    assert rec.usage()["n_calls"] == 4
    assert all(not c.ok for c in rec.calls)


def test_the_recorded_prompt_is_the_prompt_a_live_call_would_have_rendered():
    """If Pass A rendered differently from ``ProModel``, the manifest would answer a question the
    live evaluator never asks and the two methods would not be comparable."""
    from evaluation.agentic_pro.mllm import ProModel, load_prompts, render
    b = builder()
    call = b.add("l1_confirm", "look", image=None, seed=3, route={"stem": "s"}, **LOOK_KW)
    block = load_prompts("l1_confirm")
    assert call.user == render(str(block["look"]), **LOOK_KW)
    assert call.user.strip() and "$" not in call.user.replace("$$", "")
    # and the system text the header ships is the one ProModel would have sent
    live = ProModel(None)
    assert b.systems(PHASE_L1_CONFIRM)["l1_confirm"] == str(live.prompts["l1_confirm"]["system"])


def test_replay_answers_the_same_walk_from_the_joined_responses():
    """Pass C re-walks the runner's control flow; the ids it recomputes must be the ids Pass A
    filed, or the whole round trip is broken."""
    rec_builder = builder()
    walk(RecordingModel(rec_builder))
    m = rec_builder.manifest(PHASE_L1_CONFIRM)
    r = join(m, answered(m, {cid: {"mechanism": "hover", "confidence": 0.7}
                             for cid in m.call_ids}))

    replay = ReplayModel(r, builder())
    got: List[Dict[str, Any]] = []
    walk(_Collector(replay, got))
    assert len(got) == 4
    assert all(p == {"mechanism": "hover", "confidence": 0.7} for p in got)
    assert replay.misses == []
    assert replay.usage()["n_failed"] == 0


def test_replay_misses_are_recorded_not_guessed():
    """A Pass C that asks a question Pass A never filed has diverged from the manifest.  Guessing
    would hide that; the miss is counted and the payload is empty."""
    rec_builder = builder()
    walk(RecordingModel(rec_builder), candidates=("A-1",))
    m = rec_builder.manifest(PHASE_L1_CONFIRM)
    r = join(m, answered(m, {cid: {"mechanism": "none"} for cid in m.call_ids}))

    replay = ReplayModel(r, builder())
    got: List[Dict[str, Any]] = []
    walk(_Collector(replay, got), candidates=("A-1", "A-2"))     # A-2 was never recorded
    assert len(replay.misses) == 2
    assert got[2] == {} and got[3] == {}
    assert replay.usage()["n_misses"] == 2


def test_run_pass_b_answers_every_row_and_needs_nothing_but_the_manifest(tmp_path: Path):
    """The pure-function property, stated as a test: Pass B is handed a file and a generator and
    touches no repo state at all."""
    m = manifest_of(10)
    seen_systems: List[str] = []

    def generate(batch: List[PromptCall], manifest: Manifest) -> List[str]:
        seen_systems.append(manifest.header.systems["l1_confirm"])
        return [json.dumps({"call": c.call_id}) for c in batch]

    rf = run_pass_b(m, generate, batch_size=4, model_revision="rev0", runtime="fake-vllm")
    assert len(rf) == 10
    assert len(seen_systems) == 3                    # 4 + 4 + 2
    r = join(m, rf)
    assert r.complete and r.counts()[ANSWER_OK] == 10


def test_a_pass_b_batch_that_dies_becomes_per_call_failures_not_a_dead_run():
    m = manifest_of(6)

    def generate(batch: List[PromptCall], manifest: Manifest) -> List[str]:
        if batch[0].call_id == m.call_ids[2]:
            raise RuntimeError("CUDA out of memory")
        return ["{}" for _ in batch]

    rf = run_pass_b(m, generate, batch_size=2)
    r = join(m, rf)
    assert r.complete                                # total: every row has an outcome
    assert r.counts()[ANSWER_FAILED] == 2
    assert r.counts()[ANSWER_OK] == 4
    assert all(a.payload == {} for a in r if a.status == ANSWER_FAILED)


def test_pass_b_is_refused_if_it_loses_the_batch_order():
    """The order of the returned strings is the ONLY thing binding them to the rows; a
    length mismatch means the binding is gone and answers would be misrouted."""
    m = manifest_of(4)
    with pytest.raises(ManifestError, match="batch order"):
        run_pass_b(m, lambda batch, manifest: ["{}"], batch_size=4)


def test_route_index_groups_the_answers_a_record_needs():
    b = builder()
    walk(RecordingModel(b))
    m = b.manifest(PHASE_L1_CONFIRM)
    r = join(m, answered(m, {cid: {"mechanism": "none"} for cid in m.call_ids}))
    idx = r.route_index("stem", "record_id")
    assert sorted(idx) == [("seg_x", "A-1"), ("seg_x", "A-2")]
    assert [a.route["slot"] for a in idx[("seg_x", "A-1")]] == [0, 1]


def test_an_answer_reports_like_a_live_call_so_usage_accounting_is_unchanged():
    m = manifest_of(2)
    r = join(m, answered(m, {m.call_ids[0]: {"x": 1}}))
    recs = [a.to_call_record() for a in sorted(r, key=lambda a: a.call_id)]
    assert {rc.layer for rc in recs} == {"l1_confirm"}
    assert sum(1 for rc in recs if not rc.ok) == 1
    assert r.to_dict()["counts"][ANSWER_MISSING] == 1


# ---------------------------------------------------------------------------------------------
# the inherited look protocol
# ---------------------------------------------------------------------------------------------

LOOK_REQ: Dict[str, Any] = {"grid": None, "mechanism_family": "support",
                            "mechanisms": ["hover", "sink"], "entity": "bottle_1", "facts": "f0",
                            "span_s": 1.0, "n_frames": 8, "shown": set()}


def test_the_stand_ins_inherit_looks_so_the_closed_list_rule_lives_in_one_place():
    """``looks`` is inherited from ``ProModel``, not re-implemented.  A copy would be a second home
    for the rule that a reading outside the taxonomy is DISCARDED rather than coerced, and the two
    would drift — which is how the evaluator would come to file an anomaly the taxonomy does not
    contain.  With no answer yet, Pass A's looks are the looks a failed live call produces."""
    b = builder()
    rec = RecordingModel(b)
    out = rec.looks(2, [0, 1], **LOOK_REQ)
    assert len(out) == 2 and all(lk.reading == "" for lk in out)
    assert len(b.calls) == 2
    assert [c.prompt_key for c in b.calls] == ["look", "look"]
    assert [c.seed for c in b.calls] == [0, 1]
    # and the rendered prompt is the one ProModel's own _look_kw produces
    assert "bottle_1" in b.calls[0].user and "hover" in b.calls[0].user


def test_replay_rebuilds_the_looks_a_live_call_would_have_built():
    rec_builder = builder()
    RecordingModel(rec_builder).looks(2, [0, 1], **LOOK_REQ)
    m = rec_builder.manifest(PHASE_L1_CONFIRM)
    rf = answered(m, {cid: {"mechanism": "hover", "entities": ["bottle_1"], "confidence": 0.7}
                      for cid in m.call_ids})
    out = ReplayModel(join(m, rf), builder()).looks(2, [0, 1], **LOOK_REQ)
    assert [lk.reading for lk in out] == ["hover", "hover"]
    assert out[0].entities == ["bottle_1"] and out[0].confidence == pytest.approx(0.7)


def test_a_reading_outside_the_closed_list_is_still_discarded_on_replay():
    rec_builder = builder()
    RecordingModel(rec_builder).looks(1, [0], **LOOK_REQ)
    m = rec_builder.manifest(PHASE_L1_CONFIRM)
    rf = answered(m, {m.call_ids[0]: {"mechanism": "teleportation", "entities": ["bottle_1"]}})
    assert ReplayModel(join(m, rf), builder()).looks(1, [0], **LOOK_REQ)[0].reading == ""


def test_a_replayed_look_records_a_seed_only_when_pass_b_says_it_applied_one(tmp_path: Path):
    """At replay time the backend is gone, so "was the seed applied?" is a fact only Pass B knows.
    It travels in the response header; without it every replayed look would record ``seed=None``
    and a reader would conclude the per-look seeds of the protocol were never used."""
    rec_builder = builder()
    RecordingModel(rec_builder).looks(1, [7], **LOOK_REQ)
    m = rec_builder.manifest(PHASE_L1_CONFIRM)

    honored = run_pass_b(m, lambda batch, mf: ['{"mechanism": "hover"}'], seed_honored=True)
    ignored = run_pass_b(m, lambda batch, mf: ['{"mechanism": "hover"}'], seed_honored=False)
    assert ReplayModel(join(m, honored), builder()).looks(1, [7], **LOOK_REQ)[0].seed == 7
    assert ReplayModel(join(m, ignored), builder()).looks(1, [7], **LOOK_REQ)[0].seed is None
    # and the claim survives the file, so a shard's declaration is not lost in transit
    p = emit_responses(tmp_path / "r.jsonl", honored)
    assert load_responses(p, m).header.seed_honored is True


# ---------------------------------------------------------------------------------------------


class _Collector:
    """Wraps a recording/replay model so ``walk`` can be reused while payloads are captured."""

    def __init__(self, model: Any, out: List[Dict[str, Any]]):
        self.model, self.out = model, out

    def route(self, **kw: Any):
        return self.model.route(**kw)

    def call(self, *a: Any, **kw: Any) -> Dict[str, Any]:
        payload = self.model.call(*a, **kw)
        self.out.append(payload)
        return payload
