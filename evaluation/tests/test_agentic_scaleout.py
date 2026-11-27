"""Scale-out pieces of the frozen-agenda runner: the vLLM-server client, sharding, per-segment
RNG, per-candidate accounting and the shard merge (scripts/agentic_full/merge_shards.py)."""

from __future__ import annotations

import base64
import json
import random
import urllib.error
from pathlib import Path

import pytest

from models.vlms import qwen36_server as qs
from evaluation.run_agentic_scoring import (_parse_shard, budget_delta, reseed_for_segment,
                                            shard_candidates)


# -- sampling resolution mirrors the transformers loader -----------------------------------------

def test_no_preset_thinking_off_uses_the_instruct_preset():
    assert qs.resolve_sampling(False) == {"temperature": 0.7, "top_p": 0.8, "top_k": 20,
                                          "repetition_penalty": 1.0}


def test_no_preset_thinking_on_uses_the_thinking_preset():
    assert qs.resolve_sampling(True)["temperature"] == 1.0
    assert qs.resolve_sampling(True)["top_p"] == 0.95


def test_explicit_values_override_the_preset_and_unknown_keys_are_ignored():
    p = qs.resolve_sampling(False, top_p=0.5, seed=3, foo=1)
    assert p["top_p"] == 0.5 and p["temperature"] == 0.7
    assert "seed" not in p and "foo" not in p


def test_zero_temperature_is_greedy_without_sample_only_warpers():
    p = qs.resolve_sampling(False, temperature=0.0)
    assert p == {"temperature": 0.0, "repetition_penalty": 1.0}


def test_fallback_presets_match_the_loader_table():
    qwen36 = pytest.importorskip("models.vlms.qwen36")
    assert qwen36.SAMPLING_PRESETS == qs._FALLBACK_PRESETS


# -- request construction -------------------------------------------------------------------------

def test_request_body_puts_the_image_before_the_text(tmp_path: Path):
    img = tmp_path / "grid.png"
    img.write_bytes(b"\x89PNG fake")
    m = qs.Qwen36ServerModel("http://x:1", "qwen38_27b", transport=lambda *_: {})
    body = m.request_body("which?", image=img, system_prompt="sys", enable_thinking=False,
                          max_new_tokens=1024, seed=7)
    assert body["model"] == "qwen38_27b" and body["max_tokens"] == 1024 and body["seed"] == 7
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["temperature"] == 0.7
    sys_msg, user = body["messages"]
    assert sys_msg == {"role": "system", "content": "sys"}
    assert [c["type"] for c in user["content"]] == ["image_url", "text"]
    url = user["content"][0]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == b"\x89PNG fake"


def test_text_request_has_no_image_and_no_system_turn():
    m = qs.Qwen36ServerModel("http://x:1", transport=lambda *_: {})
    body = m.request_body("hi", enable_thinking=False)
    assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    assert "seed" not in body


# -- transport, retries, stats --------------------------------------------------------------------

def _reply(text: str, pt: int = 10, ct: int = 3):
    return {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": pt, "completion_tokens": ct}}


def test_generate_text_returns_the_content_and_counts_usage():
    sent = []
    m = qs.Qwen36ServerModel("http://x:1", transport=lambda path, body: (sent.append((path, body)), _reply("ok"))[1])
    assert m.generate_text("q", enable_thinking=False, max_new_tokens=8) == "ok"
    assert sent[0][0] == "/v1/chat/completions"
    s = m.stats()
    assert s["n_calls"] == 1 and s["prompt_tokens"] == 10 and s["completion_tokens"] == 3


def test_connection_errors_are_retried(monkeypatch):
    monkeypatch.setattr(qs.time, "sleep", lambda *_: None)
    calls = {"n": 0}

    def flaky(path, body):
        calls["n"] += 1
        if calls["n"] < 3:
            raise urllib.error.URLError("refused")
        return _reply("late")

    m = qs.Qwen36ServerModel("http://x:1", transport=flaky, max_retries=5)
    assert m.generate_text("q") == "late"
    assert m.stats()["n_retries"] == 2


def test_client_errors_are_not_retried(monkeypatch):
    monkeypatch.setattr(qs.time, "sleep", lambda *_: None)

    def bad(path, body):
        raise urllib.error.HTTPError("u", 400, "bad", {}, None)

    m = qs.Qwen36ServerModel("http://x:1", transport=bad, max_retries=5)
    with pytest.raises(qs.ServerError):
        m.generate_text("q")
    assert m.stats()["n_retries"] == 0 and m.stats()["n_failed"] == 1


def test_giving_up_after_the_retry_budget(monkeypatch):
    monkeypatch.setattr(qs.time, "sleep", lambda *_: None)

    def down(path, body):
        raise ConnectionRefusedError("down")

    m = qs.Qwen36ServerModel("http://x:1", transport=down, max_retries=2)
    with pytest.raises(qs.ServerError):
        m.generate_text("q")
    assert m.stats()["n_retries"] == 3


def test_generate_batch_keeps_input_order():
    def echo(path, body):
        return _reply(body["messages"][-1]["content"][-1]["text"].upper())

    m = qs.Qwen36ServerModel("http://x:1", transport=echo, batch_threads=4)
    assert m.generate_batch([(None, w) for w in "abcdefg"]) == list("ABCDEFG")


def test_missing_url_is_an_error():
    with pytest.raises(ValueError):
        qs.Qwen36ServerModel("")


# -- sharding, RNG, accounting --------------------------------------------------------------------

def _cands(n: int):
    return {f"ood_oops_{i}_seg0_0p000_1p000_abcd{i:04d}_original": [f"g{i}a", f"g{i}b"] for i in range(n)}


def test_shards_partition_the_segments_and_keep_candidates_together():
    cands = _cands(37)
    parts = [shard_candidates(cands, k, 5) for k in range(5)]
    keys = [o for p in parts for o in p]
    assert sorted(keys) == sorted(cands) and len(keys) == len(set(keys))
    for p in parts:
        for o, g in p.items():
            assert g == cands[o]
    assert max(map(len, parts)) - min(map(len, parts)) <= 1


def test_sharding_ignores_listing_order():
    cands = _cands(11)
    shuffled = dict(sorted(cands.items(), key=lambda kv: random.Random(1).random()))
    assert shard_candidates(cands, 2, 3) == shard_candidates(shuffled, 2, 3)


@pytest.mark.parametrize("spec,expected", [(None, None), ("", None), ("0/1", (0, 1)), ("3/16", (3, 16))])
def test_parse_shard(spec, expected):
    assert _parse_shard(spec) == expected


@pytest.mark.parametrize("spec", ["16/16", "a/b", "1", "-1/4", "0/0"])
def test_parse_shard_rejects_bad_specs(spec):
    with pytest.raises(SystemExit):
        _parse_shard(spec)


def test_reseed_is_per_segment_and_stable():
    class Obj:
        rng = None

    c1, v1, c2, v2 = Obj(), Obj(), Obj(), Obj()
    reseed_for_segment(c1, v1, 0, "ood_oops_8714_seg0")
    c1.rng.random()                                    # another segment's draws in between ...
    reseed_for_segment(c1, v1, 0, "ood_oops_6369_seg0")
    reseed_for_segment(c2, v2, 0, "ood_oops_6369_seg0")
    assert c1.rng.random() == c2.rng.random()          # ... do not change this segment's stream
    assert v1.rng.random() == v2.rng.random()
    reseed_for_segment(c2, None, 0, "ood_oops_8714_seg0")
    assert c2.rng.random() != random.Random("0:ood_oops_6369_seg0").random()


def test_budget_delta():
    assert budget_delta({"planner_calls": 1, "verifier_calls": 20, "executions": 5},
                        {"planner_calls": 1, "verifier_calls": 42, "executions": 16}) == \
        {"planner_calls": 0, "verifier_calls": 22, "executions": 11}


# -- calibration directory lookup -------------------------------------------------------------------

def test_find_dir_matches_the_old_linear_scan(tmp_path: Path):
    import evaluation.run_agentic_scoring as rs

    def old(root, stem):
        for d in sorted(Path(root).iterdir()):
            if d.is_dir() and (d.name == stem or d.name.startswith(stem + "_")):
                return d
        return None

    for name in ["ood_oops_1_seg0_0p0_1p0_aaaa", "ood_oops_1_seg0_0p0_1p00_bbbb", "ood_oops_1_seg0_0p0_1p0",
                 "ood_oops_1_seg0_0p0_1p0_0000", "ood_oops_10_seg0_x_cccc", "ood_oops_2_seg1_y_dddd"]:
        (tmp_path / name).mkdir()
    (tmp_path / "ood_oops_3_seg0_z_eeee").write_text("a file, not a dir")
    rs._DIR_NAMES.clear()
    for stem in ["ood_oops_1_seg0_0p0_1p0", "ood_oops_1_seg0_0p0_1p00", "ood_oops_10_seg0_x",
                 "ood_oops_2_seg1_y", "ood_oops_3_seg0_z", "ood_oops_4_seg0_none", "ood_oops_1"]:
        assert rs._find_dir(tmp_path, stem) == old(tmp_path, stem), stem
    assert rs._find_dir(tmp_path / "missing", "x") is None


def test_generated_video_lookup_peels_the_cache_hash(tmp_path: Path):
    from evaluation.run_agentic_scoring import generated_video_path
    (tmp_path / "ood_oops_1_seg0_0p0_2p6__ext4s.mp4").write_bytes(b"v")
    (tmp_path / "ood_oops_2_seg0_x_deadbeef.mp4").write_bytes(b"v")
    assert generated_video_path(tmp_path, "ood_oops_1_seg0_0p0_2p6__ext4s_a1b23c43").name == \
        "ood_oops_1_seg0_0p0_2p6__ext4s.mp4"
    assert generated_video_path(tmp_path, "ood_oops_2_seg0_x_deadbeef").name == "ood_oops_2_seg0_x_deadbeef.mp4"
    assert generated_video_path(tmp_path, "ood_oops_3_seg0_y_00000000") is None
    assert generated_video_path(None, "x") is None


# -- argument checks --------------------------------------------------------------------------------

def test_agenda_only_and_require_frozen_are_exclusive(tmp_path: Path):
    from evaluation.run_agentic_scoring import main
    with pytest.raises(SystemExit) as e:
        main(["--original-cache", str(tmp_path), "--generated-cache", str(tmp_path),
              "--output", str(tmp_path / "o.json"), "--agenda-only", "--require-frozen"])
    assert "agenda-only" in str(e.value)


# -- shard merge ------------------------------------------------------------------------------------

def _shard(reports, counts, cfg=None):
    return {"evaluator_version": "ev_x", "effective_config": cfg or {"a": 1}, "candidate_counts": counts,
            "reports": reports, "fallbacks": [], "skipped": [{"segment": "s"}], "anchor_gaps": [],
            "agendas": [{"segment": "s", "status": "built"}], "runtime": {"wall_s": 10.0}}


def test_merge_concatenates_and_sums(monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "merge_shards", Path(__file__).resolve().parents[2] / "scripts/agentic_full/merge_shards.py")
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    import evaluation.run_agentic_scoring as rs
    monkeypatch.setattr(rs, "aggregate", lambda reps, fbs: {"n": len(reps)})
    a = _shard([{"segment": "s1", "gen_video_id": "g1", "replicate": "gen"}],
               {"originals": 100, "evaluated": 1, "agendas_built": 1})
    b = _shard([{"segment": "s2", "gen_video_id": "g2", "replicate": "gen"}],
               {"originals": 100, "evaluated": 1, "agendas_built": 0})
    out = ms.merge([a, b])
    assert out["aggregate"] == {"n": 2} and len(out["reports"]) == 2
    assert out["candidate_counts"] == {"originals": 100, "evaluated": 2, "agendas_built": 1}
    assert out["runtime"]["merged_shards"] == 2 and out["runtime"]["wall_s_sum"] == 20.0
    with pytest.raises(SystemExit):
        ms.merge([a, a])                                # the same candidate in two shards
    with pytest.raises(SystemExit):
        ms.merge([a, _shard([], {}, cfg={"a": 2})])     # different configs
