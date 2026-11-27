"""r0.7 — the fast evaluation loop.

Three changes, each of which must be provably the SAME measurement or an explicitly different
one, never a silently different one:

* every layer's independent calls go out in one batch per group (`call_many` / `looks_many`),
  chunked at `max_batch`;
* L1-L4 records already written under this `evaluator_version` / `execution_profile` are reused
  instead of recomputed;
* proposer 2 (the L1 MLLM window scan) is switchable, and the switch is in the profile hash.

The tests that matter most here are the negative ones: that a disabled scan does not certify a
category as clean, and that a wider batch cannot be pooled with a sequential run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pytest

from evaluation.agentic_pro.execution import PROFILE_FIELDS, ExecutionProfile
from evaluation.agentic_pro.mllm import CallSpec, LookRequest, ProModel


# ----------------------------------------------------------------------------------- backends
class _Batching:
    """A backend that records the composition of every batch it is handed."""

    def __init__(self) -> None:
        self.batches: List[int] = []
        self.singles = 0

    def generate_text(self, prompt: str, **kw: Any) -> str:
        self.singles += 1
        return '{"mechanism": "none", "confidence": 0.1}'

    def generate_from_image(self, image: str, prompt: str, **kw: Any) -> str:
        self.singles += 1
        return '{"mechanism": "none", "confidence": 0.1}'

    def generate_batch(self, pairs: Sequence[Any], **kw: Any) -> List[str]:
        self.batches.append(len(pairs))
        return ['{"mechanism": "none", "confidence": 0.1}'] * len(pairs)


class _Sequential(_Batching):
    """Same answers, no batched entry point — the degradation path."""

    generate_batch = None  # type: ignore[assignment]


def _model(backend: Any, **kw: Any) -> ProModel:
    return ProModel(backend, seed=0, temperature=0.7, top_p=0.8, **kw)


def _reqs(n: int, grid: Optional[Path] = None) -> List[LookRequest]:
    return [LookRequest(grid=grid, mechanism_family="artefact", mechanisms=["appear", "vanish"],
                        entity=f"e{i}", facts="", span_s=1.0, n_frames=4) for i in range(n)]


# ------------------------------------------------------------------------------- batch width
def test_a_group_wider_than_max_batch_is_chunked_not_sent_whole():
    """A batch that OOMs fails as a batch and every member is recorded as an error, so the width
    the backend was measured at is a cap, not an aspiration."""
    b = _Batching()
    m = _model(b, max_batch=8)
    m.call_many([CallSpec("l1_scan", "scan", seed=1) for _ in range(20)])
    assert b.batches == [8, 8, 4]


def test_chunking_still_records_one_call_per_spec():
    b = _Batching()
    m = _model(b, max_batch=4)
    out = m.call_many([CallSpec("l1_scan", "scan", seed=1) for _ in range(10)])
    assert len(out) == 10
    assert m.usage()["n_calls"] == 10


def test_every_member_of_a_chunk_keeps_the_group_seed():
    b = _Batching()
    m = _model(b, max_batch=3)
    m.call_many([CallSpec("l1_scan", "scan", seed=77) for _ in range(7)])
    assert {c.seed for c in m.calls} == {77}
    assert sorted(c.batch_size for c in m.calls) == [1, 3, 3, 3, 3, 3, 3]


def test_max_batch_of_one_is_the_sequential_path():
    b = _Batching()
    m = _model(b, max_batch=1)
    m.call_many([CallSpec("l1_scan", "scan", seed=1) for _ in range(5)])
    assert b.batches == [1, 1, 1, 1, 1]


# --------------------------------------------------------------- the layers actually batch now
def _tax():
    from evaluation.agentic_pro.taxonomy import load_taxonomy
    return load_taxonomy()


def test_confirm_sends_one_batch_per_look_index_not_one_per_candidate(tmp_path: Path):
    """The dominant cost of the whole pipeline: 2 looks over N candidates must be 2 batches."""
    from evaluation.agentic_pro import annotation as L1
    from evaluation.tests import agentic_pro_fixtures as F

    png = tmp_path / "g.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n")
    anns = [F.annotation(anomaly_id=f"A-{i:03d}", looks=0) for i in range(10)]
    grids = {a.anomaly_id: png for a in anns}
    b = _Batching()
    m = _model(b, max_batch=32)
    L1.confirm(m, F.make_view(), anns, grids, {}, {}, taxonomy=_tax(),
               max_candidates=10, max_looks=2)
    assert b.batches == [10, 10], b.batches


def test_confirm_without_a_batching_backend_makes_the_same_calls():
    """Degradation must cost the speedup and nothing else."""
    from evaluation.agentic_pro import annotation as L1
    from evaluation.tests import agentic_pro_fixtures as F

    anns = [F.annotation(anomaly_id=f"A-{i:03d}", looks=0) for i in range(6)]
    b = _Sequential()
    m = _model(b)
    L1.confirm(m, F.make_view(), anns, {}, {}, {}, taxonomy=_tax(), max_candidates=6,
               max_looks=2, require_grid=False)
    assert m.usage()["n_calls"] == 12          # 6 candidates x 2 looks, exactly as `looks` made
    assert m.usage()["n_batched"] == 0


def _F_view() -> Any:
    from evaluation.tests import agentic_pro_fixtures as F
    return F.make_view()


# ------------------------------------------------------------------------- the scan is a switch
def test_scan_default_is_on():
    assert ExecutionProfile({}).scan_enabled is True


@pytest.mark.parametrize("raw,want", [(False, False), ("false", False), ("never", False),
                                      ("off", False), (True, True), ("true", True)])
def test_scan_switch_reads_bools_and_strings(raw: Any, want: bool):
    assert ExecutionProfile({"proposers": {"l1_scan": raw}}).scan_enabled is want


def test_a_disabled_scan_reports_zero_windows_asked_not_zero_answered():
    """`n_asked == 0` is what tells `floor_distribution` the proposer never looked.  A scan that
    ran and found nothing also reports 0 proposals — only this count separates them, and the
    difference decides whether a category's noise floor was MEASURED or assumed."""
    from evaluation.agentic_pro import annotation as L1

    b = _Batching()
    m = _model(b)
    out, ungrounded, n_asked, n_answered = L1.scan_windows(
        m, _F_view(), [], None, taxonomy=_tax(), enabled=False)
    assert (out, ungrounded, n_asked, n_answered) == ([], 0, 0, 0)
    assert m.usage()["n_calls"] == 0


def test_the_scan_switch_is_in_the_profile_hash():
    """A run without proposer 2 is blind to the defect class proposer 2 exists for.  If the two
    hashed alike they would be tabulated together and the difference in CAPABILITY would vanish."""
    assert "proposers.l1_scan" in PROFILE_FIELDS
    on = ExecutionProfile({"proposers": {"l1_scan": True}})
    off = ExecutionProfile({"proposers": {"l1_scan": False}})
    assert on.profile_hash != off.profile_hash


def test_batch_size_is_in_the_profile_hash():
    """One batch shares one RNG stream, so a sampled row's tokens depend on its neighbours."""
    assert "model.batch_size" in PROFILE_FIELDS
    a = ExecutionProfile({"model": {"batch_size": 1}})
    b = ExecutionProfile({"model": {"batch_size": 32}})
    assert a.profile_hash != b.profile_hash


def test_annotate_with_scan_disabled_issues_no_mllm_call_even_with_windows():
    """The path that was broken: `annotate` given real windows and a real model.

    `scan_windows(enabled=False)` on an EMPTY window list returns early for the trivial reason
    that there is nothing to scan, so that test passes whether or not the flag is honoured. This
    one hands `annotate` windows AND a model, which is the only configuration where forgetting
    the flag actually costs calls — the configuration `annotate_bank` was in.
    """
    from evaluation.agentic_pro import annotation as L1
    from evaluation.agentic_pro.anomaly_rules import RuleContext
    from evaluation.agentic_pro.taxonomy import TrackInventory, load_config
    from evaluation.tests import agentic_pro_fixtures as F

    view = F.make_view(n_frames=60, caches={"object_tracker": F.tracker({
        "cup_1": ("cup", {f: [10, 10, 40, 60] for f in range(60)})})})
    ctx = RuleContext(params=dict((load_config() or {}).get("rule_params") or {}))
    windows = [L1.ScanWindow(window_id=f"W-{i}", lo=i * 10, hi=i * 10 + 9,
                             frames=list(range(i * 10, i * 10 + 9)), grid=None,
                             facts="", shown=set(), processed=True) for i in range(4)]
    b = _Batching()
    m = _model(b)

    res = L1.annotate(view, ctx, m, windows, TrackInventory([]), taxonomy=_tax(),
                      scan_enabled=False, confirm_candidates=False)
    assert m.usage()["n_calls"] == 0, "a disabled scan must not reach the model"
    assert b.batches == [] and b.singles == 0
    assert res.n_scan_windows == 0, "n_asked must stay 0 so the floor knows nobody looked"
    assert res.n_scan_answered == 0


def test_every_annotate_call_site_passes_scan_enabled():
    """The bank and the candidates must run the SAME proposer set.

    r0.7 shipped with `scan_enabled` wired into `process_video` but not into `annotate_bank`, so
    `--no-l1-scan` turned proposer 2 off for candidates while the bank kept running it — and the
    profile recorded `proposers.l1_scan: false` for both. The floor then measured an annotator
    that was not the one being scored, which is precisely what B0.7 exists to prevent.

    This is asserted on the SOURCE because the defect is a missing keyword at one of two call
    sites: a behavioural test on either path alone passes while the other is wrong.
    """
    import re
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "agentic_pro" / "runner.py").read_text("utf-8")
    calls = [m.start() for m in re.finditer(r"L1\.annotate\(", src)]
    assert len(calls) >= 2, "expected an annotate call for the bank and one for a candidate"
    for pos in calls:
        # the call's argument list, up to its closing paren at the same depth
        depth, i = 0, src.index("(", pos)
        start = i
        while i < len(src):
            if src[i] == "(":
                depth += 1
            elif src[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        args = src[start:i]
        line = src[:pos].count("\n") + 1
        assert "scan_enabled" in args, (
            f"L1.annotate at runner.py:{line} does not pass scan_enabled: the bank and the "
            f"candidates would run different proposers")


def test_the_default_profile_declares_the_new_field():
    """`PROFILE_FIELDS` with no declaration in the yaml hashes a None and silently pools."""
    prof = ExecutionProfile.load(None)
    assert prof.get("proposers.l1_scan") is not None
