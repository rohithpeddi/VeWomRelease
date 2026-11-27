"""
Contract tests for models/vid_gen/profiling.py (GenerationProfiler).

Torch-free by design — the profiler must be fully inert when disabled
and degrade gracefully without torch/pynvml, so these tests run on any
machine (locally without torch, or on the cluster alongside the cosmos
plugin tests):

    pytest models/vid_gen/tests/test_profiling.py
"""

import os
import time
import unittest
from unittest import mock

from models.vid_gen.profiling import (
    GenerationProfiler,
    _GpuSampler,
    maybe_hash_frames,
)


class _FakePipe:
    """Minimal pipeline stand-in for instrument().

    Mirrors the real Cosmos3 surface: the prompt stage is
    ``tokenize_prompt`` (the pipeline has no separate text encoder /
    encode_prompt — diffusers 0.39.0)."""

    def __init__(self):
        self.tokenize_calls = 0
        self.vae = self._Vae()
        self.components = {"safety_checker": self._Guard()}

    def tokenize_prompt(self, prompt):
        self.tokenize_calls += 1
        return f"tokenized:{prompt}"

    class _Vae:
        def encode(self, pixels):
            return f"encoded:{pixels}"

        def decode(self, latents):
            return f"decoded:{latents}"

    class _Guard:
        def check_video_safety(self, frames):
            return True

        def to(self, device):
            # The real pipeline shuttles the checker GPU<->CPU around
            # every check — transfers must be timed.
            return self


class TestFromEnv(unittest.TestCase):
    def _with_env(self, value):
        env = dict(os.environ)
        if value is None:
            env.pop(GenerationProfiler.ENV_FLAG, None)
        else:
            env[GenerationProfiler.ENV_FLAG] = value
        with mock.patch.dict(os.environ, env, clear=True):
            return GenerationProfiler.from_env()

    def test_unset_disabled(self):
        self.assertFalse(self._with_env(None).enabled)

    def test_falsey_values_disabled(self):
        for val in ("", "0", "false", "False", "no", "NO"):
            self.assertFalse(self._with_env(val).enabled, val)

    def test_truthy_values_enabled(self):
        for val in ("1", "true", "yes", "on"):
            self.assertTrue(self._with_env(val).enabled, val)

    def test_kernel_flag_parsed(self):
        env = {GenerationProfiler.ENV_FLAG: "1",
               GenerationProfiler.KERNEL_ENV_FLAG: "1"}
        with mock.patch.dict(os.environ, env, clear=True):
            prof = GenerationProfiler.from_env()
        self.assertTrue(prof.enabled)
        self.assertTrue(prof.kernel_probe)

    def test_kernel_flag_default_off(self):
        env = {GenerationProfiler.ENV_FLAG: "1"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertFalse(GenerationProfiler.from_env().kernel_probe)

    def test_kernel_flag_without_profile_is_inert(self):
        env = {GenerationProfiler.KERNEL_ENV_FLAG: "1"}
        with mock.patch.dict(os.environ, env, clear=True):
            prof = GenerationProfiler.from_env()
        self.assertFalse(prof.enabled)
        # The window guard requires enabled AND kernel_probe.
        prof._maybe_kernel_window(1)
        self.assertIsNone(prof._kernel_prof)


class TestDisabledIsInert(unittest.TestCase):
    """Disabled profiler must not touch anything — the production
    default path."""

    def setUp(self):
        self.prof = GenerationProfiler(enabled=False)

    def test_section_records_nothing(self):
        with self.prof.section("pipe_call"):
            pass
        self.assertEqual(self.prof._sections, {})

    def test_chain_returns_inner_unchanged(self):
        def inner(pipe, i, t, kw):
            return kw
        self.assertIs(self.prof.chain_step_callback(inner), inner)
        self.assertIsNone(self.prof.chain_step_callback(None))

    def test_instrument_does_not_wrap(self):
        pipe = _FakePipe()
        self.prof.instrument(pipe)
        # Wrapping sets an instance attribute; disabled must not.
        self.assertNotIn("tokenize_prompt", pipe.__dict__)

    def test_start_and_report_noop(self):
        self.prof.start_run()
        self.assertIsNone(self.prof._run_t0)
        self.prof.report()  # must not raise or print state


class TestSections(unittest.TestCase):
    def setUp(self):
        self.prof = GenerationProfiler(enabled=True)

    def test_section_records_duration(self):
        with self.prof.section("export_video"):
            time.sleep(0.01)
        vals = self.prof._sections["export_video"]
        self.assertEqual(len(vals), 1)
        self.assertGreaterEqual(vals[0], 0.005)

    def test_section_accumulates_across_calls(self):
        for _ in range(3):
            with self.prof.section("vae_decode"):
                pass
        self.assertEqual(len(self.prof._sections["vae_decode"]), 3)

    def test_section_records_on_exception(self):
        with self.assertRaises(RuntimeError):
            with self.prof.section("pipe_call"):
                raise RuntimeError("boom")
        self.assertEqual(len(self.prof._sections["pipe_call"]), 1)


class TestStepCallback(unittest.TestCase):
    def setUp(self):
        self.prof = GenerationProfiler(enabled=True)

    def test_stamps_without_inner(self):
        cb = self.prof.chain_step_callback(None)
        self.assertIsNotNone(cb)
        kw = {"latents": "L"}
        out = cb(None, 0, 999, kw)
        self.assertEqual(out, kw)  # passthrough, latents untouched
        self.assertEqual(len(self.prof._step_stamps), 1)

    def test_inner_runs_first_and_its_kwargs_win(self):
        order = []

        def inner(pipe, i, t, kw):
            order.append("inner")
            return {"latents": "mutated"}

        cb = self.prof.chain_step_callback(inner)
        out = cb(None, 0, 999, {"latents": "orig"})
        self.assertEqual(out, {"latents": "mutated"})
        self.assertEqual(order, ["inner"])
        self.assertEqual(len(self.prof._step_stamps), 1)

    def test_stamp_per_step(self):
        cb = self.prof.chain_step_callback(None)
        for i in range(5):
            cb(None, i, 0, {})
        self.assertEqual(len(self.prof._step_stamps), 5)


class TestInstrument(unittest.TestCase):
    def test_wraps_and_times_known_methods(self):
        prof = GenerationProfiler(enabled=True)
        pipe = _FakePipe()
        # Neutralize the CUDA probe — instrument is under test, not SDPA.
        with mock.patch.object(prof, "_probe_sdpa"):
            prof.instrument(pipe)

        guard = pipe.components["safety_checker"]
        self.assertEqual(pipe.tokenize_prompt("p"), "tokenized:p")
        self.assertEqual(pipe.vae.encode("x"), "encoded:x")
        self.assertEqual(pipe.vae.decode("z"), "decoded:z")
        self.assertTrue(guard.check_video_safety([]))
        guard.to("cuda:0")
        guard.to("cpu")
        self.assertEqual(len(prof._sections["tokenize_prompt"]), 1)
        self.assertEqual(len(prof._sections["vae_encode"]), 1)
        self.assertEqual(len(prof._sections["vae_decode"]), 1)
        self.assertEqual(
            len(prof._sections["guardrail.check_video_safety"]), 1)
        # Both directions of the per-check shuttle are timed.
        self.assertEqual(
            len(prof._sections["guardrail.to_transfers"]), 2)
        # Wrapped methods still forward to the original.
        self.assertEqual(pipe.tokenize_calls, 1)

    def test_encode_prompt_fallback_for_non_cosmos_pipelines(self):
        """A pipeline with encode_prompt (and no tokenize_prompt) still
        gets its prompt stage wrapped."""
        prof = GenerationProfiler(enabled=True)

        class _EncoderPipe:
            def encode_prompt(self, prompt):
                return f"encoded:{prompt}"

        pipe = _EncoderPipe()
        with mock.patch.object(prof, "_probe_sdpa"), \
                mock.patch("builtins.print"):
            prof.instrument(pipe)
        self.assertEqual(pipe.encode_prompt("p"), "encoded:p")
        self.assertEqual(len(prof._sections["encode_prompt"]), 1)

    def test_instrument_is_idempotent(self):
        prof = GenerationProfiler(enabled=True)
        pipe = _FakePipe()
        with mock.patch.object(prof, "_probe_sdpa"):
            prof.instrument(pipe)
            first = pipe.tokenize_prompt
            prof.instrument(pipe)  # second call must not re-wrap
        self.assertIs(pipe.tokenize_prompt, first)

    def test_missing_methods_are_skipped(self):
        prof = GenerationProfiler(enabled=True)

        class Bare:
            pass

        with mock.patch.object(prof, "_probe_sdpa"):
            prof.instrument(Bare())  # no vae/encode/components — no raise


class TestReport(unittest.TestCase):
    def _run_chunk(self, prof):
        prof.start_run()
        cb = prof.chain_step_callback(None)
        with prof.section("pipe_call"):
            for i in range(3):
                cb(None, i, 0, {})
        with prof.section("export_video"):
            pass

    def test_report_prints_and_clears(self):
        prof = GenerationProfiler(enabled=True)
        self._run_chunk(prof)
        with mock.patch("builtins.print") as p:
            prof.report(chunk_idx=2)
        printed = "\n".join(str(c.args[0]) for c in p.call_args_list
                            if c.args)
        self.assertIn("chunk 2", printed)
        self.assertIn("pipe_call", printed)
        self.assertIn("steps: 3 callbacks", printed)
        self.assertIsNone(prof._run_t0)

    def test_median_averages_middle_pair_for_even_deltas(self):
        """35 callbacks → 34 deltas: an even count must average the two
        middle values (statistics.median), not pick the upper one."""
        prof = GenerationProfiler(enabled=True)
        prof.start_run()
        # 5 stamps → 4 deltas [1, 2, 3, 4]s: median 2.5, not 3.
        prof._step_stamps = [0.0, 1.0, 3.0, 6.0, 10.0]
        with mock.patch("builtins.print") as p:
            prof.report()
        printed = "\n".join(str(c.args[0]) for c in p.call_args_list
                            if c.args)
        self.assertIn("median 2.50 s/step", printed)

    def test_double_report_prints_once(self):
        """The aborted-path report followed by the end-of-method call
        must not double print."""
        prof = GenerationProfiler(enabled=True)
        self._run_chunk(prof)
        with mock.patch("builtins.print") as p:
            prof.report(chunk_idx=0, aborted=True)
            first = len(p.call_args_list)
            prof.report(chunk_idx=0)
        self.assertGreater(first, 0)
        self.assertEqual(len(p.call_args_list), first)

    def test_aborted_is_labeled(self):
        prof = GenerationProfiler(enabled=True)
        self._run_chunk(prof)
        with mock.patch("builtins.print") as p:
            prof.report(chunk_idx=1, aborted=True)
        printed = "\n".join(str(c.args[0]) for c in p.call_args_list
                            if c.args)
        self.assertIn("ABORTED", printed)

    def test_sync_failure_stamps_report_invalid(self):
        prof = GenerationProfiler(enabled=True)
        self._run_chunk(prof)
        prof._sync_failed = "CUDA error: device-side assert"
        with mock.patch("builtins.print") as p:
            prof.report()
        printed = "\n".join(str(c.args[0]) for c in p.call_args_list
                            if c.args)
        self.assertIn("TIMINGS INVALID", printed)
        self.assertIn("device-side assert", printed)

    def test_report_never_raises_on_telemetry_failure(self):
        """report() runs inside except-handlers — a telemetry query
        raising (lost CUDA context) must degrade the report, never
        replace the primary traceback."""
        prof = GenerationProfiler(enabled=True)
        self._run_chunk(prof)
        with mock.patch.object(
                GenerationProfiler, "_torch_memory_lines",
                side_effect=RuntimeError("device lost")), \
                mock.patch("builtins.print") as p:
            prof.report(chunk_idx=0, aborted=True)  # must not raise
        printed = "\n".join(str(c.args[0]) for c in p.call_args_list
                            if c.args)
        self.assertIn("report generation failed", printed)
        self.assertIn("device lost", printed)
        self.assertIsNone(prof._run_t0)  # run still cleared

    def test_start_run_survives_sampler_start_failure(self):
        """Telemetry startup is best-effort — a sampler that cannot
        start must degrade with a note, never abort generation."""

        class _BrokenSampler:
            def __init__(self, *a, **k):
                pass

            def start(self):
                raise RuntimeError("no threads left")

        with mock.patch("models.vid_gen.profiling._GpuSampler",
                        _BrokenSampler), \
                mock.patch("builtins.print") as p:
            prof = GenerationProfiler(enabled=True)
            prof.start_run()  # must not raise
        self.assertIsNone(prof._sampler)
        self.assertIsNotNone(prof._run_t0)
        printed = "\n".join(str(c.args[0]) for c in p.call_args_list
                            if c.args)
        self.assertIn("sampler failed to start", printed)

    def test_report_survives_broken_sampler_cleanup(self):
        """A sampler whose join() raises (e.g. a thread that never
        started) must not let report() — which runs inside except
        handlers — raise and mask the generation error."""

        class _BrokenSampler:
            error = None
            samples = {}

            def stop(self):
                pass

            def join(self, timeout=None):
                raise RuntimeError("cannot join thread before it is "
                                   "started")

        prof = GenerationProfiler(enabled=True)
        self._run_chunk(prof)
        prof._sampler = _BrokenSampler()
        with mock.patch("builtins.print") as p:
            prof.report(chunk_idx=0, aborted=True)  # must not raise
        printed = "\n".join(str(c.args[0]) for c in p.call_args_list
                            if c.args)
        self.assertIn("sampler cleanup failed", printed)
        # The report itself still prints.
        self.assertIn("COSMOS_PROFILE report", printed)
        self.assertIsNone(prof._run_t0)

    def test_start_run_survives_broken_stale_sampler(self):
        class _BrokenSampler:
            def stop(self):
                raise RuntimeError("stop exploded")

            def join(self, timeout=None):
                pass

        prof = GenerationProfiler(enabled=True)
        prof._sampler = _BrokenSampler()
        with mock.patch("builtins.print") as p:
            prof.start_run()  # must not raise
        self.assertNotIsInstance(prof._sampler, _BrokenSampler)
        printed = "\n".join(str(c.args[0]) for c in p.call_args_list
                            if c.args)
        self.assertIn("stale sampler cleanup failed", printed)
        if prof._sampler is not None:
            prof._sampler.stop()

    def test_start_run_resets_sync_failed(self):
        prof = GenerationProfiler(enabled=True)
        prof._sync_failed = "stale failure from previous chunk"
        prof.start_run()
        self.assertIsNone(prof._sync_failed)
        if prof._sampler is not None:
            prof._sampler.stop()

    def test_new_run_resets_state(self):
        prof = GenerationProfiler(enabled=True)
        self._run_chunk(prof)
        with mock.patch("builtins.print"):
            prof.report()
        prof.start_run()
        self.assertEqual(prof._sections, {})
        self.assertEqual(prof._step_stamps, [])
        if prof._sampler is not None:
            prof._sampler.stop()

    def test_start_run_stops_stale_sampler(self):
        """An error path that escaped report() must not orphan the
        previous NVML sampler thread — the next start_run stops it."""
        prof = GenerationProfiler(enabled=True)
        prof.start_run()
        stale = prof._sampler
        self.assertIsNotNone(stale)
        prof.start_run()  # no report() in between (simulated leak)
        self.assertTrue(stale._stop_evt.is_set())
        self.assertIsNot(prof._sampler, stale)
        prof._sampler.stop()


class TestSamplerNvmlContract(unittest.TestCase):
    """Every successful nvmlInit must get exactly one nvmlShutdown —
    NVML refcounts the pair, and one sampler is created per chunk."""

    @staticmethod
    def _sampler_with_fake_nvml(handles):
        sampler = _GpuSampler(interval_s=0.01)
        calls = []

        class _FakeNvml:
            @staticmethod
            def nvmlShutdown():
                calls.append("shutdown")

            @staticmethod
            def nvmlDeviceGetUtilizationRates(handle):
                raise RuntimeError("no real device")

            @staticmethod
            def nvmlDeviceGetMemoryInfo(handle):
                raise RuntimeError("no real device")

        sampler._nvml = _FakeNvml()
        sampler._handles = handles
        sampler.error = None
        return sampler, calls

    def test_shutdown_on_no_handles(self):
        sampler, calls = self._sampler_with_fake_nvml(handles=[])
        sampler.run()  # loop exits immediately — shutdown still runs
        self.assertEqual(calls, ["shutdown"])

    def test_shutdown_after_sampling_loop(self):
        sampler, calls = self._sampler_with_fake_nvml(
            handles=[(0, object())])
        sampler.start()
        time.sleep(0.03)
        sampler.stop()
        sampler.join(timeout=2.0)
        self.assertEqual(calls, ["shutdown"])

    def test_construction_holds_no_nvml_resources(self):
        """nvmlInit lives in run(), never __init__ — so a failed
        Thread.start() cannot strand an initialized NVML context."""
        sampler = _GpuSampler(interval_s=0.01)
        self.assertIsNone(sampler._nvml)
        self.assertEqual(sampler._handles, [])


class TestContext(unittest.TestCase):
    """Kernel captures are per plugin variant — one backend serves the
    whole ablation, and tedio's report must not show baseline's
    kernels."""

    def _armed_after_capture(self):
        prof = GenerationProfiler(enabled=True, kernel_probe=True)
        prof._context = "baseline"
        prof._kernel_done = True
        prof._kernel_lines = ["kernel capture (variant 'baseline', ...)"]
        return prof

    def test_context_change_rearms_capture(self):
        prof = self._armed_after_capture()
        prof.set_context("tedio")
        self.assertFalse(prof._kernel_done)
        self.assertEqual(prof._kernel_lines, [])
        self.assertEqual(prof._context, "tedio")

    def test_same_context_keeps_capture(self):
        prof = self._armed_after_capture()
        prof.set_context("baseline")  # later chunk, same variant
        self.assertTrue(prof._kernel_done)
        self.assertEqual(len(prof._kernel_lines), 1)

    def test_context_change_closes_open_window(self):
        prof = GenerationProfiler(enabled=True, kernel_probe=True)
        prof._context = "baseline"

        class _FakeProf:
            exited = False

            def __exit__(self, *a):
                _FakeProf.exited = True

        prof._kernel_prof = _FakeProf()
        prof.set_context("bachvid")
        self.assertTrue(_FakeProf.exited)
        self.assertIsNone(prof._kernel_prof)

    def test_disabled_ignores_context(self):
        prof = GenerationProfiler(enabled=False)
        prof.set_context("tedio")
        self.assertEqual(prof._context, "")


class TestFrameHashing(unittest.TestCase):
    def setUp(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy unavailable")

    @staticmethod
    def _frames():
        import numpy as np
        return [np.full((4, 4, 3), v, dtype=np.uint8) for v in (0, 128)]

    def test_disabled_prints_nothing(self):
        with mock.patch.dict(
                os.environ, {"COSMOS_HASH_FRAMES": ""}, clear=False), \
                mock.patch("builtins.print") as p:
            maybe_hash_frames(self._frames())
        p.assert_not_called()

    def test_hash_is_deterministic_and_content_sensitive(self):
        import numpy as np

        def digest_of(frames):
            with mock.patch.dict(
                    os.environ, {"COSMOS_HASH_FRAMES": "1"},
                    clear=False), \
                    mock.patch("builtins.print") as p:
                maybe_hash_frames(frames, chunk_idx=0)
            (line,) = [c.args[0] for c in p.call_args_list]
            self.assertIn("sha256", line)
            return line.rsplit(": ", 1)[1]

        d1 = digest_of(self._frames())
        d2 = digest_of(self._frames())
        self.assertEqual(d1, d2)
        different = [np.full((4, 4, 3), 7, dtype=np.uint8)]
        self.assertNotEqual(d1, digest_of(different))

    def test_label_identifies_output_in_line(self):
        with mock.patch.dict(
                os.environ, {"COSMOS_HASH_FRAMES": "1"}, clear=False), \
                mock.patch("builtins.print") as p:
            maybe_hash_frames(self._frames(), chunk_idx=3,
                              label="seg7.mp4 seed=42")
        (line,) = [c.args[0] for c in p.call_args_list]
        self.assertIn("seg7.mp4 seed=42", line)
        self.assertIn("chunk 3", line)


class TestKernelSummary(unittest.TestCase):
    """The fused-attention verdict must scan ALL positive-device-time
    events, while only the top ten are printed."""

    class _Evt:
        def __init__(self, key, us):
            self.key = key
            self.self_device_time_total = us

    class _Prof:
        def __init__(self, events):
            self._events = events

        def key_averages(self):
            return self._events

    def _summarize(self, events):
        prof = GenerationProfiler(enabled=True, kernel_probe=True)
        return prof._summarize_kernels(self._Prof(events))

    def test_flash_beyond_top_ten_is_still_found(self):
        events = [self._Evt(f"gemm_kernel_{i}", 1000.0 - i)
                  for i in range(11)]
        events.append(self._Evt("flash_fwd_kernel", 5.0))  # rank 12
        lines = self._summarize(events)
        text = "\n".join(lines)
        self.assertIn("PRESENT", text)
        self.assertIn("rank 12", text)
        # Printed rows stay top-10 — the flash kernel is not among them.
        printed_rows = [ln for ln in lines if " ms  " in ln]
        self.assertEqual(len(printed_rows), 10)
        self.assertNotIn("flash_fwd_kernel",
                         "\n".join(printed_rows))

    def test_absent_verdict_reports_scanned_count(self):
        events = [self._Evt(f"gemm_kernel_{i}", 100.0)
                  for i in range(12)]
        text = "\n".join(self._summarize(events))
        self.assertIn("no flash/fmha kernel names in any of 12",
                      text)

    def test_zero_time_events_do_not_count_as_evidence(self):
        """A flash kernel with zero device time never ran — it must not
        produce a PRESENT verdict."""
        events = [self._Evt("gemm_kernel", 100.0),
                  self._Evt("flash_fwd_kernel", 0.0)]
        text = "\n".join(self._summarize(events))
        self.assertNotIn("PRESENT", text)
        self.assertIn("any of 1", text)

    def test_no_events_reports_cleanly(self):
        text = "\n".join(self._summarize([]))
        self.assertIn("no GPU kernel events recorded", text)


class TestKernelWindow(unittest.TestCase):
    """Guard behavior only — real capture needs torch and runs on the
    GPU node."""

    def test_disabled_probe_never_opens(self):
        prof = GenerationProfiler(enabled=True, kernel_probe=False)
        for n in (1, 2, 3):
            prof._maybe_kernel_window(n)
        self.assertIsNone(prof._kernel_prof)
        self.assertFalse(prof._kernel_done)

    def test_probe_never_raises_and_settles_a_state(self):
        """Window open at stamp 1 either starts torch.profiler, marks
        the process unsupported (no torch.profiler), or records a
        transient failure — it never raises and never loops forever."""
        prof = GenerationProfiler(enabled=True, kernel_probe=True)
        with mock.patch("builtins.print"):
            prof._maybe_kernel_window(1)
            prof._maybe_kernel_window(2)
            prof._maybe_kernel_window(3)
        self.assertIsNone(prof._kernel_prof)
        # Exactly one terminal-or-retry state, no crash: either a
        # successful capture (torch present), permanent unsupported
        # (no torch.profiler), or re-armed for retry.
        self.assertIn(
            (prof._kernel_done, prof._kernel_unsupported),
            [(True, False), (False, True), (False, False)])

    def test_report_closes_dangling_window_but_allows_retry(self):
        """An aborted step leaves the window open — report() must close
        it WITHOUT marking the context done: the abort was transient
        and the next chunk retries the capture."""
        prof = GenerationProfiler(enabled=True, kernel_probe=True)

        class _FakeProf:
            exited = False

            def __exit__(self, *a):
                _FakeProf.exited = True

        prof.start_run()
        prof._kernel_prof = _FakeProf()
        with mock.patch("builtins.print"):
            prof.report(aborted=True)
        self.assertTrue(_FakeProf.exited)
        self.assertIsNone(prof._kernel_prof)
        self.assertFalse(prof._kernel_done)  # re-armed, not dead

    def test_finalize_failure_rearms_instead_of_done(self):
        """A capture whose finalization raises must NOT be marked done
        — no evidence was produced, the next chunk retries."""
        prof = GenerationProfiler(enabled=True, kernel_probe=True)

        class _ExplodingProf:
            def __exit__(self, *a):
                raise RuntimeError("CUPTI buffer error")

        prof._kernel_prof = _ExplodingProf()
        with mock.patch("builtins.print") as p:
            prof._maybe_kernel_window(2)
        self.assertFalse(prof._kernel_done)
        self.assertIsNone(prof._kernel_prof)
        self.assertEqual(prof._kernel_lines, [])
        printed = "\n".join(str(c.args[0]) for c in p.call_args_list
                            if c.args)
        self.assertIn("retry next chunk", printed)

    def test_unsupported_is_permanent_across_contexts(self):
        """torch.profiler absence is process-wide — a context change
        must not re-arm a capture that can never work."""
        prof = GenerationProfiler(enabled=True, kernel_probe=True)
        prof._kernel_unsupported = True
        prof.set_context("tedio|cfg#abc")
        self.assertTrue(prof._kernel_unsupported)
        prof._maybe_kernel_window(1)
        self.assertIsNone(prof._kernel_prof)


if __name__ == "__main__":
    unittest.main()
