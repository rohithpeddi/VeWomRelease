"""
Opt-in generation profiling — speedup Phase 0 instrumentation.

Set ``COSMOS_PROFILE=1`` in the environment before launching ANY driver
(``run_plugin_ablation.py``, ``run_generation_anticipation_guided.py``,
``run_generation_v2v.py``, ``test_all_models.py``) and the Cosmos3
wrapper prints a per-chunk wall-clock report:

* per-denoising-step time (median / mean / max from the step callback,
  plus prep+step0 = pipeline entry to the first callback)
* per-stage totals: pipe call, prompt tokenization (Cosmos3 has no
  separate text encoder — the stage is ``tokenize_prompt``), VAE
  encode (V2V conditioning) and decode, guardrail checks AND its
  GPU<->CPU transfers (the pipeline shuttles the checker around every
  check), frame conversion, resolution restore, mp4 export
* per-GPU peak memory (torch allocator) and utilization (NVML sampler,
  1 s cadence — utilization is NODE-wide per GPU, so co-scheduled
  processes show up in it)
* a one-time SDPA CAPABILITY probe (bf16, head_dim 128, toy shapes) —
  which backends this build *can* run, explicitly NOT proof of what
  the production call actually dispatches
* optionally, with ``COSMOS_PROFILE_KERNELS=1`` as well: a one-step
  ``torch.profiler`` capture of a steady-state denoising step listing
  the actual CUDA kernels by self-GPU time — the real dispatch
  evidence (flash/fmha kernel names present or not)

CUDA is asynchronous — un-synchronized host timers measure kernel
ENQUEUE, not execution (see the PyTorch CUDA-semantics notes). Every
timing boundary here (section enter/exit, wrapped stage methods, step
callback stamps) therefore synchronizes ALL visible devices first, so
the numbers are true GPU wall-clock. That syncing is overhead by
design: profiling runs are 1-segment diagnostics, never campaigns.
Sync failures RAISE on the healthy path (async CUDA errors surface at
sync points — swallowing one would let a broken generation continue
and be saved as valid output) and are suppressed only while a primary
exception is already unwinding; either way the run's report is stamped
TIMINGS INVALID.

Everything is inert when the flag is unset: ``section()`` yields
without timing or syncing, ``chain_step_callback()`` returns the inner
callback unchanged, ``instrument()``/``report()`` no-op. The module
imports torch/pynvml lazily and degrades gracefully without them, so
it stays importable (and testable) on torch-free machines.

The report is print-based on purpose — profiling runs are interactive
1-segment probes on an allocated node, and the numbers must land in the
same console stream as the wrapper's existing banners.
"""

from __future__ import annotations

import logging
import os
import statistics
import sys
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_FALSEY = ("", "0", "false", "no")


def maybe_hash_frames(frames: List[Any], chunk_idx: int = 0,
                      label: str = "") -> None:
    """Print a SHA-256 over the RAW generated frames when
    ``COSMOS_HASH_FRAMES=1`` — the output-identity check for the
    packing canary.

    Hashes the pre-encode pixels (PIL/ndarray bytes), because MP4
    checksums also test encoder/container determinism, not just the
    model output. Deliberately independent of ``COSMOS_PROFILE`` so
    the UNPROFILED throughput canary can verify identity without
    inheriting the profiler's synchronization overhead.
    """
    val = os.environ.get("COSMOS_HASH_FRAMES", "").strip().lower()
    if val in _FALSEY:
        return
    try:
        import hashlib

        import numpy as np
        digest = hashlib.sha256()
        for frame in frames:
            digest.update(np.asarray(frame, dtype=np.uint8).tobytes())
        # Include the output identity so concurrent processes' logs
        # stay unambiguous when digests are compared across layouts.
        ident = (f"{label}, chunk {chunk_idx}" if label
                 else f"chunk {chunk_idx}")
        print(f"  [canary] frames sha256 ({ident}, "
              f"{len(frames)} frames, pre-encode): {digest.hexdigest()}")
    except Exception as e:  # noqa: BLE001 — canary aid, never fatal
        print(f"  [canary] frame hashing failed: {e}")


class _GpuSampler(threading.Thread):
    """Background NVML sampler: per-GPU utilization % and used memory.

    Samples PHYSICAL device indices (NVML ignores CUDA_VISIBLE_DEVICES);
    when CUDA_VISIBLE_DEVICES is a plain integer list, only those
    devices are sampled so the report matches the process's world view.
    Utilization is per-GPU across ALL processes on the node — a
    co-scheduled sibling process contributes to it.
    """

    def __init__(self, interval_s: float = 1.0):
        super().__init__(daemon=True)
        self.interval_s = interval_s
        # NOTE: not named _stop — that would shadow the private
        # threading.Thread._stop METHOD, which Thread.join() calls.
        self._stop_evt = threading.Event()
        # physical idx -> list of (util_pct, mem_used_bytes)
        self.samples: Dict[int, List[Tuple[int, int]]] = {}
        self._handles: List[Tuple[int, Any]] = []
        # NVML is initialized INSIDE run(), never here: construction
        # must hold zero NVML resources so a failed Thread.start()
        # cannot strand an nvmlInit without its refcounted shutdown.
        self._nvml = None
        self.error: Optional[str] = None

    def _resolve_handles(self) -> List[Tuple[int, Any]]:
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        parts = [p.strip() for p in cvd.split(",") if p.strip()]
        if parts and all(p.isdigit() for p in parts):
            idxs = [int(p) for p in parts]
        else:
            # Unset, or UUID-form CVD — sample every device.
            idxs = list(range(self._nvml.nvmlDeviceGetCount()))
        return [
            (i, self._nvml.nvmlDeviceGetHandleByIndex(i)) for i in idxs
        ]

    def run(self) -> None:
        # Init in-thread (unless a test pre-injected a fake _nvml).
        # self._nvml is set immediately after a successful nvmlInit()
        # and NVML refcounts init/shutdown pairs, so every such init
        # gets exactly one nvmlShutdown() in the finally below — the
        # no-handles, handle-failure, and sampling-error paths
        # included.
        if self._nvml is None:
            try:
                import pynvml
                pynvml.nvmlInit()
                self._nvml = pynvml
            except Exception as e:  # noqa: BLE001 — best-effort
                self.error = str(e)
                return  # init failed — no shutdown owed
            try:
                self._handles = self._resolve_handles()
            except Exception as e:  # noqa: BLE001
                self.error = str(e)  # shutdown still owed (finally)
        try:
            while not self._stop_evt.is_set() and self._handles:
                for idx, handle in self._handles:
                    try:
                        util = self._nvml.nvmlDeviceGetUtilizationRates(
                            handle).gpu
                        mem = self._nvml.nvmlDeviceGetMemoryInfo(
                            handle).used
                        self.samples.setdefault(idx, []).append(
                            (util, mem))
                    except Exception:  # noqa: BLE001
                        pass
                self._stop_evt.wait(self.interval_s)
        finally:
            try:
                self._nvml.nvmlShutdown()
            except Exception:  # noqa: BLE001
                pass

    def stop(self) -> None:
        self._stop_evt.set()


class GenerationProfiler:
    """Wall-clock profiler for one generation call (= one chunk).

    Lifecycle per chunk::

        profiler.start_run()                  # resets state, starts NVML
        with profiler.section("pipe_call"):   # bracketed stages
            ...
        cb = profiler.chain_step_callback(plugin_cb_or_None)
        profiler.report(chunk_idx=k)          # prints + stops sampler

    ``report()`` clears the run (``_run_t0 = None``) so an aborted-path
    report followed by the normal end-of-method call never double
    prints.
    """

    ENV_FLAG = "COSMOS_PROFILE"
    KERNEL_ENV_FLAG = "COSMOS_PROFILE_KERNELS"

    @classmethod
    def from_env(cls) -> "GenerationProfiler":
        val = os.environ.get(cls.ENV_FLAG, "").strip().lower()
        kval = os.environ.get(cls.KERNEL_ENV_FLAG, "").strip().lower()
        return cls(
            enabled=val not in _FALSEY,
            kernel_probe=kval not in _FALSEY,
        )

    def __init__(self, enabled: bool = False, kernel_probe: bool = False):
        self.enabled = enabled
        # Kernel capture is a sub-mode of profiling — inert without it.
        self.kernel_probe = kernel_probe
        self._sections: Dict[str, List[float]] = {}
        self._section_starts: Dict[str, float] = {}
        self._step_stamps: List[float] = []
        self._run_t0: Optional[float] = None
        self._sampler: Optional[_GpuSampler] = None
        self._instrumented = False
        # First sync failure of the current run (None = clean); a
        # non-None value stamps the report TIMINGS INVALID. The warn
        # latch is per-process (a poisoned context would otherwise
        # print 35 times per chunk).
        self._sync_failed: Optional[str] = None
        self._sync_warned = False
        # One-shot torch.profiler window PER CONTEXT (plugin variant):
        # the open profiler object, a done flag, the summary lines
        # appended to subsequent reports, and the active context label.
        # set_context() re-arms the capture when the variant changes —
        # one backend serves every ablation variant, and tedio's report
        # must never show baseline's kernels.
        self._kernel_prof: Optional[Any] = None
        # done = a capture for the CURRENT context succeeded (set only
        # after _summarize_kernels returns). unsupported = torch.profiler
        # itself is absent — permanent for the process, never reset by
        # a context change. Transient failures (aborted window, failed
        # finalize) set neither, so the next chunk retries.
        self._kernel_done = False
        self._kernel_unsupported = False
        self._kernel_lines: List[str] = []
        self._context = ""

    def _sync(self) -> None:
        """Drain every visible CUDA device before taking a timestamp.

        RAISES by default: asynchronous CUDA failures surface exactly
        at sync points, and swallowing one on the healthy path would
        let a broken generation keep running and save its output as
        valid. The failure is suppressed (printed once as secondary
        diagnostics) ONLY while a primary exception is already
        unwinding — cleanup must never replace that traceback. Either
        way ``_sync_failed`` is set and the run's report is stamped
        TIMINGS INVALID.
        """
        # Inside a finally during unwind, sys.exc_info() carries the
        # in-flight primary exception; on the healthy path it is empty.
        unwinding = sys.exc_info()[0] is not None
        try:
            import torch
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    torch.cuda.synchronize(i)
        except ImportError:
            pass
        except Exception as e:
            self._sync_failed = str(e)
            if not unwinding:
                raise
            if not self._sync_warned:
                self._sync_warned = True
                print(f"  [profile] device sync failed during exception "
                      f"cleanup: {e} — secondary diagnostic; the "
                      f"primary exception is preserved")

    def set_context(self, label: str) -> None:
        """Declare the active variant (plugin-stack composition).

        Kernel captures are per-context: a changed label closes any
        open window, clears the previous variant's summary, and re-arms
        the one-step capture so each variant's report carries its OWN
        dispatch evidence. Same-label calls (later chunks of the same
        variant) are no-ops."""
        if not self.enabled or label == self._context:
            return
        self._context = label
        if self._kernel_prof is not None:
            try:
                self._kernel_prof.__exit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass
            self._kernel_prof = None
        self._kernel_done = False
        self._kernel_lines = []

    # ------------------------------------------------------------------
    # One-time pipeline instrumentation
    # ------------------------------------------------------------------

    def instrument(self, pipe: Any) -> None:
        """Wrap the pipeline's stage entry points with timers (once).

        Wraps whatever exists — a missing method is skipped, never an
        error (the report simply lacks that row). Targets:

        * ``pipe.tokenize_prompt`` — the Cosmos3 prompt stage (the
          pipeline has NO separate text encoder, per the pinned
          diffusers 0.39.0 source); ``encode_prompt`` is the fallback
          for pipelines that do have one
        * ``pipe.vae.encode`` / ``pipe.vae.decode`` — V2V conditioning
          encode would otherwise hide inside prep+step0
        * safety-checker components (name contains "safety"):
          ``check_video_safety`` / ``check_text_safety`` AND ``to`` —
          the pinned pipeline moves the checker to GPU and back to CPU
          around EVERY check, so untimed transfers would substantially
          understate the guardrail's real cost
        """
        if not self.enabled or self._instrumented or pipe is None:
            return
        self._instrumented = True

        wrapped = []
        for meth in ("tokenize_prompt", "encode_prompt"):
            if self._wrap_method(pipe, meth, meth):
                wrapped.append(meth)
                break
        vae = getattr(pipe, "vae", None)
        if vae is not None:
            for meth in ("encode", "decode"):
                if self._wrap_method(vae, meth, f"vae_{meth}"):
                    wrapped.append(f"vae.{meth}")
        components = getattr(pipe, "components", None) or {}
        for name, comp in components.items():
            if comp is None or "safety" not in str(name).lower():
                continue
            for meth in ("check_video_safety", "check_text_safety"):
                if self._wrap_method(comp, meth, f"guardrail.{meth}"):
                    wrapped.append(f"{name}.{meth}")
            if self._wrap_method(comp, "to", "guardrail.to_transfers"):
                wrapped.append(f"{name}.to")
        print(f"  [profile] COSMOS_PROFILE on — instrumented: "
              f"{wrapped or 'nothing (no known stage methods found)'}")
        self._probe_sdpa()

    def _wrap_method(self, obj: Any, name: str, section: str) -> bool:
        """Replace ``obj.name`` with a timing wrapper. Returns success."""
        fn = getattr(obj, name, None)
        if not callable(fn):
            return False
        prof = self

        def timed(*args, **kwargs):
            prof._sync()
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                # If fn raised, _sync suppresses its own failure so the
                # primary exception survives (unwinding detection).
                prof._sync()
                prof._add(section, time.perf_counter() - t0)

        try:
            setattr(obj, name, timed)
        except (AttributeError, TypeError):
            return False
        return True

    def _probe_sdpa(self) -> None:
        """CAPABILITY probe: which SDPA backends this build can run for
        the Cosmos3 dtype/head_dim class (bf16, head_dim 128) on a toy,
        mask-free shape. Backend SELECTION depends on the real inputs
        (shape, mask, layout — see the PyTorch SDPA docs), so an "ok"
        here does NOT prove the production call dispatches it. A
        math-only result IS conclusive the other way (fused kernels
        unavailable). For actual dispatch evidence set
        COSMOS_PROFILE_KERNELS=1 — the one-step torch.profiler capture
        lists the kernels that really ran."""
        try:
            import torch
            if not torch.cuda.is_available():
                return
            import torch.nn.functional as F
            from torch.nn.attention import SDPBackend, sdpa_kernel

            q = torch.randn(1, 8, 128, 128, dtype=torch.bfloat16,
                            device="cuda:0")
            results = {}
            for backend in (SDPBackend.FLASH_ATTENTION,
                            SDPBackend.EFFICIENT_ATTENTION,
                            SDPBackend.MATH):
                try:
                    with sdpa_kernel(backend):
                        F.scaled_dot_product_attention(q, q, q)
                    # CUDA launches are async — synchronize INSIDE the
                    # try so an execution error is attributed to THIS
                    # backend, not misreported by the next probe or
                    # start_run().
                    torch.cuda.synchronize(0)
                    results[backend.name] = "ok"
                except Exception:  # noqa: BLE001
                    results[backend.name] = "unavailable"
            del q
            print(f"  [profile] SDPA capability probe (bf16, head_dim "
                  f"128, toy shape — availability only, NOT actual "
                  f"dispatch; set {self.KERNEL_ENV_FLAG}=1 for kernel "
                  f"evidence): {results}")
        except Exception as e:  # noqa: BLE001 — probe is best-effort
            print(f"  [profile] SDPA probe skipped: {e}")

    # ------------------------------------------------------------------
    # Per-run lifecycle
    # ------------------------------------------------------------------

    def start_run(self) -> None:
        """Reset per-chunk state and start telemetry.

        Resource-atomic: the device sync runs BEFORE any resource
        starts, so if it raises (a real CUDA error surfacing — see
        ``_sync``) nothing is left to clean up. Everything after it is
        telemetry and best-effort — a peak-counter reset or sampler
        startup failure degrades the report with a printed note, it
        never aborts generation. Any sampler still running from an
        un-reported previous run is stopped AND joined first (its NVML
        shutdown must finish before a fresh sampler re-inits)."""
        if not self.enabled:
            return
        if self._sampler is not None:
            stale, self._sampler = self._sampler, None
            try:
                stale.stop()
                stale.join(timeout=2.0)
            except Exception as e:  # noqa: BLE001 — telemetry cleanup
                print(f"  [profile] stale sampler cleanup failed: {e}")
        self._sections = {}
        self._section_starts = {}
        self._step_stamps = []
        self._sync_failed = None
        self._sync()  # may raise — deliberately before any resource
        self._run_t0 = time.perf_counter()
        try:
            import torch
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    torch.cuda.reset_peak_memory_stats(i)
        except ImportError:
            pass
        except Exception as e:  # noqa: BLE001 — telemetry only
            print(f"  [profile] peak-memory reset failed: {e} — "
                  f"reported peaks may include earlier chunks")
        try:
            self._sampler = _GpuSampler()
            self._sampler.start()
        except Exception as e:  # noqa: BLE001 — telemetry only
            self._sampler = None
            print(f"  [profile] NVML sampler failed to start: {e}")

    @contextmanager
    def section(self, name: str):
        """Time a code block under ``name`` (accumulates across calls).

        Both boundaries synchronize all visible CUDA devices so async
        kernel enqueue is never mistaken for execution time."""
        if not self.enabled:
            yield
            return
        self._sync()
        t0 = time.perf_counter()
        self._section_starts.setdefault(name, t0)
        try:
            yield
        finally:
            # During exception unwind _sync suppresses its own failure
            # (the primary traceback survives); on the healthy path a
            # sync failure raises — see _sync.
            self._sync()
            self._add(name, time.perf_counter() - t0)

    def _add(self, name: str, duration: float) -> None:
        self._sections.setdefault(name, []).append(duration)

    def chain_step_callback(
        self, inner: Optional[Callable],
    ) -> Optional[Callable]:
        """Wrap a diffusers ``callback_on_step_end`` with a timestamp
        recorder. ``inner`` (the plugin stack's callback) runs FIRST so
        its latents work is included in the step it belongs to; the
        profiler only stamps and passes ``callback_kwargs`` through.
        Disabled → returns ``inner`` unchanged (possibly None)."""
        if not self.enabled:
            return inner

        def _cb(pipe, step_index, timestep, callback_kwargs):
            if inner is not None:
                callback_kwargs = inner(
                    pipe, step_index, timestep, callback_kwargs)
            # Drain all devices before stamping — otherwise the stamp
            # marks enqueue of this step's kernels, not their finish,
            # and per-step deltas drift from GPU reality.
            self._sync()
            self._step_stamps.append(time.perf_counter())
            self._maybe_kernel_window(len(self._step_stamps))
            return callback_kwargs

        return _cb

    # ------------------------------------------------------------------
    # One-step kernel capture (COSMOS_PROFILE_KERNELS=1)
    # ------------------------------------------------------------------

    def _maybe_kernel_window(self, n_stamps: int) -> None:
        """Capture ONE steady-state denoising step under torch.profiler.

        Window = between the 1st and 2nd step callbacks (step 0 carries
        warmup/autotuning noise). One successful capture per CONTEXT;
        the summary is appended to that context's subsequent reports.
        This — not the SDPA capability probe — is the evidence of what
        actually dispatched, with the production shapes, masks, and
        sharding.

        Done is recorded only when finalization SUCCEEDS: a transient
        failure (window aborted mid-chunk, profiler start/finalize
        error) leaves the context re-armed so the next chunk retries.
        Only a missing torch.profiler is permanent (unsupported).
        """
        if not (self.enabled and self.kernel_probe) \
                or self._kernel_done or self._kernel_unsupported:
            return
        if self._kernel_prof is None:
            if n_stamps == 1:
                try:
                    import torch.profiler as tp
                    self._kernel_prof = tp.profile(
                        activities=[tp.ProfilerActivity.CPU,
                                    tp.ProfilerActivity.CUDA])
                    self._kernel_prof.__enter__()
                except ImportError as e:
                    self._kernel_unsupported = True
                    print(f"  [profile] kernel probe unavailable "
                          f"(no torch.profiler): {e}")
                except Exception as e:  # noqa: BLE001 — probe only
                    self._kernel_prof = None
                    print(f"  [profile] kernel capture failed to "
                          f"start: {e} — will retry next chunk")
            return
        if n_stamps >= 2:
            prof, self._kernel_prof = self._kernel_prof, None
            try:
                prof.__exit__(None, None, None)
                self._kernel_lines = self._summarize_kernels(prof)
                self._kernel_done = True  # ONLY after success
            except Exception as e:  # noqa: BLE001 — probe only
                print(f"  [profile] kernel capture failed: {e} — "
                      f"will retry next chunk")

    def _summarize_kernels(self, prof: Any) -> List[str]:
        """Top CUDA kernels of the captured step + a flash verdict."""

        def dev_time_us(evt) -> float:
            # self_cuda_time_total was renamed self_device_time_total.
            return (getattr(evt, "self_device_time_total", None)
                    or getattr(evt, "self_cuda_time_total", 0.0) or 0.0)

        events = sorted(prof.key_averages(), key=dev_time_us,
                        reverse=True)
        positive = [e for e in events if dev_time_us(e) > 0]
        lines = [f"kernel capture (variant "
                 f"'{self._context or 'default'}', 1 steady-state "
                 f"step, top self-GPU time — ACTUAL dispatch):"]
        if not positive:
            return lines + ["    (no GPU kernel events recorded)"]
        for evt in positive[:10]:
            lines.append(f"    {dev_time_us(evt) / 1000.0:9.1f} ms  "
                         f"{evt.key[:70]}")
        # The verdict scans EVERY positive-device-time event, not just
        # the printed top-10 — a flash kernel ranked 11th is still
        # dispatch evidence.
        def _is_fused(evt) -> bool:
            key = evt.key.lower()
            return "flash" in key or "fmha" in key

        fused_rank = next(
            (rank for rank, evt in enumerate(positive, 1)
             if _is_fused(evt)), None)
        if fused_rank is not None:
            lines.append(f"    -> flash/fused attention kernels PRESENT "
                         f"(first at rank {fused_rank} of "
                         f"{len(positive)} GPU events)")
        else:
            lines.append(f"    -> no flash/fmha kernel names in any of "
                         f"{len(positive)} GPU events — likely the "
                         f"math/mem-efficient path; inspect further "
                         f"before concluding")
        return lines

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def report(self, chunk_idx: int = 0, aborted: bool = False) -> None:
        """Print the per-chunk report and clear the run. Safe to call
        twice (the second call no-ops) — the aborted-path report and the
        normal end-of-method call never double print.

        NON-THROWING past the state handoff: report() runs inside
        except-handlers, and a telemetry failure (e.g. a lost CUDA
        context refusing memory queries) must degrade the report, not
        replace the primary traceback it is documenting."""
        if not self.enabled or self._run_t0 is None:
            return
        total = time.perf_counter() - self._run_t0
        self._run_t0 = None
        sampler, self._sampler = self._sampler, None
        if sampler is not None:
            # Guarded like everything else in report(): a broken
            # sampler (e.g. join() on a thread that never started
            # raises RuntimeError) must degrade the report, not mask
            # the generation error report() is documenting.
            try:
                sampler.stop()
                sampler.join(timeout=2.0)
            except Exception as e:  # noqa: BLE001
                print(f"  [profile] sampler cleanup failed: {e} — "
                      f"primary exception (if any) preserved")
                sampler = None  # do not trust its samples
        # A kernel window left open by an aborted step must not keep
        # profiling the process — close and discard it. NOT marked
        # done: the abort was transient, the next chunk of this
        # context retries the capture.
        if self._kernel_prof is not None:
            try:
                self._kernel_prof.__exit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass
            self._kernel_prof = None

        try:
            tag = " — ABORTED (partial timings)" if aborted else ""
            lines = [f"COSMOS_PROFILE report (chunk {chunk_idx}){tag}",
                     f"total: {total:.1f} s"]
            if self._sync_failed:
                lines.insert(
                    1, f"!! TIMINGS INVALID — device sync failed during "
                       f"this run: {self._sync_failed}")

            stamps = self._step_stamps
            if stamps:
                pipe_t0 = self._section_starts.get("pipe_call")
                if pipe_t0 is not None:
                    lines.append(
                        f"prep+step0: {stamps[0] - pipe_t0:.2f} s "
                        f"(pipeline entry -> first step callback)")
                if len(stamps) >= 2:
                    deltas = [b - a for a, b in zip(stamps, stamps[1:])]
                    lines.append(
                        f"steps: {len(stamps)} callbacks | "
                        f"median {statistics.median(deltas):.2f} s/step "
                        f"| mean {sum(deltas) / len(deltas):.2f} | "
                        f"max {max(deltas):.2f}")

            for name in sorted(self._sections):
                vals = self._sections[name]
                lines.append(f"{name}: {sum(vals):.2f} s "
                             f"(n={len(vals)})")

            lines.extend(self._torch_memory_lines())
            lines.extend(self._sampler_lines(sampler))
            lines.extend(self._kernel_lines)

            bar = "  " + "-" * 64
            print(bar)
            for line in lines:
                print(f"  | {line}")
            print(bar)
        except Exception as e:  # noqa: BLE001 — never mask the primary
            print(f"  [profile] report generation failed: {e} — "
                  f"primary exception (if any) preserved")

    @staticmethod
    def _torch_memory_lines() -> List[str]:
        """Per-device peaks, each guarded — a lost/poisoned CUDA
        context can make any of these queries raise, and one dead
        device must not erase the others' numbers (or the report)."""
        try:
            import torch
            if not torch.cuda.is_available():
                return []
            count = torch.cuda.device_count()
        except ImportError:
            return []
        except Exception as e:  # noqa: BLE001
            return [f"cuda memory: unavailable ({e})"]
        lines = []
        for i in range(count):
            try:
                peak = torch.cuda.max_memory_reserved(i) / 2 ** 30
                total = (torch.cuda.get_device_properties(i).total_memory
                         / 2 ** 30)
                lines.append(f"cuda:{i} peak reserved: "
                             f"{peak:.1f} / {total:.1f} GB")
            except Exception as e:  # noqa: BLE001
                lines.append(f"cuda:{i} peak reserved: unavailable ({e})")
        return lines

    @staticmethod
    def _sampler_lines(sampler: Optional[_GpuSampler]) -> List[str]:
        if sampler is None:
            return []
        if sampler.error:
            return [f"gpu util: unavailable (pynvml: {sampler.error})"]
        lines = []
        for idx in sorted(sampler.samples):
            vals = sampler.samples[idx]
            if not vals:
                continue
            utils = [u for u, _ in vals]
            mems = [m for _, m in vals]
            lines.append(
                f"gpu{idx} (physical) util: "
                f"mean {sum(utils) / len(utils):.0f}% / "
                f"max {max(utils)}% | nvml mem max "
                f"{max(mems) / 2 ** 30:.1f} GB "
                f"[{len(vals)} samples, node-wide]")
        return lines or ["gpu util: no samples collected"]
