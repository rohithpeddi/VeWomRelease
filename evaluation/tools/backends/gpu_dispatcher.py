"""
GPUDispatcher — generic multi-GPU work distribution utility.

Distributes a list of work items across available GPUs using
``torch.multiprocessing``.  Each GPU subprocess:
1. Creates a backend instance on its assigned device
2. Calls ``backend.load()``
3. Processes its shard of work items via a user-supplied worker function
4. Calls ``backend.unload()``
5. Returns results via a shared ``Manager`` dict

This generalises the existing SAM3 ``track_videos_parallel`` pattern
so that DA3, CoTracker3, MEMFOF, VitPose, and VLM steps all share
the same multi-GPU infrastructure.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.multiprocessing as mp

logger = logging.getLogger(__name__)

# Wall-clock guard for a single work item. A hung decoder / model call (e.g.
# decord's seek_accurate spinning on a malformed video) cannot be caught by
# ``except`` — without a timeout one bad item pins a GPU forever and stalls the
# whole shard. Override via RUN_TOOLS_ITEM_TIMEOUT_S (0 disables).
_PER_ITEM_TIMEOUT_S = int(os.environ.get("RUN_TOOLS_ITEM_TIMEOUT_S", "600"))


@contextmanager
def _per_item_timeout(seconds: int, key: str = ""):
    """Best-effort SIGALRM guard around one work item.

    Raises ``TimeoutError`` if the body exceeds *seconds* so the caller can skip
    the item instead of hanging. No-op where SIGALRM is unavailable (Windows) or
    when not on the main thread (SIGALRM only fires on the main thread).
    """
    use_alarm = (
        seconds and seconds > 0
        and hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
    )
    if not use_alarm:
        yield
        return

    def _handler(signum, frame):
        raise TimeoutError("work item '%s' exceeded %ds budget" % (key, seconds))

    old = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _step_parallel_enabled(parallel_cfg: Dict[str, Any], step_key: str) -> bool:
    """Check if parallelization is enabled for a specific step.

    Parameters
    ----------
    parallel_cfg : dict
        Output of ``get_parallel_config()``.
    step_key : str
        Step identifier, e.g. ``"step3"``, ``"step6"``, ``"vlm"``.

    Returns
    -------
    bool
        *True* unless explicitly disabled in ``step_overrides``.
    """
    overrides = parallel_cfg.get("step_overrides", {})
    step_cfg = overrides.get(step_key, {})
    return step_cfg.get("enabled", True)


class GPUDispatcher:
    """Distribute a list of work items across multiple GPUs.

    Parameters
    ----------
    num_gpus : int
        Number of GPUs to use.  ``-1`` means all available.
        Capped at ``torch.cuda.device_count()`` and ``len(work_items)``.
    """

    def __init__(self, num_gpus: int = -1):
        available = torch.cuda.device_count()
        self.num_gpus = min(num_gpus if num_gpus > 0 else available, available)

    def dispatch(
        self,
        work_items: List[Any],
        backend_factory: Callable[[int], Any],
        worker_fn: Callable[[Any, Any, Optional[Path]], Any],
        item_key_fn: Callable[[Any], str],
        cache_dir: Optional[Path] = None,
        global_log_file: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Distribute *work_items* across GPUs and gather results.

        Parameters
        ----------
        work_items : list
            Items to process (e.g. video paths).
        backend_factory : callable
            ``gpu_id -> backend`` — creates a backend on the given device.
        worker_fn : callable
            ``(backend, work_item, cache_dir) -> result`` — processes one item.
        item_key_fn : callable
            ``work_item -> str`` — unique key for the result dict.
        cache_dir : Path or None
            Cache directory passed through to workers.
        global_log_file : Path or None
            Global log file path for subprocess logging.

        Returns
        -------
        dict
            ``{item_key: result}`` for each work item.
        """
        actual_gpus = min(self.num_gpus, len(work_items))

        if actual_gpus <= 1:
            # Single-GPU fallback — run sequentially, no multiprocessing
            logger.info(
                "GPUDispatcher: single-GPU mode — processing %d item(s) sequentially.",
                len(work_items),
            )
            backend = backend_factory(0)
            backend.load()
            results: Dict[str, Any] = {}
            try:
                for idx, item in enumerate(work_items):
                    t0 = time.perf_counter()
                    key = item_key_fn(item)
                    logger.info(
                        "  [%d/%d] Processing '%s' …", idx + 1, len(work_items), key,
                    )
                    try:
                        with _per_item_timeout(_PER_ITEM_TIMEOUT_S, key):
                            results[key] = worker_fn(backend, item, cache_dir)
                    except Exception:
                        logger.exception("  FAILED on '%s'", key)
                        results[key] = None
                    dt = time.perf_counter() - t0
                    logger.info("  [%d/%d] Done in %.2fs", idx + 1, len(work_items), dt)
            finally:
                backend.unload()
            return results

        # --- Multi-GPU dispatch ---
        logger.info(
            "GPUDispatcher: distributing %d item(s) across %d GPU(s).",
            len(work_items), actual_gpus,
        )

        # Round-robin shard assignment
        shards: List[List[Any]] = [[] for _ in range(actual_gpus)]
        for i, item in enumerate(work_items):
            shards[i % actual_gpus].append(item)

        for g in range(actual_gpus):
            logger.info("  GPU-%d: %d item(s)", g, len(shards[g]))

        mp.set_start_method("spawn", force=True)
        manager = mp.Manager()
        result_dict = manager.dict()

        processes: list = []
        t0 = time.perf_counter()
        for gpu_id in range(actual_gpus):
            if not shards[gpu_id]:
                continue
            p = mp.Process(
                target=_gpu_process_fn,
                args=(
                    gpu_id, backend_factory, worker_fn, item_key_fn,
                    shards[gpu_id], result_dict, cache_dir, global_log_file,
                ),
            )
            p.start()
            processes.append(p)
            logger.info("  Spawned worker for GPU-%d (pid=%d)", gpu_id, p.pid)

        for p in processes:
            p.join()

        dt = time.perf_counter() - t0
        successes = sum(1 for v in result_dict.values() if v is not None)
        logger.info(
            "GPUDispatcher finished: %d/%d succeeded in %.2fs",
            successes, len(work_items), dt,
        )
        return dict(result_dict)


def _gpu_process_fn(
    gpu_id: int,
    backend_factory: Callable[[int], Any],
    worker_fn: Callable[[Any, Any, Optional[Path]], Any],
    item_key_fn: Callable[[Any], str],
    shard: List[Any],
    result_dict: dict,
    cache_dir: Optional[Path],
    global_log_file: Optional[Path],
) -> None:
    """Process function executed in each GPU subprocess.

    Re-configures logging (since ``spawn`` doesn't inherit handlers),
    creates a backend on the assigned GPU, and processes the shard.
    """
    # Re-configure logging in subprocess
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    worker_logger = logging.getLogger(f"{__name__}.gpu{gpu_id}")

    if global_log_file is not None:
        fh = logging.FileHandler(str(global_log_file), encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter(
            f"%(asctime)s [%(levelname)s] %(name)s (pid=%(process)d/GPU-{gpu_id}): %(message)s"
        ))
        logging.getLogger().addHandler(fh)

    worker_logger.info(
        "GPU-%d worker starting: %d item(s)", gpu_id, len(shard),
    )

    backend = backend_factory(gpu_id)
    backend.load()

    try:
        for idx, item in enumerate(shard):
            key = item_key_fn(item)
            t0 = time.perf_counter()
            worker_logger.info(
                "GPU-%d: [%d/%d] Processing '%s' …",
                gpu_id, idx + 1, len(shard), key,
            )
            try:
                result = worker_fn(backend, item, cache_dir)
                result_dict[key] = result
                dt = time.perf_counter() - t0
                worker_logger.info(
                    "GPU-%d: [%d/%d] '%s' done in %.2fs",
                    gpu_id, idx + 1, len(shard), key, dt,
                )
            except Exception:
                worker_logger.exception(
                    "GPU-%d: [%d/%d] FAILED on '%s'",
                    gpu_id, idx + 1, len(shard), key,
                )
                result_dict[key] = None
    finally:
        backend.unload()
        worker_logger.info("GPU-%d worker finished.", gpu_id)
