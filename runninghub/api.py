"""
Small typed client around the RunningHub OpenAPI v2 surface used by the
Wan-2.7 video-extend pipeline.

Exposes four operations:
    upload_video(path)               -- multipart upload -> remote URL
    submit_wan27_extend(payload)     -- POST extend task  -> task_id
    poll_task(task_id, ...)          -- block until SUCCESS/FAILED -> result
    download(url, dst)               -- stream a remote file to disk

RunningHub wraps every JSON response in an envelope:
    {"code": 0, "msg": "success", "data": {...}}

`_unwrap` raises on non-zero code and returns the `data` payload. All four
operations therefore return RunningHub's `data` dict directly.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Callable

import requests

from paths import (
    API_KEY_ENV, BASE_URL, PIXVERSE_EXTEND_PATH, QUERY_PATH, UPLOAD_PATH,
    WAN27_EXTEND_PATH,
)

# ----- retry knobs (used by all HTTP calls below) ------------------------- #
RETRY_MAX_ATTEMPTS = 5
RETRY_BASE_DELAY_S = 2.0                              # 2, 4, 8, 16, 32s
RETRY_STATUSES     = (429, 500, 502, 503, 504)
RETRY_EXCEPTIONS   = (
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
)


def _with_retries(call: Callable[[], requests.Response],
                  what: str = "HTTP call") -> requests.Response:
    """
    Invoke `call()` (which must perform a single HTTP request and return
    the Response) up to RETRY_MAX_ATTEMPTS times, with exponential backoff
    on transient failures: ConnectionError / Timeout / chunked-encoding
    aborts, and HTTP statuses in RETRY_STATUSES.

    Returns the first non-retryable response, or re-raises the last
    exception if every attempt failed.
    """
    last_exc: Exception | None = None
    for attempt in range(RETRY_MAX_ATTEMPTS):
        try:
            resp = call()
            if (resp.status_code in RETRY_STATUSES
                    and attempt < RETRY_MAX_ATTEMPTS - 1):
                time.sleep(RETRY_BASE_DELAY_S * (2 ** attempt))
                continue
            return resp
        except RETRY_EXCEPTIONS as e:
            last_exc = e
            if attempt == RETRY_MAX_ATTEMPTS - 1:
                raise
            time.sleep(RETRY_BASE_DELAY_S * (2 ** attempt))
    # Unreachable: either returned a response or re-raised.
    raise RunningHubError(f"{what} exhausted retries; last={last_exc!r}")


# --------------------------------------------------------------------------- #
class RunningHubError(RuntimeError):
    """Raised when an API call returns a non-zero `code` or a network error."""


def _api_key() -> str:
    key = os.environ.get(API_KEY_ENV)
    if not key:
        raise RunningHubError(
            f"Environment variable {API_KEY_ENV} is not set.\n"
            f"  PowerShell:  $env:{API_KEY_ENV} = '<your_api_key>'\n"
            f"  bash:        export {API_KEY_ENV}=<your_api_key>"
        )
    return key


def _headers(json_body: bool = True) -> dict:
    h = {"Authorization": f"Bearer {_api_key()}"}
    if json_body:
        h["Content-Type"] = "application/json"
    return h


def _unwrap(resp: requests.Response) -> Any:
    """Parse the {code, msg, data} envelope; raise on error."""
    try:
        body = resp.json()
    except ValueError:
        raise RunningHubError(
            f"Non-JSON response (HTTP {resp.status_code}): {resp.text[:300]}"
        )
    code = body.get("code")
    if code not in (0, "0", None):
        raise RunningHubError(
            f"API error code={code} msg={body.get('msg')!r}  body={body}"
        )
    return body.get("data", body)


# --------------------------------------------------------------------------- #
def upload_video(path: Path, timeout: float = 300.0) -> dict:
    """
    Multipart-upload a local video file. Returns the `data` dict from the
    API response, which contains a `download_url` field (or similar) to be
    passed as `videoUrl` to downstream endpoints.

    The file is read into memory once so the retry helper can replay the
    same payload on each attempt (an open file handle would be consumed by
    the first failed POST).
    """
    path = Path(path)
    if not path.is_file():
        raise RunningHubError(f"Upload source does not exist: {path}")

    url = f"{BASE_URL.rstrip('/')}{UPLOAD_PATH}"
    payload = path.read_bytes()

    def _do():
        files = {"file": (path.name, payload, "video/mp4")}
        return requests.post(url, headers=_headers(json_body=False),
                             files=files, timeout=timeout)

    resp = _with_retries(_do, what=f"upload {path.name}")
    return _unwrap(resp)


def extract_video_url(upload_data: dict) -> str:
    """Find the public URL inside an upload response (field name varies)."""
    for key in ("download_url", "downloadUrl", "url", "fileUrl", "file_url"):
        v = upload_data.get(key)
        if isinstance(v, str) and v.startswith("http"):
            return v
    raise RunningHubError(
        f"No URL field found in upload response. data={upload_data}"
    )


# --------------------------------------------------------------------------- #
def _submit_extend(path: str, payload: dict, what: str,
                   timeout: float = 60.0) -> str:
    """POST a video-extend job to `path` and return the `taskId`.

    Shared by submit_wan27_extend / submit_pixverse_extend: the two models
    differ only in endpoint path and payload shape (built by the caller).
    """
    url = f"{BASE_URL.rstrip('/')}{path}"
    resp = _with_retries(
        lambda: requests.post(url, headers=_headers(), json=payload,
                              timeout=timeout),
        what=what,
    )
    data = _unwrap(resp)
    task_id = data.get("taskId") or data.get("task_id")
    if not task_id:
        raise RunningHubError(f"No taskId in submit response: {data}")
    return task_id


def submit_wan27_extend(payload: dict, timeout: float = 60.0) -> str:
    """Submit a Wan-2.7 video-extend job. Returns the `taskId`."""
    return _submit_extend(WAN27_EXTEND_PATH, payload,
                          "submit_wan27_extend", timeout)


def submit_pixverse_extend(payload: dict, timeout: float = 60.0) -> str:
    """Submit a PixVerse V6 video-extend job. Returns the `taskId`."""
    return _submit_extend(PIXVERSE_EXTEND_PATH, payload,
                          "submit_pixverse_extend", timeout)


# --------------------------------------------------------------------------- #
TERMINAL = {"SUCCESS", "FAILED", "CANCELED", "CANCELLED"}


def query_task(task_id: str, timeout: float = 30.0) -> dict:
    """One-shot status check. Returns the `data` dict (status, results, ...)."""
    url = f"{BASE_URL.rstrip('/')}{QUERY_PATH}"
    resp = _with_retries(
        lambda: requests.post(url, headers=_headers(),
                              json={"taskId": task_id}, timeout=timeout),
        what=f"query_task {task_id}",
    )
    return _unwrap(resp)


def poll_task(task_id: str, interval: float = 10.0, max_wait_s: float = 900.0,
              on_status=None) -> dict:
    """
    Poll until the task reaches a terminal state or `max_wait_s` elapses.
    `on_status(status, elapsed_s, data)` is called every poll for logging.
    Returns the final `data` dict; raises if FAILED or timed out.
    """
    start = time.time()
    while True:
        data = query_task(task_id)
        status = (data.get("status") or "").upper()
        elapsed = time.time() - start
        if on_status:
            on_status(status, elapsed, data)
        if status == "SUCCESS":
            return data
        if status in TERMINAL:
            raise RunningHubError(
                f"Task {task_id} ended with status={status}  "
                f"errorCode={data.get('errorCode')!r}  "
                f"errorMessage={data.get('errorMessage')!r}  "
                f"failedReason={data.get('failedReason')!r}"
            )
        if elapsed >= max_wait_s:
            raise RunningHubError(
                f"Task {task_id} timed out after {elapsed:.0f}s "
                f"(last status={status!r})"
            )
        time.sleep(interval)


def first_output_url(result_data: dict) -> str:
    """Pull the first generated video URL out of a SUCCESS result."""
    results = result_data.get("results") or []
    if not results:
        raise RunningHubError(f"SUCCESS result has empty `results`: {result_data}")
    url = results[0].get("url") or results[0].get("fileUrl")
    if not url:
        raise RunningHubError(f"No url on results[0]: {results[0]}")
    return url


# --------------------------------------------------------------------------- #
def download(url: str, dst: Path, timeout: float = 600.0,
             chunk_size: int = 1 << 16) -> int:
    """
    Stream a remote file to `dst`. Returns bytes written.

    Retries the whole download from scratch on transient network failures
    or 5xx responses; partial bytes from a failed attempt are discarded.
    """
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)

    def _do_get():
        return requests.get(url, stream=True, timeout=timeout)

    last_exc: Exception | None = None
    for attempt in range(RETRY_MAX_ATTEMPTS):
        try:
            with _do_get() as resp:
                if (resp.status_code in RETRY_STATUSES
                        and attempt < RETRY_MAX_ATTEMPTS - 1):
                    time.sleep(RETRY_BASE_DELAY_S * (2 ** attempt))
                    continue
                resp.raise_for_status()
                total = 0
                with dst.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        total += len(chunk)
                return total
        except RETRY_EXCEPTIONS as e:
            last_exc = e
            if attempt == RETRY_MAX_ATTEMPTS - 1:
                raise
            time.sleep(RETRY_BASE_DELAY_S * (2 ** attempt))
    raise RunningHubError(f"download exhausted retries; last={last_exc!r}")
