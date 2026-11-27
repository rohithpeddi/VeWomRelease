from types import SimpleNamespace

import numpy as np
import pytest

from evaluation.tools import video_loading


class _FakeCapture:
    def __init__(self, raw_count=5, opened=True, fail_retrieve_at=None):
        self.raw_count = raw_count
        self.opened = opened
        self.fail_retrieve_at = fail_retrieve_at
        self.current = -1
        self.released = False

    def isOpened(self):
        return self.opened

    def get(self, _prop):
        return self.raw_count

    def grab(self):
        self.current += 1
        return self.current < self.raw_count

    def retrieve(self):
        if self.current == self.fail_retrieve_at:
            return False, None
        return True, np.full((1, 1, 3), self.current, dtype=np.uint8)

    def release(self):
        self.released = True


def _install_cv2(monkeypatch, capture):
    fake_cv2 = SimpleNamespace(
        CAP_PROP_FRAME_COUNT=7,
        COLOR_BGR2RGB=8,
        VideoCapture=lambda _path: capture,
        cvtColor=lambda frame, _conversion: frame,
    )
    monkeypatch.setitem(__import__("sys").modules, "cv2", fake_cv2)


def _values(frames):
    return [int(frame[0, 0, 0]) for frame in frames]


def test_opencv_open_failure_uses_imageio(monkeypatch):
    capture = _FakeCapture(opened=False)
    _install_cv2(monkeypatch, capture)
    fallback = [np.full((1, 1, 3), i, dtype=np.uint8) for i in range(5)]
    monkeypatch.setattr(video_loading.iio, "imiter", lambda _path: iter(fallback))

    frames = video_loading.load_video_frames("broken.mp4", frame_interval=2)

    assert _values(frames) == [0, 2, 4]
    assert capture.released


def test_missing_sampled_retrieve_restarts_instead_of_shifting(monkeypatch):
    capture = _FakeCapture(raw_count=5, fail_retrieve_at=2)
    _install_cv2(monkeypatch, capture)
    fallback = [np.full((1, 1, 3), i, dtype=np.uint8) for i in range(5)]
    monkeypatch.setattr(video_loading.iio, "imiter", lambda _path: iter(fallback))

    frames = video_loading.load_video_frames("partial.mp4", frame_interval=2)

    # A compacted OpenCV result would be [0, 4] and downstream code would
    # mislabel 4 as native index 2.  Full fallback preserves [0, 2, 4].
    assert _values(frames) == [0, 2, 4]
    assert capture.released


def test_successful_opencv_decode_does_not_call_fallback(monkeypatch):
    capture = _FakeCapture(raw_count=5)
    _install_cv2(monkeypatch, capture)

    def unexpected(_path):
        raise AssertionError("imageio fallback should not run")

    monkeypatch.setattr(video_loading.iio, "imiter", unexpected)
    frames = video_loading.load_video_frames("ok.mp4", frame_interval=2)
    assert _values(frames) == [0, 2, 4]


def test_both_decoders_fail_reports_both_causes(monkeypatch):
    capture = _FakeCapture(opened=False)
    _install_cv2(monkeypatch, capture)

    def fail_imageio(_path):
        raise ValueError("bad container")

    monkeypatch.setattr(video_loading.iio, "imiter", fail_imageio)
    with pytest.raises(RuntimeError, match="OpenCV:.*imageio: bad container"):
        video_loading.load_video_frames("bad.mp4", frame_interval=1)
