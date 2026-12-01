import time

import numpy as np

from core.capture.stream_reader import StreamReader
from core.capture.video_file_reader import VideoFileReader
from core.capture import open_source


class FakeCap:
    """Fausse capture : renvoie `n` images puis simule une coupure."""

    def __init__(self, n=3, fps=25.0):
        self.n, self.i, self.fps = n, 0, fps

    def isOpened(self):
        return True

    def read(self):
        if self.i < self.n:
            self.i += 1
            return True, np.full((4, 4, 3), self.i, np.uint8)
        return False, None

    def get(self, prop):
        import cv2
        return {cv2.CAP_PROP_FPS: self.fps, cv2.CAP_PROP_FRAME_COUNT: self.n}.get(prop, 0)

    def release(self):
        pass


def test_stream_reconnects_after_drop():
    calls = []

    def factory(src):
        calls.append(src)
        return FakeCap(n=2)

    r = StreamReader("rtsp://cam", capture_factory=factory, max_backoff_s=0.05, initial_backoff_s=0.01)
    r.start()
    try:
        deadline = time.time() + 2
        while len(calls) < 3 and time.time() < deadline:
            time.sleep(0.01)
        assert len(calls) >= 3  # reconnexions successives
        frame = None
        while frame is None and time.time() < deadline + 1:
            frame, _ = r.read()
            time.sleep(0.005)
        assert frame is not None
    finally:
        r.stop()
    assert r.status == "stopped"


def test_file_reader_no_skip():
    rd = VideoFileReader("x.mp4", capture_factory=lambda p: FakeCap(n=5, fps=10.0))
    items = list(rd.frames())
    assert len(items) == 5
    ts = [t for _, t in items]
    assert ts == sorted(ts) and ts[1] == 0.1
    assert rd.fps == 10.0 and rd.is_live is False


def test_open_source_dispatch():
    assert isinstance(open_source("0", capture_factory=lambda s: FakeCap()), StreamReader)
    assert isinstance(open_source("rtsp://a/b", capture_factory=lambda s: FakeCap()), StreamReader)
    assert isinstance(open_source("video.mp4", capture_factory=lambda s: FakeCap()), VideoFileReader)
