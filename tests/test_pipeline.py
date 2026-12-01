import numpy as np
from fixtures_pose import standing

from config.settings import Settings
from core.annotator import draw
from core.behavior.behavior_analyzer import BehaviorAnalyzer
from core.identity import IdentityResolver
from core.pipeline import Pipeline
from core.types import EventType, Identity, Zone

S = Settings(data_dir="/tmp/sivac_test")
FULL = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]


class FakeTracker:
    def track(self, frame):
        return [standing(1, dx=100)]

    def reset(self):
        pass


class CountingFaces:
    calls = 0

    def detect(self, frame):
        CountingFaces.calls += 1
        return []


class FakeRec:
    def identify(self, e):
        return Identity(None, "UNKNOWN", 0.0)


def make(zones):
    return Pipeline(FakeTracker(), CountingFaces(), IdentityResolver(FakeRec(), stride=5), BehaviorAnalyzer(S, zones))


def test_pipeline_end_to_end_intrusion():
    p = make([Zone(1, "Tout", "cam", FULL, "restricted")])
    frame = np.zeros((480, 640, 3), np.uint8)
    res = p.process(frame, 0.0, 0)
    assert [e.event_type for e in res.events] == [EventType.INTRUSION]
    assert res.frame.shape == frame.shape
    assert res.frame is not frame and res.frame.any()  # annoté sur une copie
    assert not frame.any()


def test_face_stride():
    CountingFaces.calls = 0
    p = make([])
    frame = np.zeros((480, 640, 3), np.uint8)
    for i in range(5):
        p.process(frame, i * 0.04, i)
    assert CountingFaces.calls == 1


def test_draw_handles_no_tracks():
    out = draw(np.zeros((10, 10, 3), np.uint8), [], {}, [], set(), False)
    assert out.shape == (10, 10, 3)
