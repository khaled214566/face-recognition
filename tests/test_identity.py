import numpy as np
import pytest

from core.detection.face_engine import FaceEngine, MultipleFacesError, NoFaceError
from core.identity import IdentityResolver
from core.types import FaceDetection, Identity, Track


class FakeRecognizer:
    def __init__(self, answers):
        self.answers = list(answers)

    def identify(self, emb):
        return self.answers.pop(0)


def face(cx, cy, s=20):
    return FaceDetection((cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2), np.zeros(512, np.float32))


A = Identity(1, "A", 0.8)
B = Identity(2, "B", 0.6)
U = Identity(None, "UNKNOWN", 0.1)


def test_face_assigned_to_containing_track():
    r = IdentityResolver(FakeRecognizer([A]), stride=1, window=7, unknown_after=5)
    tracks = [Track(1, (0, 0, 100, 300)), Track(2, (200, 0, 300, 300))]
    ids, _ = r.update(0, tracks, [face(250, 40)])
    assert 2 in ids and ids[2].name == "A"
    assert 1 not in ids


def test_face_in_lower_part_not_assigned():
    r = IdentityResolver(FakeRecognizer([A]), stride=1, window=7, unknown_after=5)
    ids, _ = r.update(0, [Track(1, (0, 0, 100, 300))], [face(50, 250)])
    assert ids == {}


def test_majority_vote():
    r = IdentityResolver(FakeRecognizer([A, A, B]), stride=1, window=7, unknown_after=5)
    t = [Track(1, (0, 0, 100, 300))]
    for i in range(3):
        ids, _ = r.update(i, t, [face(50, 40)])
    assert ids[1].name == "A" and ids[1].score == pytest.approx(0.8)


def test_unknown_reported_once_after_n():
    r = IdentityResolver(FakeRecognizer([U] * 6), stride=1, window=7, unknown_after=5)
    t = [Track(1, (0, 0, 100, 300))]
    reported = []
    for i in range(6):
        _, unk = r.update(i, t, [face(50, 40)])
        reported += unk
    assert reported == [1]


def test_stride_and_forget():
    r = IdentityResolver(FakeRecognizer([A]), stride=5, window=7, unknown_after=5)
    assert r.should_run(0) and not r.should_run(3) and r.should_run(5)
    r.update(0, [Track(1, (0, 0, 100, 300))], [face(50, 40)])
    r.forget([1])
    ids, _ = r.update(1, [Track(1, (0, 0, 100, 300))], [])
    assert ids == {}


class _FakeApp:
    def __init__(self, n):
        self.n = n

    def get(self, img):
        class F:
            bbox = np.array([0, 0, 10, 10])
            normed_embedding = np.ones(512, np.float32)
            det_score = 0.9
        return [F() for _ in range(self.n)]


def test_extract_single_embedding_rejects():
    img = np.zeros((50, 50, 3), np.uint8)
    with pytest.raises(NoFaceError):
        FaceEngine.from_app(_FakeApp(0)).extract_single_embedding(img)
    with pytest.raises(MultipleFacesError):
        FaceEngine.from_app(_FakeApp(2)).extract_single_embedding(img)
    emb = FaceEngine.from_app(_FakeApp(1)).extract_single_embedding(img)
    assert emb.shape == (512,)
