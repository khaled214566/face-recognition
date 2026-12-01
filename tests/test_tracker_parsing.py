from types import SimpleNamespace

import numpy as np

from core.detection.person_tracker import tracks_from_result
from core.detection.pose_estimator import keypoints_from_result


def _result(with_kp=True):
    boxes = SimpleNamespace(
        xyxy=np.array([[0, 0, 50, 150], [100, 0, 150, 150]], np.float32),
        id=np.array([7, np.nan], np.float32),
        conf=np.array([0.9, 0.8], np.float32),
    )
    kp = SimpleNamespace(data=np.random.rand(2, 17, 3).astype(np.float32)) if with_kp else None
    return SimpleNamespace(boxes=boxes, keypoints=kp)


def test_tracks_from_result_skips_boxes_without_id():
    tracks = tracks_from_result(_result())
    assert len(tracks) == 1
    t = tracks[0]
    assert t.track_id == 7 and t.bbox == (0.0, 0.0, 50.0, 150.0)
    assert t.keypoints.shape == (17, 3)
    assert abs(t.confidence - 0.9) < 1e-6


def test_no_ids_at_all():
    r = _result()
    r.boxes.id = None
    assert tracks_from_result(r) == []


def test_keypoints_missing():
    assert keypoints_from_result(_result(with_kp=False)) == [None, None]
