"""Détection de personnes + suivi ByteTrack (Ultralytics YOLOv8-Pose)."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

from core.detection.pose_estimator import keypoints_from_result, to_numpy
from core.types import Track

log = logging.getLogger(__name__)


def tracks_from_result(result: Any) -> list[Track]:
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return []
    xyxy = to_numpy(boxes.xyxy)
    ids = to_numpy(boxes.id)
    conf = to_numpy(boxes.conf) if boxes.conf is not None else np.ones(len(xyxy))
    kps = keypoints_from_result(result)
    out = []
    for i in range(len(xyxy)):
        if np.isnan(ids[i]):
            continue
        x1, y1, x2, y2 = (float(v) for v in xyxy[i])
        out.append(Track(int(ids[i]), (x1, y1, x2, y2), kps[i], float(conf[i])))
    return out


def _device(device: str) -> Any:
    if device != "auto":
        return device
    try:
        import torch
        return 0 if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


class PersonTracker:
    """Un seul passage réseau : boîtes + Track IDs ByteTrack + 17 keypoints."""

    def __init__(self, settings: Any):
        from ultralytics import YOLO

        model_path = settings.models_dir / settings.pose_model
        weights = str(model_path) if model_path.exists() else settings.pose_model
        self.model = YOLO(weights)
        self.device = _device(settings.device)
        log.info("YOLO %s sur %s", weights, self.device)

    def track(self, frame: np.ndarray) -> list[Track]:
        results = self.model.track(
            frame, persist=True, tracker="bytetrack.yaml", classes=[0], verbose=False, device=self.device
        )
        return tracks_from_result(results[0]) if results else []

    def reset(self) -> None:
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and getattr(predictor, "trackers", None):
            for t in predictor.trackers:
                t.reset()
