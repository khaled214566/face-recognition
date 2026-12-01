"""Extraction des 17 points clés COCO depuis un résultat YOLOv8-Pose.

Ordre COCO : 0 nez, 1-2 yeux, 3-4 oreilles, 5-6 épaules, 7-8 coudes, 9-10 poignets,
11-12 hanches, 13-14 genoux, 15-16 chevilles (gauche puis droite).
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

NOSE, L_EYE, R_EYE = 0, 1, 2
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16

SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4),
]


def to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        x = x.numpy()
    return np.asarray(x)


def keypoints_from_result(result: Any) -> list[Optional[np.ndarray]]:
    n = len(to_numpy(result.boxes.xyxy)) if result.boxes is not None else 0
    kp = getattr(result, "keypoints", None)
    if kp is None or getattr(kp, "data", None) is None:
        return [None] * n
    data = to_numpy(kp.data).astype(np.float32)
    if data.ndim != 3 or data.shape[0] != n:
        return [None] * n
    if data.shape[2] == 2:  # pas de confiance fournie
        data = np.concatenate([data, np.ones((*data.shape[:2], 1), np.float32)], axis=2)
    return [data[i] for i in range(n)]
