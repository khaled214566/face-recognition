"""Fonctions géométriques élémentaires utilisées par les règles."""
from __future__ import annotations

import math
from typing import Sequence

from core.types import BBox


def angle(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    """Angle ABC en degrés (sommet en b)."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 == 0 or n2 == 0:
        return 180.0
    cos = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cos))


def body_height(bbox: BBox) -> float:
    return max(1.0, bbox[3] - bbox[1])


def center(bbox: BBox) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)


def foot_point(bbox: BBox) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2, bbox[3])


def distance(p: Sequence[float], q: Sequence[float]) -> float:
    return math.hypot(p[0] - q[0], p[1] - q[1])
