"""Types du domaine partagés par toutes les couches (aucune dépendance GUI)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

import numpy as np

BBox = tuple[float, float, float, float]  # x1, y1, x2, y2 en pixels


class EventType(str, Enum):
    VIOLENCE = "VIOLENCE"
    INTRUSION = "INTRUSION"
    LOITERING = "LOITERING"
    RUNNING = "RUNNING"
    CROUCHING = "CROUCHING"
    THREATENING_GESTURE = "THREATENING_GESTURE"
    UNKNOWN_PERSON = "UNKNOWN_PERSON"


class Severity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"

    @property
    def rank(self) -> int:
        return {"INFO": 0, "WARNING": 1, "CRITICAL": 2}[self.value]


@dataclass
class Track:
    track_id: int
    bbox: BBox
    keypoints: Optional[np.ndarray] = None  # (17, 3) : x, y, confiance
    confidence: float = 1.0


@dataclass
class FaceDetection:
    bbox: BBox
    embedding: np.ndarray
    det_score: float = 1.0


@dataclass
class Identity:
    person_id: Optional[int]
    name: str
    score: float

    @property
    def known(self) -> bool:
        return self.person_id is not None


UNKNOWN = "UNKNOWN"


@dataclass
class Zone:
    id: Optional[int]
    name: str
    camera_id: str
    points: list[tuple[float, float]]  # normalisés 0-1
    zone_type: str  # "restricted" | "loitering"
    max_loiter_seconds: float = 10.0


@dataclass
class Event:
    event_type: EventType
    severity: Severity
    track_id: Optional[int]
    description: str
    timestamp: datetime = field(default_factory=datetime.now)
    person_id: Optional[int] = None
    bbox: Optional[BBox] = None


@dataclass
class FrameResult:
    frame: np.ndarray
    tracks: list[Track]
    identities: dict[int, Identity]
    events: list[Event]
    fps: float
