"""Historique spatio-temporel (x, y, t) de chaque piste."""
from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np

from core.behavior.geometry import body_height, center, distance
from core.types import Track


class TrackState:
    def __init__(self, track_id: int):
        self.track_id = track_id
        self.positions: deque[tuple[float, float, float]] = deque()
        self.heights: deque[float] = deque()
        self.keypoints: deque[tuple[np.ndarray, float]] = deque()
        self.last_seen = 0.0
        self.track: Optional[Track] = None

    def update(self, track: Track, t: float, history_s: float) -> None:
        cx, cy = center(track.bbox)
        self.positions.append((cx, cy, t))
        self.heights.append(body_height(track.bbox))
        if track.keypoints is not None:
            self.keypoints.append((track.keypoints, t))
        self.last_seen = t
        self.track = track
        while self.positions and t - self.positions[0][2] > history_s:
            self.positions.popleft()
            self.heights.popleft()
        while self.keypoints and t - self.keypoints[0][1] > history_s:
            self.keypoints.popleft()

    @property
    def height(self) -> float:
        return float(np.median(self.heights)) if self.heights else 1.0

    def speed(self, window_s: float = 0.5, min_span: float = 0.3) -> Optional[float]:
        """Vitesse du centre en hauteurs de corps par seconde, sur la dernière fenêtre."""
        if len(self.positions) < 2:
            return None
        t_end = self.positions[-1][2]
        pts = [p for p in self.positions if t_end - p[2] <= window_s + 1e-9]
        if len(pts) < 2 or pts[-1][2] - pts[0][2] < min_span:
            return None
        d = distance(pts[0][:2], pts[-1][:2])
        return d / (pts[-1][2] - pts[0][2]) / self.height


class TrackRegistry:
    def __init__(self, history_s: float = 2.0, ttl_s: float = 2.0):
        self.history_s, self.ttl_s = history_s, ttl_s
        self.states: dict[int, TrackState] = {}

    def update(self, tracks: list[Track], t: float) -> dict[int, TrackState]:
        for tr in tracks:
            st = self.states.get(tr.track_id)
            if st is None:
                st = self.states[tr.track_id] = TrackState(tr.track_id)
            st.update(tr, t, self.history_s)
        return self.states

    def active(self, t: float, max_age: float = 0.5) -> dict[int, TrackState]:
        return {k: s for k, s in self.states.items() if t - s.last_seen <= max_age}

    def purge(self, t: float) -> list[int]:
        dead = [k for k, s in self.states.items() if t - s.last_seen > self.ttl_s]
        for k in dead:
            del self.states[k]
        return dead

    def reset(self) -> None:
        self.states.clear()
