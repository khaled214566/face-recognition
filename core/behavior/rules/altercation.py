"""Altercation physique : proxémie critique + agitation des poignets / des centres."""
from __future__ import annotations

import math
from collections import deque
from itertools import combinations
from typing import Any, Optional

import numpy as np

from core.behavior.geometry import center
from core.behavior.track_state import TrackState
from core.detection.pose_estimator import L_WRIST, R_WRIST
from core.types import Event, EventType, Severity


def wrist_speed(st: TrackState, conf: float) -> Optional[float]:
    """Vitesse max des poignets entre les deux derniers squelettes, en hauteurs/s."""
    if len(st.keypoints) < 2:
        return None
    (k0, t0), (k1, t1) = st.keypoints[-2], st.keypoints[-1]
    dt = t1 - t0
    if dt <= 0:
        return None
    speeds = [
        math.dist(k0[w, :2], k1[w, :2]) / dt / st.height
        for w in (L_WRIST, R_WRIST)
        if k0[w, 2] >= conf and k1[w, 2] >= conf
    ]
    return max(speeds) if speeds else None


MIN_STEP_H = 0.05  # en dessous de 5 % de la hauteur : bruit de détection, ignoré


def direction_reversals(st: TrackState, window_s: float) -> int:
    if len(st.positions) < 3:
        return 0
    t_end = st.positions[-1][2]
    xs = [p[0] for p in st.positions if t_end - p[2] <= window_s]
    steps = np.diff(xs)
    steps = steps[np.abs(steps) >= MIN_STEP_H * st.height]
    dx = np.sign(steps)
    return int(np.sum(dx[1:] != dx[:-1])) if len(dx) > 1 else 0


class AltercationDetector:
    def __init__(self, settings: Any):
        self.s = settings
        self._samples: dict[tuple[int, int], deque[tuple[float, bool]]] = {}
        self._fired: set[tuple[int, int]] = set()

    def _agitated(self, st: TrackState) -> bool:
        ws = wrist_speed(st, self.s.kp_conf)
        if ws is not None and ws > self.s.violence_wrist_speed:
            return True
        return direction_reversals(st, self.s.violence_window_s) >= 2

    def update(self, states: dict[int, TrackState], t: float) -> list[Event]:
        s, events = self.s, []
        current = {k: v for k, v in states.items() if v.last_seen == t and v.track is not None}
        close_pairs = set()
        for a, b in combinations(sorted(current), 2):
            sa, sb = current[a], current[b]
            h = (sa.height + sb.height) / 2
            if math.dist(center(sa.track.bbox), center(sb.track.bbox)) >= s.violence_distance * h:
                continue
            key = (a, b)
            close_pairs.add(key)
            buf = self._samples.setdefault(key, deque())
            buf.append((t, self._agitated(sa) or self._agitated(sb)))
            while buf and t - buf[0][0] > s.violence_window_s + 1e-9:
                buf.popleft()
            span = buf[-1][0] - buf[0][0]
            ratio = sum(1 for _, ag in buf if ag) / len(buf)
            if key not in self._fired and span >= 0.9 * s.violence_window_s and ratio >= s.violence_ratio:
                self._fired.add(key)
                events.append(Event(
                    EventType.VIOLENCE, Severity.CRITICAL, a,
                    f"Altercation physique probable entre #{a} et #{b}", bbox=sa.track.bbox,
                ))
        for key in [k for k in self._samples if k not in close_pairs]:
            del self._samples[key]
            self._fired.discard(key)
        return events

    def forget(self, track_ids: list[int]) -> None:
        ids = set(track_ids)
        for key in [k for k in self._samples if k[0] in ids or k[1] in ids]:
            del self._samples[key]
        self._fired = {k for k in self._fired if k[0] not in ids and k[1] not in ids}
