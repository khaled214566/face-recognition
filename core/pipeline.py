"""Pipeline global : suivi + pose → visages → règles → événements → annotation."""
from __future__ import annotations

import time
from collections import deque
from typing import Any, Optional

import numpy as np

from core.annotator import draw
from core.behavior.behavior_analyzer import BehaviorAnalyzer
from core.identity import IdentityResolver
from core.types import FrameResult, Zone

ALERT_HIGHLIGHT_S = 3.0


class Pipeline:
    def __init__(
        self,
        tracker: Any,
        face_engine: Any,
        resolver: IdentityResolver,
        analyzer: BehaviorAnalyzer,
        zones: Optional[list[Zone]] = None,
        kp_conf: float = 0.5,
    ):
        self.tracker, self.face_engine = tracker, face_engine
        self.resolver, self.analyzer = resolver, analyzer
        self.kp_conf = kp_conf
        self._zones: list[Zone] = []
        self._alerts: dict[int, float] = {}  # track_id -> fin de surbrillance
        self._durations: deque[float] = deque(maxlen=30)
        self.set_zones(zones if zones is not None else analyzer.zones.zones)

    def set_zones(self, zones: list[Zone]) -> None:
        self._zones = list(zones)
        self.analyzer.set_zones(self._zones)

    @property
    def zones(self) -> list[Zone]:
        return self._zones

    def process(self, frame: np.ndarray, t: float, frame_index: int) -> FrameResult:
        start = time.perf_counter()
        tracks = self.tracker.track(frame)
        faces = self.face_engine.detect(frame) if tracks and self.resolver.should_run(frame_index) else []
        identities, unknown = self.resolver.update(frame_index, tracks, faces)
        events = self.analyzer.analyze(tracks, t, (frame.shape[1], frame.shape[0]), identities, unknown)
        if self.analyzer.last_purged:
            self.resolver.forget(self.analyzer.last_purged)

        for ev in events:
            if ev.track_id is not None:
                self._alerts[ev.track_id] = t + ALERT_HIGHLIGHT_S
        self._alerts = {k: v for k, v in self._alerts.items() if v > t}
        blink = int(t * 4) % 2 == 0
        annotated = draw(frame, tracks, identities, self._zones, set(self._alerts), blink, self.kp_conf)

        self._durations.append(time.perf_counter() - start)
        fps = len(self._durations) / sum(self._durations) if sum(self._durations) > 0 else 0.0
        return FrameResult(annotated, tracks, identities, events, fps)

    def reset(self) -> None:
        self.tracker.reset()
        self.resolver.reset()
        self.analyzer.reset()
        self._alerts.clear()
        self._durations.clear()
