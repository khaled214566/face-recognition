"""Coordinateur de l'analyse comportementale."""
from __future__ import annotations

from typing import Any

from core.behavior.event_detector import EventDetector
from core.behavior.rules.altercation import AltercationDetector
from core.behavior.rules.motion_kinematics import MotionKinematics
from core.behavior.rules.zone_monitor import ZoneMonitor
from core.behavior.track_state import TrackRegistry
from core.types import Event, EventType, Identity, Severity, Track, Zone


class BehaviorAnalyzer:
    def __init__(self, settings: Any, zones: list[Zone]):
        self.s = settings
        self.registry = TrackRegistry(settings.history_s, settings.track_ttl_s)
        self.zones = ZoneMonitor(zones, settings.loiter_grace_s)
        self.kinematics = MotionKinematics(settings)
        self.altercation = AltercationDetector(settings)
        self.detector = EventDetector(settings.event_cooldown_s)
        self.last_purged: list[int] = []

    def set_zones(self, zones: list[Zone]) -> None:
        self.zones.set_zones(zones)

    def analyze(
        self,
        tracks: list[Track],
        t: float,
        frame_size: tuple[int, int],
        identities: dict[int, Identity],
        unknown_ids: list[int],
    ) -> list[Event]:
        states = self.registry.update(tracks, t)
        self.last_purged = self.registry.purge(t)
        if self.last_purged:
            for rule in (self.zones, self.kinematics, self.altercation):
                rule.forget(self.last_purged)

        events: list[Event] = []
        events += self.zones.update(tracks, t, frame_size)
        events += self.kinematics.update(states, t)
        events += self.altercation.update(states, t)
        bboxes = {tr.track_id: tr.bbox for tr in tracks}
        for tid in unknown_ids:
            events.append(Event(EventType.UNKNOWN_PERSON, Severity.INFO, tid,
                                f"Personne non répertoriée (piste #{tid})", bbox=bboxes.get(tid)))

        for ev in events:
            ident = identities.get(ev.track_id) if ev.track_id is not None else None
            if ident is not None and ident.known:
                ev.person_id = ident.person_id
                ev.description = f"{ident.name} — {ev.description}"
        return self.detector.filter(events, t)

    def reset(self) -> None:
        self.registry.reset()
        self.zones.reset()
        self.kinematics = MotionKinematics(self.s)
        self.altercation = AltercationDetector(self.s)
        self.detector.reset()
