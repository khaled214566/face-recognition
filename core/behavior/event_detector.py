"""Génération d'événements typés avec délai anti-répétition par (piste, type)."""
from __future__ import annotations

from core.types import Event


class EventDetector:
    def __init__(self, cooldown_s: float = 10.0):
        self.cooldown_s = cooldown_s
        self._last: dict[tuple, float] = {}

    def filter(self, events: list[Event], t: float) -> list[Event]:
        out = []
        for ev in events:
            key = (ev.track_id, ev.event_type)
            last = self._last.get(key)
            if last is not None and t - last < self.cooldown_s:
                continue
            self._last[key] = t
            out.append(ev)
        return out

    def reset(self) -> None:
        self._last.clear()
