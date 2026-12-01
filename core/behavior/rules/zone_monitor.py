"""Intrusion (immédiate) et flânerie (temporisée) dans des polygones ROI."""
from __future__ import annotations

from dataclasses import dataclass

from shapely.geometry import Point, Polygon

from core.behavior.geometry import foot_point
from core.types import Event, EventType, Severity, Track, Zone


@dataclass
class _Stay:
    entered: float
    last_inside: float
    alerted: bool = False


class ZoneMonitor:
    def __init__(self, zones: list[Zone], grace_s: float = 1.0):
        self.grace_s = grace_s
        self._stays: dict[tuple[int, int], _Stay] = {}
        self.set_zones(zones)

    def set_zones(self, zones: list[Zone]) -> None:
        self.zones = [z for z in zones if len(z.points) >= 3]
        self._polys = [Polygon(z.points) for z in self.zones]
        self._stays.clear()

    def update(self, tracks: list[Track], t: float, frame_size: tuple[int, int]) -> list[Event]:
        w, h = frame_size
        events: list[Event] = []
        for tr in tracks:
            fx, fy = foot_point(tr.bbox)
            p = Point(fx / w, fy / h)
            for zi, (zone, poly) in enumerate(zip(self.zones, self._polys)):
                if not poly.covers(p):
                    continue
                key = (tr.track_id, zi)
                stay = self._stays.get(key)
                if stay is None or t - stay.last_inside > self.grace_s:
                    stay = self._stays[key] = _Stay(entered=t, last_inside=t)
                stay.last_inside = t
                if stay.alerted:
                    continue
                if zone.zone_type == "restricted":
                    stay.alerted = True
                    events.append(Event(EventType.INTRUSION, Severity.CRITICAL, tr.track_id,
                                        f"Intrusion dans la zone « {zone.name} »", bbox=tr.bbox))
                elif zone.zone_type == "loitering" and t - stay.entered >= zone.max_loiter_seconds:
                    stay.alerted = True
                    events.append(Event(EventType.LOITERING, Severity.WARNING, tr.track_id,
                                        f"Présence prolongée (> {zone.max_loiter_seconds:.0f} s) "
                                        f"dans la zone « {zone.name} »", bbox=tr.bbox))
        return events

    def forget(self, track_ids: list[int]) -> None:
        ids = set(track_ids)
        for key in [k for k in self._stays if k[0] in ids]:
            del self._stays[key]

    def reset(self) -> None:
        self._stays.clear()
