import pytest

from core.behavior.geometry import angle
from core.behavior.rules.zone_monitor import ZoneMonitor
from core.behavior.track_state import TrackRegistry
from core.types import EventType, Track, Zone

FRAME = (640, 480)
# zone couvrant la moitié gauche de l'image
LEFT = [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)]


def inside(tid=1, scale=1.0):
    # pieds en (100, 400) * scale
    return Track(tid, (80 * scale, 200 * scale, 120 * scale, 400 * scale))


def outside(tid=1):
    return Track(tid, (480, 200, 520, 400))


def feed(zm, track_fn, t0, t1, step=0.2):
    """Envoie des images continues de t0 à t1 (exclu) ; renvoie les événements."""
    evs, t = [], t0
    while t < t1 - 1e-9:
        evs += zm.update([track_fn()] if track_fn else [], round(t, 3), FRAME)
        t += step
    return evs


def types(evs):
    return [e.event_type for e in evs]


def test_intrusion_once_per_stay():
    zm = ZoneMonitor([Zone(1, "Interdit", "cam", LEFT, "restricted")], grace_s=1.0)
    assert types(zm.update([inside()], 0.0, FRAME)) == [EventType.INTRUSION]
    assert zm.update([inside()], 0.5, FRAME) == []
    zm.update([outside()], 3.0, FRAME)  # sort au-delà de la tolérance
    zm.update([outside()], 5.0, FRAME)
    assert types(zm.update([inside()], 6.0, FRAME)) == [EventType.INTRUSION]


def test_loitering_after_threshold():
    zm = ZoneMonitor([Zone(1, "Hall", "cam", LEFT, "loitering", 10.0)], grace_s=1.0)
    assert feed(zm, inside, 0.0, 10.0) == []
    assert types(feed(zm, inside, 10.0, 10.5)) == [EventType.LOITERING]
    assert feed(zm, inside, 10.5, 12.0) == []


def test_grace_period():
    zm = ZoneMonitor([Zone(1, "Hall", "cam", LEFT, "loitering", 10.0)], grace_s=1.0)
    feed(zm, inside, 0.0, 5.0)
    feed(zm, outside, 5.0, 5.6)             # sortie brève (< 1 s)
    assert feed(zm, inside, 5.6, 9.9) == []
    assert types(feed(zm, inside, 9.9, 10.4)) == [EventType.LOITERING]


def test_occlusion_counts_as_grace():
    zm = ZoneMonitor([Zone(1, "Hall", "cam", LEFT, "loitering", 10.0)], grace_s=1.0)
    feed(zm, inside, 0.0, 3.0)
    feed(zm, None, 3.0, 3.6)                # piste momentanément absente
    assert types(feed(zm, inside, 3.6, 10.4)) == [EventType.LOITERING]


def test_normalized_points_scale():
    z = [Zone(1, "Interdit", "cam", LEFT, "restricted")]
    a = ZoneMonitor(z, 1.0).update([inside()], 0.0, (640, 480))
    b = ZoneMonitor(z, 1.0).update([inside(scale=2.0)], 0.0, (1280, 960))
    assert types(a) == types(b) == [EventType.INTRUSION]


def test_registry_purges_stale_tracks():
    reg = TrackRegistry(history_s=2.0, ttl_s=2.0)
    reg.update([inside(1)], 0.0)
    reg.update([inside(2)], 1.0)
    assert reg.purge(1.5) == []
    assert reg.purge(2.5) == [1]
    assert set(reg.states) == {2}

    zm = ZoneMonitor([Zone(1, "Hall", "cam", LEFT, "loitering", 10.0)], grace_s=1.0)
    feed(zm, inside, 0.0, 6.0)
    zm.forget([1])
    assert feed(zm, inside, 6.0, 12.0) == []  # chrono remis à zéro par forget


def test_track_speed_in_body_heights():
    reg = TrackRegistry(history_s=2.0, ttl_s=2.0)
    for i in range(11):  # 200 px/s, hauteur 100 px -> 2 h/s
        x = 20 * i
        reg.update([Track(1, (x, 0, x + 40, 100))], i * 0.1)
    assert reg.states[1].speed() == pytest.approx(2.0, rel=0.05)


def test_angle():
    assert angle((1, 0), (0, 0), (0, 1)) == pytest.approx(90.0)
    assert angle((1, 0), (0, 0), (-1, 0)) == pytest.approx(180.0)
