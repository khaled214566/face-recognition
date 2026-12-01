from fixtures_pose import standing

from config.settings import Settings
from core.behavior.rules.altercation import AltercationDetector
from core.behavior.track_state import TrackRegistry
from core.types import EventType

S = Settings(data_dir="/tmp/sivac_test")


def flailing(tid, dx, t, amp=40):
    tr = standing(tid, dx=dx)
    sign = 1 if int(round(t * 10)) % 2 == 0 else -1
    tr.keypoints[9, 0] += sign * amp   # poignet gauche
    tr.keypoints[10, 0] -= sign * amp  # poignet droit
    return tr


def run(frames_fn, duration, step=0.1):
    reg, det = TrackRegistry(S.history_s, S.track_ttl_s), AltercationDetector(S)
    evs, t = [], 0.0
    while t <= duration + 1e-9:
        reg.update(frames_fn(t), t)
        evs += det.update(reg.states, t)
        t = round(t + step, 3)
    return evs


def test_fight_detected():
    evs = run(lambda t: [flailing(1, 0, t), flailing(2, 60, t)], 1.5)
    assert [e.event_type for e in evs] == [EventType.VIOLENCE]
    assert evs[0].track_id == 1 and "#2" in evs[0].description


def test_close_but_calm_no_violence():
    assert run(lambda t: [standing(1), standing(2, dx=60)], 2.0) == []


def test_far_apart_no_violence():
    assert run(lambda t: [flailing(1, 0, t), flailing(2, 400, t)], 2.0) == []


def test_detection_jitter_is_not_agitation():
    def jitter(t):
        j = 1.5 if int(round(t * 10)) % 2 == 0 else -1.5
        return [standing(1, dx=j), standing(2, dx=60 - j)]
    assert run(jitter, 2.0) == []
