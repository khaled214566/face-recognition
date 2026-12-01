from fixtures_pose import crouching, extended_arm_right, raised_arm, standing

from config.settings import Settings
from core.behavior.rules.motion_kinematics import MotionKinematics
from core.behavior.track_state import TrackRegistry
from core.types import EventType


def run(frames_fn, duration, step=0.1):
    """frames_fn(t) -> liste de pistes ; renvoie la liste de tous les événements."""
    s = Settings(data_dir="/tmp/sivac_test")
    reg, mk = TrackRegistry(s.history_s, s.track_ttl_s), MotionKinematics(s)
    evs, t = [], 0.0
    while t <= duration + 1e-9:
        reg.update(frames_fn(t), t)
        evs += mk.update(reg.states, t)
        t = round(t + step, 3)
    return [e.event_type for e in evs]


def test_running_detected():
    # hauteur 162 px ; 2 h/s = 324 px/s
    assert run(lambda t: [standing(dx=324 * t)], 1.0).count(EventType.RUNNING) == 1


def test_walking_not_running():
    assert EventType.RUNNING not in run(lambda t: [standing(dx=0.8 * 162 * t)], 2.0)


def test_crouching_detected_after_1s():
    assert EventType.CROUCHING not in run(lambda t: [crouching()], 0.8)
    assert run(lambda t: [crouching()], 1.5).count(EventType.CROUCHING) == 1


def test_standing_not_crouching():
    assert EventType.CROUCHING not in run(lambda t: [standing()], 2.0)


def test_low_confidence_keypoints_ignored():
    assert run(lambda t: [crouching(conf=0.3)], 2.0) == []


def test_raised_arm_threat():
    assert run(lambda t: [raised_arm()], 1.0).count(EventType.THREATENING_GESTURE) == 1


def test_extended_arm_toward_other_track():
    toward = run(lambda t: [extended_arm_right(1), standing(2, dx=150)], 1.0)
    assert toward.count(EventType.THREATENING_GESTURE) == 1
    alone = run(lambda t: [extended_arm_right(1)], 1.0)
    assert EventType.THREATENING_GESTURE not in alone
    behind = run(lambda t: [extended_arm_right(1), standing(2, dx=-150)], 1.0)
    assert EventType.THREATENING_GESTURE not in behind
