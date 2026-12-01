"""Course / fuite, accroupissement / dissimulation, gestes menaçants."""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from core.behavior.geometry import angle, center
from core.behavior.track_state import TrackState
from core.detection.pose_estimator import (
    L_ANKLE, L_ELBOW, L_EYE, L_HIP, L_KNEE, L_SHOULDER, L_WRIST, NOSE,
    R_ANKLE, R_ELBOW, R_EYE, R_HIP, R_KNEE, R_SHOULDER, R_WRIST,
)
from core.types import Event, EventType, Severity

THREAT_MIN_S = 0.3  # une posture menaçante doit tenir au moins 0.3 s (anti-bruit)
MIN_VALID_KP_FOR_SHAPE = 8


class _Timers:
    """Déclenche une fois quand une condition tient `min_s` secondes ; réarmé quand elle cesse."""

    def __init__(self):
        self._since: dict[tuple[int, str], float] = {}
        self._fired: set[tuple[int, str]] = set()

    def step(self, key: tuple[int, str], cond: bool, t: float, min_s: float) -> bool:
        if not cond:
            self._since.pop(key, None)
            self._fired.discard(key)
            return False
        start = self._since.setdefault(key, t)
        if key not in self._fired and t - start >= min_s - 1e-9:
            self._fired.add(key)
            return True
        return False

    def forget(self, ids: set[int]) -> None:
        for k in [k for k in self._since if k[0] in ids]:
            del self._since[k]
        self._fired = {k for k in self._fired if k[0] not in ids}


def _valid(kp: np.ndarray, conf: float) -> np.ndarray:
    return kp[:, 2] >= conf


def knee_angle(kp: np.ndarray, conf: float) -> Optional[float]:
    ok = _valid(kp, conf)
    angles = [
        angle(kp[h, :2], kp[k, :2], kp[a, :2])
        for h, k, a in ((L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE))
        if ok[h] and ok[k] and ok[a]
    ]
    return float(np.mean(angles)) if angles else None


def shape_ratio(kp: np.ndarray, conf: float) -> Optional[float]:
    ok = _valid(kp, conf)
    if ok.sum() < MIN_VALID_KP_FOR_SHAPE:
        return None
    pts = kp[ok, :2]
    w = float(pts[:, 0].max() - pts[:, 0].min())
    h = float(pts[:, 1].max() - pts[:, 1].min())
    return h / w if w > 0 else None


def is_crouching(kp: np.ndarray, s: Any) -> bool:
    ratio, knee = shape_ratio(kp, s.kp_conf), knee_angle(kp, s.kp_conf)
    return ratio is not None and knee is not None and ratio < s.crouch_ratio and knee < s.crouch_knee_angle


def arm_raised(kp: np.ndarray, conf: float) -> bool:
    ok = _valid(kp, conf)
    head = [kp[i, 1] for i in (NOSE, L_EYE, R_EYE) if ok[i]]
    if not head:
        return False
    top = min(head)
    return any(ok[w] and kp[w, 1] < top for w in (L_WRIST, R_WRIST))


def arm_pointing_at(kp: np.ndarray, target: tuple[float, float], s: Any, height: float) -> bool:
    ok = _valid(kp, s.kp_conf)
    for sh, el, wr in ((L_SHOULDER, L_ELBOW, L_WRIST), (R_SHOULDER, R_ELBOW, R_WRIST)):
        if not (ok[sh] and ok[el] and ok[wr]):
            continue
        if angle(kp[sh, :2], kp[el, :2], kp[wr, :2]) <= s.arm_extended_angle:
            continue
        if kp[wr, 1] > kp[sh, 1] + 0.25 * height:  # bras pendant le long du corps : ignoré
            continue
        arm = kp[wr, :2] - kp[sh, :2]
        to_target = np.asarray(target) - kp[sh, :2]
        na, nt = np.linalg.norm(arm), np.linalg.norm(to_target)
        if na > 0 and nt > 0 and float(arm @ to_target) / (na * nt) > 0.7:
            return True
    return False


class MotionKinematics:
    def __init__(self, settings: Any):
        self.s = settings
        self._timers = _Timers()

    def update(self, states: dict[int, TrackState], t: float) -> list[Event]:
        s, events = self.s, []
        current = {tid: st for tid, st in states.items() if st.last_seen == t and st.track is not None}
        for tid, st in current.items():
            bbox = st.track.bbox
            speed = st.speed()
            if self._timers.step((tid, "run"), speed is not None and speed > s.running_speed, t, s.running_min_s):
                events.append(Event(EventType.RUNNING, Severity.WARNING, tid,
                                    f"Course / fuite rapide ({speed:.1f} hauteurs/s)", bbox=bbox))

            kp = st.track.keypoints
            crouch = kp is not None and is_crouching(kp, s)
            if self._timers.step((tid, "crouch"), crouch, t, s.crouch_min_s):
                events.append(Event(EventType.CROUCHING, Severity.INFO, tid,
                                    "Accroupissement / dissimulation prolongé", bbox=bbox))

            threat, target = False, None
            if kp is not None:
                if arm_raised(kp, s.kp_conf):
                    threat = True
                else:
                    for oid, other in current.items():
                        if oid == tid:
                            continue
                        oc = center(other.track.bbox)
                        if math.dist(center(bbox), oc) > s.threat_distance * st.height:
                            continue
                        if arm_pointing_at(kp, oc, s, st.height):
                            threat, target = True, oid
                            break
            if self._timers.step((tid, "threat"), threat, t, THREAT_MIN_S):
                desc = f"Bras tendu vers la personne #{target}" if target is not None else "Bras levé au-dessus de la tête"
                events.append(Event(EventType.THREATENING_GESTURE, Severity.WARNING, tid,
                                    f"Geste menaçant : {desc}", bbox=bbox))
        return events

    def forget(self, track_ids: list[int]) -> None:
        self._timers.forget(set(track_ids))
