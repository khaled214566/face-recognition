"""Fabriques de squelettes COCO-17 synthétiques (coordonnées image, y vers le bas)."""
import numpy as np

from core.types import Track

_STANDING = [
    (50, 10), (48, 8), (52, 8), (45, 10), (55, 10),      # nez, yeux, oreilles
    (35, 40), (65, 40), (30, 70), (70, 70), (30, 100), (70, 100),  # épaules, coudes, poignets
    (40, 95), (60, 95), (40, 135), (60, 135), (40, 170), (60, 170),  # hanches, genoux, chevilles
]
_CROUCH = [
    (50, 50), (48, 48), (52, 48), (45, 50), (55, 50),
    (35, 60), (65, 60), (25, 75), (75, 75), (30, 90), (70, 90),
    (40, 85), (60, 85), (15, 95), (85, 95), (35, 110), (65, 110),
]


def _kp(points, conf=0.9, dx=0.0, dy=0.0):
    arr = np.array([[x + dx, y + dy, conf] for x, y in points], np.float32)
    return arr


def _track(tid, kp):
    xs, ys = kp[:, 0], kp[:, 1]
    return Track(tid, (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())), kp)


def standing(tid=1, dx=0.0, conf=0.9):
    return _track(tid, _kp(_STANDING, conf, dx))


def crouching(tid=1, dx=0.0, conf=0.9):
    return _track(tid, _kp(_CROUCH, conf, dx))


def raised_arm(tid=1, dx=0.0):
    pts = list(_STANDING)
    pts[8], pts[10] = (68, 20), (70, 0)  # coude et poignet droits au-dessus de la tête
    return _track(tid, _kp(pts, dx=dx))


def extended_arm_right(tid=1, dx=0.0):
    pts = list(_STANDING)
    pts[8], pts[10] = (95, 40), (125, 40)  # bras droit tendu à l'horizontale vers +x
    return _track(tid, _kp(pts, dx=dx))
