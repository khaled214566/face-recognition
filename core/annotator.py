"""Dessin des overlays (boîtes, identités, squelettes, zones) sur une copie de l'image."""
from __future__ import annotations

import cv2
import numpy as np

from core.detection.pose_estimator import SKELETON
from core.types import Identity, Track, Zone

GREEN, ORANGE, RED = (80, 200, 80), (0, 165, 255), (40, 40, 230)
ZONE_COLORS = {"restricted": (40, 40, 200), "loitering": (0, 200, 220)}


def _ascii(text: str) -> str:
    # cv2.putText ne gère que l'ASCII : on retire les accents
    import unicodedata
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode() or "?"


def draw(
    frame: np.ndarray,
    tracks: list[Track],
    identities: dict[int, Identity],
    zones: list[Zone],
    alert_track_ids: set[int],
    blink: bool,
    kp_conf: float = 0.5,
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]

    if zones:
        overlay = out.copy()
        for z in zones:
            pts = np.array([[int(x * w), int(y * h)] for x, y in z.points], np.int32)
            if len(pts) < 3:
                continue
            color = ZONE_COLORS.get(z.zone_type, (200, 200, 200))
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(out, [pts], True, color, 2)
            cv2.putText(out, _ascii(z.name), tuple(pts[0] + [4, 18]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        out = cv2.addWeighted(overlay, 0.18, out, 0.82, 0)

    for tr in tracks:
        x1, y1, x2, y2 = (int(v) for v in tr.bbox)
        ident = identities.get(tr.track_id)
        in_alert = tr.track_id in alert_track_ids
        color = RED if in_alert else (GREEN if ident is not None and ident.known else ORANGE)
        thick = 4 if in_alert and blink else 2
        if not (in_alert and not blink):
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        else:
            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 255), 1)

        if tr.keypoints is not None:
            kp = tr.keypoints
            for a, b in SKELETON:
                if kp[a, 2] >= kp_conf and kp[b, 2] >= kp_conf:
                    cv2.line(out, (int(kp[a, 0]), int(kp[a, 1])), (int(kp[b, 0]), int(kp[b, 1])), (230, 200, 60), 2, cv2.LINE_AA)
            for x, y, c in kp:
                if c >= kp_conf:
                    cv2.circle(out, (int(x), int(y)), 3, (255, 255, 255), -1)

        label = f"#{tr.track_id}"
        if ident is not None:
            label += f" {_ascii(ident.name)} {ident.score:.2f}" if ident.known else " UNKNOWN"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(out, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    if alert_track_ids and blink:
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), RED, 8)
    return out
