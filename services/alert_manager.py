"""Chaîne de traitement d'une alerte : snapshot → base → notification (résilience hors-ligne)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.types import Event, Severity

log = logging.getLogger(__name__)


class AlertManager:
    def __init__(self, db: Any, snapshots_dir: Path, notifier: Any, min_severity: str = "WARNING"):
        self.db = db
        self.snapshots_dir = Path(snapshots_dir)
        self.notifier = notifier
        self.min_rank = Severity(min_severity).rank

    def handle(self, event: Event, frame: np.ndarray, camera_source: str) -> tuple[int, Path]:
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        tid = event.track_id if event.track_id is not None else "x"
        name = f"{event.timestamp:%Y%m%d_%H%M%S_%f}_{event.event_type.value}_{tid}.jpg"
        snap = self.snapshots_dir / name
        # 1. snapshot sur disque (imencode + write : gère les chemins non ASCII sous Windows)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok:
            snap.write_bytes(buf.tobytes())
        else:
            log.error("Échec d'encodage du snapshot %s", snap)
        # 2. événement en base, avant tout envoi réseau
        event_id = self.db.add_event(event, camera_source, str(snap))
        # 3. notification distante (asynchrone, jamais bloquante)
        if event.severity.rank >= self.min_rank and self.notifier is not None:
            try:
                self.notifier.send_async(event, camera_source, snap)
            except Exception:  # noqa: BLE001
                log.exception("Notification impossible pour l'événement %s", event_id)
        return event_id, snap
