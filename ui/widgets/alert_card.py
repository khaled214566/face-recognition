"""Carte d'alerte (vignette + type + heure + gravité)."""
from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

SEVERITY_COLORS = {"CRITICAL": "#ef4444", "WARNING": "#f59e0b", "INFO": "#3b82f6"}
EVENT_LABELS = {
    "VIOLENCE": "Violence", "INTRUSION": "Intrusion", "LOITERING": "Flânerie", "RUNNING": "Course / fuite",
    "CROUCHING": "Accroupissement", "THREATENING_GESTURE": "Geste menaçant", "UNKNOWN_PERSON": "Personne inconnue",
}


class AlertCard(QWidget):
    clicked = pyqtSignal(int)

    def __init__(self, data: dict, parent=None):
        super().__init__(parent)
        self.event_id = int(data.get("id", -1))
        self.setObjectName("AlertCard")
        self.setCursor(Qt.PointingHandCursor)
        color = SEVERITY_COLORS.get(data.get("severity", "INFO"), "#9ca3af")
        self.setStyleSheet(f"#AlertCard {{ border-left: 4px solid {color}; }}")

        thumb = QLabel()
        thumb.setFixedSize(96, 64)
        snap = data.get("snapshot_path")
        if snap and Path(snap).exists():
            thumb.setPixmap(QPixmap(snap).scaled(96, 64, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        title = QLabel(f"<b>{EVENT_LABELS.get(data.get('type', ''), data.get('type', ''))}</b>"
                       f" <span style='color:{color}'>{data.get('severity', '')}</span>")
        when = QLabel(str(data.get("timestamp", "")))
        when.setObjectName("Muted")
        desc = QLabel(data.get("description", ""))
        desc.setWordWrap(True)

        text = QVBoxLayout()
        text.setSpacing(2)
        for w in (title, when, desc):
            text.addWidget(w)
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 6, 8, 6)
        row.addWidget(thumb)
        row.addLayout(text, 1)

    def mouseReleaseEvent(self, event):  # noqa: N802
        self.clicked.emit(self.event_id)
        super().mouseReleaseEvent(event)
