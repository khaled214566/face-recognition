"""Fenêtre principale : navigation, barre d'état, alertes locales (son + notification bureau)."""
from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QIcon, QPixmap, QColor
from PyQt5.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QListWidget, QMainWindow, QStackedWidget, QStatusBar,
    QStyle, QSystemTrayIcon, QVBoxLayout, QWidget,
)

from services.sound_alert import SoundAlert
from ui.views.batch_view import BatchView
from ui.views.enrollment_view import EnrollmentView
from ui.views.history_view import HistoryView
from ui.views.live_view import LiveView
from ui.views.zone_editor_view import ZoneEditorView
from ui.widgets.alert_card import EVENT_LABELS

PAGES = ["🎥  Surveillance", "🗺  Éditeur de zones", "🧑  Enrôlement", "📋  Historique", "🎞  Analyse par lots"]


class MainWindow(QMainWindow):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.setWindowTitle("SIVAC — Vidéosurveillance intelligente")
        self.resize(1400, 860)

        self.live = LiveView(ctx)
        self.zones = ZoneEditorView(ctx, source_provider=self.live.current_source)
        self.enroll = EnrollmentView(ctx)
        self.history = HistoryView(ctx)
        self.batch = BatchView(ctx)

        self.stack = QStackedWidget()
        for v in (self.live, self.zones, self.enroll, self.history, self.batch):
            self.stack.addWidget(v)
        self.nav = QListWidget()
        self.nav.setObjectName("Nav")
        self.nav.addItems(PAGES)
        self.nav.currentRowChanged.connect(self._switch)
        self.nav.setCurrentRow(0)

        brand = QLabel("SIVAC")
        brand.setObjectName("Brand")
        side = QVBoxLayout()
        side.setContentsMargins(0, 0, 0, 0)
        side.addWidget(brand)
        side.addWidget(self.nav, 1)
        sw = QWidget()
        sw.setLayout(side)
        sw.setFixedWidth(200)

        central = QWidget()
        lay = QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(sw)
        lay.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage(f"Données : {ctx.settings.data_dir}  ·  {len(ctx.vectors)} visage(s) indexé(s)")

        self.sound = SoundAlert(ctx.alarm_wav())
        self.tray = None
        if QSystemTrayIcon.isSystemTrayAvailable():
            self.tray = QSystemTrayIcon(self._icon(), self)
            self.tray.setToolTip("SIVAC")
            self.tray.show()

        self.live.alert.connect(self._on_alert)
        self.live.status_changed.connect(self.status.showMessage)
        self.live.snapshot_requested.connect(self.history.open_event)
        self.zones.zones_changed.connect(self.live.set_zones)

    def _icon(self) -> QIcon:
        icon = self.style().standardIcon(QStyle.SP_MessageBoxWarning)
        if icon.isNull():
            pix = QPixmap(16, 16)
            pix.fill(QColor("#ef4444"))
            icon = QIcon(pix)
        return icon

    def _switch(self, row: int) -> None:
        self.stack.setCurrentIndex(row)
        page = self.stack.currentWidget()
        if page is self.history:
            self.history.refresh()
        elif page is self.zones:
            self.zones.reload()

    def _on_alert(self, d: dict) -> None:
        if d.get("severity") in ("WARNING", "CRITICAL"):
            self.sound.play()
            if self.tray is not None:
                icon = QSystemTrayIcon.Critical if d["severity"] == "CRITICAL" else QSystemTrayIcon.Warning
                self.tray.showMessage(f"SIVAC — {EVENT_LABELS.get(d['type'], d['type'])}", d.get("description", ""), icon, 5000)
        if self.stack.currentWidget() is self.history:
            self.history.refresh()

    def closeEvent(self, e):  # noqa: N802
        self.live.stop()
        if self.batch.worker is not None:
            self.batch.queue.clear()
            self.batch.worker.stop()
            self.batch.worker.wait(5000)
        self.enroll.stop_camera()
        self.ctx.notifier.shutdown()
        if self.tray is not None:
            self.tray.hide()
        super().closeEvent(e)
