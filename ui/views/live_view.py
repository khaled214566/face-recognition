"""Vue Surveillance : flux temps réel, overlays et alertes en direct."""
from __future__ import annotations

from datetime import datetime

from PyQt5.QtCore import QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QMessageBox, QPushButton, QSplitter, QVBoxLayout, QWidget,
)

from ui.widgets.alert_card import AlertCard
from ui.widgets.video_widget import VideoWidget
from ui.workers.video_worker import VideoWorker

SOURCE_PRESETS = ["0", "1", "rtsp://utilisateur:motdepasse@192.168.1.10:554/stream"]
MAX_CARDS = 200


class LiveView(QWidget):
    alert = pyqtSignal(dict)           # relayé à la fenêtre principale (son, toast, historique)
    status_changed = pyqtSignal(str)
    snapshot_requested = pyqtSignal(int)

    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.worker: VideoWorker | None = None

        self.source = QComboBox()
        self.source.setEditable(True)
        self.source.addItems(SOURCE_PRESETS)
        self.source.setToolTip("Numéro de webcam, URL RTSP/HTTP ou chemin d'un fichier vidéo")
        browse = QPushButton("Fichier…")
        browse.clicked.connect(self._browse)
        self.record = QCheckBox("Enregistrer la vidéo annotée")
        self.start_btn = QPushButton("▶  Démarrer")
        self.start_btn.setObjectName("Primary")
        self.start_btn.clicked.connect(self.toggle)

        top = QHBoxLayout()
        top.addWidget(QLabel("Source :"))
        top.addWidget(self.source, 1)
        top.addWidget(browse)
        top.addWidget(self.record)
        top.addWidget(self.start_btn)

        self.video = VideoWidget(placeholder="Choisissez une source puis « Démarrer »")
        self.info = QLabel("Arrêté")
        self.info.setObjectName("Muted")
        left = QVBoxLayout()
        left.addWidget(self.video, 1)
        left.addWidget(self.info)
        lw = QWidget()
        lw.setLayout(left)

        self.cards = QListWidget()
        self.cards.setObjectName("AlertList")
        clear = QPushButton("Vider")
        clear.clicked.connect(self.cards.clear)
        right = QVBoxLayout()
        head = QHBoxLayout()
        head.addWidget(QLabel("<b>Alertes en direct</b>"))
        head.addStretch(1)
        head.addWidget(clear)
        right.addLayout(head)
        right.addWidget(self.cards, 1)
        rw = QWidget()
        rw.setLayout(right)
        rw.setMinimumWidth(320)

        split = QSplitter()
        split.addWidget(lw)
        split.addWidget(rw)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)

        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(split, 1)

        self._blink_timer = QTimer(self)
        self._blink_timer.timeout.connect(self._blink)
        self._blink_left = 0

    # ------------------------------------------------------------------ actions
    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choisir une vidéo", "", "Vidéos (*.mp4 *.avi *.mkv *.mov);;Tous (*)")
        if path:
            self.source.setCurrentText(path)

    def current_source(self) -> str:
        return self.source.currentText().strip()

    def toggle(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.stop()
        else:
            self.start()

    def start(self) -> None:
        spec = self.current_source()
        if not spec:
            QMessageBox.warning(self, "Source manquante", "Indiquez une webcam, une URL RTSP ou un fichier.")
            return
        record = None
        if self.record.isChecked():
            record = self.ctx.settings.exports_dir / f"live_{datetime.now():%Y%m%d_%H%M%S}.mp4"
        self.worker = VideoWorker(self.ctx, spec, record_path=record)
        self.worker.frame_ready.connect(self.video.set_frame)
        self.worker.event_raised.connect(self._on_event)
        self.worker.stats.connect(self._on_stats)
        self.worker.error.connect(self._on_error)
        self.worker.finished.connect(self._on_finished)
        self.worker.start()
        self.start_btn.setText("■  Arrêter")

    def stop(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(5000)

    def set_zones(self, camera_id: str, zones) -> None:
        if self.worker is not None and self.worker.isRunning() and self.worker.camera_id == camera_id:
            self.worker.set_zones(zones)

    # ------------------------------------------------------------------ slots
    def _on_event(self, data: dict) -> None:
        card = AlertCard(data)
        card.clicked.connect(self.snapshot_requested)
        item = QListWidgetItem()
        item.setSizeHint(card.sizeHint())
        self.cards.insertItem(0, item)
        self.cards.setItemWidget(item, card)
        while self.cards.count() > MAX_CARDS:
            self.cards.takeItem(self.cards.count() - 1)
        if data.get("severity") in ("WARNING", "CRITICAL"):
            self._blink_left = 8  # ~2 s de clignotement
            self._blink_timer.start(250)
        self.alert.emit(data)

    def _blink(self) -> None:
        self._blink_left -= 1
        on = self._blink_left % 2 == 1
        self.video.setProperty("alert", on)
        self.video.style().unpolish(self.video)
        self.video.style().polish(self.video)
        if self._blink_left <= 0:
            self._blink_timer.stop()
            self.video.setProperty("alert", False)
            self.video.style().polish(self.video)

    def _on_stats(self, s: dict) -> None:
        text = f"{s.get('status', '')}  ·  {s.get('fps', 0):.1f} FPS IA  ·  {s.get('tracks', 0)} personne(s)"
        self.info.setText(text)
        self.status_changed.emit(text)

    def _on_error(self, msg: str) -> None:
        QMessageBox.critical(self, "Erreur", msg)

    def _on_finished(self) -> None:
        self.start_btn.setText("▶  Démarrer")
        self.video.clear_frame("Flux arrêté")
