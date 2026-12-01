"""Analyse forensique par lots de vidéos préenregistrées."""
from __future__ import annotations

from pathlib import Path

from PyQt5.QtWidgets import (
    QFileDialog, QHBoxLayout, QLabel, QListWidget, QMessageBox, QProgressBar, QPushButton,
    QTextEdit, QVBoxLayout, QWidget,
)

from ui.widgets.video_widget import VideoWidget
from ui.workers.video_worker import VideoWorker


class BatchView(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.queue: list[str] = []
        self.worker: VideoWorker | None = None
        self._events = 0

        self.files = QListWidget()
        add = QPushButton("Ajouter des vidéos…")
        add.clicked.connect(self._add)
        rem = QPushButton("Retirer")
        rem.clicked.connect(lambda: self.files.takeItem(self.files.currentRow()))
        self.run_btn = QPushButton("▶  Lancer l'analyse")
        self.run_btn.setObjectName("Primary")
        self.run_btn.clicked.connect(self._toggle)
        self.progress = QProgressBar()
        self.current = QLabel("")
        self.current.setObjectName("Muted")
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.preview = VideoWidget(placeholder="Aperçu de l'analyse")

        btns = QHBoxLayout()
        for b in (add, rem, self.run_btn):
            btns.addWidget(b)
        left = QVBoxLayout()
        left.addWidget(QLabel("<b>Vidéos à analyser</b> (exports annotés avec son dans le dossier exports)"))
        left.addWidget(self.files, 1)
        left.addLayout(btns)
        left.addWidget(self.progress)
        left.addWidget(self.current)
        left.addWidget(self.log, 1)
        lw = QWidget()
        lw.setLayout(left)
        lay = QHBoxLayout(self)
        lay.addWidget(lw, 2)
        lay.addWidget(self.preview, 3)

    def _add(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Vidéos", "", "Vidéos (*.mp4 *.avi *.mkv *.mov)")
        for p in paths:
            self.files.addItem(p)

    def _toggle(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.queue.clear()
            self.worker.stop()
            return
        self.queue = [self.files.item(i).text() for i in range(self.files.count())]
        if not self.queue:
            QMessageBox.information(self, "Analyse", "Ajoutez au moins une vidéo.")
            return
        self.run_btn.setText("■  Arrêter")
        self._next()

    def _next(self) -> None:
        if not self.queue:
            self.run_btn.setText("▶  Lancer l'analyse")
            self.current.setText("Toutes les vidéos ont été traitées.")
            return
        path = self.queue.pop(0)
        out = self.ctx.settings.exports_dir / f"{Path(path).stem}_annote.mp4"
        self._events = 0
        self.current.setText(f"Analyse : {path}")
        self.worker = VideoWorker(self.ctx, path, record_path=out)
        self.worker.frame_ready.connect(self.preview.set_frame)
        self.worker.progress.connect(self._on_progress)
        self.worker.event_raised.connect(self._on_event)
        self.worker.error.connect(lambda m: self.log.append(f"<span style='color:#ef4444'>{m}</span>"))
        self.worker.finished_file.connect(lambda o, p=path: self.log.append(
            f"✔ {Path(p).name} : {self._events} événement(s) → {o or 'pas d’export'}"))
        self.worker.finished.connect(self._next)
        self.worker.start()

    def _on_progress(self, i: int, total: int) -> None:
        self.progress.setMaximum(max(total, 1))
        self.progress.setValue(min(i, max(total, 1)))

    def _on_event(self, d: dict) -> None:
        self._events += 1
        self.log.append(f"[{d['timestamp']}] {d['severity']} {d['type']} — {d['description']}")
