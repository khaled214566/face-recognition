"""Enrôlement multi-angles et gestion des personnes connues."""
from __future__ import annotations

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView, QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView,
    QInputDialog, QLabel, QLineEdit, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
    QTextEdit, QVBoxLayout, QWidget,
)

from core.capture.stream_reader import StreamReader
from ui.widgets.video_widget import VideoWidget, frame_to_qimage
from ui.workers.task_worker import TaskWorker

ANGLES = [("front", "Face"), ("left", "Profil gauche"), ("right", "Profil droit"), ("other", "Angle libre")]


class _Slot(QGroupBox):
    def __init__(self, key: str, label: str, parent=None):
        super().__init__(label, parent)
        self.key = key
        self.image: np.ndarray | None = None
        self.preview = QLabel("—")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setFixedSize(150, 110)
        self.preview.setObjectName("SlotPreview")
        self.cam_btn = QPushButton("Webcam")
        self.file_btn = QPushButton("Fichier…")
        self.clear_btn = QPushButton("✕")
        self.clear_btn.setFixedWidth(30)
        self.clear_btn.clicked.connect(self.clear)
        row = QHBoxLayout()
        for b in (self.cam_btn, self.file_btn, self.clear_btn):
            row.addWidget(b)
        lay = QVBoxLayout(self)
        lay.addWidget(self.preview, alignment=Qt.AlignCenter)
        lay.addLayout(row)

    def set_image(self, img: np.ndarray) -> None:
        self.image = img
        pix = QPixmap.fromImage(frame_to_qimage(img)).scaled(150, 110, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.preview.setPixmap(pix)

    def clear(self) -> None:
        self.image = None
        self.preview.clear()
        self.preview.setText("—")


class EnrollmentView(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self._reader: StreamReader | None = None
        self._last_cam: np.ndarray | None = None
        self._task: TaskWorker | None = None

        # --- aperçu webcam
        self.preview = VideoWidget(placeholder="Webcam arrêtée")
        self.preview.setMinimumSize(360, 270)
        self.cam_index = QLineEdit("0")
        self.cam_index.setFixedWidth(60)
        self.cam_toggle = QPushButton("Allumer la webcam")
        self.cam_toggle.clicked.connect(self._toggle_cam)
        cam_row = QHBoxLayout()
        cam_row.addWidget(QLabel("Webcam n°"))
        cam_row.addWidget(self.cam_index)
        cam_row.addWidget(self.cam_toggle)
        cam_row.addStretch(1)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll_cam)

        # --- formulaire
        self.name = QLineEdit()
        self.name.setPlaceholderText("Nom complet")
        self.notes = QTextEdit()
        self.notes.setFixedHeight(60)
        form = QFormLayout()
        form.addRow("Nom", self.name)
        form.addRow("Notes", self.notes)

        grid = QGridLayout()
        self.slots: list[_Slot] = []
        for i, (key, label) in enumerate(ANGLES):
            s = _Slot(key, label)
            s.cam_btn.clicked.connect(lambda _=False, slot=s: self._capture_into(slot))
            s.file_btn.clicked.connect(lambda _=False, slot=s: self._file_into(slot))
            grid.addWidget(s, i // 2, i % 2)
            self.slots.append(s)

        self.save_btn = QPushButton("Enregistrer la personne")
        self.save_btn.setObjectName("Primary")
        self.save_btn.clicked.connect(self._save_new)
        self.add_btn = QPushButton("Ajouter ces photos à la personne sélectionnée")
        self.add_btn.clicked.connect(self._add_to_selected)
        self.status = QLabel("")
        self.status.setObjectName("Muted")
        self.status.setWordWrap(True)

        left = QVBoxLayout()
        left.addLayout(cam_row)
        left.addWidget(self.preview, 1)
        left.addLayout(form)
        left.addLayout(grid)
        left.addWidget(self.save_btn)
        left.addWidget(self.add_btn)
        left.addWidget(self.status)

        # --- table des personnes
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["ID", "Nom", "Photos", "Notes"])
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self._show_photo)
        self.photo = QLabel()
        self.photo.setFixedHeight(160)
        self.photo.setAlignment(Qt.AlignCenter)
        edit = QPushButton("Modifier")
        edit.clicked.connect(self._edit_selected)
        delete = QPushButton("Supprimer")
        delete.setObjectName("Danger")
        delete.clicked.connect(self._delete_selected)
        btns = QHBoxLayout()
        btns.addWidget(edit)
        btns.addWidget(delete)
        right = QVBoxLayout()
        right.addWidget(QLabel("<b>Personnes enregistrées</b>"))
        right.addWidget(self.table, 1)
        right.addWidget(self.photo)
        right.addLayout(btns)

        lay = QHBoxLayout(self)
        lw, rw = QWidget(), QWidget()
        lw.setLayout(left)
        rw.setLayout(right)
        lay.addWidget(lw, 3)
        lay.addWidget(rw, 2)
        self.refresh()

    # ------------------------------------------------------------ webcam
    def _toggle_cam(self) -> None:
        if self._reader is not None:
            self.stop_camera()
            return
        idx = self.cam_index.text().strip() or "0"
        self._reader = StreamReader(int(idx) if idx.isdigit() else idx)
        self._reader.start()
        self._timer.start(33)
        self.cam_toggle.setText("Éteindre la webcam")

    def stop_camera(self) -> None:
        self._timer.stop()
        if self._reader is not None:
            self._reader.stop()
            self._reader = None
        self.preview.clear_frame("Webcam arrêtée")
        self.cam_toggle.setText("Allumer la webcam")

    def _poll_cam(self) -> None:
        frame, _ = self._reader.read() if self._reader else (None, 0)
        if frame is not None:
            self._last_cam = frame
            self.preview.set_frame(frame_to_qimage(frame))

    def _capture_into(self, slot: _Slot) -> None:
        if self._last_cam is None:
            QMessageBox.information(self, "Webcam", "Allumez la webcam puis placez-vous face à elle.")
            return
        slot.set_image(self._last_cam.copy())

    def _file_into(self, slot: _Slot) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Photo", "", "Images (*.jpg *.jpeg *.png *.bmp)")
        if path:
            img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)  # gère les chemins accentués
            if img is None:
                QMessageBox.warning(self, "Image illisible", path)
            else:
                slot.set_image(img)

    # ------------------------------------------------------------ enregistrement
    def _filled(self) -> list[_Slot]:
        return [s for s in self.slots if s.image is not None]

    def _run(self, fn, done) -> None:
        self.save_btn.setEnabled(False)
        self.add_btn.setEnabled(False)
        self.status.setText("Analyse des visages… (le premier chargement du modèle peut prendre une minute)")
        self._task = TaskWorker(fn, self)
        self._task.succeeded.connect(done)
        self._task.failed.connect(lambda msg: (QMessageBox.warning(self, "Enrôlement", msg), self._done_ui()))
        self._task.finished.connect(self._done_ui)
        self._task.start()

    def _done_ui(self) -> None:
        self.save_btn.setEnabled(True)
        self.add_btn.setEnabled(True)
        if self.status.text().startswith("Analyse"):
            self.status.setText("")

    def _embed_all(self, person_id: int, slots: list[_Slot]) -> list[str]:
        """Valide puis ajoute chaque photo ; renvoie la liste des erreurs par angle."""
        from core.detection.face_engine import EnrollmentError
        errors = []
        for s in slots:
            try:
                self.ctx.add_face(person_id, s.image, s.key)
            except EnrollmentError as exc:
                errors.append(f"{s.title()} : {exc}")
        return errors

    def _save_new(self) -> None:
        name = self.name.text().strip()
        slots = self._filled()
        if not name or not slots:
            QMessageBox.information(self, "Enrôlement", "Indiquez un nom et au moins une photo.")
            return
        notes = self.notes.toPlainText().strip() or None

        def work():
            engine = self.ctx.face_engine()
            # validation de toutes les photos AVANT de créer la personne
            from core.detection.face_engine import EnrollmentError
            problems = []
            for s in slots:
                try:
                    engine.extract_single_embedding(s.image)
                except EnrollmentError as exc:
                    problems.append(f"{s.title()} : {exc}")
            if problems:
                raise ValueError("\n".join(problems))
            person = self.ctx.db.create_person(name, notes)
            self._embed_all(person.id, slots)
            return name

        def done(n):
            self.status.setText(f"« {n} » enregistré(e) avec {len(slots)} photo(s).")
            self.name.clear()
            self.notes.clear()
            for s in self.slots:
                s.clear()
            self.refresh()

        self._run(work, done)

    def _selected_id(self) -> int | None:
        row = self.table.currentRow()
        return int(self.table.item(row, 0).text()) if row >= 0 and self.table.item(row, 0) else None

    def _add_to_selected(self) -> None:
        pid, slots = self._selected_id(), self._filled()
        if pid is None or not slots:
            QMessageBox.information(self, "Enrôlement", "Sélectionnez une personne et ajoutez au moins une photo.")
            return

        def done(errors):
            self.status.setText("Photos ajoutées." if not errors else "Certaines photos ont été refusées :\n" + "\n".join(errors))
            for s in self.slots:
                s.clear()
            self.refresh()

        self._run(lambda: self._embed_all(pid, slots), done)

    # ------------------------------------------------------------ table
    def refresh(self) -> None:
        persons = self.ctx.db.list_persons()
        self.table.setRowCount(len(persons))
        for r, p in enumerate(persons):
            values = [str(p.id), p.name, str(self.ctx.db.count_embeddings(p.id)), p.notes or ""]
            for c, v in enumerate(values):
                self.table.setItem(r, c, QTableWidgetItem(v))

    def _show_photo(self) -> None:
        pid = self._selected_id()
        self.photo.clear()
        if pid is None:
            return
        for e in self.ctx.db.embeddings_for_person(pid):
            if e.photo_path:
                pix = QPixmap(e.photo_path)
                if not pix.isNull():
                    self.photo.setPixmap(pix.scaledToHeight(160, Qt.SmoothTransformation))
                    return

    def _edit_selected(self) -> None:
        pid = self._selected_id()
        if pid is None:
            return
        p = self.ctx.db.get_person(pid)
        name, ok = QInputDialog.getText(self, "Modifier", "Nom :", text=p.name)
        if not ok:
            return
        notes, ok = QInputDialog.getMultiLineText(self, "Modifier", "Notes :", text=p.notes or "")
        try:
            self.ctx.db.update_person(pid, name=name, notes=notes if ok else None)
        except ValueError as exc:
            QMessageBox.warning(self, "Modifier", str(exc))
        self.refresh()

    def _delete_selected(self) -> None:
        pid = self._selected_id()
        if pid is None:
            return
        p = self.ctx.db.get_person(pid)
        if QMessageBox.question(self, "Supprimer", f"Supprimer « {p.name} » et ses visages ?") == QMessageBox.Yes:
            self.ctx.delete_person(pid)
            self.refresh()

    def hideEvent(self, e):  # noqa: N802 - libère la webcam quand on quitte l'onglet
        self.stop_camera()
        super().hideEvent(e)
