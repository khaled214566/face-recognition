"""Éditeur interactif de zones polygonales (coordonnées normalisées 0-1)."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import QPointF, Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QPainter, QPen, QPixmap, QPolygonF
from PyQt5.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMessageBox, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from core.capture import open_source
from core.capture.stream_reader import StreamReader
from core.types import Zone
from ui.widgets.video_widget import frame_to_qimage

ZONE_TYPES = [("restricted", "Zone interdite (intrusion)"), ("loitering", "Zone de flânerie (temporisée)")]
COLORS = {"restricted": QColor(239, 68, 68), "loitering": QColor(245, 200, 11)}


class ZoneCanvas(QWidget):
    """Affiche une image ; clic gauche = sommet, double-clic = fermer, clic droit = annuler."""

    polygon_closed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 320)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._pix: QPixmap | None = None
        self._img_size = (1, 1)
        self._points: list[tuple[float, float]] = []  # coordonnées image (px)
        self.existing: list[Zone] = []

    # ------------------------------------------------------------ données
    def set_image(self, frame: np.ndarray) -> None:
        self._pix = QPixmap.fromImage(frame_to_qimage(frame))
        self._img_size = (frame.shape[1], frame.shape[0])
        self._points.clear()
        self.update()

    def has_image(self) -> bool:
        return self._pix is not None

    def add_point_image(self, x: float, y: float) -> None:
        w, h = self._img_size
        self._points.append((min(max(x, 0), w), min(max(y, 0), h)))
        self.update()

    def undo(self) -> None:
        if self._points:
            self._points.pop()
            self.update()

    def clear_points(self) -> None:
        self._points.clear()
        self.update()

    def points_normalized(self) -> list[tuple[float, float]]:
        w, h = self._img_size
        return [(round(x / w, 4), round(y / h, 4)) for x, y in self._points]

    # ------------------------------------------------------------ géométrie écran ↔ image
    def _target_rect(self):
        if self._pix is None:
            return 0.0, 0.0, 1.0
        w, h = self._img_size
        scale = min(self.width() / w, self.height() / h)
        ox, oy = (self.width() - w * scale) / 2, (self.height() - h * scale) / 2
        return ox, oy, scale

    def _to_image(self, pos) -> tuple[float, float]:
        ox, oy, sc = self._target_rect()
        return (pos.x() - ox) / sc, (pos.y() - oy) / sc

    def _to_screen(self, x: float, y: float) -> QPointF:
        ox, oy, sc = self._target_rect()
        return QPointF(ox + x * sc, oy + y * sc)

    # ------------------------------------------------------------ événements
    def mousePressEvent(self, e):  # noqa: N802
        if self._pix is None:
            return
        if e.button() == Qt.LeftButton:
            self.add_point_image(*self._to_image(e.pos()))
        elif e.button() == Qt.RightButton:
            self.undo()

    def mouseDoubleClickEvent(self, e):  # noqa: N802
        if len(self._points) >= 3:
            self.polygon_closed.emit()

    def paintEvent(self, _):  # noqa: N802
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(17, 24, 39))
        if self._pix is None:
            p.setPen(QColor(156, 163, 175))
            p.drawText(self.rect(), Qt.AlignCenter, "Capturez une image de la caméra pour dessiner")
            return
        ox, oy, sc = self._target_rect()
        w, h = self._img_size
        p.drawPixmap(int(ox), int(oy), int(w * sc), int(h * sc), self._pix)
        p.setRenderHint(QPainter.Antialiasing)
        for z in self.existing:
            col = COLORS.get(z.zone_type, QColor(200, 200, 200))
            poly = QPolygonF([self._to_screen(x * w, y * h) for x, y in z.points])
            fill = QColor(col)
            fill.setAlpha(60)
            p.setBrush(QBrush(fill))
            p.setPen(QPen(col, 2))
            p.drawPolygon(poly)
            if z.points:
                p.drawText(self._to_screen(z.points[0][0] * w, z.points[0][1] * h) + QPointF(4, 16), z.name)
        if self._points:
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(59, 130, 246), 2, Qt.DashLine))
            pts = [self._to_screen(x, y) for x, y in self._points]
            p.drawPolyline(QPolygonF(pts))
            p.setBrush(QColor(59, 130, 246))
            for q in pts:
                p.drawEllipse(q, 4, 4)


class ZoneEditorView(QWidget):
    zones_changed = pyqtSignal(str, list)  # camera_id, zones

    def __init__(self, ctx, source_provider=None, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.source_provider = source_provider  # renvoie la source choisie dans la vue Surveillance

        self.camera = QLineEdit("0")
        self.camera.setToolTip("Identifiant de caméra = la source vidéo (numéro, URL RTSP ou fichier)")
        self.camera.editingFinished.connect(self.reload)
        use_live = QPushButton("Source de la surveillance")
        use_live.clicked.connect(self._use_live_source)
        grab = QPushButton("📷  Capturer une image")
        grab.clicked.connect(self.capture_frame)
        open_img = QPushButton("Image…")
        open_img.clicked.connect(self._open_image)

        top = QHBoxLayout()
        top.addWidget(QLabel("Caméra :"))
        top.addWidget(self.camera, 1)
        top.addWidget(use_live)
        top.addWidget(grab)
        top.addWidget(open_img)

        self.canvas = ZoneCanvas()
        self.canvas.polygon_closed.connect(self.save_zone)

        self.name = QLineEdit()
        self.name.setPlaceholderText("ex. Entrée du dépôt")
        self.type = QComboBox()
        for key, label in ZONE_TYPES:
            self.type.addItem(label, key)
        self.delay = QDoubleSpinBox()
        self.delay.setRange(1, 3600)
        self.delay.setValue(10)
        self.delay.setSuffix(" s")
        form = QFormLayout()
        form.addRow("Nom", self.name)
        form.addRow("Type", self.type)
        form.addRow("Délai de flânerie", self.delay)

        save = QPushButton("Enregistrer la zone")
        save.setObjectName("Primary")
        save.clicked.connect(self.save_zone)
        undo = QPushButton("Annuler le dernier point")
        undo.clicked.connect(self.canvas.undo)
        reset = QPushButton("Effacer le tracé")
        reset.clicked.connect(self.canvas.clear_points)

        self.list = QListWidget()
        delete = QPushButton("Supprimer la zone sélectionnée")
        delete.clicked.connect(self.delete_selected)
        imp = QPushButton("Importer JSON")
        imp.clicked.connect(self.import_json)
        exp = QPushButton("Exporter JSON")
        exp.clicked.connect(self.export_json)

        help_ = QLabel("Clic gauche : ajouter un sommet · Clic droit : annuler · Double-clic : fermer et enregistrer")
        help_.setObjectName("Muted")
        help_.setWordWrap(True)

        side = QVBoxLayout()
        side.addLayout(form)
        for b in (save, undo, reset):
            side.addWidget(b)
        side.addSpacing(12)
        side.addWidget(QLabel("<b>Zones de cette caméra</b>"))
        side.addWidget(self.list, 1)
        side.addWidget(delete)
        row = QHBoxLayout()
        row.addWidget(imp)
        row.addWidget(exp)
        side.addLayout(row)
        side.addWidget(help_)
        sw = QWidget()
        sw.setLayout(side)
        sw.setFixedWidth(320)

        body = QHBoxLayout()
        body.addWidget(self.canvas, 1)
        body.addWidget(sw)
        lay = QVBoxLayout(self)
        lay.addLayout(top)
        lay.addLayout(body, 1)
        self.reload()

    def camera_id(self) -> str:
        return self.camera.text().strip() or "0"

    def _use_live_source(self) -> None:
        if self.source_provider:
            self.camera.setText(self.source_provider())
            self.reload()

    def capture_frame(self) -> None:
        spec = self.camera_id()
        frame, err = None, None
        try:
            src = open_source(spec)
            if isinstance(src, StreamReader):
                cap = cv2.VideoCapture(src.source)
                for _ in range(5):  # quelques images pour laisser l'exposition se régler
                    ok, img = cap.read()
                    frame = img if ok else frame
                cap.release()
            else:
                frame = next(src.frames())[0]
        except Exception as exc:  # noqa: BLE001
            err = exc
        if frame is None:
            QMessageBox.warning(self, "Capture impossible",
                                f"Aucune image reçue de « {spec} ». La caméra est peut-être utilisée par la surveillance."
                                + (f"\n{err}" if err else ""))
            return
        self.canvas.set_image(frame)

    def _open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Image de référence", "", "Images (*.jpg *.png *.bmp)")
        if path:
            frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                self.canvas.set_image(frame)

    def reload(self) -> None:
        zones = self.ctx.db.list_zones(self.camera_id())
        self.canvas.existing = zones
        self.canvas.update()
        self.list.clear()
        labels = dict(ZONE_TYPES)
        for z in zones:
            extra = f" · {z.max_loiter_seconds:.0f} s" if z.zone_type == "loitering" else ""
            item = QListWidgetItem(f"{z.name}  —  {labels.get(z.zone_type, z.zone_type)}{extra}")
            item.setData(Qt.UserRole, z.id)
            self.list.addItem(item)
        self.zones_changed.emit(self.camera_id(), zones)

    def save_zone(self) -> None:
        pts = self.canvas.points_normalized()
        if len(pts) < 3:
            QMessageBox.information(self, "Zone incomplète", "Placez au moins 3 sommets.")
            return
        name = self.name.text().strip() or f"Zone {self.list.count() + 1}"
        zone = Zone(None, name, self.camera_id(), pts, self.type.currentData(), float(self.delay.value()))
        self.ctx.db.save_zone(zone)
        self.canvas.clear_points()
        self.name.clear()
        self.reload()

    def delete_selected(self) -> None:
        item = self.list.currentItem()
        if item is None:
            return
        self.ctx.db.delete_zone(item.data(Qt.UserRole))
        self.reload()

    def export_json(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Exporter les zones", "zones_config.json", "JSON (*.json)")
        if not path:
            return
        data = [{"name": z.name, "camera_id": z.camera_id, "polygon_points": [list(p) for p in z.points],
                 "zone_type": z.zone_type, "max_loiter_seconds": z.max_loiter_seconds}
                for z in self.ctx.db.list_zones()]
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def import_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Importer des zones", "", "JSON (*.json)")
        if not path:
            return
        try:
            for d in json.loads(Path(path).read_text(encoding="utf-8")):
                self.ctx.db.save_zone(Zone(None, d["name"], d["camera_id"], [tuple(p) for p in d["polygon_points"]],
                                           d.get("zone_type", "restricted"), float(d.get("max_loiter_seconds", 10))))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Import impossible", f"Fichier invalide : {exc}")
        self.reload()
