"""Historique des alertes : filtres, aperçu des snapshots, acquittement, export."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import QDateTime, Qt
from PyQt5.QtGui import QColor, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDateTimeEdit, QDialog, QFileDialog, QHBoxLayout,
    QHeaderView, QLabel, QMessageBox, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from core.types import EventType, Severity
from services.report_exporter import export_csv, export_pdf
from ui.widgets.alert_card import EVENT_LABELS, SEVERITY_COLORS

COLUMNS = ["ID", "Date", "Source", "Type", "Gravité", "Piste", "Description", "Acquitté"]


def show_snapshot(parent, path: str, title: str = "Instantané") -> None:
    dlg = QDialog(parent)
    dlg.setWindowTitle(title)
    lbl = QLabel()
    pix = QPixmap(path) if path else QPixmap()
    if pix.isNull():
        lbl.setText("Instantané introuvable")
    else:
        lbl.setPixmap(pix.scaled(1100, 750, Qt.KeepAspectRatio, Qt.SmoothTransformation))
    QVBoxLayout(dlg).addWidget(lbl)
    dlg.exec_()


class HistoryView(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self._rows = []

        self.type = QComboBox()
        self.type.addItem("Tous les types", None)
        for t in EventType:
            self.type.addItem(EVENT_LABELS.get(t.value, t.value), t.value)
        self.sev = QComboBox()
        self.sev.addItem("Toutes gravités", None)
        for s in Severity:
            self.sev.addItem(s.value, s.value)
        self.use_dates = QCheckBox("Période")
        self.since = QDateTimeEdit(QDateTime.currentDateTime().addDays(-1))
        self.until = QDateTimeEdit(QDateTime.currentDateTime().addDays(1))
        for w in (self.since, self.until):
            w.setCalendarPopup(True)
            w.setDisplayFormat("dd/MM/yyyy HH:mm")
        refresh = QPushButton("Actualiser")
        refresh.clicked.connect(self.refresh)
        for w in (self.type, self.sev):
            w.currentIndexChanged.connect(self.refresh)

        filters = QHBoxLayout()
        for w in (self.type, self.sev, self.use_dates, self.since, QLabel("→"), self.until, refresh):
            filters.addWidget(w)
        filters.addStretch(1)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(6, QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self._preview)
        self.table.doubleClicked.connect(lambda _: self._open_snapshot())

        self.snap = QLabel("Sélectionnez un événement")
        self.snap.setAlignment(Qt.AlignCenter)
        self.snap.setMinimumWidth(360)
        ack = QPushButton("Acquitter")
        ack.clicked.connect(self._ack)
        big = QPushButton("Agrandir")
        big.clicked.connect(self._open_snapshot)
        csv_btn = QPushButton("Exporter CSV")
        csv_btn.clicked.connect(lambda: self._export("csv"))
        pdf_btn = QPushButton("Exporter PDF")
        pdf_btn.clicked.connect(lambda: self._export("pdf"))
        side = QVBoxLayout()
        side.addWidget(self.snap, 1)
        for b in (ack, big, csv_btn, pdf_btn):
            side.addWidget(b)
        sw = QWidget()
        sw.setLayout(side)

        split = QSplitter()
        split.addWidget(self.table)
        split.addWidget(sw)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        lay = QVBoxLayout(self)
        lay.addLayout(filters)
        lay.addWidget(split, 1)
        self.refresh()

    def _query(self):
        since = until = None
        if self.use_dates.isChecked():
            since = self.since.dateTime().toPyDateTime()
            until = self.until.dateTime().toPyDateTime()
        return self.ctx.db.list_events(self.type.currentData(), self.sev.currentData(), since, until, limit=2000)

    def refresh(self) -> None:
        self._rows = self._query()
        self.table.setRowCount(len(self._rows))
        for r, e in enumerate(self._rows):
            vals = [str(e.id), e.timestamp.strftime("%d/%m/%Y %H:%M:%S"), e.camera_source,
                    EVENT_LABELS.get(e.event_type, e.event_type), e.severity,
                    "" if e.track_id is None else str(e.track_id), e.description, "✔" if e.acknowledged else ""]
            for c, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if c == 4:
                    item.setForeground(QColor(SEVERITY_COLORS.get(e.severity, "#9ca3af")))
                self.table.setItem(r, c, item)

    def _current(self):
        r = self.table.currentRow()
        return self._rows[r] if 0 <= r < len(self._rows) else None

    def _preview(self) -> None:
        e = self._current()
        if e is None:
            return
        pix = QPixmap(e.snapshot_path or "")
        if pix.isNull():
            self.snap.setText("Instantané introuvable")
        else:
            self.snap.setPixmap(pix.scaled(self.snap.width(), 300, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _open_snapshot(self) -> None:
        e = self._current()
        if e is not None:
            show_snapshot(self, e.snapshot_path or "", f"{e.event_type} — {e.timestamp:%d/%m/%Y %H:%M:%S}")

    def open_event(self, event_id: int) -> None:
        e = self.ctx.db.get_event(event_id)
        if e is not None:
            show_snapshot(self, e.snapshot_path or "", f"{e.event_type} — {e.timestamp:%d/%m/%Y %H:%M:%S}")

    def _ack(self) -> None:
        e = self._current()
        if e is not None:
            self.ctx.db.acknowledge_event(e.id)
            self.refresh()

    def _export(self, kind: str) -> None:
        default = self.ctx.settings.exports_dir / f"rapport_{datetime.now():%Y%m%d_%H%M}.{kind}"
        path, _ = QFileDialog.getSaveFileName(self, "Exporter", str(default), f"{kind.upper()} (*.{kind})")
        if not path:
            return
        try:
            (export_csv if kind == "csv" else export_pdf)(self._rows, Path(path))
            QMessageBox.information(self, "Export", f"Rapport enregistré :\n{path}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Export impossible", str(exc))
