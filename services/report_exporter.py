"""Rapports d'événements CSV et PDF."""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

FIELDS = ["id", "timestamp", "camera_source", "event_type", "severity", "person_id",
          "track_id", "description", "snapshot_path", "acknowledged"]


def export_csv(events: Iterable[Any], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:  # BOM : ouverture correcte dans Excel
        w = csv.writer(fh, delimiter=",")
        w.writerow(FIELDS)
        for e in events:
            row = []
            for f in FIELDS:
                v = getattr(e, f, "")
                row.append(v.strftime("%Y-%m-%d %H:%M:%S") if isinstance(v, datetime) else ("" if v is None else v))
            w.writerow(row)
    return path


def export_pdf(events: Iterable[Any], path: Path, title: str = "Rapport SIVAC") -> Path:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    events = list(events)
    doc = SimpleDocTemplate(str(path), pagesize=landscape(A4), title=title)
    cell = styles["BodyText"]
    data = [["Date", "Source", "Type", "Gravité", "Piste", "Description", "Acquitté"]]
    for e in events:
        data.append([
            e.timestamp.strftime("%d/%m/%Y %H:%M:%S"), Paragraph(str(e.camera_source or ""), cell),
            e.event_type, e.severity, str(e.track_id if e.track_id is not None else ""),
            Paragraph(str(e.description or ""), cell), "oui" if e.acknowledged else "non",
        ])
    table = Table(data, colWidths=[90, 110, 110, 60, 40, 300, 50], repeatRows=1)
    sev_color = {"CRITICAL": colors.HexColor("#f8d7da"), "WARNING": colors.HexColor("#fff3cd")}
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
    ]
    for i, e in enumerate(events, start=1):
        if e.severity in sev_color:
            style.append(("BACKGROUND", (0, i), (-1, i), sev_color[e.severity]))
    table.setStyle(TableStyle(style))
    story = [
        Paragraph(title, styles["Title"]),
        Paragraph(f"Généré le {datetime.now():%d/%m/%Y %H:%M} — {len(events)} événement(s)", styles["Normal"]),
        Spacer(1, 12),
        table,
    ]
    doc.build(story)
    return path
