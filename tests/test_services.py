import csv
import logging
import wave
from concurrent.futures import Executor, Future
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from config.settings import Settings
from core.types import Event, EventType, Severity
from services.alert_manager import AlertManager
from services.notifier import Notifier
from services.report_exporter import export_csv, export_pdf
from services.sound_alert import generate_beep_wav


class SyncExecutor(Executor):
    def submit(self, fn, *a, **k):
        f = Future()
        try:
            f.set_result(fn(*a, **k))
        except Exception as exc:  # noqa: BLE001
            f.set_exception(exc)
        return f


def ev(sev=Severity.CRITICAL):
    return Event(EventType.INTRUSION, sev, 3, "Intrusion test", datetime(2026, 11, 21, 16, 0, 0))


def test_snapshot_before_db_before_notify(tmp_path):
    order = []

    class DB:
        def add_event(self, e, cam, snap):
            assert Path(snap).exists()
            order.append("db")
            return 42

    class N:
        def send_async(self, e, cam, snap):
            order.append("notify")

    am = AlertManager(DB(), tmp_path, N(), "WARNING")
    eid, snap = am.handle(ev(), np.zeros((20, 20, 3), np.uint8), "cam0")
    assert eid == 42 and snap.exists() and snap.suffix == ".jpg"
    assert "INTRUSION" in snap.name
    assert order == ["db", "notify"]


def test_min_severity(tmp_path):
    sent = []

    class DB:
        def add_event(self, *a):
            return 1

    class N:
        def send_async(self, *a):
            sent.append(a)

    AlertManager(DB(), tmp_path, N(), "WARNING").handle(ev(Severity.INFO), np.zeros((5, 5, 3), np.uint8), "c")
    assert sent == []


def test_notifier_failure_is_swallowed(tmp_path, caplog):
    snap = tmp_path / "s.jpg"
    snap.write_bytes(b"\xff\xd8\xff")
    s = Settings(data_dir=tmp_path, smtp_host="127.0.0.1", smtp_port=1, smtp_from="a@b.c", smtp_to="d@e.f")
    n = Notifier(s, executor=SyncExecutor())
    with caplog.at_level(logging.ERROR):
        n.send_async(ev(), "cam0", snap)  # ne doit pas lever
    assert any("Email" in r.message for r in caplog.records)


def test_unconfigured_channels_do_nothing(tmp_path):
    n = Notifier(Settings(data_dir=tmp_path), executor=SyncExecutor())
    assert n.channels() == []
    n.send_async(ev(), "cam0", tmp_path / "missing.jpg")


def test_build_email_has_attachment(tmp_path):
    snap = tmp_path / "s.jpg"
    snap.write_bytes(b"\xff\xd8\xffdata")
    s = Settings(data_dir=tmp_path, smtp_host="h", smtp_from="a@b.c", smtp_to="d@e.f, g@h.i")
    msg = Notifier(s).build_email(ev(), "cam0", snap)
    assert "INTRUSION" in msg["Subject"] and msg["To"] == "d@e.f, g@h.i"
    atts = list(msg.iter_attachments())
    assert len(atts) == 1 and atts[0].get_content_type() == "image/jpeg"


def test_export_csv(tmp_path):
    from types import SimpleNamespace as NS
    rows = [NS(id=1, timestamp=datetime(2026, 1, 1), camera_source="c", event_type="RUNNING", severity="WARNING",
               person_id=None, track_id=2, description="d", snapshot_path="s", acknowledged=False)] * 2
    p = export_csv(rows, tmp_path / "r.csv")
    lines = list(csv.reader(open(p, encoding="utf-8-sig")))
    assert lines[0][0] == "id" and len(lines) == 3


def test_export_pdf(tmp_path):
    pytest.importorskip("reportlab")
    from types import SimpleNamespace as NS
    rows = [NS(id=1, timestamp=datetime(2026, 1, 1), camera_source="c", event_type="RUNNING", severity="WARNING",
               person_id=None, track_id=2, description="Description é", snapshot_path="s", acknowledged=True)]
    p = export_pdf(rows, tmp_path / "r.pdf")
    assert p.read_bytes()[:4] == b"%PDF"


def test_beep_wav(tmp_path):
    p = generate_beep_wav(tmp_path / "a.wav")
    with wave.open(str(p)) as w:
        assert w.getnframes() > 0 and w.getframerate() == 44100


def test_annotated_video_writer_without_audio(tmp_path):
    from services.video_exporter import AnnotatedVideoWriter
    w = AnnotatedVideoWriter(tmp_path / "out.mp4", 10, (64, 48))
    for _ in range(5):
        w.write(np.zeros((48, 64, 3), np.uint8))
    p = w.close(audio_source=None)
    assert p.exists() and p.stat().st_size > 0
    assert not (tmp_path / "out_video_only.mp4").exists()
