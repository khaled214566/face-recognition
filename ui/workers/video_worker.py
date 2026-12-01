"""QThread qui possède la capture et le pipeline IA : l'interface ne gèle jamais."""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Optional

from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage

from core.capture import StreamReader, VideoFileReader, open_source
from ui.widgets.video_widget import frame_to_qimage

log = logging.getLogger(__name__)


class VideoWorker(QThread):
    frame_ready = pyqtSignal(QImage)
    event_raised = pyqtSignal(dict)
    stats = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(int, int)  # image courante, total (fichiers)
    finished_file = pyqtSignal(str)

    def __init__(self, ctx, source_spec: str, camera_id: Optional[str] = None,
                 record_path: Optional[Path] = None, emit_frames: bool = True, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.source_spec = source_spec
        self.camera_id = camera_id or source_spec
        self.record_path = Path(record_path) if record_path else None
        self.emit_frames = emit_frames
        self._stop = threading.Event()
        self._pending_zones = None
        self._lock = threading.Lock()

    def stop(self) -> None:
        self._stop.set()

    def set_zones(self, zones) -> None:
        with self._lock:
            self._pending_zones = list(zones)

    # ------------------------------------------------------------------ boucle
    def run(self) -> None:
        try:
            self.stats.emit({"status": "Chargement des modèles…", "fps": 0.0, "tracks": 0})
            pipeline = self.ctx.make_pipeline(self.camera_id)
            source = open_source(self.source_spec)
        except Exception as exc:  # noqa: BLE001
            log.exception("Démarrage impossible")
            self.error.emit(f"Démarrage impossible : {exc}")
            return
        try:
            if isinstance(source, StreamReader):
                self._run_live(source, pipeline)
            else:
                self._run_file(source, pipeline)
        except Exception as exc:  # noqa: BLE001
            log.exception("Erreur du pipeline")
            self.error.emit(f"Erreur pendant l'analyse : {exc}")

    def _apply_zones(self, pipeline) -> None:
        with self._lock:
            zones, self._pending_zones = self._pending_zones, None
        if zones is not None:
            pipeline.set_zones(zones)

    def _step(self, pipeline, frame, t, index, writer_holder, fps_hint):
        self._apply_zones(pipeline)
        result = pipeline.process(frame, t, index)
        for ev in result.events:
            try:
                event_id, snap = self.ctx.alerts.handle(ev, result.frame, self.camera_id)
            except Exception as exc:  # noqa: BLE001
                log.exception("Enregistrement de l'alerte impossible")
                self.error.emit(f"Alerte non enregistrée : {exc}")
                continue
            self.event_raised.emit({
                "id": event_id, "type": ev.event_type.value, "severity": ev.severity.value,
                "description": ev.description, "snapshot_path": str(snap),
                "timestamp": ev.timestamp.strftime("%d/%m/%Y %H:%M:%S"), "track_id": ev.track_id,
            })
        if self.record_path is not None:
            if writer_holder[0] is None:
                from services.video_exporter import AnnotatedVideoWriter
                h, w = result.frame.shape[:2]
                writer_holder[0] = AnnotatedVideoWriter(self.record_path, fps_hint, (w, h))
            writer_holder[0].write(result.frame)
        if self.emit_frames:
            self.frame_ready.emit(frame_to_qimage(result.frame))
        return result

    def _run_live(self, reader: StreamReader, pipeline) -> None:
        reader.start()
        writer = [None]
        t0, index, last_stats = time.monotonic(), 0, 0.0
        try:
            while not self._stop.is_set():
                frame, _ts = reader.read()
                if frame is None:
                    if time.monotonic() - last_stats > 0.5:
                        self.stats.emit({"status": self._status_label(reader.status), "fps": 0.0, "tracks": 0})
                        last_stats = time.monotonic()
                    self.msleep(5)
                    continue
                # Saut adaptatif : on traite toujours la DERNIÈRE image, les intermédiaires sont abandonnées.
                result = self._step(pipeline, frame, time.monotonic() - t0, index, writer, 20.0)
                index += 1
                if time.monotonic() - last_stats > 0.5:
                    self.stats.emit({"status": "En direct", "fps": result.fps, "tracks": len(result.tracks)})
                    last_stats = time.monotonic()
        finally:
            reader.stop()
            if writer[0] is not None:
                writer[0].close()
            self.stats.emit({"status": "Arrêté", "fps": 0.0, "tracks": 0})

    def _run_file(self, reader: VideoFileReader, pipeline) -> None:
        writer = [None]
        total, last_stats = reader.frame_count, 0.0
        index = 0
        for index, (frame, t) in enumerate(reader.frames()):
            if self._stop.is_set():
                break
            result = self._step(pipeline, frame, t, index, writer, reader.fps)
            if time.monotonic() - last_stats > 0.3:
                self.stats.emit({"status": "Analyse du fichier", "fps": result.fps, "tracks": len(result.tracks)})
                self.progress.emit(index + 1, total)
                last_stats = time.monotonic()
        self.progress.emit(index + 1, total)
        out = ""
        if writer[0] is not None:
            out = str(writer[0].close(audio_source=reader.path))
        self.stats.emit({"status": "Terminé", "fps": 0.0, "tracks": 0})
        self.finished_file.emit(out)

    @staticmethod
    def _status_label(status: str) -> str:
        return {"connecting": "Connexion…", "reconnecting": "Reconnexion…", "running": "En direct"}.get(status, status)
