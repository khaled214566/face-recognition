"""Enregistrement de vidéo annotée, avec remux de l'audio d'origine via FFmpeg."""
from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)


class AnnotatedVideoWriter:
    def __init__(self, path: Path, fps: float, size: tuple[int, int]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._tmp = self.path.with_name(self.path.stem + "_video_only.mp4")
        self.size = size
        self._writer = cv2.VideoWriter(str(self._tmp), cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, fps), size)
        if not self._writer.isOpened():
            raise IOError(f"Impossible de créer la vidéo {self._tmp}")

    def write(self, frame: np.ndarray) -> None:
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        self._writer.write(frame)

    def close(self, audio_source: Optional[str] = None) -> Path:
        self._writer.release()
        ffmpeg = shutil.which("ffmpeg")
        if audio_source and ffmpeg and Path(audio_source).exists():
            cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(self._tmp), "-i", str(audio_source),
                   "-map", "0:v", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-shortest", str(self.path)]
            try:
                subprocess.run(cmd, check=True, timeout=600)
                self._tmp.unlink(missing_ok=True)
                return self.path
            except Exception as exc:  # noqa: BLE001
                log.warning("Remux audio échoué (%s) : vidéo sans son conservée", exc)
        elif audio_source and not ffmpeg:
            log.info("FFmpeg introuvable : export sans audio")
        self._tmp.replace(self.path)
        return self.path
