"""Lecture séquentielle d'un fichier vidéo (mode forensique : aucune image sautée)."""
from __future__ import annotations

from typing import Callable, Iterator

import cv2
import numpy as np


class VideoFileReader:
    is_live = False

    def __init__(self, path: str, capture_factory: Callable = cv2.VideoCapture):
        self.path = str(path)
        self._factory = capture_factory
        cap = self._factory(self.path)
        try:
            self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
            self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        finally:
            cap.release()
        self.status = "ready"

    def frames(self) -> Iterator[tuple[np.ndarray, float]]:
        cap = self._factory(self.path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Impossible d'ouvrir la vidéo : {self.path}")
        self.status = "running"
        i = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                yield frame, i / self.fps
                i += 1
        finally:
            cap.release()
            self.status = "finished"
