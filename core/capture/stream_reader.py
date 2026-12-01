"""Lecture multithread d'un flux en direct (webcam / RTSP / HTTP) avec reconnexion."""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional, Union

import cv2
import numpy as np

log = logging.getLogger(__name__)


class StreamReader:
    """Lit en continu dans un thread et ne garde que la dernière image (file de taille 1).

    Le consommateur traite donc toujours l'image la plus récente : c'est la base
    du saut de trames adaptatif (si l'inférence est lente, les images
    intermédiaires sont simplement abandonnées).
    """

    is_live = True

    def __init__(
        self,
        source: Union[int, str],
        capture_factory: Callable = cv2.VideoCapture,
        max_backoff_s: float = 30.0,
        initial_backoff_s: float = 1.0,
    ):
        self.source = source
        self._factory = capture_factory
        self._max_backoff = max_backoff_s
        self._initial_backoff = initial_backoff_s
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._ts = 0.0
        self._fresh = False
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.status = "stopped"

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self.status = "connecting"
        self._thread = threading.Thread(target=self._run, name="StreamReader", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        self.status = "stopped"

    def read(self) -> tuple[Optional[np.ndarray], float]:
        """Retourne (image, horodatage) si une nouvelle image est arrivée, sinon (None, ts)."""
        with self._lock:
            if not self._fresh:
                return None, self._ts
            self._fresh = False
            return self._frame, self._ts

    def _run(self) -> None:
        backoff = self._initial_backoff
        while not self._stop.is_set():
            cap = None
            try:
                cap = self._factory(self.source)
                if cap is None or not cap.isOpened():
                    raise ConnectionError(f"Impossible d'ouvrir {self.source!r}")
                self.status = "running"
                got_any = False
                while not self._stop.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    got_any = True
                    with self._lock:
                        self._frame, self._ts, self._fresh = frame, time.time(), True
                if got_any:
                    backoff = self._initial_backoff
            except Exception as exc:  # noqa: BLE001 - on log et on retente
                log.warning("Flux %r : %s", self.source, exc)
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:  # noqa: BLE001
                        pass
            if self._stop.is_set():
                break
            self.status = "reconnecting"
            log.info("Reconnexion à %r dans %.2f s", self.source, backoff)
            self._stop.wait(backoff)
            backoff = min(backoff * 2, self._max_backoff)
