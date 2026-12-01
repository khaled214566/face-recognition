"""Couche d'acquisition vidéo."""
from __future__ import annotations

from typing import Callable, Union

import cv2

from core.capture.stream_reader import StreamReader
from core.capture.video_file_reader import VideoFileReader

LIVE_PREFIXES = ("rtsp://", "rtmp://", "http://", "https://")


def open_source(spec: str, capture_factory: Callable = cv2.VideoCapture) -> Union[StreamReader, VideoFileReader]:
    """Chiffre → webcam ; URL réseau → flux ; sinon fichier vidéo."""
    spec = str(spec).strip()
    if spec.isdigit():
        return StreamReader(int(spec), capture_factory=capture_factory)
    if spec.lower().startswith(LIVE_PREFIXES):
        return StreamReader(spec, capture_factory=capture_factory)
    return VideoFileReader(spec, capture_factory=capture_factory)


__all__ = ["StreamReader", "VideoFileReader", "open_source"]
