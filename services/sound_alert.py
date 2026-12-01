"""Alerte sonore : bip d'alarme généré, joué via Qt (repli winsound)."""
from __future__ import annotations

import logging
import math
import struct
import sys
import wave
from pathlib import Path

log = logging.getLogger(__name__)


def generate_beep_wav(path: Path, freq: float = 880.0, duration: float = 0.4, rate: int = 44100) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(rate * duration)
    with wave.open(str(path), "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = bytearray()
        for i in range(n):
            # deux bips successifs, enveloppe douce pour éviter les clics
            env = min(1.0, i / 400, (n - i) / 400)
            on = (i // (n // 4)) % 2 == 0
            val = int(0.6 * 32767 * env * math.sin(2 * math.pi * freq * i / rate)) if on else 0
            frames += struct.pack("<h", val)
        w.writeframes(bytes(frames))
    return path


class SoundAlert:
    def __init__(self, wav_path: Path):
        self.wav_path = Path(wav_path)
        if not self.wav_path.exists():
            generate_beep_wav(self.wav_path)
        self._effect = None
        try:
            from PyQt5.QtCore import QUrl
            from PyQt5.QtMultimedia import QSoundEffect

            self._effect = QSoundEffect()
            self._effect.setSource(QUrl.fromLocalFile(str(self.wav_path.resolve())))
            self._effect.setVolume(0.8)
        except Exception as exc:  # noqa: BLE001
            log.info("QtMultimedia indisponible (%s), repli winsound", exc)
            self._effect = None

    def play(self) -> None:
        try:
            if self._effect is not None:
                self._effect.play()
            elif sys.platform == "win32":
                import winsound
                winsound.PlaySound(str(self.wav_path), winsound.SND_FILENAME | winsound.SND_ASYNC)
        except Exception as exc:  # noqa: BLE001
            log.warning("Lecture du son impossible : %s", exc)
