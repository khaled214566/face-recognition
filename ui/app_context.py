"""Composition de l'application : instancie et relie les adaptateurs (racine de composition)."""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config.settings import Settings, get_settings
from core.behavior.behavior_analyzer import BehaviorAnalyzer
from core.identity import IdentityResolver, Recognizer
from core.pipeline import Pipeline
from database.database_manager import DatabaseManager
from database.vector_store import VectorStore
from services.alert_manager import AlertManager
from services.notifier import Notifier

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"


class AppContext:
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.settings.ensure_dirs()
        self.db = DatabaseManager(f"sqlite:///{self.settings.db_path.as_posix()}")
        self.vectors = VectorStore(self.settings.faiss_path)
        self._sync_index()
        self.notifier = Notifier(self.settings)
        self.alerts = AlertManager(self.db, self.settings.snapshots_dir, self.notifier, self.settings.notify_min_severity)
        self._face_engine = None
        self._face_lock = threading.Lock()

    def _sync_index(self) -> None:
        items = [(eid, vec) for eid, _pid, vec in self.db.all_embeddings()]
        loaded = self.vectors.load()
        if not loaded or len(self.vectors) != len(items):
            log.info("Reconstruction de l'index FAISS (%d visages)", len(items))
            self.vectors.rebuild(items)
            self.vectors.save()

    # ------------------------------------------------------------ modèles (chargement paresseux)
    def face_engine(self):
        with self._face_lock:
            if self._face_engine is None:
                from core.detection.face_engine import FaceEngine
                self._face_engine = FaceEngine(self.settings)
            return self._face_engine

    def make_pipeline(self, camera_id: str) -> Pipeline:
        from core.detection.person_tracker import PersonTracker

        s = self.settings
        tracker = PersonTracker(s)  # un tracker par flux : l'état ByteTrack est propre à la source
        resolver = IdentityResolver(Recognizer(self.vectors, self.db, s.face_threshold),
                                    s.face_stride, s.identity_window, s.unknown_after)
        analyzer = BehaviorAnalyzer(s, self.db.list_zones(camera_id))
        return Pipeline(tracker, self.face_engine(), resolver, analyzer, kp_conf=s.kp_conf)

    # ------------------------------------------------------------ enrôlement
    def add_face(self, person_id: int, image: np.ndarray, angle_type: str):
        emb = self.face_engine().extract_single_embedding(image)  # lève EnrollmentError
        folder = self.settings.faces_dir / str(person_id)
        folder.mkdir(parents=True, exist_ok=True)
        photo = folder / f"{angle_type}_{int(time.time() * 1000)}.jpg"
        ok, buf = cv2.imencode(".jpg", image)
        if ok:
            photo.write_bytes(buf.tobytes())
        row = self.db.add_face_embedding(person_id, emb, str(photo), angle_type)
        self.vectors.add([row.id], emb[None, :])
        self.vectors.save()
        return row

    def delete_person(self, person_id: int) -> None:
        removed = self.db.delete_person(person_id)
        self.vectors.remove(removed)
        self.vectors.save()

    def alarm_wav(self) -> Path:
        return ASSETS_DIR / "alarm.wav"
