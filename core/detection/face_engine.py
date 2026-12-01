"""Détection et embeddings faciaux avec InsightFace (SCRFD + ArcFace, pack buffalo_l)."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

from core.types import FaceDetection

log = logging.getLogger(__name__)


class EnrollmentError(ValueError):
    """Photo d'enrôlement inutilisable."""


class NoFaceError(EnrollmentError):
    def __init__(self):
        super().__init__("Aucun visage détecté sur l'image. Rapprochez-vous et regardez la caméra.")


class MultipleFacesError(EnrollmentError):
    def __init__(self, n: int):
        super().__init__(f"{n} visages détectés : une seule personne doit être visible pendant l'enrôlement.")


def _providers(device: str) -> tuple[list[str], int]:
    try:
        import onnxruntime as ort
        available = ort.get_available_providers()
    except Exception:  # noqa: BLE001
        available = ["CPUExecutionProvider"]
    want_gpu = device in ("auto", "cuda") or device.isdigit()
    if want_gpu and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"], 0
    return ["CPUExecutionProvider"], -1


class FaceEngine:
    def __init__(self, settings: Any = None, app: Any = None):
        if app is not None:
            self.app = app
            return
        from insightface.app import FaceAnalysis

        providers, ctx_id = _providers(settings.device)
        log.info("Chargement InsightFace %s (%s)", settings.face_model, providers[0])
        # seuls détection + reconnaissance : on évite les modules âge/genre/landmarks 3D (gain CPU)
        self.app = FaceAnalysis(name=settings.face_model, root=str(settings.models_dir), providers=providers,
                                allowed_modules=["detection", "recognition"])
        size = settings.face_det_size
        self.app.prepare(ctx_id=ctx_id, det_size=(size, size))

    @classmethod
    def from_app(cls, app: Any) -> "FaceEngine":
        return cls(app=app)

    def detect(self, frame: np.ndarray) -> list[FaceDetection]:
        out = []
        for f in self.app.get(frame):
            emb = getattr(f, "normed_embedding", None)
            if emb is None:
                continue
            x1, y1, x2, y2 = [float(v) for v in f.bbox[:4]]
            out.append(FaceDetection((x1, y1, x2, y2), np.asarray(emb, np.float32), float(getattr(f, "det_score", 1.0))))
        return out

    def extract_single_embedding(self, image: np.ndarray) -> np.ndarray:
        faces = self.detect(image)
        if not faces:
            raise NoFaceError()
        if len(faces) > 1:
            raise MultipleFacesError(len(faces))
        return faces[0].embedding
