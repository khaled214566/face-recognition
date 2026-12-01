"""Index vectoriel FAISS des embeddings faciaux (similarité cosinus)."""
from __future__ import annotations

import threading
from pathlib import Path

import faiss
import numpy as np


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    if v.ndim == 1:
        v = v[None, :]
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return np.ascontiguousarray(v / norms)


class VectorStore:
    """IndexIDMap(IndexFlatIP) : produit scalaire sur vecteurs L2-normalisés = cosinus.

    L'identifiant FAISS de chaque vecteur est l'id SQL de ``FaceEmbedding``,
    ce qui permet la suppression ciblée d'une personne.
    """

    def __init__(self, path: Path, dim: int = 512):
        self.path = Path(path)
        self.dim = dim
        self._lock = threading.RLock()
        self._index = self._new_index()

    def _new_index(self):
        return faiss.IndexIDMap(faiss.IndexFlatIP(self.dim))

    def __len__(self) -> int:
        return int(self._index.ntotal)

    def add(self, ids: list[int], vectors: np.ndarray) -> None:
        with self._lock:
            self._index.add_with_ids(_normalize(vectors), np.asarray(ids, dtype=np.int64))

    def remove(self, ids: list[int]) -> None:
        if not ids:
            return
        with self._lock:
            self._index.remove_ids(np.asarray(ids, dtype=np.int64))

    def search(self, vector: np.ndarray, k: int = 1) -> list[tuple[int, float]]:
        with self._lock:
            if self._index.ntotal == 0:
                return []
            scores, ids = self._index.search(_normalize(vector), min(k, self._index.ntotal))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self._index, str(self.path))

    def load(self) -> bool:
        if not self.path.exists():
            return False
        with self._lock:
            self._index = faiss.read_index(str(self.path))
        return True

    def rebuild(self, items: list[tuple[int, np.ndarray]]) -> None:
        with self._lock:
            self._index = self._new_index()
            if items:
                ids = [i for i, _ in items]
                self.add(ids, np.stack([v for _, v in items]))
