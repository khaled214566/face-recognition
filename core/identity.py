"""Association visages ↔ pistes et identité stable par vote."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from typing import Any, Optional, Protocol

import numpy as np

from core.types import UNKNOWN, FaceDetection, Identity, Track


class RecognizerLike(Protocol):
    def identify(self, embedding: np.ndarray) -> Identity: ...


class Recognizer:
    """Cherche l'embedding le plus proche dans l'index et le traduit en personne."""

    def __init__(self, store: Any, db: Any, threshold: float):
        self.store, self.db, self.threshold = store, db, threshold

    def identify(self, embedding: np.ndarray) -> Identity:
        hits = self.store.search(embedding, k=1)
        if not hits:
            return Identity(None, UNKNOWN, 0.0)
        emb_id, score = hits[0]
        if score < self.threshold:
            return Identity(None, UNKNOWN, score)
        info = self.db.person_name_for_embedding(emb_id)
        if info is None:
            return Identity(None, UNKNOWN, score)
        return Identity(info[0], info[1], score)


def _assign(face: FaceDetection, tracks: list[Track]) -> Optional[int]:
    fx = (face.bbox[0] + face.bbox[2]) / 2
    fy = (face.bbox[1] + face.bbox[3]) / 2
    best, best_area = None, float("inf")
    for t in tracks:
        x1, y1, x2, y2 = t.bbox
        top_third = y1 + (y2 - y1) / 3
        if x1 <= fx <= x2 and y1 <= fy <= top_third:
            area = (x2 - x1) * (y2 - y1)
            if area < best_area:
                best, best_area = t.track_id, area
    return best


class IdentityResolver:
    def __init__(self, recognizer: RecognizerLike, stride: int = 5, window: int = 7, unknown_after: int = 5):
        self.recognizer = recognizer
        self.stride = max(1, stride)
        self.window = window
        self.unknown_after = unknown_after
        self._votes: dict[int, deque[Identity]] = defaultdict(lambda: deque(maxlen=self.window))
        self._unknown_count: dict[int, int] = defaultdict(int)
        self._reported: set[int] = set()

    def should_run(self, frame_index: int) -> bool:
        return frame_index % self.stride == 0

    def update(self, frame_index: int, tracks: list[Track], faces: list[FaceDetection]) -> tuple[dict[int, Identity], list[int]]:
        newly_unknown: list[int] = []
        for f in faces:
            tid = _assign(f, tracks)
            if tid is None:
                continue
            ident = self.recognizer.identify(f.embedding)
            self._votes[tid].append(ident)
            if ident.known:
                self._unknown_count[tid] = 0
            else:
                self._unknown_count[tid] += 1
                if self._unknown_count[tid] >= self.unknown_after and tid not in self._reported:
                    self._reported.add(tid)
                    newly_unknown.append(tid)
        active = {t.track_id for t in tracks}
        return {tid: self._current(tid) for tid in active if self._votes.get(tid)}, newly_unknown

    def _current(self, tid: int) -> Identity:
        votes = self._votes[tid]
        counts = Counter(v.person_id for v in votes)
        winner, _ = counts.most_common(1)[0]
        matches = [v for v in votes if v.person_id == winner]
        score = float(np.mean([v.score for v in matches]))
        return Identity(winner, matches[-1].name, score)

    def forget(self, track_ids: list[int]) -> None:
        for tid in track_ids:
            self._votes.pop(tid, None)
            self._unknown_count.pop(tid, None)
            self._reported.discard(tid)

    def reset(self) -> None:
        self._votes.clear()
        self._unknown_count.clear()
        self._reported.clear()
