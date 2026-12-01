"""Accès SQLite (sessions et CRUD) pour SIVAC."""
from __future__ import annotations

import threading
from datetime import datetime
from typing import Optional

import numpy as np
from sqlalchemy import create_engine, event, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from core.types import Event, Zone
from database.models import Base, FaceEmbedding, Person, SecurityEvent, SecurityZone


class DatabaseManager:
    """Façade CRUD thread-safe (le worker vidéo et la GUI écrivent tous deux)."""

    def __init__(self, url: str):
        kwargs = {"connect_args": {"check_same_thread": False}}
        if url in ("sqlite://", "sqlite:///:memory:"):
            kwargs["poolclass"] = StaticPool
        self.engine = create_engine(url, **kwargs)

        @event.listens_for(self.engine, "connect")
        def _fk_on(dbapi_conn, _):  # pragma: no cover - trivial
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

        Base.metadata.create_all(self.engine)
        self._session = sessionmaker(self.engine, expire_on_commit=False)
        self._lock = threading.RLock()

    # ------------------------------------------------------------ personnes
    def create_person(self, name: str, notes: Optional[str] = None) -> Person:
        name = name.strip()
        if not name:
            raise ValueError("Le nom ne peut pas être vide.")
        with self._lock, self._session() as s:
            p = Person(name=name, notes=notes)
            s.add(p)
            try:
                s.commit()
            except IntegrityError as exc:
                s.rollback()
                raise ValueError(f"Une personne nommée « {name} » existe déjà.") from exc
            return p

    def list_persons(self) -> list[Person]:
        with self._session() as s:
            return list(s.scalars(select(Person).order_by(Person.name)))

    def get_person(self, person_id: int) -> Optional[Person]:
        with self._session() as s:
            return s.get(Person, person_id)

    def update_person(self, person_id: int, name: Optional[str] = None, notes: Optional[str] = None) -> None:
        with self._lock, self._session() as s:
            p = s.get(Person, person_id)
            if p is None:
                raise ValueError("Personne introuvable.")
            if name is not None:
                p.name = name.strip()
            if notes is not None:
                p.notes = notes
            try:
                s.commit()
            except IntegrityError as exc:
                s.rollback()
                raise ValueError(f"Une personne nommée « {name} » existe déjà.") from exc

    def delete_person(self, person_id: int) -> list[int]:
        with self._lock, self._session() as s:
            p = s.get(Person, person_id)
            if p is None:
                return []
            ids = [e.id for e in p.embeddings]
            s.delete(p)
            s.commit()
            return ids

    def count_embeddings(self, person_id: int) -> int:
        with self._session() as s:
            return len(list(s.scalars(select(FaceEmbedding.id).where(FaceEmbedding.person_id == person_id))))

    def embeddings_for_person(self, person_id: int) -> list[FaceEmbedding]:
        with self._session() as s:
            return list(s.scalars(select(FaceEmbedding).where(FaceEmbedding.person_id == person_id)))

    # ------------------------------------------------------------ embeddings
    def add_face_embedding(self, person_id: int, vector: np.ndarray, photo_path: str, angle_type: str) -> FaceEmbedding:
        vec = np.asarray(vector, dtype=np.float32).reshape(-1)
        with self._lock, self._session() as s:
            e = FaceEmbedding(person_id=person_id, vector=vec.tobytes(), photo_path=photo_path, angle_type=angle_type)
            s.add(e)
            s.flush()
            e.embedding_index = e.id
            s.commit()
            return e

    def all_embeddings(self) -> list[tuple[int, int, np.ndarray]]:
        with self._session() as s:
            rows = s.execute(select(FaceEmbedding.id, FaceEmbedding.person_id, FaceEmbedding.vector)).all()
            return [(r[0], r[1], np.frombuffer(r[2], dtype=np.float32).copy()) for r in rows]

    def person_name_for_embedding(self, embedding_id: int) -> Optional[tuple[int, str]]:
        with self._session() as s:
            row = s.execute(
                select(Person.id, Person.name).join(FaceEmbedding).where(FaceEmbedding.id == embedding_id)
            ).first()
            return (row[0], row[1]) if row else None

    # ------------------------------------------------------------ zones
    @staticmethod
    def _to_zone(z: SecurityZone) -> Zone:
        return Zone(z.id, z.name, z.camera_id, [tuple(p) for p in z.polygon_points], z.zone_type, z.max_loiter_seconds)

    def save_zone(self, zone: Zone) -> int:
        pts = [[float(x), float(y)] for x, y in zone.points]
        with self._lock, self._session() as s:
            row = s.get(SecurityZone, zone.id) if zone.id is not None else None
            if row is None:
                row = SecurityZone()
                s.add(row)
            row.name, row.camera_id, row.polygon_points = zone.name, zone.camera_id, pts
            row.zone_type, row.max_loiter_seconds = zone.zone_type, zone.max_loiter_seconds
            s.commit()
            return row.id

    def list_zones(self, camera_id: Optional[str] = None) -> list[Zone]:
        with self._session() as s:
            q = select(SecurityZone)
            if camera_id is not None:
                q = q.where(SecurityZone.camera_id == camera_id)
            return [self._to_zone(z) for z in s.scalars(q.order_by(SecurityZone.id))]

    def delete_zone(self, zone_id: int) -> None:
        with self._lock, self._session() as s:
            row = s.get(SecurityZone, zone_id)
            if row is not None:
                s.delete(row)
                s.commit()

    # ------------------------------------------------------------ événements
    def add_event(self, ev: Event, camera_source: str, snapshot_path: Optional[str]) -> int:
        with self._lock, self._session() as s:
            row = SecurityEvent(
                timestamp=ev.timestamp,
                camera_source=camera_source,
                event_type=ev.event_type.value if hasattr(ev.event_type, "value") else str(ev.event_type),
                severity=ev.severity.value if hasattr(ev.severity, "value") else str(ev.severity),
                person_id=ev.person_id,
                track_id=ev.track_id,
                snapshot_path=snapshot_path,
                description=ev.description,
            )
            s.add(row)
            s.commit()
            return row.id

    def list_events(
        self,
        event_type: Optional[str] = None,
        severity: Optional[str] = None,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
        limit: int = 500,
    ) -> list[SecurityEvent]:
        with self._session() as s:
            q = select(SecurityEvent)
            if event_type:
                q = q.where(SecurityEvent.event_type == event_type)
            if severity:
                q = q.where(SecurityEvent.severity == severity)
            if since:
                q = q.where(SecurityEvent.timestamp >= since)
            if until:
                q = q.where(SecurityEvent.timestamp <= until)
            q = q.order_by(SecurityEvent.timestamp.desc(), SecurityEvent.id.desc()).limit(limit)
            return list(s.scalars(q))

    def get_event(self, event_id: int) -> Optional[SecurityEvent]:
        with self._session() as s:
            return s.get(SecurityEvent, event_id)

    def acknowledge_event(self, event_id: int) -> None:
        with self._lock, self._session() as s:
            row = s.get(SecurityEvent, event_id)
            if row is not None:
                row.acknowledged = True
                s.commit()
