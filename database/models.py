"""Schéma relationnel SQLAlchemy (section 4 du cahier des charges)."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, LargeBinary, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Person(Base):
    __tablename__ = "persons"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    embeddings: Mapped[list["FaceEmbedding"]] = relationship(
        back_populates="person", cascade="all, delete-orphan"
    )


class FaceEmbedding(Base):
    __tablename__ = "face_embeddings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    person_id: Mapped[int] = mapped_column(ForeignKey("persons.id", ondelete="CASCADE"), nullable=False)
    photo_path: Mapped[str] = mapped_column(String(500), default="")
    embedding_index: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)  # id dans FAISS
    angle_type: Mapped[str] = mapped_column(String(10), default="other")  # front/left/right/other
    vector: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)  # float32 x 512, pour reconstruire l'index

    person: Mapped[Person] = relationship(back_populates="embeddings")


class SecurityZone(Base):
    __tablename__ = "security_zones"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    camera_id: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    polygon_points: Mapped[list] = mapped_column(JSON, nullable=False)
    zone_type: Mapped[str] = mapped_column(String(20), default="restricted")
    max_loiter_seconds: Mapped[float] = mapped_column(Float, default=10.0)


class SecurityEvent(Base):
    __tablename__ = "security_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, index=True)
    camera_source: Mapped[str] = mapped_column(String(300), default="")
    event_type: Mapped[str] = mapped_column(String(30), nullable=False, index=True)
    severity: Mapped[str] = mapped_column(String(10), nullable=False)
    person_id: Mapped[Optional[int]] = mapped_column(ForeignKey("persons.id", ondelete="SET NULL"), nullable=True)
    track_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    snapshot_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    description: Mapped[str] = mapped_column(Text, default="")
    acknowledged: Mapped[bool] = mapped_column(Boolean, default=False)
