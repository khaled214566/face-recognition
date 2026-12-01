"""Configuration globale de SIVAC (Pydantic BaseSettings).

Toutes les valeurs peuvent être surchargées par variables d'environnement
préfixées ``SIVAC_`` ou dans un fichier ``.env`` à la racine du projet.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SIVAC_", env_file=".env", extra="ignore")

    # --- Chemins (hors OneDrive par défaut) ---
    data_dir: Path = Path.home() / "SIVAC_data"

    # --- Visages ---
    face_model: str = "buffalo_l"
    face_threshold: float = 0.45
    face_stride: int = 5
    identity_window: int = 7
    unknown_after: int = 5
    face_det_size: int = 640

    # --- Suivi / pose ---
    pose_model: str = "yolov8n-pose.pt"
    device: str = "auto"  # "auto", "cpu", "cuda", "0"...
    kp_conf: float = 0.5
    history_s: float = 2.0
    track_ttl_s: float = 2.0

    # --- Règles comportementales (unités : hauteurs de corps) ---
    running_speed: float = 1.5
    running_min_s: float = 0.5
    crouch_ratio: float = 1.2
    crouch_knee_angle: float = 110.0
    crouch_min_s: float = 1.0
    arm_extended_angle: float = 150.0
    threat_distance: float = 1.5
    violence_distance: float = 0.6
    violence_wrist_speed: float = 3.0
    violence_window_s: float = 1.0
    violence_ratio: float = 0.6
    loiter_grace_s: float = 1.0
    event_cooldown_s: float = 10.0

    # --- Notifications ---
    smtp_host: Optional[str] = None
    smtp_port: int = 587
    smtp_user: Optional[str] = None
    smtp_password: Optional[str] = None
    smtp_from: Optional[str] = None
    smtp_to: Optional[str] = None
    smtp_ssl: bool = False
    telegram_token: Optional[str] = None
    telegram_chat_id: Optional[str] = None
    notify_min_severity: str = "WARNING"

    @field_validator("notify_min_severity")
    @classmethod
    def _upper_severity(cls, v: str) -> str:
        v = v.strip().upper()
        if v not in ("INFO", "WARNING", "CRITICAL"):
            raise ValueError("notify_min_severity doit valoir INFO, WARNING ou CRITICAL")
        return v

    # --- Chemins dérivés ---
    @property
    def db_path(self) -> Path:
        return self.data_dir / "database.sqlite"

    @property
    def faiss_path(self) -> Path:
        return self.data_dir / "faces.index"

    @property
    def snapshots_dir(self) -> Path:
        return self.data_dir / "snapshots"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"

    @property
    def faces_dir(self) -> Path:
        return self.data_dir / "faces"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.snapshots_dir, self.models_dir, self.exports_dir, self.faces_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
