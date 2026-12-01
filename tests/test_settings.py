from config.settings import Settings
from core.types import Severity


def test_settings_defaults(tmp_path):
    s = Settings(data_dir=tmp_path)
    assert s.db_path == tmp_path / "database.sqlite"
    assert s.face_threshold == 0.45
    s.ensure_dirs()
    assert s.snapshots_dir.is_dir()


def test_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("SIVAC_RUNNING_SPEED", "2.0")
    assert Settings(data_dir=tmp_path).running_speed == 2.0


def test_severity_rank():
    assert Severity.INFO.rank < Severity.WARNING.rank < Severity.CRITICAL.rank


def test_severity_setting_is_case_insensitive(monkeypatch, tmp_path):
    monkeypatch.setenv("SIVAC_NOTIFY_MIN_SEVERITY", "warning")
    assert Settings(data_dir=tmp_path).notify_min_severity == "WARNING"
