"""Point d'entrée de SIVAC."""
from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Pré-charger onnxruntime et torch avant PyQt5/faiss évite les conflits de DLL
# sous Windows (access violation dans onnxruntime et WinError 1114 sur c10.dll).
import onnxruntime  # noqa: F401
import torch  # noqa: F401

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QMessageBox

from config.settings import get_settings


def setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s : %(message)s")
    file_h = RotatingFileHandler(log_dir / "sivac.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    file_h.setFormatter(fmt)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logging.basicConfig(level=logging.INFO, handlers=[file_h, console])


def main() -> int:
    settings = get_settings()
    settings.ensure_dirs()
    setup_logging(settings.data_dir / "logs")

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication(sys.argv)
    app.setApplicationName("SIVAC")
    qss = Path(__file__).resolve().parent / "assets" / "style.qss"
    if qss.exists():
        app.setStyleSheet(qss.read_text(encoding="utf-8"))

    from ui.app_context import AppContext
    from ui.main_window import MainWindow

    try:
        ctx = AppContext(settings)
    except Exception as exc:  # noqa: BLE001
        logging.exception("Initialisation impossible")
        QMessageBox.critical(None, "SIVAC", f"Initialisation impossible :\n{exc}")
        return 1
    window = MainWindow(ctx)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
