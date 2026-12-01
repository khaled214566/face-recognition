from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PyQt5")
from PyQt5.QtWidgets import QApplication  # noqa: E402

from config.settings import Settings  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_main_window_builds(app, tmp_path):
    from ui.app_context import AppContext
    from ui.main_window import MainWindow

    ctx = AppContext(Settings(data_dir=tmp_path))
    w = MainWindow(ctx)
    assert w.nav.count() == 5
    assert w.stack.count() == 5
    w.close()


def test_frame_to_qimage(app):
    from ui.widgets.video_widget import frame_to_qimage

    img = frame_to_qimage(np.zeros((3, 4, 3), np.uint8))
    assert (img.width(), img.height()) == (4, 3)


def test_zone_editor_normalizes(app):
    from ui.views.zone_editor_view import ZoneCanvas

    c = ZoneCanvas()
    c.set_image(np.zeros((480, 640, 3), np.uint8))
    for x, y in [(0, 0), (320, 0), (640, 480)]:
        c.add_point_image(x, y)
    pts = c.points_normalized()
    assert pts == [(0.0, 0.0), (0.5, 0.0), (1.0, 1.0)]
    assert all(0.0 <= v <= 1.0 for p in pts for v in p)


def test_context_rebuilds_index_from_db(app, tmp_path):
    from ui.app_context import AppContext

    s = Settings(data_dir=tmp_path)
    ctx = AppContext(s)
    p = ctx.db.create_person("Ali")
    ctx.db.add_face_embedding(p.id, np.ones(512, np.float32), "", "front")
    s.faiss_path.unlink(missing_ok=True)
    ctx2 = AppContext(s)
    assert len(ctx2.vectors) == 1


def test_video_worker_file_mode_records_events_and_export(app, tmp_path):
    import cv2
    from fixtures_pose import standing

    from core.behavior.behavior_analyzer import BehaviorAnalyzer
    from core.identity import IdentityResolver
    from core.pipeline import Pipeline
    from core.types import Identity, Zone
    from ui.app_context import AppContext
    from ui.workers.video_worker import VideoWorker

    src = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for _ in range(12):
        w.write(np.full((240, 320, 3), 60, np.uint8))
    w.release()

    s = Settings(data_dir=tmp_path / "data")
    ctx = AppContext(s)

    class T:
        def track(self, f):
            return [standing(1, dx=50)]

        def reset(self):
            pass

    class F:
        def detect(self, f):
            return []

    class R:
        def identify(self, e):
            return Identity(None, "UNKNOWN", 0.0)

    full = [Zone(None, "Tout", str(src), [(0, 0), (1, 0), (1, 1), (0, 1)], "restricted")]
    ctx.make_pipeline = lambda cam: Pipeline(T(), F(), IdentityResolver(R()), BehaviorAnalyzer(s, full))

    out = tmp_path / "out.mp4"
    worker = VideoWorker(ctx, str(src), record_path=out, emit_frames=False)
    got, done = [], []
    worker.event_raised.connect(got.append)
    worker.finished_file.connect(done.append)
    worker.run()  # exécution synchrone pour le test
    assert [d["type"] for d in got] == ["INTRUSION"]
    assert len(ctx.db.list_events()) == 1
    assert Path(got[0]["snapshot_path"]).exists()
    assert done == [str(out)] and out.exists()
