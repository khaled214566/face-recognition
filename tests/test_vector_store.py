import numpy as np
import pytest

pytest.importorskip("faiss")
from database.vector_store import VectorStore  # noqa: E402


def _rand(n):
    return np.random.default_rng(0).random((n, 512)).astype(np.float32) - 0.5


def test_search_finds_self(tmp_path):
    vs = VectorStore(tmp_path / "f.index")
    v = _rand(3)
    vs.add([10, 20, 30], v)
    [(i, score)] = vs.search(v[1])
    assert i == 20 and score == pytest.approx(1.0, abs=1e-4)
    assert len(vs) == 3


def test_remove(tmp_path):
    vs = VectorStore(tmp_path / "f.index")
    v = _rand(2)
    vs.add([1, 2], v)
    vs.remove([1])
    assert all(i != 1 for i, _ in vs.search(v[0], k=2))
    assert len(vs) == 1


def test_save_load(tmp_path):
    p = tmp_path / "f.index"
    vs = VectorStore(p)
    vs.add([5], _rand(1))
    vs.save()
    vs2 = VectorStore(p)
    assert vs2.load() is True and len(vs2) == 1
    assert VectorStore(tmp_path / "absent.index").load() is False


def test_empty_search_returns_empty(tmp_path):
    assert VectorStore(tmp_path / "f.index").search(_rand(1)[0]) == []


def test_rebuild(tmp_path):
    vs = VectorStore(tmp_path / "f.index")
    v = _rand(2)
    vs.add([1], v[:1])
    vs.rebuild([(7, v[0]), (8, v[1])])
    assert len(vs) == 2 and vs.search(v[1])[0][0] == 8
