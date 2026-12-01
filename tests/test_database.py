from datetime import datetime, timedelta

import numpy as np
import pytest

from core.types import Event, EventType, Severity, Zone
from database.database_manager import DatabaseManager


@pytest.fixture
def db():
    return DatabaseManager("sqlite://")


def test_person_crud(db):
    p = db.create_person("Ahmed", notes="test")
    assert p.id is not None
    with pytest.raises(ValueError):
        db.create_person("Ahmed")
    db.update_person(p.id, name="Ahmed B.", notes="maj")
    got = db.get_person(p.id)
    assert got.name == "Ahmed B." and got.notes == "maj"
    assert [x.name for x in db.list_persons()] == ["Ahmed B."]


def test_delete_person_returns_embedding_ids(db):
    p = db.create_person("Sara")
    e1 = db.add_face_embedding(p.id, np.ones(512, np.float32), "a.jpg", "front")
    e2 = db.add_face_embedding(p.id, np.ones(512, np.float32), "b.jpg", "left")
    removed = db.delete_person(p.id)
    assert sorted(removed) == sorted([e1.id, e2.id])
    assert db.all_embeddings() == []
    assert db.get_person(p.id) is None


def test_embedding_roundtrip(db):
    p = db.create_person("Ali")
    v = np.random.rand(512).astype(np.float32)
    e = db.add_face_embedding(p.id, v, "x.jpg", "other")
    assert e.embedding_index == e.id
    [(eid, pid, vec)] = db.all_embeddings()
    assert eid == e.id and pid == p.id and np.allclose(vec, v)
    assert db.person_name_for_embedding(e.id) == (p.id, "Ali")
    assert db.person_name_for_embedding(9999) is None


def test_zone_roundtrip(db):
    z = Zone(None, "Porte", "cam0", [(0.1, 0.2), (0.5, 0.2), (0.5, 0.9)], "restricted", 5.0)
    zid = db.save_zone(z)
    db.save_zone(Zone(None, "Autre", "cam1", [(0, 0), (1, 0), (1, 1)], "loitering"))
    zones = db.list_zones("cam0")
    assert len(zones) == 1
    assert zones[0].id == zid and zones[0].points == [(0.1, 0.2), (0.5, 0.2), (0.5, 0.9)]
    assert zones[0].max_loiter_seconds == 5.0
    z.id = zid
    z.name = "Porte A"
    db.save_zone(z)
    assert db.list_zones("cam0")[0].name == "Porte A"
    db.delete_zone(zid)
    assert db.list_zones("cam0") == []


def test_events_filter_and_ack(db):
    now = datetime.now()
    db.add_event(Event(EventType.INTRUSION, Severity.CRITICAL, 1, "a", now - timedelta(minutes=2)), "cam0", "s1.jpg")
    db.add_event(Event(EventType.RUNNING, Severity.WARNING, 2, "b", now - timedelta(minutes=1)), "cam0", "s2.jpg")
    eid = db.add_event(Event(EventType.RUNNING, Severity.INFO, 3, "c", now), "cam0", "s3.jpg")
    assert [e.description for e in db.list_events()] == ["c", "b", "a"]
    assert len(db.list_events(event_type="RUNNING")) == 2
    assert len(db.list_events(severity="CRITICAL")) == 1
    assert len(db.list_events(since=now - timedelta(seconds=90))) == 2
    db.acknowledge_event(eid)
    assert db.list_events(event_type="RUNNING")[0].acknowledged is True
