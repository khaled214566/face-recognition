from fixtures_pose import standing

from config.settings import Settings
from core.behavior.behavior_analyzer import BehaviorAnalyzer
from core.behavior.event_detector import EventDetector
from core.types import Event, EventType, Identity, Severity, Zone

S = Settings(data_dir="/tmp/sivac_test")
FULL = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]


def test_cooldown():
    ed = EventDetector(cooldown_s=10.0)
    ev = Event(EventType.RUNNING, Severity.WARNING, 1, "x")
    assert len(ed.filter([ev], 0.0)) == 1
    assert ed.filter([ev], 2.0) == []
    assert len(ed.filter([ev], 11.0)) == 1
    other = Event(EventType.RUNNING, Severity.WARNING, 2, "y")
    assert len(ed.filter([other], 11.5)) == 1


def test_analyzer_attaches_person_id():
    ba = BehaviorAnalyzer(S, [Zone(1, "Tout", "cam", FULL, "restricted")])
    evs = ba.analyze([standing(5)], 0.0, (640, 480), {5: Identity(3, "Ahmed", 0.7)}, [])
    assert [e.event_type for e in evs] == [EventType.INTRUSION]
    assert evs[0].person_id == 3 and "Ahmed" in evs[0].description


def test_analyzer_unknown_event():
    ba = BehaviorAnalyzer(S, [])
    evs = ba.analyze([standing(4)], 0.0, (640, 480), {}, [4])
    assert [(e.event_type, e.severity) for e in evs] == [(EventType.UNKNOWN_PERSON, Severity.INFO)]


def test_analyzer_purges_and_reports():
    ba = BehaviorAnalyzer(S, [])
    ba.analyze([standing(4)], 0.0, (640, 480), {}, [])
    ba.analyze([], 3.0, (640, 480), {}, [])
    assert ba.last_purged == [4]
