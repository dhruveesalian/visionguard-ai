"""Tests for ByteTrack tracking, zone geometry, crowd thresholds, movement, and event engine."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import RestrictedZoneConfig
from src.crowd_analyzer import CrowdAnalyzer
from src.detector import DetectionItem
from src.event_engine import (
    EVENT_CROWD_THRESHOLD,
    EVENT_MANUAL_INCIDENT,
    EVENT_RESTRICTED_ZONE_ENTRY,
    IncidentEventEngine,
)
from src.evidence_manager import EvidenceManager
from src.movement_analyzer import MovementAnalyzer
from src.tracker import MultiObjectTracker, TrackedObject
from src.zone_monitor import RestrictedZoneMonitor


def test_bytetrack_maintains_persistent_id_across_frames() -> None:
    tracker = MultiObjectTracker(class_names={0: "person"})
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    observed_ids = set()

    for step in range(8):
        dx = step * 8.0
        det = DetectionItem(
            class_id=0,
            class_name="person",
            confidence=0.90,
            x1=100.0 + dx,
            y1=120.0,
            x2=160.0 + dx,
            y2=280.0,
        )
        tracks = tracker.update([det], frame=frame, frame_number=step, timestamp=step * 0.1)
        for trk in tracks:
            observed_ids.add(trk.track_id)

    assert len(observed_ids) == 1, f"Expected 1 persistent track ID, got {observed_ids}"
    assert len(tracker.unique_person_ids) == 1
    trajectories = tracker.get_trajectories()
    assert len(trajectories[next(iter(observed_ids))]) == 8


def test_restricted_zone_deduplication_and_reentry_cooldown() -> None:
    zone = RestrictedZoneConfig(
        zone_id="z1",
        name="Loading Bay",
        polygon=[[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]],
    )
    monitor = RestrictedZoneMonitor(zones=[zone], exit_cooldown_seconds=3.0)

    def make_person(cx: float) -> TrackedObject:
        return TrackedObject(
            track_id=7, class_id=0, class_name="person", confidence=0.9,
            x1=cx - 20, y1=100, x2=cx + 20, y2=200,
        )

    # t=0.0 outside (x=100 < 500)
    assert monitor.update([make_person(100)], 1000, 500, 0.0) == []
    # t=1.0 enters (x=650 >= 500) -> 1 event
    entries1 = monitor.update([make_person(650)], 1000, 500, 1.0)
    assert len(entries1) == 1
    # t=2.0..3.0 continuous presence -> 0 duplicate events
    assert monitor.update([make_person(680)], 1000, 500, 2.0) == []
    assert monitor.update([make_person(700)], 1000, 500, 3.0) == []
    # t=4.0 exits, t=5.0 re-enters after only 1s (< 3.0s cooldown) -> suppressed
    assert monitor.update([make_person(200)], 1000, 500, 4.0) == []
    assert monitor.update([make_person(650)], 1000, 500, 5.0) == []
    # t=6.0 exits again, remains outside until t=9.5 (3.5s >= 3.0s) -> new entry emitted
    assert monitor.update([make_person(200)], 1000, 500, 6.0) == []
    entries2 = monitor.update([make_person(650)], 1000, 500, 9.5)
    assert len(entries2) == 1


def test_crowd_threshold_and_event_engine_cooldown(tmp_path) -> None:
    crowd = CrowdAnalyzer(crowd_threshold=2)
    engine = IncidentEventEngine(
        video_session_id=1, cooldown_seconds=5.0, crowd_threshold=2
    )

    people = [
        TrackedObject(i, 0, "person", 0.85, 10 * i, 10, 10 * i + 20, 60)
        for i in range(1, 4)  # 3 people > threshold 2
    ]

    obs1 = crowd.update(people, frame_number=0, timestamp=0.0)
    ev1 = engine.evaluate_frame(timestamp=0.0, zone_entries=[], crowd_obs=obs1)
    assert len(ev1) == 1
    assert ev1[0].event_type == EVENT_CROWD_THRESHOLD
    assert ev1[0].supporting_metadata["source"] == "rule_engine"
    assert "confidence" not in ev1[0].supporting_metadata

    # Within 5s cooldown -> deduplicated
    obs2 = crowd.update(people, frame_number=10, timestamp=2.0)
    ev2 = engine.evaluate_frame(timestamp=2.0, zone_entries=[], crowd_obs=obs2)
    assert len(ev2) == 0

    # After cooldown expires -> new alert
    obs3 = crowd.update(people, frame_number=60, timestamp=6.0)
    ev3 = engine.evaluate_frame(timestamp=6.0, zone_entries=[], crowd_obs=obs3)
    assert len(ev3) == 1
    assert crowd.max_people_count == 3

    # Evidence saving & CSV export
    mgr = EvidenceManager(evidence_root=tmp_path / "evidence")
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    saved = mgr.save_evidence_frame(frame, ev1[0], session_tag="session_test")
    assert saved.exists()
    csv_file = mgr.export_events_csv([e.to_dict() for e in engine.events], tmp_path / "ev.csv")
    assert csv_file.exists() and "crowd_threshold_exceeded" in csv_file.read_text(encoding="utf-8")


def test_movement_analyzer_computes_speed_and_direction() -> None:
    tracker = MultiObjectTracker(class_names={0: "person"})
    mv = MovementAnalyzer(unusual_speed_px_per_sec=150.0)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    signals = []
    for step in range(8):
        dx = step * 12.0  # 12 px per 0.05s = 240 px/s East (realistic frame-to-frame overlap)
        det = DetectionItem(0, "person", 0.92, 50 + dx, 100, 110 + dx, 200)
        tracks = tracker.update([det], frame=frame, frame_number=step, timestamp=step * 0.05)
        signals.extend(mv.update(tracks, tracker.lifecycles, step * 0.05))

    assert len(mv.track_metrics) == 1
    metric = next(iter(mv.track_metrics.values()))
    assert metric.direction_label == "E"
    assert metric.speed_px_per_sec == pytest.approx(240.0, rel=0.1)
    assert any(s.reason == "rapid_movement" for s in signals)


def test_manual_incident_creation() -> None:
    engine = IncidentEventEngine(video_session_id=42)
    ev = engine.create_manual_incident("Suspicious unattended package", timestamp=12.5, severity="high")
    assert ev.event_type == EVENT_MANUAL_INCIDENT
    assert ev.severity == "high"
    assert ev.supporting_metadata["source"] == "operator_manual"

def test_polygon_zone_temporary_tracking_loss_does_not_duplicate_event():
    zone = RestrictedZoneConfig(
        zone_id="z1",
        name="Loading Bay",
        polygon=[[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]],
    )

    monitor = RestrictedZoneMonitor(
        zones=[zone],
        exit_cooldown_seconds=3.0,
        missing_grace_frames=3,
    )

    person = TrackedObject(
        track_id=7,
        class_id=0,
        class_name="person",
        confidence=0.9,
        x1=630,
        y1=100,
        x2=670,
        y2=200,
    )

    # Initial entry.
    events = monitor.update([person], 1000, 500, 1.0)
    assert len(events) == 1

    # Temporary disappearance: fewer than 3 frames.
    monitor.update([], 1000, 500, 2.0)
    monitor.update([], 1000, 500, 3.0)

    # Same track reappears inside.
    events = monitor.update([person], 1000, 500, 4.0)

    assert len(events) == 0
    assert len(monitor.events) == 1

def test_polygon_zone_entry_resets_after_tracking_loss_grace_expires():
    zone = RestrictedZoneConfig(
        zone_id="z1",
        name="Loading Bay",
        polygon=[[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]],
    )

    monitor = RestrictedZoneMonitor(
        zones=[zone],
        exit_cooldown_seconds=3.0,
        missing_grace_frames=3,
    )

    person = TrackedObject(
        track_id=7,
        class_id=0,
        class_name="person",
        confidence=0.9,
        x1=630,
        y1=100,
        x2=670,
        y2=200,
    )

    # Initial entry.
    events = monitor.update([person], 1000, 500, 1.0)
    assert len(events) == 1

    # Disappearance reaches the 3-frame grace limit.
    monitor.update([], 1000, 500, 2.0)
    monitor.update([], 1000, 500, 3.0)
    monitor.update([], 1000, 500, 4.0)

    # Re-entry after the exit cooldown has expired.
    events = monitor.update([person], 1000, 500, 8.0)
    assert len(events) == 1
    assert len(monitor.events) == 2    


def test_event_engine_rejects_negative_cooldown():
    with pytest.raises(ValueError):
        IncidentEventEngine(cooldown_seconds=-1.0)


def test_event_engine_rejects_invalid_thresholds():
    with pytest.raises(ValueError):
        IncidentEventEngine(crowd_threshold=0)

    with pytest.raises(ValueError):
        IncidentEventEngine(unusual_speed_px_per_sec=-10.0)


def test_event_engine_rejects_non_finite_timestamps():
    engine = IncidentEventEngine(video_session_id=1)

    with pytest.raises(ValueError):
        engine.evaluate_frame(
            timestamp=float("nan"),
            zone_entries=[],
        )

    with pytest.raises(ValueError):
        engine.evaluate_frame(
            timestamp=float("inf"),
            zone_entries=[],
        )
