
from src.event_engine import (
    IncidentRecord,
    EVENT_RESTRICTED_ZONE_ENTRY,
    EVENT_UNUSUAL_MOVEMENT,
)
from src.incident_correlator import IncidentCorrelator


def create_event(
    event_id,
    event_type,
    timestamp,
    session_id="session_1",
    tracking_id=10,
):
    return IncidentRecord(
        event_id=event_id,
        video_session_id=session_id,
        event_type=event_type,
        severity="HIGH",
        description=f"Test event: {event_type}",
        timestamp=timestamp,
        tracking_id=tracking_id,
        evidence_path=None,
        supporting_metadata={},
    )


def test_correlates_events_for_same_person_in_same_session():
    events = [
        create_event(
            "event_1",
            EVENT_RESTRICTED_ZONE_ENTRY,
            10.0,
        ),
        create_event(
            "event_2",
            EVENT_UNUSUAL_MOVEMENT,
            15.0,
        ),
    ]

    correlator = IncidentCorrelator(window_seconds=10.0)

    incidents = correlator.correlate(events)

    assert len(incidents) == 1

    correlated = incidents[0]

    assert correlated.video_session_id == "session_1"
    assert correlated.tracking_id == 10
    assert len(correlated.events) == 2
    assert correlated.start_timestamp == 10.0
    assert correlated.end_timestamp == 15.0


def test_does_not_correlate_events_from_different_people():
    events = [
        create_event(
            "event_1",
            EVENT_RESTRICTED_ZONE_ENTRY,
            10.0,
            tracking_id=10,
        ),
        create_event(
            "event_2",
            EVENT_UNUSUAL_MOVEMENT,
            12.0,
            tracking_id=20,
        ),
    ]

    correlator = IncidentCorrelator(window_seconds=10.0)

    incidents = correlator.correlate(events)

    assert incidents == []


def test_does_not_correlate_events_from_different_sessions():
    events = [
        create_event(
            "event_1",
            EVENT_RESTRICTED_ZONE_ENTRY,
            10.0,
            session_id="session_1",
            tracking_id=10,
        ),
        create_event(
            "event_2",
            EVENT_UNUSUAL_MOVEMENT,
            12.0,
            session_id="session_2",
            tracking_id=10,
        ),
    ]

    correlator = IncidentCorrelator(window_seconds=10.0)

    incidents = correlator.correlate(events)

    assert incidents == []


def test_does_not_correlate_events_outside_time_window():
    events = [
        create_event(
            "event_1",
            EVENT_RESTRICTED_ZONE_ENTRY,
            10.0,
        ),
        create_event(
            "event_2",
            EVENT_UNUSUAL_MOVEMENT,
            25.0,
        ),
    ]

    correlator = IncidentCorrelator(window_seconds=10.0)

    incidents = correlator.correlate(events)

    assert incidents == []


def test_ignores_events_without_tracking_id():
    events = [
        create_event(
            "event_1",
            EVENT_RESTRICTED_ZONE_ENTRY,
            10.0,
            tracking_id=None,
        ),
        create_event(
            "event_2",
            EVENT_UNUSUAL_MOVEMENT,
            12.0,
            tracking_id=None,
        ),
    ]

    correlator = IncidentCorrelator(window_seconds=10.0)

    incidents = correlator.correlate(events)

    assert incidents == []


def test_correlator_sorts_events_by_timestamp():
    events = [
        create_event(
            "event_2",
            EVENT_UNUSUAL_MOVEMENT,
            15.0,
        ),
        create_event(
            "event_1",
            EVENT_RESTRICTED_ZONE_ENTRY,
            10.0,
        ),
    ]

    correlator = IncidentCorrelator(window_seconds=10.0)

    incidents = correlator.correlate(events)

    assert len(incidents) == 1
    assert incidents[0].events[0].event_id == "event_1"
    assert incidents[0].events[1].event_id == "event_2"
    assert incidents[0].start_timestamp == 10.0
    assert incidents[0].end_timestamp == 15.0


import pytest


@pytest.mark.parametrize(
    "window_seconds",
    [0, -1, float("inf"), float("-inf"), float("nan")],
)
def test_rejects_invalid_correlation_windows(window_seconds):
    with pytest.raises(ValueError):
        IncidentCorrelator(window_seconds=window_seconds)



@pytest.mark.parametrize(
    "timestamp",
    [float("nan"), float("inf"), float("-inf"), None, "invalid"],
)
def test_rejects_invalid_event_timestamps(timestamp):
    events = [
        create_event(
            "event_1",
            EVENT_RESTRICTED_ZONE_ENTRY,
            timestamp,
        ),
        create_event(
            "event_2",
            EVENT_UNUSUAL_MOVEMENT,
            12.0,
        ),
    ]

    correlator = IncidentCorrelator(window_seconds=10.0)

    with pytest.raises(ValueError):
        correlator.correlate(events)


def test_does_not_correlate_duplicate_event_ids():
    event = create_event(
        "event_1",
        EVENT_RESTRICTED_ZONE_ENTRY,
        10.0,
    )

    duplicate = create_event(
        "event_1",
        EVENT_UNUSUAL_MOVEMENT,
        12.0,
    )

    correlator = IncidentCorrelator(window_seconds=10.0)

    incidents = correlator.correlate([event, duplicate])

    assert incidents == []


def test_separates_independent_incident_groups():
    events = [
        create_event(
            "event_1",
            EVENT_RESTRICTED_ZONE_ENTRY,
            10.0,
        ),
        create_event(
            "event_2",
            EVENT_UNUSUAL_MOVEMENT,
            15.0,
        ),
        create_event(
            "event_3",
            EVENT_RESTRICTED_ZONE_ENTRY,
            40.0,
        ),
        create_event(
            "event_4",
            EVENT_UNUSUAL_MOVEMENT,
            45.0,
        ),
    ]

    correlator = IncidentCorrelator(window_seconds=10.0)

    incidents = correlator.correlate(events)

    assert len(incidents) == 2

    assert incidents[0].start_timestamp == 10.0
    assert incidents[0].end_timestamp == 15.0

    assert incidents[1].start_timestamp == 40.0
    assert incidents[1].end_timestamp == 45.0
