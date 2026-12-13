
from unittest import result

import pytest

from src.event_engine import IncidentRecord
from src.incident_correlator import CorrelatedIncident
from src.risk_assessor import IncidentRiskAssessor


def create_event(
    event_id="event-1",
    severity="high",
    timestamp=10.0,
    event_type="restricted_zone_entry",
    tracking_id=1,
    session_id="session-1",
):
    return IncidentRecord(
        event_id=event_id,
        video_session_id=session_id,
        event_type=event_type,
        severity=severity,
        description="Test incident",
        timestamp=timestamp,
        tracking_id=tracking_id,
    )


def create_correlated_incident(events):
    return CorrelatedIncident(
        correlation_id="correlation-1",
        video_session_id="session-1",
        tracking_id=1,
        start_timestamp=min(e.timestamp for e in events),
        end_timestamp=max(e.timestamp for e in events),
        events=events,
    )


def test_assesses_individual_incident():
    assessor = IncidentRiskAssessor()

    event = create_event(
        severity="high",
        timestamp=10.0,
    )

    result = assessor.assess(event, reference_timestamp=10.0)

    assert result.risk_score == 40
    assert result.risk_level == "MODERATE"
    assert result.event_count == 1
    assert result.source_id == "event-1"


def test_assesses_correlated_incident():
    assessor = IncidentRiskAssessor()

    events = [
        create_event(
            event_id="event-1",
            severity="high",
            timestamp=10.0,
        ),
        create_event(
            event_id="event-2",
            severity="medium",
            timestamp=15.0,
            event_type="unusual_movement",
        ),
    ]

    incident = create_correlated_incident(events)

    result = assessor.assess(
        incident,
        reference_timestamp=15.0,
    )

    assert result.risk_score == 57
    assert result.risk_level == "HIGH"
    assert result.event_count == 2
    assert len(result.event_types) == 2


@pytest.mark.parametrize(
    "severity, expected_score, expected_level",
    [
        ("low", 20, "LOW"),
        ("medium", 30, "MODERATE"),
        ("high", 40, "MODERATE"),
        ("critical", 50, "HIGH"),
    ],
)
def test_severity_scoring(
    severity,
    expected_score,
    expected_level,
):
    assessor = IncidentRiskAssessor()

    event = create_event(
        severity=severity,
        timestamp=10.0,
    )

    result = assessor.assess(event, 10.0)

    assert result.risk_score == expected_score
    assert result.risk_level == expected_level


def test_repeated_events_increase_score():
    assessor = IncidentRiskAssessor()

    events = [
        create_event("event-1", timestamp=10.0),
        create_event(
            "event-2",
            timestamp=11.0,
            severity="high",
        ),
    ]

    incident = create_correlated_incident(events)

    result = assessor.assess(incident, 11.0)

    assert result.risk_score == 45
    assert any(
        "repetition points" in factor
        for factor in result.contributing_factors
    )


def test_duration_increases_score():
    assessor = IncidentRiskAssessor()

    events = [
        create_event("event-1", timestamp=10.0),
        create_event(
            "event-2",
            timestamp=25.0,
            event_type="unusual_movement",
        ),
    ]

    incident = create_correlated_incident(events)

    result = assessor.assess(incident, 25.0)

    assert result.risk_score == 61
    assert any(
        "duration" in factor
        for factor in result.contributing_factors
    )


def test_recency_increases_score():
    assessor = IncidentRiskAssessor()

    event = create_event(timestamp=10.0)

    recent = assessor.assess(event, reference_timestamp=10.0)
    older = assessor.assess(event, reference_timestamp=40.0)

    assert recent.risk_score > older.risk_score


def test_score_never_exceeds_100():
    assessor = IncidentRiskAssessor()

    events = [
        create_event(
            event_id=f"event-{i}",
            severity="critical",
            timestamp=float(i * 5),
            event_type=f"type-{i}",
        )
        for i in range(1, 10)
    ]

    incident = create_correlated_incident(events)

    result = assessor.assess(
        incident,
        reference_timestamp=45.0,
    )

    assert result.risk_score <= 100


@pytest.mark.parametrize(
    "timestamp",
    [float("nan"), float("inf"), float("-inf"), None, "invalid"],
)
def test_rejects_invalid_reference_timestamp(timestamp):
    assessor = IncidentRiskAssessor()
    event = create_event()

    with pytest.raises(ValueError):
        assessor.assess(event, timestamp)


def test_rejects_reference_timestamp_before_event():
    assessor = IncidentRiskAssessor()

    event = create_event(timestamp=20.0)

    with pytest.raises(ValueError):
        assessor.assess(event, reference_timestamp=10.0)


def test_rejects_empty_correlated_incident():
    assessor = IncidentRiskAssessor()

    incident = CorrelatedIncident(
        correlation_id="empty",
        video_session_id="session-1",
        tracking_id=1,
        start_timestamp=10.0,
        end_timestamp=10.0,
        events=[],
    )

    with pytest.raises(ValueError):
        assessor.assess(incident, reference_timestamp=10.0)


def test_rejects_invalid_incident_type():
    assessor = IncidentRiskAssessor()

    with pytest.raises(TypeError):
        assessor.assess(
            "invalid incident",
            reference_timestamp=10.0,
        )


def test_assessment_to_dict():
    assessor = IncidentRiskAssessor()

    event = create_event()

    result = assessor.assess(event, reference_timestamp=10.0)
    data = result.to_dict()

    assert data["source_id"] == event.event_id
    assert data["risk_score"] == result.risk_score
    assert data["risk_level"] == result.risk_level
    assert isinstance(data["contributing_factors"], list)
