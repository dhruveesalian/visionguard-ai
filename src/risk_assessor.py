
"""Explainable rule-based incident risk assessment."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Union

from src.event_engine import IncidentRecord
from src.incident_correlator import CorrelatedIncident


@dataclass(slots=True)
class RiskAssessment:
    """Transparent risk assessment for an incident."""

    assessment_id: str
    source_id: str
    risk_score: int
    risk_level: str
    contributing_factors: List[str]
    event_count: int
    event_types: List[str]
    tracking_id: int | None
    video_session_id: str | int | None

    def to_dict(self) -> dict:
        return {
            "assessment_id": self.assessment_id,
            "source_id": self.source_id,
            "risk_score": self.risk_score,
            "risk_level": self.risk_level,
            "contributing_factors": self.contributing_factors,
            "event_count": self.event_count,
            "event_types": self.event_types,
            "tracking_id": self.tracking_id,
            "video_session_id": self.video_session_id,
        }


class IncidentRiskAssessor:
    """Calculate explainable operational risk scores using rules."""

    SEVERITY_POINTS = {
        "low": 10,
        "medium": 20,
        "high": 30,
        "critical": 40,
    }

    def __init__(
        self,
        recency_window_seconds: float = 30.0,
    ) -> None:
        if (
            isinstance(recency_window_seconds, bool)
            or not isinstance(recency_window_seconds, (int, float))
            or not math.isfinite(recency_window_seconds)
            or recency_window_seconds <= 0
        ):
            raise ValueError(
                "recency_window_seconds must be finite and positive."
            )

        self.recency_window_seconds = float(
            recency_window_seconds
        )

    @staticmethod
    def _validate_timestamp(timestamp: float) -> float:
        if isinstance(timestamp, bool):
            raise ValueError("Timestamp must be finite.")

        try:
            value = float(timestamp)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Timestamp must be finite.") from exc

        if not math.isfinite(value):
            raise ValueError("Timestamp must be finite.")

        return value

    @staticmethod
    def _risk_level(score: int) -> str:
        if score >= 75:
            return "CRITICAL"
        if score >= 50:
            return "HIGH"
        if score >= 25:
            return "MODERATE"
        return "LOW"

    def assess(
        self,
        incident: Union[IncidentRecord, CorrelatedIncident],
        reference_timestamp: float,
    ) -> RiskAssessment:
        """Assess one event or one correlated incident."""

        reference_timestamp = self._validate_timestamp(
            reference_timestamp
        )

        if isinstance(incident, CorrelatedIncident):
            events = incident.events
            source_id = incident.correlation_id
            tracking_id = incident.tracking_id
            session_id = incident.video_session_id
            start_timestamp = incident.start_timestamp
            end_timestamp = incident.end_timestamp

        elif isinstance(incident, IncidentRecord):
            events = [incident]
            source_id = incident.event_id
            tracking_id = incident.tracking_id
            session_id = incident.video_session_id
            start_timestamp = incident.timestamp
            end_timestamp = incident.timestamp

        else:
            raise TypeError(
                "incident must be an IncidentRecord or CorrelatedIncident."
            )

        if not events:
            raise ValueError("Incident must contain at least one event.")

        timestamps = [
            self._validate_timestamp(event.timestamp)
            for event in events
        ]

        if reference_timestamp < max(timestamps):
            raise ValueError(
                "Reference timestamp cannot precede incident events."
            )

        event_types = sorted({
            event.event_type for event in events
        })

        # 1. Highest event severity: 10–40 points.
        severity = max(
            (
                self.SEVERITY_POINTS.get(
                    event.severity.lower(), 10
                )
                for event in events
            ),
            default=10,
        )

        score = severity
        factors = [
            f"Highest event severity contributes {severity} points."
        ]

        # 2. Distinct event types: up to 20 points.
        type_points = min(
            max(len(event_types) - 1, 0) * 10,
            20,
        )
        score += type_points

        if type_points:
            factors.append(
                f"{len(event_types)} distinct event types contribute "
                f"{type_points} points."
            )

        # 3. Repeated events: up to 20 points.
        repeated_points = min(
            max(len(events) - 1, 0) * 5,
            20,
        )
        score += repeated_points

        if repeated_points:
            factors.append(
                f"{len(events)} events contribute "
                f"{repeated_points} repetition points."
            )

        # 4. Duration: up to 10 points.
        duration = max(
            0.0,
            end_timestamp - start_timestamp,
        )
        duration_points = min(
            int(duration // 5) * 2,
            10,
        )
        score += duration_points

        if duration_points:
            factors.append(
                f"Incident duration of {duration:.1f}s contributes "
                f"{duration_points} points."
            )

        # 5. Recency: up to 10 points.
        age = reference_timestamp - max(timestamps)

        recency_points = max(
            0,
            int(
                10 * (
                    1 - age / self.recency_window_seconds
                )
            ),
        )
        score += recency_points

        if recency_points:
            factors.append(
                f"Recent activity contributes {recency_points} points."
            )

        score = min(score, 100)

        return RiskAssessment(
            assessment_id=str(__import__("uuid").uuid4()),
            source_id=source_id,
            risk_score=score,
            risk_level=self._risk_level(score),
            contributing_factors=factors,
            event_count=len(events),
            event_types=event_types,
            tracking_id=tracking_id,
            video_session_id=session_id,
        )
