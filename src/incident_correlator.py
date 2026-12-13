
"""Context-aware correlation of related incident events."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from typing import List

from src.event_engine import IncidentRecord


@dataclass
class CorrelatedIncident:
    """A group of related events involving one tracked object."""

    correlation_id: str
    video_session_id: str
    tracking_id: int
    start_timestamp: float
    end_timestamp: float
    events: List[IncidentRecord]

    @property
    def event_types(self) -> List[str]:
        return sorted({event.event_type for event in self.events})

    @property
    def duration_seconds(self) -> float:
        return self.end_timestamp - self.start_timestamp


class IncidentCorrelator:
    """Groups distinct events for the same tracked object within a time window."""

    def __init__(self, window_seconds: float = 10.0):
        if (
            isinstance(window_seconds, bool)
            or not isinstance(window_seconds, (int, float))
            or not math.isfinite(window_seconds)
            or window_seconds <= 0
        ):
            raise ValueError(
                "window_seconds must be a finite positive number."
            )

        self.window_seconds = float(window_seconds)

    @staticmethod
    def _validate_timestamp(timestamp) -> float:
        """Validate and normalize an event timestamp."""

        if isinstance(timestamp, bool):
            raise ValueError("Event timestamps must be finite numbers.")

        try:
            timestamp = float(timestamp)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "Event timestamps must be finite numbers."
            ) from exc

        if not math.isfinite(timestamp):
            raise ValueError("Event timestamps must be finite numbers.")

        return timestamp

    def correlate(
        self,
        events: List[IncidentRecord],
    ) -> List[CorrelatedIncident]:
        """Group distinct event IDs for the same person and session."""

        grouped = {}
        seen_event_ids = set()

        for event in events:
            timestamp = self._validate_timestamp(event.timestamp)

            if event.tracking_id is None:
                continue

            # Prevent one event from being counted more than once.
            if event.event_id in seen_event_ids:
                continue

            seen_event_ids.add(event.event_id)

            key = (event.video_session_id, event.tracking_id)

            grouped.setdefault(key, []).append(
                (timestamp, event)
            )

        correlated_incidents = []

        for (session_id, tracking_id), group in grouped.items():
            ordered = sorted(
                group,
                key=lambda item: item[0],
            )

            current_group = []

            for item in ordered:
                timestamp, event = item

                if not current_group:
                    current_group.append((timestamp, event))
                    continue

                elapsed = timestamp - current_group[0][0]

                if elapsed <= self.window_seconds:
                    current_group.append((timestamp, event))
                else:
                    self._add_if_correlated(
                        correlated_incidents,
                        session_id,
                        tracking_id,
                        current_group,
                    )

                    current_group = [(timestamp, event)]

            self._add_if_correlated(
                correlated_incidents,
                session_id,
                tracking_id,
                current_group,
            )

        return sorted(
            correlated_incidents,
            key=lambda incident: incident.start_timestamp,
        )

    @staticmethod
    def _add_if_correlated(
        results: List[CorrelatedIncident],
        session_id: str,
        tracking_id: int,
        events,
    ) -> None:
        distinct_types = {
            event.event_type
            for _, event in events
        }

        if len(events) < 2 or len(distinct_types) < 2:
            return

        results.append(
            CorrelatedIncident(
                correlation_id=str(uuid.uuid4()),
                video_session_id=session_id,
                tracking_id=tracking_id,
                start_timestamp=events[0][0],
                end_timestamp=events[-1][0],
                events=[
                    event
                    for _, event in events
                ],
            )
        )
