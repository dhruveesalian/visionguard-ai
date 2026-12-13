
"""Rule-based Incident Intelligence Engine with deduplication and cooldown control."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.crowd_analyzer import CrowdFrameObservation
from src.movement_analyzer import UnusualMovementSignal
from src.tracker import TrackLifecycle
from src.zone_monitor import ZoneEntryEvent

EVENT_RESTRICTED_ZONE_ENTRY = "restricted_zone_entry"
EVENT_CROWD_THRESHOLD = "crowd_threshold_exceeded"
EVENT_UNUSUAL_MOVEMENT = "unusual_movement"
EVENT_TRACKING_INTERRUPTION = "tracking_interruption"
EVENT_MANUAL_INCIDENT = "manual_incident"

SUPPORTED_EVENT_CATEGORIES: Tuple[str, ...] = (
    EVENT_RESTRICTED_ZONE_ENTRY,
    EVENT_CROWD_THRESHOLD,
    EVENT_UNUSUAL_MOVEMENT,
    EVENT_TRACKING_INTERRUPTION,
    EVENT_MANUAL_INCIDENT,
)


@dataclass(slots=True)
class IncidentRecord:
    """Structured rule-based incident record."""

    event_id: str
    video_session_id: Optional[int]
    event_type: str
    severity: str
    description: str
    timestamp: float
    tracking_id: Optional[int] = None
    evidence_path: Optional[str] = None
    supporting_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "video_session_id": self.video_session_id,
            "event_type": self.event_type,
            "severity": self.severity,
            "description": self.description,
            "timestamp": round(self.timestamp, 3),
            "tracking_id": self.tracking_id,
            "evidence_path": self.evidence_path,
            "supporting_metadata": self.supporting_metadata,
        }


class IncidentEventEngine:
    """Configurable rule-based event evaluator with deduplication."""

    def __init__(
        self,
        video_session_id: Optional[int] = None,
        cooldown_seconds: float = 8.0,
        crowd_threshold: int = 5,
        unusual_speed_px_per_sec: float = 260.0,
    ) -> None:

        if not math.isfinite(cooldown_seconds) or cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be finite and non-negative.")

        if crowd_threshold < 1:
            raise ValueError("crowd_threshold must be at least 1.")

        if (
            not math.isfinite(unusual_speed_px_per_sec)
            or unusual_speed_px_per_sec < 0
        ):
            raise ValueError(
                "unusual_speed_px_per_sec must be finite and non-negative."
            )

        self.video_session_id: Optional[int] = video_session_id
        self.cooldown_seconds = float(cooldown_seconds)
        self.crowd_threshold = int(crowd_threshold)
        self.unusual_speed_px_per_sec = float(unusual_speed_px_per_sec)

        self._last_emitted_ts: Dict[Tuple[str, str], float] = {}
        self.events: List[IncidentRecord] = []

    @staticmethod
    def _validate_timestamp(timestamp: float) -> float:
        """Reject invalid timestamps before event processing."""

        try:
            value = float(timestamp)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Timestamp must be a finite number.") from exc

        if not math.isfinite(value):
            raise ValueError("Timestamp must be a finite number.")

        return value

    def reset(self, video_session_id: Optional[int] = None) -> None:
        if video_session_id is not None:
            self.video_session_id = video_session_id

        self._last_emitted_ts.clear()
        self.events.clear()

    def _can_emit(
        self,
        event_type: str,
        dedup_key: str,
        timestamp: float,
    ) -> bool:

        timestamp = self._validate_timestamp(timestamp)

        key = (event_type, dedup_key)
        prev_ts = self._last_emitted_ts.get(key)

        if prev_ts is not None:
            elapsed = timestamp - prev_ts

            # Do not allow an older timestamp to bypass cooldown.
            if elapsed < 0:
                return False

            if elapsed < self.cooldown_seconds:
                return False

        self._last_emitted_ts[key] = timestamp
        return True

    def _make_event(
        self,
        event_type: str,
        severity: str,
        description: str,
        timestamp: float,
        tracking_id: Optional[int] = None,
        supporting_metadata: Optional[Dict[str, Any]] = None,
    ) -> IncidentRecord:

        timestamp = self._validate_timestamp(timestamp)

        record = IncidentRecord(
            event_id=str(uuid.uuid4()),
            video_session_id=self.video_session_id,
            event_type=event_type,
            severity=severity,
            description=description,
            timestamp=timestamp,
            tracking_id=tracking_id,
            evidence_path=None,
            supporting_metadata=supporting_metadata or {},
        )

        self.events.append(record)
        return record

    def evaluate_frame(
        self,
        timestamp: float,
        zone_entries: List[ZoneEntryEvent],
        crowd_obs: Optional[CrowdFrameObservation] = None,
        movement_signals: Optional[List[UnusualMovementSignal]] = None,
        interrupted_tracks: Optional[List[TrackLifecycle]] = None,
    ) -> List[IncidentRecord]:

        timestamp = self._validate_timestamp(timestamp)

        emitted: List[IncidentRecord] = []

        # 1. Restricted-zone entry
        for entry in zone_entries:
            dedup_key = f"{entry.zone_id}:{entry.track_id}"

            if self._can_emit(
                EVENT_RESTRICTED_ZONE_ENTRY,
                dedup_key,
                entry.timestamp,
            ):
                emitted.append(
                    self._make_event(
                        event_type=EVENT_RESTRICTED_ZONE_ENTRY,
                        severity="critical",
                        description=(
                            f"Rule trigger: Tracked {entry.class_name} "
                            f"(ID #{entry.track_id}) entered restricted "
                            f"polygon '{entry.zone_name}' "
                            f"at t={entry.timestamp:.2f}s."
                        ),
                        timestamp=entry.timestamp,
                        tracking_id=entry.track_id,
                        supporting_metadata={
                            "source": "rule_engine",
                            "zone_id": entry.zone_id,
                            "zone_name": entry.zone_name,
                            "anchor_point_px": [
                                round(entry.position[0], 1),
                                round(entry.position[1], 1),
                            ],
                        },
                    )
                )

        # 2. Crowd threshold exceeded
        if crowd_obs is not None and crowd_obs.threshold_exceeded:
            if self._can_emit(
                EVENT_CROWD_THRESHOLD,
                "global_crowd",
                crowd_obs.timestamp,
            ):
                severity = (
                    "critical"
                    if crowd_obs.people_count >= crowd_obs.threshold + 3
                    else "high"
                )

                emitted.append(
                    self._make_event(
                        event_type=EVENT_CROWD_THRESHOLD,
                        severity=severity,
                        description=(
                            f"Rule trigger: Detected {crowd_obs.people_count} "
                            f"people in frame, exceeding configured threshold "
                            f"of {crowd_obs.threshold} "
                            f"at t={crowd_obs.timestamp:.2f}s."
                        ),
                        timestamp=crowd_obs.timestamp,
                        supporting_metadata={
                            "source": "rule_engine",
                            "people_count": crowd_obs.people_count,
                            "crowd_threshold": crowd_obs.threshold,
                            "frame_number": crowd_obs.frame_number,
                        },
                    )
                )

        # 3. Unusual movement
        for sig in movement_signals or []:
            dedup_key = f"{sig.track_id}:{sig.reason}"

            if self._can_emit(
                EVENT_UNUSUAL_MOVEMENT,
                dedup_key,
                sig.timestamp,
            ):
                if sig.reason == "rapid_movement":
                    desc = (
                        f"Rule trigger: Tracked {sig.class_name} "
                        f"(ID #{sig.track_id}) reached "
                        f"{sig.measured_speed_px_per_sec:.1f} px/s "
                        f"(threshold {self.unusual_speed_px_per_sec:.1f} px/s)."
                    )
                    severity = "medium"
                else:
                    desc = (
                        f"Rule trigger: Tracked {sig.class_name} "
                        f"(ID #{sig.track_id}) remained nearly stationary "
                        f"({sig.displacement_px:.1f} px net shift over "
                        f"{sig.duration_seconds:.1f}s)."
                    )
                    severity = "low"

                emitted.append(
                    self._make_event(
                        event_type=EVENT_UNUSUAL_MOVEMENT,
                        severity=severity,
                        description=desc,
                        timestamp=sig.timestamp,
                        tracking_id=sig.track_id,
                        supporting_metadata={
                            "source": "rule_engine",
                            "reason": sig.reason,
                            "measured_speed_px_per_sec": round(
                                sig.measured_speed_px_per_sec, 2
                            ),
                            "displacement_px": round(sig.displacement_px, 2),
                            "duration_seconds": round(sig.duration_seconds, 2),
                        },
                    )
                )

        # 4. Tracking interruption
        for lifecycle in interrupted_tracks or []:
            dedup_key = f"interrupt:{lifecycle.track_id}"

            if self._can_emit(
                EVENT_TRACKING_INTERRUPTION,
                dedup_key,
                timestamp,
            ):
                emitted.append(
                    self._make_event(
                        event_type=EVENT_TRACKING_INTERRUPTION,
                        severity="low",
                        description=(
                            f"Rule trigger: Tracked {lifecycle.class_name} "
                            f"(ID #{lifecycle.track_id}) lost after "
                            f"{lifecycle.observations} frames "
                            f"(last seen at t={lifecycle.last_seen_ts:.2f}s)."
                        ),
                        timestamp=timestamp,
                        tracking_id=lifecycle.track_id,
                        supporting_metadata={
                            "source": "rule_engine",
                            "last_seen_ts": round(lifecycle.last_seen_ts, 2),
                            "observations": lifecycle.observations,
                        },
                    )
                )

        return emitted

    def create_manual_incident(
        self,
        description: str,
        timestamp: float,
        severity: str = "medium",
        tracking_id: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IncidentRecord:

        timestamp = self._validate_timestamp(timestamp)

        clean_severity = severity.lower().strip()

        if clean_severity not in {"low", "medium", "high", "critical"}:
            clean_severity = "medium"

        clean_metadata = dict(metadata or {})
        clean_metadata.setdefault("source", "operator_manual")

        return self._make_event(
            event_type=EVENT_MANUAL_INCIDENT,
            severity=clean_severity,
            description=(
                description.strip()
                or f"Manual incident logged at t={timestamp:.2f}s."
            ),
            timestamp=timestamp,
            tracking_id=tracking_id,
            supporting_metadata=clean_metadata,
        )
