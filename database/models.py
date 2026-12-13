"""SQLAlchemy ORM models for video sessions, detections, incidents, and metrics."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database.db import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class VideoSession(Base):
    """Represents an uploaded or analyzed video session."""

    __tablename__ = "video_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    processed_video_path: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    preview_video_path: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    duration: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    width: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    height: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    fps: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="uploaded", index=True)
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    processing_time: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    detections: Mapped[List["Detection"]] = relationship(
        back_populates="video_session",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    events: Mapped[List["IncidentEvent"]] = relationship(
        back_populates="video_session",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    metrics: Mapped[Optional["AnalysisMetrics"]] = relationship(
        back_populates="video_session",
        cascade="all, delete-orphan",
        passive_deletes=True,
        uselist=False,
    )
    correlated_incidents: Mapped[List["CorrelatedIncidentRecord"]] = relationship(
        back_populates="video_session",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    risk_assessments: Mapped[List["RiskAssessmentRecord"]] = relationship(
        back_populates="video_session",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

class Detection(Base):
    """Stores per-frame object detection and ByteTrack tracking output."""

    __tablename__ = "detections"
    __table_args__ = (
        Index("ix_detections_session_frame", "video_session_id", "frame_number"),
        Index("ix_detections_session_class", "video_session_id", "class_name"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_session_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("video_sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    frame_number: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    timestamp: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    class_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    x1: Mapped[float] = mapped_column(Float, nullable=False)
    y1: Mapped[float] = mapped_column(Float, nullable=False)
    x2: Mapped[float] = mapped_column(Float, nullable=False)
    y2: Mapped[float] = mapped_column(Float, nullable=False)
    tracking_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)

    video_session: Mapped["VideoSession"] = relationship(back_populates="detections")


class IncidentEvent(Base):
    """Stores rule-based safety incidents and operator-logged events."""

    __tablename__ = "incident_events"
    __table_args__ = (
        Index("ix_events_session_type", "video_session_id", "event_type"),
        Index("ix_events_session_severity", "video_session_id", "severity"),
    )

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    video_session_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("video_sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    severity: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    timestamp: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    tracking_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    evidence_path: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    supporting_metadata: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    video_session: Mapped["VideoSession"] = relationship(back_populates="events")


class AnalysisMetrics(Base):
    """Stores aggregated session-level video processing and analytics metrics."""

    __tablename__ = "analysis_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_session_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("video_sessions.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    total_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processed_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_people: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    unique_tracks: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_events: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    average_fps: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    processing_duration: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    max_people_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    average_people_count: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    people_timeline: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    movement_summary: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    video_session: Mapped["VideoSession"] = relationship(back_populates="metrics")

class CorrelatedIncidentRecord(Base):
    """Stores groups of related incident events."""

    __tablename__ = "correlated_incidents"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )

    video_session_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("video_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    tracking_id: Mapped[int] = mapped_column(
        Integer, nullable=False, index=True
    )

    start_timestamp: Mapped[float] = mapped_column(Float, nullable=False)
    end_timestamp: Mapped[float] = mapped_column(Float, nullable=False)

    event_ids: Mapped[List[str]] = mapped_column(
        JSON, nullable=False, default=list
    )

    event_types: Mapped[List[str]] = mapped_column(
        JSON, nullable=False, default=list
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    video_session: Mapped["VideoSession"] = relationship(
        back_populates="correlated_incidents"
    )


class RiskAssessmentRecord(Base):
    """Stores explainable incident risk assessments."""

    __tablename__ = "risk_assessments"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )

    video_session_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("video_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    source_type: Mapped[str] = mapped_column(
        String(32), nullable=False
    )

    source_id: Mapped[str] = mapped_column(
        String(36), nullable=False, index=True
    )

    risk_score: Mapped[int] = mapped_column(Integer, nullable=False)

    risk_level: Mapped[str] = mapped_column(
        String(16), nullable=False, index=True
    )

    contributing_factors: Mapped[List[str]] = mapped_column(
        JSON, nullable=False, default=list
    )

    event_count: Mapped[int] = mapped_column(Integer, nullable=False)

    event_types: Mapped[List[str]] = mapped_column(
        JSON, nullable=False, default=list
    )

    tracking_id: Mapped[Optional[int]] = mapped_column(
        Integer, nullable=True
    )

    reference_timestamp: Mapped[float] = mapped_column(
        Float, nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utcnow
    )

    video_session: Mapped["VideoSession"] = relationship(
        back_populates="risk_assessments"
    )