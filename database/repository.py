"""Database repository layer encapsulating all CRUD and aggregation queries."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from database.models import (
    AnalysisMetrics,
    CorrelatedIncidentRecord,
    Detection,
    IncidentEvent,
    RiskAssessmentRecord,
    VideoSession,
)

class VisionGuardRepository:
    """Clean data-access layer over SQLAlchemy ORM models."""

    @staticmethod
    def create_video_session(
        db: Session,
        filename: str,
        file_path: str,
        duration: float,
        width: int,
        height: int,
        fps: float,
        status: str = "uploaded",
    ) -> VideoSession:
        session_obj = VideoSession(
            filename=filename,
            file_path=file_path,
            duration=float(duration),
            width=int(width),
            height=int(height),
            fps=float(fps),
            status=status,
            progress=0.0,
        )
        db.add(session_obj)
        db.commit()
        db.refresh(session_obj)
        return session_obj

    @staticmethod
    def get_video_session(db: Session, video_id: int) -> Optional[VideoSession]:
        return db.get(VideoSession, int(video_id))

    @staticmethod
    def list_video_sessions(
        db: Session, status: Optional[str] = None, limit: int = 100
    ) -> List[VideoSession]:
        stmt = select(VideoSession).order_by(VideoSession.created_at.desc()).limit(limit)
        if status:
            stmt = stmt.where(VideoSession.status == status)
        return list(db.scalars(stmt).all())

    @staticmethod
    def update_video_session(
        db: Session,
        video_id: int,
        *,
        status: Optional[str] = None,
        progress: Optional[float] = None,
        processed_video_path: Optional[str] = None,
        preview_video_path: Optional[str] = None,
        processing_time: Optional[float] = None,
        error_message: Optional[str] = None,
        completed: bool = False,
    ) -> Optional[VideoSession]:
        obj = db.get(VideoSession, int(video_id))
        if obj is None:
            return None
        if status is not None:
            obj.status = status
        if progress is not None:
            obj.progress = float(max(0.0, min(100.0, progress)))
        if processed_video_path is not None:
            obj.processed_video_path = processed_video_path
        if preview_video_path is not None:
            obj.preview_video_path = preview_video_path
        if processing_time is not None:
            obj.processing_time = float(processing_time)
        if error_message is not None:
            obj.error_message = error_message
        if completed:
            obj.completed_at = datetime.now(timezone.utc)
            obj.progress = 100.0
        db.add(obj)
        db.commit()
        db.refresh(obj)
        return obj

    @staticmethod
    def clear_session_results(db: Session, video_id: int) -> None:
        """Delete previous analysis results before re-running analysis."""

        db.query(RiskAssessmentRecord).filter(
            RiskAssessmentRecord.video_session_id == video_id
        ).delete(synchronize_session=False)

        db.query(CorrelatedIncidentRecord).filter(
            CorrelatedIncidentRecord.video_session_id == video_id
        ).delete(synchronize_session=False)

        db.query(Detection).filter(
            Detection.video_session_id == video_id
        ).delete(synchronize_session=False)

        db.query(IncidentEvent).filter(
            IncidentEvent.video_session_id == video_id
        ).delete(synchronize_session=False)

        db.query(AnalysisMetrics).filter(
            AnalysisMetrics.video_session_id == video_id
        ).delete(synchronize_session=False)

        db.commit()

    @staticmethod
    def bulk_insert_detections(
        db: Session, video_id: int, rows: Iterable[Dict[str, Any]]
    ) -> int:
        mappings = [
            {
                "video_session_id": int(video_id),
                "frame_number": int(r["frame_number"]),
                "timestamp": float(r["timestamp"]),
                "class_name": str(r["class_name"]),
                "confidence": float(r["confidence"]),
                "x1": float(r["x1"]),
                "y1": float(r["y1"]),
                "x2": float(r["x2"]),
                "y2": float(r["y2"]),
                "tracking_id": int(r["tracking_id"]) if r.get("tracking_id") is not None else None,
            }
            for r in rows
        ]
        if not mappings:
            return 0
        db.bulk_insert_mappings(Detection, mappings)
        db.commit()
        return len(mappings)

    @staticmethod
    def list_detections(
        db: Session,
        video_id: int,
        frame_number: Optional[int] = None,
        class_name: Optional[str] = None,
        limit: int = 2000,
        offset: int = 0,
    ) -> List[Detection]:
        stmt = (
            select(Detection)
            .where(Detection.video_session_id == int(video_id))
            .order_by(Detection.frame_number.asc(), Detection.id.asc())
        )
        if frame_number is not None:
            stmt = stmt.where(Detection.frame_number == int(frame_number))
        if class_name:
            stmt = stmt.where(Detection.class_name == class_name.strip().lower())
        stmt = stmt.offset(offset).limit(limit)
        return list(db.scalars(stmt).all())

    @staticmethod
    def count_detections(db: Session, video_id: int) -> int:
        stmt = select(func.count(Detection.id)).where(Detection.video_session_id == int(video_id))
        return int(db.scalar(stmt) or 0)

    @staticmethod
    def create_events(
        db: Session, video_id: int, events: Iterable[Dict[str, Any]]
    ) -> List[IncidentEvent]:
        created: List[IncidentEvent] = []
        for ev in events:
            model = IncidentEvent(
                id=str(ev["event_id"]),
                video_session_id=int(video_id),
                event_type=str(ev["event_type"]),
                severity=str(ev["severity"]),
                description=str(ev["description"]),
                timestamp=float(ev["timestamp"]),
                tracking_id=int(ev["tracking_id"]) if ev.get("tracking_id") is not None else None,
                evidence_path=ev.get("evidence_path"),
                supporting_metadata=dict(ev.get("supporting_metadata") or {}),
            )
            db.add(model)
            created.append(model)
        if created:
            db.commit()
            for item in created:
                db.refresh(item)
        return created

    @staticmethod
    def list_events(
        db: Session,
        video_id: Optional[int] = None,
        event_type: Optional[str] = None,
        severity: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 500,
    ) -> List[IncidentEvent]:
        stmt = select(IncidentEvent).order_by(
            IncidentEvent.created_at.desc(), IncidentEvent.timestamp.asc()
        )
        if video_id is not None:
            stmt = stmt.where(IncidentEvent.video_session_id == int(video_id))
        if event_type and event_type != "All":
            stmt = stmt.where(IncidentEvent.event_type == event_type.strip().lower())
        if severity and severity != "All":
            stmt = stmt.where(IncidentEvent.severity == severity.strip().lower())
        if search:
            pattern = f"%{search.strip()}%"
            stmt = stmt.where(IncidentEvent.description.ilike(pattern))
        stmt = stmt.limit(limit)
        return list(db.scalars(stmt).all())
    
    @staticmethod
    def get_event(db: Session, event_id: str) -> Optional[IncidentEvent]:
        return db.get(IncidentEvent, str(event_id))
    
    @staticmethod
    def create_correlated_incidents(
        db: Session,
        video_id: int,
        incidents: Iterable[Any],
    ) -> List[CorrelatedIncidentRecord]:

        created = []

        for incident in incidents:
            model = CorrelatedIncidentRecord(
                id=str(incident.correlation_id),
                video_session_id=int(video_id),
                tracking_id=int(incident.tracking_id),
                start_timestamp=float(incident.start_timestamp),
                end_timestamp=float(incident.end_timestamp),
                event_ids=[
                    str(event.event_id) for event in incident.events
                ],
                event_types=list(incident.event_types),
            )
            db.add(model)
            created.append(model)

        if created:
            db.commit()

        return created

    @staticmethod
    def create_risk_assessments(
        db: Session,
        video_id: int,
        assessments: Iterable[Any],
        source_type: str,
        reference_timestamp: float,
    ) -> List[RiskAssessmentRecord]:

        if source_type not in {"event", "correlated_incident"}:
            raise ValueError("Invalid risk assessment source_type.")

        created = []

        for assessment in assessments:
            model = RiskAssessmentRecord(
                id=str(assessment.assessment_id),
                video_session_id=int(video_id),
                source_type=source_type,
                source_id=str(assessment.source_id),
                risk_score=int(assessment.risk_score),
                risk_level=str(assessment.risk_level),
                contributing_factors=list(
                    assessment.contributing_factors
                ),
                event_count=int(assessment.event_count),
                event_types=list(assessment.event_types),
                tracking_id=assessment.tracking_id,
                reference_timestamp=float(reference_timestamp),
            )
            db.add(model)
            created.append(model)

        if created:
            db.commit()

        return created

    @staticmethod
    def list_correlated_incidents(
        db: Session,
        video_id: int,
        limit: int = 500,
    ) -> List[CorrelatedIncidentRecord]:

        stmt = (
            select(CorrelatedIncidentRecord)
            .where(
                CorrelatedIncidentRecord.video_session_id == int(video_id)
            )
            .order_by(
                CorrelatedIncidentRecord.start_timestamp.asc()
            )
            .limit(limit)
        )

        return list(db.scalars(stmt).all())

    @staticmethod
    def list_risk_assessments(
        db: Session,
        video_id: int,
        source_type: Optional[str] = None,
        risk_level: Optional[str] = None,
        limit: int = 500,
    ) -> List[RiskAssessmentRecord]:

        stmt = (
            select(RiskAssessmentRecord)
            .where(
                RiskAssessmentRecord.video_session_id == int(video_id)
            )
            .order_by(
                RiskAssessmentRecord.risk_score.desc()
            )
        )

        if source_type:
            stmt = stmt.where(
                RiskAssessmentRecord.source_type == source_type
            )

        if risk_level:
            stmt = stmt.where(
                RiskAssessmentRecord.risk_level == risk_level.upper()
            )

        return list(db.scalars(stmt.limit(limit)).all())
    
    @staticmethod
    def upsert_analysis_metrics(
        db: Session,
        video_id: int,
        *,
        total_frames: int,
        processed_frames: int,
        total_people: int,
        unique_tracks: int,
        total_events: int,
        average_fps: float,
        processing_duration: float,
        max_people_count: int = 0,
        average_people_count: float = 0.0,
        people_timeline: Optional[List[Dict[str, Any]]] = None,
        movement_summary: Optional[Dict[str, Any]] = None,
    ) -> AnalysisMetrics:
        existing = db.scalar(
            select(AnalysisMetrics).where(AnalysisMetrics.video_session_id == int(video_id))
        )
        if existing is None:
            existing = AnalysisMetrics(video_session_id=int(video_id))
        existing.total_frames = int(total_frames)
        existing.processed_frames = int(processed_frames)
        existing.total_people = int(total_people)
        existing.unique_tracks = int(unique_tracks)
        existing.total_events = int(total_events)
        existing.average_fps = float(average_fps)
        existing.processing_duration = float(processing_duration)
        existing.max_people_count = int(max_people_count)
        existing.average_people_count = float(average_people_count)
        existing.people_timeline = list(people_timeline or [])
        existing.movement_summary = dict(movement_summary or {})
        db.add(existing)
        db.commit()
        db.refresh(existing)
        return existing

    @staticmethod
    def get_analysis_metrics(db: Session, video_id: int) -> Optional[AnalysisMetrics]:
        return db.scalar(
            select(AnalysisMetrics).where(AnalysisMetrics.video_session_id == int(video_id))
        )
