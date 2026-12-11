"""Analytics engine computing real-data metrics across sessions, detections, and events."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from database.models import AnalysisMetrics, Detection, IncidentEvent, VideoSession


class AnalyticsEngine:
    """Computes genuine session-level and platform-wide analytics from database records."""

    @staticmethod
    def get_global_summary(db: Session) -> Dict[str, Any]:
        """Aggregate platform-wide statistics directly from stored records."""
        total_videos = int(db.scalar(select(func.count(VideoSession.id))) or 0)
        completed_videos = int(
            db.scalar(
                select(func.count(VideoSession.id)).where(VideoSession.status == "completed")
            )
            or 0
        )
        processing_videos = int(
            db.scalar(
                select(func.count(VideoSession.id)).where(
                    VideoSession.status.in_(["queued", "processing"])
                )
            )
            or 0
        )

        total_people_detections = int(
            db.scalar(select(func.coalesce(func.sum(AnalysisMetrics.total_people), 0))) or 0
        )
        total_unique_tracks = int(
            db.scalar(select(func.coalesce(func.sum(AnalysisMetrics.unique_tracks), 0))) or 0
        )
        total_events = int(db.scalar(select(func.count(IncidentEvent.id))) or 0)
        critical_events = int(
            db.scalar(
                select(func.count(IncidentEvent.id)).where(IncidentEvent.severity == "critical")
            )
            or 0
        )
        avg_fps = float(
            db.scalar(select(func.coalesce(func.avg(AnalysisMetrics.average_fps), 0.0))) or 0.0
        )
        total_processing_duration = float(
            db.scalar(
                select(func.coalesce(func.sum(AnalysisMetrics.processing_duration), 0.0))
            )
            or 0.0
        )

        events = list(db.scalars(select(IncidentEvent)).all())
        events_by_category = dict(Counter(e.event_type for e in events))
        events_by_severity = dict(Counter(e.severity for e in events))

        return {
            "total_videos": total_videos,
            "completed_videos": completed_videos,
            "processing_videos": processing_videos,
            "total_detected_people": total_people_detections,
            "total_unique_tracked_objects": total_unique_tracks,
            "total_events": total_events,
            "critical_events": critical_events,
            "events_by_category": events_by_category,
            "events_by_severity": events_by_severity,
            "average_processing_fps": round(avg_fps, 2),
            "total_processing_duration_sec": round(total_processing_duration, 2),
        }

    @staticmethod
    def get_session_analytics(db: Session, video_id: int) -> Dict[str, Any]:
        """Compute complete analytics payload for a specific video session."""
        session = db.get(VideoSession, int(video_id))
        if session is None:
            raise ValueError(f"Video session {video_id} not found.")

        metrics = db.scalar(
            select(AnalysisMetrics).where(AnalysisMetrics.video_session_id == int(video_id))
        )
        events = list(
            db.scalars(
                select(IncidentEvent)
                .where(IncidentEvent.video_session_id == int(video_id))
                .order_by(IncidentEvent.timestamp.asc())
            ).all()
        )
        class_rows = db.execute(
            select(Detection.class_name, func.count(Detection.id))
            .where(Detection.video_session_id == int(video_id))
            .group_by(Detection.class_name)
        ).all()
        detections_by_class = {str(cls): int(cnt) for cls, cnt in class_rows}

        events_by_category = dict(Counter(e.event_type for e in events))
        events_by_severity = dict(Counter(e.severity for e in events))

        # Bucket event frequency by 5-second intervals for clean bar/line charting
        bucket_counts: Dict[str, int] = {}
        for ev in events:
            bucket_start = int(ev.timestamp // 5) * 5
            label = f"{bucket_start}-{bucket_start + 5}s"
            bucket_counts[label] = bucket_counts.get(label, 0) + 1
        event_frequency: List[Dict[str, Any]] = [
            {"window": label, "count": cnt} for label, cnt in bucket_counts.items()
        ]

        return {
            "video_id": session.id,
            "filename": session.filename,
            "status": session.status,
            "duration": round(session.duration, 2),
            "fps": round(session.fps, 2),
            "resolution": f"{session.width}x{session.height}",
            "total_frames": metrics.total_frames if metrics else 0,
            "processed_frames": metrics.processed_frames if metrics else 0,
            "total_people_detections": metrics.total_people if metrics else 0,
            "unique_tracks": metrics.unique_tracks if metrics else 0,
            "total_events": len(events),
            "max_people_count": metrics.max_people_count if metrics else 0,
            "average_people_count": round(metrics.average_people_count, 2) if metrics else 0.0,
            "average_processing_fps": round(metrics.average_fps, 2) if metrics else 0.0,
            "processing_duration_sec": round(metrics.processing_duration, 2) if metrics else 0.0,
            "events_by_category": events_by_category,
            "events_by_severity": events_by_severity,
            "detections_by_class": detections_by_class,
            "people_timeline": metrics.people_timeline if metrics else [],
            "event_frequency": event_frequency,
            "movement_summary": metrics.movement_summary if metrics else {},
        }
