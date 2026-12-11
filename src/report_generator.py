"""Downloadable CSV and structured text/JSON incident report generator."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from sqlalchemy.orm import Session

from database.repository import VisionGuardRepository
from src.analytics import AnalyticsEngine
from src.config import REPORTS_DIR


class ReportGenerator:
    """Generates session incident CSV reports and structured audit summaries."""

    def __init__(self, reports_dir: Path | None = None) -> None:
        self.reports_dir: Path = (reports_dir or REPORTS_DIR).resolve()
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def build_session_report_data(self, db: Session, video_id: int) -> Dict[str, Any]:
        session = VisionGuardRepository.get_video_session(db, video_id)
        if session is None:
            raise ValueError(f"Video session {video_id} not found.")
        analytics = AnalyticsEngine.get_session_analytics(db, video_id)
        events = VisionGuardRepository.list_events(db, video_id=video_id, limit=5000)

        return {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "session": {
                "id": session.id,
                "filename": session.filename,
                "status": session.status,
                "duration_sec": round(session.duration, 2),
                "resolution": f"{session.width}x{session.height}",
                "fps": round(session.fps, 2),
                "created_at": session.created_at.isoformat() if session.created_at else None,
                "completed_at": session.completed_at.isoformat() if session.completed_at else None,
                "processing_time_sec": round(session.processing_time or 0.0, 2),
            },
            "analytics": analytics,
            "events": [
                {
                    "event_id": ev.id,
                    "video_session_id": ev.video_session_id,
                    "event_type": ev.event_type,
                    "severity": ev.severity,
                    "timestamp": round(ev.timestamp, 3),
                    "tracking_id": ev.tracking_id,
                    "description": ev.description,
                    "evidence_path": ev.evidence_path or "",
                    "supporting_metadata": json.dumps(ev.supporting_metadata or {}),
                    "created_at": ev.created_at.isoformat() if ev.created_at else "",
                }
                for ev in events
            ],
        }

    def render_csv_string(self, db: Session, video_id: int) -> str:
        """Build a complete CSV report containing session summary header and event rows."""
        payload = self.build_session_report_data(db, video_id)
        sess = payload["session"]
        ana = payload["analytics"]

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["# VISIONGUARD AI - INCIDENT & ANALYTICS REPORT"])
        writer.writerow(["Generated UTC", payload["generated_at_utc"]])
        writer.writerow(["Video Session ID", sess["id"]])
        writer.writerow(["Filename", sess["filename"]])
        writer.writerow(["Status", sess["status"]])
        writer.writerow(["Resolution", sess["resolution"]])
        writer.writerow(["Source FPS", sess["fps"]])
        writer.writerow(["Duration (s)", sess["duration_sec"]])
        writer.writerow(["Processed Frames", ana["processed_frames"]])
        writer.writerow(["Unique Tracked Objects", ana["unique_tracks"]])
        writer.writerow(["Peak People Count", ana["max_people_count"]])
        writer.writerow(["Average People Count", ana["average_people_count"]])
        writer.writerow(["Total Events", ana["total_events"]])
        writer.writerow(["Average Processing FPS", ana["average_processing_fps"]])
        writer.writerow([])

        writer.writerow(
            [
                "event_id",
                "video_session_id",
                "event_type",
                "severity",
                "timestamp_sec",
                "tracking_id",
                "description",
                "evidence_path",
                "supporting_metadata",
                "created_at",
            ]
        )
        for ev in payload["events"]:
            writer.writerow(
                [
                    ev["event_id"],
                    ev["video_session_id"],
                    ev["event_type"],
                    ev["severity"],
                    ev["timestamp"],
                    ev["tracking_id"] if ev["tracking_id"] is not None else "",
                    ev["description"],
                    ev["evidence_path"],
                    ev["supporting_metadata"],
                    ev["created_at"],
                ]
            )
        return buf.getvalue()

    def write_csv_report(self, db: Session, video_id: int) -> Path:
        """Persist session CSV report under outputs/reports and return its file path."""
        csv_text = self.render_csv_string(db, video_id)
        dest = self.reports_dir / f"visionguard_report_session_{video_id}.csv"
        dest.write_text(csv_text, encoding="utf-8")
        return dest
