"""Evidence snapshot management for detected incidents without altering source footage."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import cv2
import numpy as np

from src.config import EVIDENCE_DIR, safe_resolve_within
from src.event_engine import IncidentRecord


class EvidenceManager:
    """Saves annotated evidence frames and manages incident evidence metadata."""

    def __init__(self, evidence_root: Optional[Path] = None) -> None:
        self.evidence_root: Path = (evidence_root or EVIDENCE_DIR).resolve()
        self.evidence_root.mkdir(parents=True, exist_ok=True)

    def save_evidence_frame(
        self,
        frame: np.ndarray,
        event: IncidentRecord,
        session_tag: str,
    ) -> Path:
        """Render an evidence stamp onto a copy of frame and save it under outputs/evidence."""
        safe_session = "".join(c for c in session_tag if c.isalnum() or c in ("-", "_")) or "session"
        session_dir = safe_resolve_within(self.evidence_root, safe_session)
        session_dir.mkdir(parents=True, exist_ok=True)

        short_id = event.event_id.replace("-", "")[:12]
        filename = f"{event.event_type}_{short_id}.jpg"
        dest_path = safe_resolve_within(session_dir, filename)

        stamped = frame.copy()
        h, w = stamped.shape[:2]
        banner_h = 36
        cv2.rectangle(stamped, (0, h - banner_h), (w, h), (11, 16, 32), -1)
        track_part = f" | Track #{event.tracking_id}" if event.tracking_id is not None else ""
        stamp = (
            f"[{event.severity.upper()}] {event.event_type}{track_part} | t={event.timestamp:.2f}s"
        )
        cv2.putText(
            stamped,
            stamp,
            (12, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )

        cv2.imwrite(str(dest_path), stamped, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        event.evidence_path = str(dest_path)
        return dest_path

    @staticmethod
    def filter_events(
        events: Iterable[Dict[str, Any]],
        event_type: Optional[str] = None,
        severity: Optional[str] = None,
        search_text: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Filter event dictionaries by category, severity, and keyword substring."""
        et_filter = event_type.strip().lower() if event_type and event_type != "All" else None
        sev_filter = severity.strip().lower() if severity and severity != "All" else None
        query = search_text.strip().lower() if search_text else None

        filtered: List[Dict[str, Any]] = []
        for ev in events:
            if et_filter and str(ev.get("event_type", "")).lower() != et_filter:
                continue
            if sev_filter and str(ev.get("severity", "")).lower() != sev_filter:
                continue
            if query:
                haystack = " ".join(
                    [
                        str(ev.get("event_id", "")),
                        str(ev.get("event_type", "")),
                        str(ev.get("severity", "")),
                        str(ev.get("description", "")),
                        str(ev.get("tracking_id", "")),
                    ]
                ).lower()
                if query not in haystack:
                    continue
            filtered.append(ev)
        return filtered

    @staticmethod
    def export_events_csv(events: Iterable[Dict[str, Any]], output_path: Path) -> Path:
        """Write filtered or session events to a UTF-8 CSV file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "event_id",
            "video_session_id",
            "event_type",
            "severity",
            "timestamp",
            "tracking_id",
            "description",
            "evidence_path",
            "supporting_metadata",
        ]
        with output_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for ev in events:
                writer.writerow({k: ev.get(k, "") for k in fieldnames})
        return output_path
