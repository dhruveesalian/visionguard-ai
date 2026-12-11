"""Service layer bridging FastAPI endpoints, database persistence, and CV pipeline."""

from __future__ import annotations

import logging
import threading
import uuid
from pathlib import Path
from typing import Optional

import cv2
from fastapi import HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from backend.job_manager import BackgroundJobManager
from backend.schemas import ManualIncidentRequest
from database.db import SessionLocal
from database.models import VideoSession
from database.repository import VisionGuardRepository
from src.config import (
    EVIDENCE_DIR,
    SAMPLE_VIDEOS_DIR,
    UPLOADS_DIR,
    AnalysisConfig,
    app_settings,
    load_analysis_config,
    safe_resolve_within,
    sanitize_filename,
)
from src.detector import ObjectDetector
from src.event_engine import IncidentEventEngine
from src.evidence_manager import EvidenceManager
from src.pipeline import VideoAnalysisPipeline
from src.video_processor import VideoValidationError, validate_video_file

logger = logging.getLogger(__name__)

_detector_lock = threading.Lock()
_shared_detector: Optional[ObjectDetector] = None
job_manager = BackgroundJobManager(max_workers=2)


def get_shared_detector() -> ObjectDetector:
    """Return a thread-safe lazily initialized shared YOLO detector instance."""
    global _shared_detector
    with _detector_lock:
        if _shared_detector is None:
            cfg = load_analysis_config()
            _shared_detector = ObjectDetector(
                confidence_threshold=cfg.detection_confidence,
                iou_threshold=cfg.detection_iou,
                target_classes=cfg.target_classes,
            )
        return _shared_detector


async def save_and_register_upload(db: Session, upload_file: UploadFile) -> VideoSession:
    """Stream an uploaded video safely to disk, validate metadata, and create DB session."""
    raw_name = upload_file.filename or "upload.mp4"
    safe_name = sanitize_filename(raw_name)
    ext = Path(safe_name).suffix.lower()
    if ext not in app_settings.allowed_video_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported video format '{ext}'. "
                f"Allowed: {', '.join(app_settings.allowed_video_extensions)}."
            ),
        )

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    unique_name = f"{uuid.uuid4().hex[:10]}_{safe_name}"
    dest_path = safe_resolve_within(UPLOADS_DIR, unique_name)

    total_written = 0
    chunk_size = 1024 * 1024  # 1 MB streaming chunks
    try:
        with dest_path.open("wb") as out_fh:
            while True:
                chunk = await upload_file.read(chunk_size)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > app_settings.max_upload_size_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=(
                            f"Uploaded file exceeds maximum allowed size of "
                            f"{app_settings.max_upload_size_mb} MB."
                        ),
                    )
                out_fh.write(chunk)

        meta = validate_video_file(dest_path)
    except HTTPException:
        dest_path.unlink(missing_ok=True)
        raise
    except VideoValidationError as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        logger.exception("Unexpected error during video upload")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process uploaded video: {exc}",
        ) from exc

    return VisionGuardRepository.create_video_session(
        db=db,
        filename=safe_name,
        file_path=str(dest_path),
        duration=meta.duration,
        width=meta.width,
        height=meta.height,
        fps=meta.fps,
        status="uploaded",
    )


def register_sample_video(db: Session, filename: str) -> VideoSession:
    """Validate and register a built-in sample video from assets/sample_videos."""
    try:
        sample_path = safe_resolve_within(SAMPLE_VIDEOS_DIR, filename)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if not sample_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Sample video '{filename}' not found in assets/sample_videos.",
        )

    try:
        meta = validate_video_file(sample_path)
    except VideoValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return VisionGuardRepository.create_video_session(
        db=db,
        filename=sample_path.name,
        file_path=str(sample_path),
        duration=meta.duration,
        width=meta.width,
        height=meta.height,
        fps=meta.fps,
        status="uploaded",
    )


def trigger_video_analysis(
    db: Session,
    video_id: int,
    config_override: Optional[AnalysisConfig] = None,
    run_async: bool = True,
    max_frames: Optional[int] = None,
    session_factory=SessionLocal,
) -> VideoSession:
    """Queue or execute video analysis for a registered VideoSession."""
    session = VisionGuardRepository.get_video_session(db, video_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Video session {video_id} not found.",
        )

    if job_manager.is_job_active(video_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Video session {video_id} is already being analyzed.",
        )

    cfg = config_override or load_analysis_config()
    pipeline = VideoAnalysisPipeline(detector=get_shared_detector())

    if run_async:
        VisionGuardRepository.update_video_session(
            db, video_id, status="queued", progress=0.0, error_message=""
        )
        job_manager.submit_analysis(
            video_id=video_id,
            pipeline=pipeline,
            config=cfg,
            max_frames=max_frames,
            session_factory=session_factory,
        )
        refreshed = VisionGuardRepository.get_video_session(db, video_id)
        assert refreshed is not None
        return refreshed

    pipeline.run_session(db=db, video_id=video_id, config=cfg, max_frames=max_frames)
    refreshed = VisionGuardRepository.get_video_session(db, video_id)
    assert refreshed is not None
    return refreshed


def log_manual_incident(db: Session, req: ManualIncidentRequest):
    """Create and persist a manual operator incident, extracting a video frame snapshot if possible."""
    session = VisionGuardRepository.get_video_session(db, req.video_session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Video session {req.video_session_id} not found.",
        )

    engine = IncidentEventEngine(video_session_id=req.video_session_id)
    record = engine.create_manual_incident(
        description=req.description,
        timestamp=req.timestamp,
        severity=req.severity,
        tracking_id=req.tracking_id,
    )

    # Extract nearest video frame as evidence snapshot without touching original video
    source_path = session.processed_video_path or session.file_path
    if source_path and Path(source_path).exists():
        cap = cv2.VideoCapture(source_path)
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, req.timestamp) * 1000.0)
            ok, frame = cap.read()
            if ok and frame is not None:
                ev_mgr = EvidenceManager(EVIDENCE_DIR)
                ev_mgr.save_evidence_frame(
                    frame, record, session_tag=f"session_{req.video_session_id}"
                )
        finally:
            cap.release()

    created = VisionGuardRepository.create_events(db, req.video_session_id, [record.to_dict()])
    return created[0]
