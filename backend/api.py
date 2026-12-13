"""FastAPI REST API application for VISIONGUARD AI."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, File, HTTPException, Query, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.schemas import (
    AnalyzeRequest,
    DetectionsListOut,
    DetectionOut,
    EventOut,
    GlobalAnalyticsOut,
    HealthOut,
    ManualIncidentRequest,
    SampleVideoRegisterRequest,
    SessionAnalyticsOut,
    VideoSessionOut,
    VideoStatusOut,
    CorrelatedIncidentOut,
    RiskAssessmentOut,
)
from backend.services import (
    get_shared_detector,
    job_manager,
    log_manual_incident,
    register_sample_video,
    save_and_register_upload,
    trigger_video_analysis,
)
from database.db import SessionLocal, get_db, init_db
from database.repository import VisionGuardRepository
from src.analytics import AnalyticsEngine
from src.config import (
    EVIDENCE_DIR,
    PROCESSED_VIDEOS_DIR,
    SAMPLE_VIDEOS_DIR,
    UPLOADS_DIR,
    AnalysisConfig,
    app_settings,
    load_analysis_config,
    save_analysis_config,
)
from src.report_generator import ReportGenerator

logging.basicConfig(
    level=getattr(logging, app_settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield
    job_manager.shutdown(wait=False)


app = FastAPI(
    title="VISIONGUARD AI API",
    description="Intelligent Video Analytics & Incident Detection Platform REST API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthOut, tags=["System"])
def health_check(db: Session = Depends(get_db)) -> HealthOut:
    """Check API health, database connectivity, and YOLO model availability."""
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    detector = get_shared_detector()
    info = detector.model_info()
    return HealthOut(
        status="ok" if db_ok else "degraded",
        app_name=app_settings.app_name,
        database_ok=db_ok,
        model_path=info["model_path"],
        model_exists=info["model_exists_locally"],
        device=info["device"],
        active_jobs=job_manager.active_job_count(),
    )


@app.get("/api/settings", response_model=AnalysisConfig, tags=["Settings"])
def get_settings() -> AnalysisConfig:
    """Return active validated detection, tracking, zone, and event settings."""
    return load_analysis_config()


@app.put("/api/settings", response_model=AnalysisConfig, tags=["Settings"])
def update_settings(new_config: AnalysisConfig) -> AnalysisConfig:
    """Validate and persist updated analysis configuration."""
    return save_analysis_config(new_config)


@app.post(
    "/api/videos/upload",
    response_model=VideoSessionOut,
    status_code=status.HTTP_201_CREATED,
    tags=["Videos"],
)
async def upload_video(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> VideoSessionOut:
    """Upload and validate an MP4, AVI, or MOV video without loading it into RAM."""
    session = await save_and_register_upload(db, file)
    return VideoSessionOut.model_validate(session)


@app.post(
    "/api/videos/sample",
    response_model=VideoSessionOut,
    status_code=status.HTTP_201_CREATED,
    tags=["Videos"],
)
def use_sample_video(
    req: SampleVideoRegisterRequest,
    db: Session = Depends(get_db),
) -> VideoSessionOut:
    """Register an included public sample video from assets/sample_videos for testing."""
    session = register_sample_video(db, req.filename)
    return VideoSessionOut.model_validate(session)


@app.post(
    "/api/videos/analyze",
    response_model=VideoStatusOut,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Videos"],
)
def analyze_video(
    req: AnalyzeRequest,
    db: Session = Depends(get_db),
) -> VideoStatusOut:
    """Start frame-by-frame YOLO + ByteTrack + incident analysis for a video session."""
    session_factory = lambda: SessionLocal()
    try:
        bind = db.get_bind()
        if bind is not None:
            from sqlalchemy.orm import sessionmaker
            session_factory = sessionmaker(
                bind=bind, autoflush=False, autocommit=False, expire_on_commit=False
            )
    except Exception:
        pass

    session = trigger_video_analysis(
        db=db,
        video_id=req.video_id,
        config_override=req.config_override,
        run_async=req.run_async,
        max_frames=req.max_frames,
        session_factory=session_factory,
    )
    return VideoStatusOut(
        video_id=session.id,
        status=session.status,
        progress=session.progress,
        job_active=job_manager.is_job_active(session.id),
        error_message=session.error_message,
        processing_time=session.processing_time,
    )


@app.get("/api/videos", response_model=List[VideoSessionOut], tags=["Videos"])
def list_videos(
    status_filter: Optional[str] = Query(default=None, alias="status"),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> List[VideoSessionOut]:
    """List uploaded and processed video sessions."""
    sessions = VisionGuardRepository.list_video_sessions(db, status=status_filter, limit=limit)
    return [VideoSessionOut.model_validate(s) for s in sessions]


@app.get("/api/videos/{video_id}", response_model=VideoSessionOut, tags=["Videos"])
def get_video(video_id: int, db: Session = Depends(get_db)) -> VideoSessionOut:
    """Fetch metadata and paths for a single video session."""
    session = VisionGuardRepository.get_video_session(db, video_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Video session {video_id} not found.")
    return VideoSessionOut.model_validate(session)


@app.get("/api/videos/{video_id}/status", response_model=VideoStatusOut, tags=["Videos"])
def get_video_status(video_id: int, db: Session = Depends(get_db)) -> VideoStatusOut:
    """Poll processing status and completion percentage for a video session."""
    session = VisionGuardRepository.get_video_session(db, video_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Video session {video_id} not found.")
    return VideoStatusOut(
        video_id=session.id,
        status=session.status,
        progress=session.progress,
        job_active=job_manager.is_job_active(video_id),
        error_message=session.error_message,
        processing_time=session.processing_time,
    )


@app.get("/api/videos/{video_id}/media/{kind}", tags=["Videos"])
def get_video_media(
    video_id: int,
    kind: str,
    db: Session = Depends(get_db),
) -> FileResponse:
    """Serve original, preview, or annotated video safely within permitted directories."""
    session = VisionGuardRepository.get_video_session(db, video_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Video session {video_id} not found.")

    if kind == "original":
        raw_path = session.file_path
    elif kind == "processed":
        raw_path = session.processed_video_path
    elif kind == "preview":
        raw_path = session.preview_video_path or session.file_path
    else:
        raise HTTPException(status_code=400, detail="Media kind must be original, preview, or processed.")

    if not raw_path:
        raise HTTPException(status_code=404, detail=f"No '{kind}' video available for session {video_id}.")

    target = Path(raw_path).resolve()
    allowed_roots = (UPLOADS_DIR.resolve(), PROCESSED_VIDEOS_DIR.resolve(), SAMPLE_VIDEOS_DIR.resolve())
    if not any(root in target.parents for root in allowed_roots) or not target.is_file():
        raise HTTPException(status_code=404, detail="Requested media file is unavailable.")

    return FileResponse(path=str(target), filename=target.name)


@app.get("/api/detections/{video_id}", response_model=DetectionsListOut, tags=["Detections"])
def get_detections(
    video_id: int,
    frame_number: Optional[int] = Query(default=None, ge=0),
    class_name: Optional[str] = Query(default=None),
    limit: int = Query(default=2000, ge=1, le=10000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> DetectionsListOut:
    """Return persisted object detections and ByteTrack IDs for a video session."""
    session = VisionGuardRepository.get_video_session(db, video_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Video session {video_id} not found.")

    total = VisionGuardRepository.count_detections(db, video_id)
    rows = VisionGuardRepository.list_detections(
        db,
        video_id=video_id,
        frame_number=frame_number,
        class_name=class_name,
        limit=limit,
        offset=offset,
    )
    return DetectionsListOut(
        video_id=video_id,
        total_count=total,
        returned_count=len(rows),
        detections=[DetectionOut.model_validate(r) for r in rows],
    )


@app.get("/api/events", response_model=List[EventOut], tags=["Events"])
def list_events(
    video_id: Optional[int] = Query(default=None, ge=1),
    event_type: Optional[str] = Query(default=None),
    severity: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    limit: int = Query(default=500, ge=1, le=2000),
    db: Session = Depends(get_db),
) -> List[EventOut]:
    """Query incident events with optional session, category, severity, and keyword filters."""
    events = VisionGuardRepository.list_events(
        db,
        video_id=video_id,
        event_type=event_type,
        severity=severity,
        search=search,
        limit=limit,
    )
    return [EventOut.model_validate(ev) for ev in events]


@app.post(
    "/api/events/manual",
    response_model=EventOut,
    status_code=status.HTTP_201_CREATED,
    tags=["Events"],
)
def create_manual_event(
    req: ManualIncidentRequest,
    db: Session = Depends(get_db),
) -> EventOut:
    """Log an operator-marked incident event associated with a video session."""
    created = log_manual_incident(db, req)
    return EventOut.model_validate(created)


@app.get("/api/events/{event_id}", response_model=EventOut, tags=["Events"])
def get_event(event_id: str, db: Session = Depends(get_db)) -> EventOut:
    """Retrieve a single incident event by its unique UUID."""
    ev = VisionGuardRepository.get_event(db, event_id)
    if ev is None:
        raise HTTPException(status_code=404, detail=f"Incident event '{event_id}' not found.")
    return EventOut.model_validate(ev)


@app.get(
    "/api/videos/{video_id}/correlated-incidents",
    response_model=List[CorrelatedIncidentOut],
    tags=["Incident Intelligence"],
)
def get_correlated_incidents(
    video_id: int,
    limit: int = Query(default=500, ge=1, le=2000),
    db: Session = Depends(get_db),
) -> List[CorrelatedIncidentOut]:
    """Return correlated incidents for a video session."""
    session = VisionGuardRepository.get_video_session(db, video_id)

    if session is None:
        raise HTTPException(
            status_code=404,
            detail=f"Video session {video_id} not found.",
        )

    incidents = VisionGuardRepository.list_correlated_incidents(
        db,
        video_id=video_id,
        limit=limit,
    )

    return [
        CorrelatedIncidentOut.model_validate(incident)
        for incident in incidents
    ]


@app.get(
    "/api/videos/{video_id}/risk-assessments",
    response_model=List[RiskAssessmentOut],
    tags=["Incident Intelligence"],
)
def get_risk_assessments(
    video_id: int,
    source_type: Optional[str] = Query(
        default=None,
        pattern="^(event|correlated_incident)$",
    ),
    risk_level: Optional[str] = Query(
        default=None,
        pattern="^(LOW|MODERATE|HIGH|CRITICAL)$",
    ),
    limit: int = Query(default=500, ge=1, le=2000),
    db: Session = Depends(get_db),
) -> List[RiskAssessmentOut]:
    """Return risk assessments with optional source and risk-level filters."""
    session = VisionGuardRepository.get_video_session(db, video_id)

    if session is None:
        raise HTTPException(
            status_code=404,
            detail=f"Video session {video_id} not found.",
        )

    assessments = VisionGuardRepository.list_risk_assessments(
        db,
        video_id=video_id,
        source_type=source_type,
        risk_level=risk_level,
        limit=limit,
    )

    return [
        RiskAssessmentOut.model_validate(assessment)
        for assessment in assessments
    ]

@app.get("/api/events/{event_id}/evidence", tags=["Events"])
def get_event_evidence(event_id: str, db: Session = Depends(get_db)) -> FileResponse:
    """Serve the saved evidence snapshot image for an incident event."""
    ev = VisionGuardRepository.get_event(db, event_id)
    if ev is None or not ev.evidence_path:
        raise HTTPException(status_code=404, detail="Evidence image not found.")
    target = Path(ev.evidence_path).resolve()
    if EVIDENCE_DIR.resolve() not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="Evidence file is unavailable.")
    return FileResponse(path=str(target), media_type="image/jpeg", filename=target.name)


@app.get("/api/analytics/overview", response_model=GlobalAnalyticsOut, tags=["Analytics"])
def get_overview_analytics(db: Session = Depends(get_db)) -> GlobalAnalyticsOut:
    """Return real database-backed analytics across all analyzed videos."""
    return GlobalAnalyticsOut(**AnalyticsEngine.get_global_summary(db))


@app.get("/api/analytics/{video_id}", response_model=SessionAnalyticsOut, tags=["Analytics"])
def get_video_analytics(video_id: int, db: Session = Depends(get_db)) -> SessionAnalyticsOut:
    """Return real database-backed analytics for a specific video session."""
    try:
        payload = AnalyticsEngine.get_session_analytics(db, video_id)
        return SessionAnalyticsOut(**payload)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/reports/{video_id}", tags=["Reports"])
def download_session_report(
    video_id: int,
    format: str = Query(default="csv", pattern="^(csv|json)$"),
    db: Session = Depends(get_db),
):
    """Generate and return a downloadable CSV or JSON incident report for a video session."""
    generator = ReportGenerator()
    try:
        if format == "json":
            return generator.build_session_report_data(db, video_id)
        csv_text = generator.render_csv_string(db, video_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="visionguard_report_session_{video_id}.csv"'
        },
    )
