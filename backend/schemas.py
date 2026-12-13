"""Pydantic schemas for FastAPI request validation and API responses."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from src.config import AnalysisConfig


class VideoSessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    file_path: str
    processed_video_path: Optional[str] = None
    preview_video_path: Optional[str] = None
    duration: float
    width: int
    height: int
    fps: float
    status: str
    progress: float = 0.0
    error_message: Optional[str] = None
    created_at: datetime
    completed_at: Optional[datetime] = None
    processing_time: Optional[float] = None


class VideoStatusOut(BaseModel):
    video_id: int
    status: str
    progress: float
    job_active: bool
    error_message: Optional[str] = None
    processing_time: Optional[float] = None


class AnalyzeRequest(BaseModel):
    video_id: int = Field(..., ge=1)
    run_async: bool = Field(default=True)
    max_frames: Optional[int] = Field(default=None, ge=1, le=100000)
    config_override: Optional[AnalysisConfig] = None


class SampleVideoRegisterRequest(BaseModel):
    filename: str = Field(default="pedestrians_sample.avi", min_length=1, max_length=255)


class DetectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    video_session_id: int
    frame_number: int
    timestamp: float
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    tracking_id: Optional[int] = None


class DetectionsListOut(BaseModel):
    video_id: int
    total_count: int
    returned_count: int
    detections: List[DetectionOut]


class EventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    video_session_id: int
    event_type: str
    severity: str
    description: str
    timestamp: float
    tracking_id: Optional[int] = None
    evidence_path: Optional[str] = None
    supporting_metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class ManualIncidentRequest(BaseModel):
    video_session_id: int = Field(..., ge=1)
    timestamp: float = Field(..., ge=0.0)
    severity: str = Field(default="medium")
    description: str = Field(..., min_length=3, max_length=1000)
    tracking_id: Optional[int] = Field(default=None, ge=1)


class SessionAnalyticsOut(BaseModel):
    video_id: int
    filename: str
    status: str
    duration: float
    fps: float
    resolution: str
    total_frames: int
    processed_frames: int
    total_people_detections: int
    unique_tracks: int
    total_events: int
    max_people_count: int
    average_people_count: float
    average_processing_fps: float
    processing_duration_sec: float
    events_by_category: Dict[str, int]
    events_by_severity: Dict[str, int]
    detections_by_class: Dict[str, int]
    people_timeline: List[Dict[str, Any]]
    event_frequency: List[Dict[str, Any]]
    movement_summary: Dict[str, Any]


class GlobalAnalyticsOut(BaseModel):
    total_videos: int
    completed_videos: int
    processing_videos: int
    total_detected_people: int
    total_unique_tracked_objects: int
    total_events: int
    critical_events: int
    events_by_category: Dict[str, int]
    events_by_severity: Dict[str, int]
    average_processing_fps: float
    total_processing_duration_sec: float


class HealthOut(BaseModel):
    status: str
    app_name: str
    database_ok: bool
    model_path: str
    model_exists: bool
    device: str
    active_jobs: int


class CorrelatedIncidentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    video_session_id: int
    tracking_id: int
    start_timestamp: float
    end_timestamp: float
    event_ids: List[str]
    event_types: List[str]
    created_at: datetime


class RiskAssessmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    video_session_id: int
    source_type: str
    source_id: str
    risk_score: int
    risk_level: str
    contributing_factors: List[str]
    event_count: int
    event_types: List[str]
    tracking_id: Optional[int] = None
    reference_timestamp: float
    created_at: datetime
