"""Centralized configuration, path management, validation, and runtime settings for VISIONGUARD AI."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Load .env from project root if present (without overriding explicit OS env vars)
load_dotenv(PROJECT_ROOT / ".env", override=False)

# Core directories
APP_DIR: Path = PROJECT_ROOT / "app"
SRC_DIR: Path = PROJECT_ROOT / "src"
BACKEND_DIR: Path = PROJECT_ROOT / "backend"
DATABASE_DIR: Path = PROJECT_ROOT / "database"
TESTS_DIR: Path = PROJECT_ROOT / "tests"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
SAMPLE_VIDEOS_DIR: Path = ASSETS_DIR / "sample_videos"
SCREENSHOTS_DIR: Path = ASSETS_DIR / "screenshots"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
UPLOADS_DIR: Path = OUTPUTS_DIR / "uploads"
PROCESSED_VIDEOS_DIR: Path = OUTPUTS_DIR / "processed_videos"
EVIDENCE_DIR: Path = OUTPUTS_DIR / "evidence"
REPORTS_DIR: Path = OUTPUTS_DIR / "reports"
MODELS_DIR: Path = PROJECT_ROOT / "models"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
ULTRALYTICS_CONFIG_DIR: Path = PROJECT_ROOT / ".ultralytics"
RUNTIME_SETTINGS_PATH: Path = OUTPUTS_DIR / "runtime_settings.json"

# Keep Ultralytics config inside the workspace to avoid home/AppData permission failures
os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG_DIR))

UI_COLORS: Dict[str, str] = {
    "bg_primary": "#0B1020",
    "bg_secondary": "#111827",
    "bg_card": "#172033",
    "accent_primary": "#38BDF8",
    "accent_secondary": "#8B5CF6",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "critical": "#EF4444",
    "text_primary": "#F8FAFC",
    "text_secondary": "#94A3B8",
}

SUPPORTED_TARGET_CLASSES: List[str] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "backpack",
    "umbrella",
    "handbag",
    "suitcase",
    "cell phone",
    "laptop",
]


def ensure_directories() -> None:
    """Create all required project directories if they do not yet exist."""
    for directory in (
        APP_DIR / "pages",
        SRC_DIR,
        BACKEND_DIR,
        DATABASE_DIR,
        TESTS_DIR,
        SAMPLE_VIDEOS_DIR,
        SCREENSHOTS_DIR,
        OUTPUTS_DIR,
        UPLOADS_DIR,
        PROCESSED_VIDEOS_DIR,
        EVIDENCE_DIR,
        REPORTS_DIR,
        MODELS_DIR,
        DOCS_DIR,
        ULTRALYTICS_CONFIG_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


ensure_directories()


def _parse_csv_list(raw: str, default: List[str]) -> List[str]:
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return items if items else list(default)


def resolve_project_path(raw_path: str) -> Path:
    """Resolve a relative path against PROJECT_ROOT without escaping workspace intent."""
    p = Path(raw_path)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def resolve_database_url(raw_url: str) -> str:
    """Normalize SQLite relative URLs to absolute paths rooted at PROJECT_ROOT."""
    if raw_url.startswith("sqlite:///./"):
        rel_path = raw_url[len("sqlite:///./") :]
        abs_path = (PROJECT_ROOT / rel_path).resolve()
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{abs_path.as_posix()}"
    return raw_url


def sanitize_filename(filename: str) -> str:
    """Return a safe basename stripping directory components and unsafe characters."""
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    if not cleaned:
        cleaned = "video.mp4"
    return cleaned[:160]


def safe_resolve_within(base_dir: Path, user_path: str | Path) -> Path:
    """Resolve a path and verify it stays strictly within base_dir (prevents path traversal)."""
    resolved_base = base_dir.resolve()
    candidate = (resolved_base / Path(user_path)).resolve()
    if candidate != resolved_base and resolved_base not in candidate.parents:
        raise ValueError(f"Path '{user_path}' escapes allowed directory '{resolved_base}'.")
    return candidate


class RestrictedZoneConfig(BaseModel):
    """Polygon restricted-zone definition (normalized [0, 1] or pixel coordinates)."""

    zone_id: str = Field(default="zone-1", min_length=1, max_length=64)
    name: str = Field(default="Restricted Area A", min_length=1, max_length=100)
    enabled: bool = Field(default=True)
    # Default zone covers right-side sector in normalized [0..1] coordinates
    polygon: List[List[float]] = Field(
        default_factory=lambda: [[0.55, 0.20], [0.95, 0.20], [0.95, 0.88], [0.55, 0.88]]
    )

    @field_validator("polygon")
    @classmethod
    def validate_polygon(cls, value: List[List[float]]) -> List[List[float]]:
        if len(value) < 3:
            raise ValueError("A restricted zone polygon must contain at least 3 vertices.")
        for pt in value:
            if len(pt) != 2:
                raise ValueError("Each polygon vertex must be a [x, y] pair.")
            if pt[0] < 0 or pt[1] < 0:
                raise ValueError("Polygon coordinates must be non-negative.")
        return value


class AnalysisConfig(BaseModel):
    """Validated runtime settings shared across CV pipeline, FastAPI, and Streamlit."""

    detection_confidence: float = Field(
        default=float(os.getenv("DETECTION_CONFIDENCE", "0.35")), ge=0.10, le=0.95
    )
    detection_iou: float = Field(
        default=float(os.getenv("DETECTION_IOU", "0.45")), ge=0.10, le=0.95
    )
    target_classes: List[str] = Field(
        default_factory=lambda: _parse_csv_list(
            os.getenv("TARGET_CLASSES", "person,backpack,handbag,suitcase,cell phone,laptop"),
            ["person"],
        )
    )
    frame_interval: int = Field(
        default=int(os.getenv("FRAME_INTERVAL", "1")), ge=1, le=30
    )
    resize_width: int = Field(
        default=int(os.getenv("RESIZE_WIDTH", "960")), ge=320, le=3840
    )
    resize_height: int = Field(
        default=int(os.getenv("RESIZE_HEIGHT", "540")), ge=240, le=2160
    )
    crowd_threshold: int = Field(
        default=int(os.getenv("CROWD_THRESHOLD", "5")), ge=1, le=500
    )
    event_cooldown_seconds: float = Field(
        default=float(os.getenv("EVENT_COOLDOWN_SECONDS", "8.0")), ge=0.0, le=300.0
    )
    zone_exit_cooldown_seconds: float = Field(
        default=float(os.getenv("ZONE_EXIT_COOLDOWN_SECONDS", "5.0")), ge=0.0, le=300.0
    )
    unusual_speed_px_per_sec: float = Field(
        default=float(os.getenv("UNUSUAL_SPEED_PX_PER_SEC", "260.0")), ge=20.0, le=5000.0
    )
    loitering_seconds: float = Field(
        default=float(os.getenv("LOITERING_SECONDS", "15.0")), ge=2.0, le=600.0
    )
    track_interruption_seconds: float = Field(
        default=float(os.getenv("TRACK_INTERRUPTION_SECONDS", "2.5")), ge=0.5, le=60.0
    )
    enable_track_interruption_events: bool = Field(default=False)
    restricted_zones: List[RestrictedZoneConfig] = Field(
        default_factory=lambda: [RestrictedZoneConfig()]
    )

    @field_validator("target_classes")
    @classmethod
    def validate_target_classes(cls, classes: List[str]) -> List[str]:
        cleaned = [c.strip().lower() for c in classes if c.strip()]
        if not cleaned:
            raise ValueError("At least one target object class must be selected.")
        return cleaned


class AppSettings(BaseModel):
    """Application-level infrastructure and security settings."""

    app_name: str = os.getenv("APP_NAME", "VISIONGUARD AI")
    app_tagline: str = "See. Understand. Detect. Respond."
    app_env: str = os.getenv("APP_ENV", "development")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    api_host: str = os.getenv("API_HOST", "127.0.0.1")
    api_port: int = int(os.getenv("API_PORT", "8000"))
    api_base_url: str = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
    streamlit_port: int = int(os.getenv("STREAMLIT_PORT", "8501"))

    database_url: str = resolve_database_url(
        os.getenv("DATABASE_URL", "sqlite:///./outputs/visionguard.db")
    )

    yolo_model_path: str = os.getenv("YOLO_MODEL_PATH", "models/yolov8n.pt")
    device: str = os.getenv("DEVICE", "auto")
    tracker_type: str = os.getenv("TRACKER_TYPE", "bytetrack")

    max_upload_size_mb: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "250"))
    allowed_video_extensions: Tuple[str, ...] = tuple(
        ext.strip().lower()
        for ext in os.getenv("ALLOWED_VIDEO_EXTENSIONS", ".mp4,.avi,.mov").split(",")
        if ext.strip()
    )
    cleanup_temp_files: bool = os.getenv("CLEANUP_TEMP_FILES", "true").lower() == "true"

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def resolved_model_path(self) -> Path:
        return resolve_project_path(self.yolo_model_path)


app_settings = AppSettings()


def load_analysis_config() -> AnalysisConfig:
    """Load persisted runtime analysis settings, falling back to environment defaults."""
    if RUNTIME_SETTINGS_PATH.exists():
        try:
            raw: Dict[str, Any] = json.loads(RUNTIME_SETTINGS_PATH.read_text(encoding="utf-8"))
            return AnalysisConfig(**raw)
        except Exception:
            # Fall back cleanly if file was corrupted or schema changed
            return AnalysisConfig()
    return AnalysisConfig()


def save_analysis_config(config: AnalysisConfig) -> AnalysisConfig:
    """Validate and persist runtime analysis settings to outputs/runtime_settings.json."""
    ensure_directories()
    RUNTIME_SETTINGS_PATH.write_text(config.model_dump_json(indent=2), encoding="utf-8")
    return config
