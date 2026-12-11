# VISIONGUARD AI — Beginner-Friendly Developer & Interview Guide

Welcome! This guide explains every module in **VISIONGUARD AI** for a fourth-year B.E. Artificial Intelligence & Data Science portfolio, covering purpose, core libraries, data flow, code examples, and technical interview questions.

---

## End-to-End Data Flow
1. **Upload / Register Video** (`app/pages/video_analysis.py` → `backend/api.py` → `src/video_processor.py` → `database/repository.py`)
2. **Background Pipeline Execution** (`backend/job_manager.py` → `src/pipeline.py`)
3. **Frame Streaming & AI Inference** (`video_processor.iter_video_frames` → `detector.ObjectDetector` → `tracker.MultiObjectTracker`)
4. **Rule Evaluation & Evidence** (`zone_monitor`, `crowd_analyzer`, `movement_analyzer` → `event_engine.IncidentEventEngine` → `evidence_manager.EvidenceManager`)
5. **Persistence & Analytics** (`database/models.py` → `src/analytics.py` → `src/report_generator.py` → Streamlit Dashboard)

---

## Module-by-Module Breakdown

### 1. `src/config.py` — Centralized Configuration & Security Guards
- **Purpose**: Stores paths, color palette, upload size limits, validated runtime settings (`AnalysisConfig`), and path-traversal protection (`safe_resolve_within`, `sanitize_filename`).
- **Libraries**: `pydantic`, `python-dotenv`, `pathlib`, `json`.
- **Connects To**: Every module in `src/`, `backend/`, `database/`, and `app/`.
- **Example**:
  ```python
  from src.config import load_analysis_config
  cfg = load_analysis_config()
  print(cfg.detection_confidence, cfg.crowd_threshold)
  ```
- **Interview Question**: *Why validate runtime settings with Pydantic instead of reading raw JSON dictionaries?*
  **Answer**: Pydantic catches invalid ranges (e.g., confidence > 1.0 or polygons with < 3 vertices) at the API/UI boundary before bad values crash CV inference.

### 2. `src/detector.py` — Deep Learning Object Detection
- **Purpose**: Wraps Ultralytics `YOLOv8` safely to detect target classes (`person`, `backpack`, etc.) on CPU or CUDA.
- **Libraries**: `ultralytics`, `torch`, `opencv-python`, `numpy`.
- **Important Functions**: `ObjectDetector.load_model()`, `ObjectDetector.detect(frame)`, `draw_detections()`.
- **Example**:
  ```python
  from src.detector import ObjectDetector
  detector = ObjectDetector(confidence_threshold=0.35, target_classes=["person"])
  detections = detector.detect(frame_bgr)
  ```
- **Interview Question**: *Why separate `ObjectDetector` from `MultiObjectTracker`?*
  **Answer**: Decoupling lets you swap YOLO weights or run unit tests on tracking independently of deep learning inference.

### 3. `src/video_processor.py` — Streaming Video Validation & Preprocessing
- **Purpose**: Rejects unsupported/corrupted/oversized files, extracts FPS/resolution/duration, yields frames lazily (`O(1)` RAM), and writes browser-playable `.webm` outputs without modifying originals.
- **Libraries**: `opencv-python` (`cv2.VideoCapture`, `cv2.VideoWriter`).
- **Interview Question**: *Why use a Python generator (`yield`) for `iter_video_frames`?*
  **Answer**: Loading a 1080p video fully into RAM as NumPy arrays consumes gigabytes; a generator keeps only one frame in memory at a time.

### 4. `src/tracker.py` — Multi-Object Tracking (ByteTrack)
- **Purpose**: Assigns persistent tracking IDs across frames using ByteTrack (Kalman filter motion prediction + two-stage IoU matching with `lap` linear assignment), prevents double-counting frames as new people, and stores trajectories.
- **Libraries**: `ultralytics.trackers.byte_tracker.BYTETracker`, `lap`, `numpy`.
- **Interview Question**: *What makes ByteTrack better than simple high-confidence IoU matching?*
  **Answer**: ByteTrack keeps low-confidence detections for a second matching stage against existing tracks, recovering temporarily occluded pedestrians without spawning false tracks.

### 5. `src/zone_monitor.py` — Restricted-Zone Polygon Monitoring
- **Purpose**: Checks whether each person's ground-plane foot point `((x1 + x2)/2, y2)` lies inside configured polygons (`cv2.pointPolygonTest`). Prevents duplicate alerts while someone remains inside and enforces an exit cooldown before re-entry triggers a new alert.
- **Interview Question**: *Why use the bounding box bottom-center (`foot_point`) instead of box center for zone intrusion?*
  **Answer**: In perspective camera views, a tall person's head/torso can overlap a background zone polygon while their feet are still standing outside the restricted floor region.

### 6. `src/crowd_analyzer.py` & `src/movement_analyzer.py` — Scene Telemetry
- **Purpose**: `CrowdAnalyzer` tracks people-count timelines, peak/average occupancy, and threshold violations. `MovementAnalyzer` calculates displacement, direction, smoothed velocity (`px/s`), and track duration.
- **Interview Question**: *Why avoid reporting `people/m²` or `m/s` here?*
  **Answer**: Without camera homography calibration, pixel coordinates cannot be mapped reliably to metric ground distances.

### 7. `src/event_engine.py` & `src/evidence_manager.py` — Rule Engine & Evidence
- **Purpose**: Converts zone entries, crowd breaches, movement flags, and manual operator notes into deduplicated `IncidentRecord` objects with cooldown timers, then stamps and saves JPEG snapshots.
- **Key Engineering Principle**: Deterministic rule alerts are tagged `source="rule_engine"` with actual measurements—never disguised as ML predictions.

### 8. `database/db.py`, `models.py`, `repository.py` — Relational Persistence
- **Purpose**: Defines SQLAlchemy 2.x ORM tables (`VideoSession`, `Detection`, `IncidentEvent`, `AnalysisMetrics`) with cascade deletes, composite indexes, and SQLite WAL concurrency (upgradeable to PostgreSQL via `DATABASE_URL`).
- **Interview Question**: *Why use `bulk_insert_mappings` for detections?*
  **Answer**: Videos generate thousands of bounding boxes; bulk mapping inserts cut SQLite commit overhead dramatically compared to row-by-row `session.add()`.

### 9. `backend/api.py`, `services.py`, `job_manager.py`, `schemas.py` — FastAPI Layer
- **Purpose**: Exposes REST endpoints (`/api/videos/upload`, `/analyze`, `/status`, `/detections`, `/events`, `/analytics`, `/reports`, `/health`) and runs long video jobs asynchronously in a `ThreadPoolExecutor` so HTTP requests stay responsive.
- **Interview Question**: *Why run video processing in a worker thread pool instead of inside the FastAPI async route?*
  **Answer**: CPU/GPU OpenCV + PyTorch loops are blocking compute tasks that would freeze FastAPI's asyncio event loop and stall health/status polling.

### 10. `app/` — Streamlit Enterprise Dashboard
- **Purpose**: Multi-page dark-navy dashboard (`Overview`, `Video Analysis`, `Event Monitoring`, `Analytics`, `Detection Results`, `Reports`, `Settings`, `About Project`) communicating with FastAPI through `VisionGuardApiClient`.
