# VISIONGUARD AI

**Intelligent Video Analytics & Incident Detection Platform**  
*See. Understand. Detect. Respond.*

---

## 1. Project Overview
**VISIONGUARD AI** is a modular, full-stack computer vision and video analytics platform built for automated safety monitoring and incident decision support. It transforms uploaded video footage into structured object detections, persistent ByteTrack movement trajectories, restricted-zone breach events, crowd-count timelines, saved JPEG evidence frames, and downloadable CSV/JSON audit reports through a FastAPI backend and a dark-navy Streamlit dashboard.

> **Decision-Support Boundary**: VISIONGUARD AI surfaces spatial, temporal, and occupancy events for human review. It never performs facial recognition, never identifies individuals, and never claims to determine criminal intent.

---

## 2. Problem Statement
Manual video monitoring requires continuous human attention across hours of footage, increasing operator fatigue and risking missed safety incidents. Reviewing long recordings post-event is time-consuming and unstructured. VISIONGUARD AI automates object detection, tracking, zone monitoring, occupancy estimation, and evidence extraction so operators can inspect verifiable events rapidly.

---

## 3. Project Objectives
1. Automated frame-by-frame video analysis without loading entire videos into RAM.
2. Deep learning object detection via pretrained Ultralytics YOLOv8 (`yolov8n.pt`).
3. Decoupled multi-object tracking using ByteTrack (`ID` persistence and trajectories).
4. Human movement analysis in image-plane pixel space (`px/s`, displacement, direction).
5. Configurable polygon restricted-zone monitoring with exit re-entry cooldown.
6. Frame-level crowd counting, timelines, peak/average metrics, and threshold alerts.
7. Configurable, deduplicated rule-based incident detection engine.
8. Automatic timestamped evidence frame extraction (preserving original footage untouched).
9. Interactive Plotly analytics dashboard backed by SQLite / SQLAlchemy ORM.
10. RESTful FastAPI backend with asynchronous background job management.
11. Downloadable CSV and JSON incident reports.
12. Reproducible automated test suite (`pytest`) and portfolio-ready documentation.

---

## 4. Key Features
- **Video Validation & Streaming**: Supports `.mp4`, `.avi`, and `.mov` with format, file-size, corruption, and path-traversal guards.
- **YOLOv8 + ByteTrack Separation**: Decoupled `ObjectDetector` and `MultiObjectTracker` preventing frame-by-frame double counting.
- **Restricted-Zone Geometry**: Normalized `[0..1]` or pixel polygons checked against each tracked person's ground-plane foot anchor.
- **Honest Rule-Based Event Engine**: Deterministic alerts (`restricted_zone_entry`, `crowd_threshold_exceeded`, `unusual_movement`, `tracking_interruption`, `manual_incident`) tagged with exact supporting measurements and cooldown suppression.
- **Interactive Enterprise Dashboard**: 8 cohesive pages (`Overview`, `Video Analysis`, `Event Monitoring`, `Analytics`, `Detection Results`, `Reports`, `Settings`, `About Project`).

---

## 5. Technology Stack
- **Language**: Python 3.11+ (verified on Python 3.14.7)
- **Deep Learning & CV**: PyTorch, Ultralytics YOLOv8, OpenCV, NumPy, ByteTrack (`lap`)
- **Backend API**: FastAPI, Uvicorn, Pydantic v2, HTTPX
- **Database**: SQLite (MVP) + SQLAlchemy 2.x ORM (upgradeable to PostgreSQL via `DATABASE_URL`)
- **Frontend & Charts**: Streamlit, Plotly, Pandas, Custom Dark-Navy CSS
- **Testing**: Pytest, FastAPI `TestClient`

---

## 6. Architecture Diagram

```mermaid
flowchart LR
    UI["Streamlit Dashboard (app/)"] -->|REST HTTP| API["FastAPI Backend (backend/api.py)"]
    API --> Jobs["BackgroundJobManager"]
    Jobs --> Pipe["VideoAnalysisPipeline (src/pipeline.py)"]
    Pipe --> VP["OpenCV Video Streamer"]
    VP --> Det["YOLOv8 Detector"]
    Det --> Trk["ByteTrack Tracker"]
    Trk --> Rules["Zone / Crowd / Movement / Incident Engine"]
    Rules --> Ev["EvidenceManager (outputs/evidence/)"]
    Pipe --> DB[("SQLite / PostgreSQL (SQLAlchemy)")]
```

Detailed sequence and ER diagrams are available in [docs/architecture.md](docs/architecture.md).

---

## 7. Project Folder Structure

```text
visionguard-ai/
├── app/
│   ├── main.py
│   ├── dashboard.py
│   ├── components.py
│   ├── api_client.py
│   └── pages/
│       ├── overview.py
│       ├── video_analysis.py
│       ├── event_monitoring.py
│       ├── analytics_page.py
│       ├── detection_results.py
│       ├── reports.py
│       ├── settings.py
│       └── about.py
├── src/
│   ├── config.py
│   ├── detector.py
│   ├── tracker.py
│   ├── video_processor.py
│   ├── zone_monitor.py
│   ├── crowd_analyzer.py
│   ├── movement_analyzer.py
│   ├── event_engine.py
│   ├── evidence_manager.py
│   ├── analytics.py
│   ├── report_generator.py
│   └── pipeline.py
├── backend/
│   ├── api.py
│   ├── schemas.py
│   ├── services.py
│   └── job_manager.py
├── database/
│   ├── db.py
│   ├── models.py
│   └── repository.py
├── tests/
│   ├── test_detector.py
│   ├── test_video_processor.py
│   ├── test_events.py
│   └── test_api.py
├── assets/
│   ├── sample_videos/
│   └── screenshots/
├── docs/
│   ├── architecture.md
│   ├── methodology.md
│   ├── evaluation.md
│   ├── limitations.md
│   └── learning_guide.md
├── .streamlit/config.toml
├── .env.example
├── .gitignore
├── requirements.txt
├── LICENSE
└── run.py
```

---

## 8. Installation Instructions

```powershell
# 1. Navigate to the project directory
cd visionguard-ai

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Copy environment template
copy .env.example .env
```

> On first run, if `models/yolov8n.pt` is not yet present locally, Ultralytics downloads the pretrained YOLOv8n checkpoint (~6.2 MB) into `models/`.

---

## 9. Execution Instructions

### Launch Full Platform (FastAPI + Streamlit)
```powershell
.\.venv\Scripts\python.exe run.py
```
- **Streamlit Dashboard**: `http://127.0.0.1:8501`
- **FastAPI Backend**: `http://127.0.0.1:8000`
- **Interactive OpenAPI Docs (Swagger)**: `http://127.0.0.1:8000/docs`

### Run Components Separately
```powershell
# FastAPI backend only
.\.venv\Scripts\python.exe run.py --api-only

# Streamlit dashboard only
.\.venv\Scripts\python.exe run.py --ui-only

# Automated Pytest suite
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 10. API Documentation

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | API, database, YOLO model, and active job health check |
| `GET` / `PUT` | `/api/settings` | Read or update validated detection, zone, and event thresholds |
| `POST` | `/api/videos/upload` | Stream, validate, and register `.mp4`/`.avi`/`.mov` video |
| `POST` | `/api/videos/sample` | Register sample test dataset from `assets/sample_videos/` |
| `POST` | `/api/videos/analyze` | Queue asynchronous (or synchronous) CV pipeline execution |
| `GET` | `/api/videos` | List registered video sessions |
| `GET` | `/api/videos/{video_id}` | Get video metadata and processed output paths |
| `GET` | `/api/videos/{video_id}/status` | Poll background processing progress (`0-100%`) |
| `GET` | `/api/videos/{video_id}/media/{kind}` | Stream `original`, `preview`, or `processed` video file |
| `GET` | `/api/detections/{video_id}` | Query per-frame bounding boxes and ByteTrack IDs |
| `GET` | `/api/events` | Filter incident events by session, category, severity, keyword |
| `GET` | `/api/events/{event_id}` | Retrieve single incident record |
| `GET` | `/api/events/{event_id}/evidence` | Retrieve saved annotated JPEG evidence image |
| `POST` | `/api/events/manual` | Log a manual operator incident with snapshot capture |
| `GET` | `/api/analytics/overview` | Platform-wide aggregated DB analytics |
| `GET` | `/api/analytics/{video_id}` | Session timelines, event frequency, class counts, FPS metrics |
| `GET` | `/api/reports/{video_id}` | Download structured CSV (`?format=csv`) or JSON (`?format=json`) report |

---

## 11. Sample Visual Output
Annotated output frame captured from `assets/sample_videos/pedestrians_sample.avi` showing YOLOv8 person detections, persistent ByteTrack IDs, movement trajectory trails, restricted-zone intrusion highlighting, and telemetry HUD:

![Sample Annotated Frame](assets/screenshots/sample_detection_overlay.jpg)

---

## 12. Evaluation Methodology & Actual Results
See [docs/evaluation.md](docs/evaluation.md) and [docs/methodology.md](docs/methodology.md) for full methodology details.

### Measured Benchmark (`pedestrians_sample.avi`, 60 frames, CPU)
- **Source Video**: `768x576` @ `10.0 FPS` (`795` frames total, `79.5 s`)
- **Processed Scope**: `60` frames (`conf=0.35`, `crowd_threshold=3`)
- **Total Per-Frame Person Detections**: `256`
- **Unique ByteTrack Persons Tracked**: `10`
- **Peak / Average People Count**: `6` peak / `4.02` mean
- **Incidents Generated**: `11` (`9` `restricted_zone_entry`, `2` `crowd_threshold_exceeded`)
- **Measured Processing Speed**: `4.56 FPS` (`13.158 s` total wall-clock duration)
- **Automated Test Suite**: `19/19` Pytest unit & integration tests passing

---

## 13. Limitations & Future Improvements
See [docs/limitations.md](docs/limitations.md). Key planned enhancements:
- Live RTSP / webcam stream analytics (`Live Analytics` module)
- Camera homography calibration for physical speed (`m/s`) and spatial density (`people/m²`)
- CUDA GPU acceleration and Docker Compose deployment for PostgreSQL + multi-worker queues

---

## 14. Attribution & Licensing
- **Sample Video Dataset**: Public OpenCV `vtest.avi` pedestrian test clip (`opencv/opencv`, Apache-2.0 License), stored locally as `assets/sample_videos/pedestrians_sample.avi` for reproducible testing.
- **Object Detection Model**: Ultralytics YOLOv8n (`yolov8n.pt`, pretrained on COCO, AGPL-3.0 / Ultralytics licensing).
- **Project License**: MIT License ([LICENSE](LICENSE)).

---

## 15. Author & Learning Guide
Built as an industry-oriented Artificial Intelligence & Data Science portfolio project.  
For file-by-file explanations, architecture walkthroughs, and technical interview preparation, read [docs/learning_guide.md](docs/learning_guide.md).
