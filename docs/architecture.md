# VISIONGUARD AI — System Architecture

## 1. High-Level Platform Architecture

```mermaid
flowchart LR
    User["Operator / Browser UI"] -->|HTTP / Multipart Upload| UI["Streamlit Dashboard (app/)"]
    UI -->|REST JSON / Media Requests| API["FastAPI Backend (backend/api.py)"]
    API -->|Submit Non-Blocking Job| Jobs["BackgroundJobManager (ThreadPoolExecutor)"]
    API -->|CRUD & Queries| Repo["VisionGuardRepository (database/repository.py)"]
    Jobs -->|Orchestrate Frame Loop| Pipe["VideoAnalysisPipeline (src/pipeline.py)"]

    subgraph CV["Computer Vision & Analytics Engine (src/)"]
        VP["VideoProcessor (OpenCV)"] --> Det["ObjectDetector (YOLOv8 / PyTorch)"]
        Det --> Trk["MultiObjectTracker (ByteTrack)"]
        Trk --> ZM["RestrictedZoneMonitor"]
        Trk --> CA["CrowdAnalyzer"]
        Trk --> MA["MovementAnalyzer"]
        ZM --> EE["IncidentEventEngine"]
        CA --> EE
        MA --> EE
        EE --> EvMgr["EvidenceManager"]
    end

    Pipe --> CV
    Pipe -->|Detections, Events, Metrics| Repo
    Repo -->|SQLAlchemy ORM| DB[("SQLite (MVP) / PostgreSQL")]
    Pipe -->|Annotated WebM & Evidence JPEGs| Store[("outputs/ Storage")]
```

## 2. Asynchronous Video Analysis Sequence

```mermaid
sequenceDiagram
    participant U as Streamlit UI
    participant A as FastAPI API
    participant J as BackgroundJobManager
    participant P as VideoAnalysisPipeline
    participant D as SQLite / SQLAlchemy

    U->>A: POST /api/videos/upload (MP4/AVI/MOV)
    A->>A: Validate extension, size, OpenCV frames
    A->>D: Insert VideoSession (status="uploaded")
    A-->>U: 201 Created (video_id, metadata)

    U->>A: POST /api/videos/analyze {video_id, run_async: true}
    A->>D: Update status="queued"
    A->>J: submit_analysis(video_id)
    A-->>U: 202 Accepted

    loop Poll every 1.0s
        U->>A: GET /api/videos/{video_id}/status
        A->>D: Query status & progress (%)
        A-->>U: {status, progress}
    end

    J->>P: run_session(video_id)
    P->>P: Stream frames -> YOLO -> ByteTrack -> Rules -> Evidence JPEG
    P->>D: Bulk insert Detections, Events, AnalysisMetrics
    P->>D: Update status="completed", progress=100%

    U->>A: GET /api/analytics/{video_id} & /api/events
    A-->>U: Real DB telemetry, charts, and video previews
```

## 3. Database Entity-Relationship Schema

```mermaid
erDiagram
    VIDEO_SESSIONS ||--o{ DETECTIONS : contains
    VIDEO_SESSIONS ||--o{ INCIDENT_EVENTS : triggers
    VIDEO_SESSIONS ||--|| ANALYSIS_METRICS : summarizes

    VIDEO_SESSIONS {
        int id PK
        string filename
        string file_path
        string processed_video_path
        string preview_video_path
        float duration
        int width
        int height
        float fps
        string status
        float progress
        datetime created_at
        datetime completed_at
        float processing_time
    }

    DETECTIONS {
        int id PK
        int video_session_id FK
        int frame_number
        float timestamp
        string class_name
        float confidence
        float x1
        float y1
        float x2
        float y2
        int tracking_id
    }

    INCIDENT_EVENTS {
        string id PK
        int video_session_id FK
        string event_type
        string severity
        text description
        float timestamp
        int tracking_id
        string evidence_path
        json supporting_metadata
        datetime created_at
    }

    ANALYSIS_METRICS {
        int id PK
        int video_session_id FK
        int total_frames
        int processed_frames
        int total_people
        int unique_tracks
        int total_events
        float average_fps
        float processing_duration
        int max_people_count
        float average_people_count
        json people_timeline
        json movement_summary
    }
```
