# VISIONGUARD AI — Methodology

## 1. Frame-by-Frame Streaming & Preprocessing (`src/video_processor.py`)
- Videos are validated upfront for allowed extensions (`.mp4`, `.avi`, `.mov`), maximum file size, and decodable video frames via OpenCV (`cv2.VideoCapture`).
- Rather than reading entire videos into memory, `iter_video_frames` lazily yields one frame at a time (`O(1)` memory footprint with respect to video length).
- Frames are resized with aspect-ratio preservation to even dimensions fitting within `(resize_width, resize_height)` (default `960x540`).
- Original uploaded files are preserved untouched; annotated footage and browser-compatible WebM previews are written separately.

## 2. Deep Learning Object Detection (`src/detector.py`)
- Inference uses a pretrained Ultralytics YOLOv8 nano detector (`yolov8n.pt`, COCO 80-class vocabulary) executing on CUDA when available or CPU fallback.
- Detections are filtered by configurable confidence threshold (`DETECTION_CONFIDENCE`), NMS IoU threshold (`DETECTION_IOU`), and target class subset (`TARGET_CLASSES`).

## 3. Decoupled Multi-Object Tracking (`src/tracker.py`)
- Detection and tracking are strictly separated: `ObjectDetector` outputs `DetectionItem` instances, which `MultiObjectTracker` adapts into a batch format consumed by ByteTrack (`ultralytics.trackers.byte_tracker.BYTETracker`).
- ByteTrack associates both high-confidence and low-confidence detections using Kalman-filter state prediction and IoU matching, maintaining persistent track IDs across temporary occlusions without counting every frame as a new object.
- Trajectory trails (`(cx, cy, timestamp)`) are tracked per ID for movement analytics and polyline rendering.

## 4. Spatial & Temporal Rule Modules
- **Restricted-Zone Monitoring (`src/zone_monitor.py`)**: Uses `cv2.pointPolygonTest` against configurable polygon vertices (normalized `[0, 1]` coordinates auto-scaled to frame dimensions) evaluated at each tracked person's ground-plane foot point `((x1 + x2) / 2, y2)`. Presence state tracking suppresses duplicate alerts during continuous occupancy and enforces an exit cooldown before re-entry can trigger a new event.
- **Crowd Density Analysis (`src/crowd_analyzer.py`)**: Computes frame-level tracked person counts, peak count, average count, and threshold violations (`people_count > crowd_threshold`). Because camera homography is not assumed, density is explicitly reported as people-count per frame/region rather than physical density per square metre.
- **Movement Analysis (`src/movement_analyzer.py`)**: Computes net displacement (px), cumulative path length (px), smoothed recent-window velocity (`px/s`), compass heading (`N/NE/...`), and track duration. Sustained rapid velocity or prolonged low-displacement dwell emit deterministic movement signals.

## 5. Incident Intelligence & Evidence Management (`src/event_engine.py`, `src/evidence_manager.py`)
- All automated alerts are explicitly tagged with `source: "rule_engine"` and deterministic supporting measurements (counts, speeds, coordinates). No rule trigger is misrepresented as an ML prediction or given a fabricated confidence score.
- Per `(event_type, dedup_key)` cooldown prevents alert flooding across consecutive frames.
- For every triggered incident, an annotated JPEG frame with a telemetry footer is saved under `outputs/evidence/` alongside structured database records in SQLite (upgradeable to PostgreSQL via `DATABASE_URL`).
