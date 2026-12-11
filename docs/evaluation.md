# VISIONGUARD AI — Evaluation Methodology & Benchmarks

## 1. Separation of Deep Learning vs. Rule-Engine Metrics
VISIONGUARD AI strictly distinguishes statistical model evaluation from deterministic rule-engine behavior:

| Layer | Evaluation Scope | Metrics Reported |
| --- | --- | --- |
| **Deep Learning Detector (`YOLOv8n`)** | Frame-level bounding boxes and class labels against ground-truth annotations (e.g., COCO / MOT labels) | Precision, Recall, F1-score, mAP@0.50, mAP@0.50:0.95 |
| **Multi-Object Tracker (`ByteTrack`)** | Identity preservation across frames against ground-truth tracking IDs | MOTA, IDF1, ID Switches (IDSW), Fragmentation |
| **Rule-Based Event Engine** | Deterministic verification of threshold/polygon/cooldown logic | Trigger accuracy on synthetic/real boundary tests, cooldown suppression rate |
| **System Performance** | End-to-end runtime execution on target hardware | Processing FPS, average per-frame latency (ms), total session duration (s) |

> **Scientific Integrity Policy**: Detection mAP and tracking MOTA/IDF1 are reported only when paired with a labeled ground-truth benchmark dataset. Without frame-level ground-truth annotations on custom uploaded footage, only directly measured runtime metrics (counts, confidence distributions, processing FPS, and latency) are reported.

---

## 2. Reproducible Benchmark Procedure
To measure actual processing throughput and output statistics on the included public OpenCV pedestrian dataset (`assets/sample_videos/pedestrians_sample.avi`):

```bash
.venv\Scripts\python.exe -m pytest -v
```

You can also run a standalone 50-frame benchmark measurement directly via `VideoAnalysisPipeline` on a temporary SQLite database to inspect:
- Processed frames and total wall-clock latency
- Effective processing throughput (FPS)
- Unique ByteTrack IDs assigned vs. total per-frame detections
- Triggered rule-engine events and saved evidence snapshots

## 3. Observed Sample Benchmark (60 Frames, CPU)
Measured directly on `assets/sample_videos/pedestrians_sample.avi` (`768x576`, `10.0 FPS`) using `yolov8n.pt` on CPU (`conf=0.35`, `crowd_threshold=3`, normalized restricted polygon `[0.30, 0.25]`–`[0.75, 0.90]`):

- **Frames Processed**: `60`
- **Total Per-Frame Person Detections**: `256`
- **Unique ByteTrack Tracked Persons**: `10`
- **Peak / Mean People Count**: `6` peak / `4.02` average
- **Rule-Engine Incidents Triggered**: `11` (`9` `restricted_zone_entry` critical alerts, `2` `crowd_threshold_exceeded` high alerts)
- **Measured Wall-Clock Processing Time**: `13.158 s` (`4.56 FPS` end-to-end including dual WebM encoding, overlays, DB persistence, and evidence JPEGs)
- **Measured Movement Telemetry**: `8` multi-frame tracks analyzed, `42.72 px/s` mean speed, `90.68 px/s` peak speed, `3.04 s` mean track duration

> Precision, Recall, F1-score, and mAP are intentionally not reported for `pedestrians_sample.avi` because the sample clip does not ship with ground-truth bounding-box labels.

