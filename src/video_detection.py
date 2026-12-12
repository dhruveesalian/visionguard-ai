
"""VISIONGUARD AI - Detection, tracking, crowd analytics and zone monitoring."""

import cv2
import time
from pathlib import Path

from src.detector import ObjectDetector
from src.tracker import MultiObjectTracker, draw_tracks
from src.zone_monitor import RestrictedZone, ZoneMonitor
from src.crowd_analytics import CrowdAnalyzer


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_VIDEO = BASE_DIR / "sample_videos" / "test.mp4"

OUTPUT_DIR = BASE_DIR / "outputs" / "processed_videos"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_VIDEO = OUTPUT_DIR / "test_crowd_zone_analytics_v2.mp4"

CONFIDENCE_THRESHOLD = 0.35


# --------------------------------------------------
# 2. INITIALIZE AI MODULES
# --------------------------------------------------

print("Initializing VISIONGUARD AI...")

detector = ObjectDetector(
    device="cpu",
    confidence_threshold=CONFIDENCE_THRESHOLD
)

detector.load_model()

tracker = MultiObjectTracker(
    track_high_thresh=0.25,
    track_low_thresh=0.10,
    new_track_thresh=0.25,
    track_buffer=30,
    match_thresh=0.80
)

tracker.set_class_names(detector.class_names)

# Crowd analytics
crowd_analyzer = CrowdAnalyzer(
    moderate_threshold=5,
    high_threshold=10,
    overcrowding_threshold=15
)

print("YOLO detector loaded.")
print("ByteTrack initialized.")
print("Crowd analytics initialized.")


# --------------------------------------------------
# 3. OPEN INPUT VIDEO
# --------------------------------------------------

if not INPUT_VIDEO.exists():
    raise FileNotFoundError(f"Video not found: {INPUT_VIDEO}")

cap = cv2.VideoCapture(str(INPUT_VIDEO))

if not cap.isOpened():
    raise RuntimeError("Could not open input video.")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if fps <= 0:
    fps = 25.0

if width <= 0 or height <= 0:
    cap.release()
    raise ValueError("Invalid video dimensions.")


# --------------------------------------------------
# 4. CONFIGURE RESTRICTED ZONE
# --------------------------------------------------

restricted_zone = RestrictedZone(
    name="RESTRICTED AREA",
    x1=int(width * 0.40),
    y1=int(height * 0.25),
    x2=int(width * 0.85),
    y2=int(height * 0.90)
)

zone_monitor = ZoneMonitor([restricted_zone])

print("Restricted-zone monitoring initialized.")


# --------------------------------------------------
# 5. CREATE OUTPUT VIDEO
# --------------------------------------------------

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    str(OUTPUT_VIDEO),
    fourcc,
    float(fps),
    (int(width), int(height)),
    True
)

print("Output path:", OUTPUT_VIDEO)
print("Writer opened:", writer.isOpened())
print("Writer dimensions:", width, "x", height)
print("Writer FPS:", fps)

if not writer.isOpened():
    cap.release()
    raise RuntimeError(
        f"Could not create output video: {OUTPUT_VIDEO}"
    )

# --------------------------------------------------
# 6. PROCESS VIDEO
# --------------------------------------------------

processed_frames = 0
total_frame_detections = 0
total_zone_alerts = 0

start_time = time.perf_counter()

try:
    while True:

        success, frame = cap.read()

        if not success:
            break

        timestamp = processed_frames / fps

        # A. YOLO object detection
        detections = detector.detect(frame)

        total_frame_detections += len(detections)

        # B. ByteTrack object tracking
        tracked_objects = tracker.update(
            detections=detections,
            frame=frame,
            frame_number=processed_frames,
            timestamp=timestamp
        )

        # C. Filter tracked people
        tracked_people = [
            obj for obj in tracked_objects
            if obj.class_name.lower() == "person"
        ]

        # D. Crowd analytics
        crowd_status = crowd_analyzer.analyze(tracked_people)

        # E. Restricted-zone monitoring
        new_alerts = zone_monitor.update(tracked_people)

        total_zone_alerts += len(new_alerts)

        for alert in new_alerts:
            print(
                f"[ZONE ALERT] {alert.timestamp} | "
                f"{alert.message}"
            )

        zone_counts = zone_monitor.get_zone_counts()
        people_inside = zone_counts[restricted_zone.name]

        # F. Draw object tracking and trajectories
        trajectories = tracker.get_trajectories()

        annotated_frame = draw_tracks(
            frame=frame,
            tracked_objects=tracked_objects,
            trajectories=trajectories,
            show_trajectories=True
        )

        # G. Draw restricted zone
        cv2.rectangle(
            annotated_frame,
            (restricted_zone.x1, restricted_zone.y1),
            (restricted_zone.x2, restricted_zone.y2),
            (0, 0, 255),
            3
        )

        cv2.putText(
            annotated_frame,
            restricted_zone.name,
            (restricted_zone.x1, max(25, restricted_zone.y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
            cv2.LINE_AA
        )

        # H. Determine crowd display status
        if crowd_status.overcrowding:
            crowd_color = (0, 0, 255)
            crowd_label = "OVERCROWDING WARNING"
        elif crowd_status.status == "HIGH":
            crowd_color = (0, 165, 255)
            crowd_label = "HIGH"
        elif crowd_status.status == "MODERATE":
            crowd_color = (0, 255, 255)
            crowd_label = "MODERATE"
        else:
            crowd_color = (0, 255, 0)
            crowd_label = "LOW"

        # I. Display dashboard information
        active_people = len(tracked_people)
        active_objects = len(tracked_objects)

        dashboard_lines = [
            (
                f"VISIONGUARD AI | Frame: {processed_frames + 1}",
                (248, 189, 56)
            ),
            (
                f"People: {active_people} | Objects: {active_objects}",
                (255, 255, 255)
            ),
            (
                f"CROWD STATUS: {crowd_label}",
                crowd_color
            ),
            (
                f"Overcrowding: {'YES' if crowd_status.overcrowding else 'NO'}",
                crowd_color
            ),
            (
                f"Peak Crowd Count: {crowd_status.peak_count}",
                (255, 255, 255)
            ),
            (
                f"People inside restricted zone: {people_inside}",
                (0, 0, 255)
            ),
            (
                f"Total zone entry alerts: {total_zone_alerts}",
                (0, 165, 255)
            )
        ]

        for index, (text, color) in enumerate(dashboard_lines):
            cv2.putText(
                annotated_frame,
                text,
                (15, 30 + index * 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                color,
                2,
                cv2.LINE_AA
            )

        # J. Save annotated frame
        writer.write(annotated_frame)

        processed_frames += 1

        if processed_frames % 30 == 0:
            print(
                f"Processed {processed_frames}/{total_frames} frames | "
                f"Crowd: {crowd_status.status} | "
                f"People: {crowd_status.people_count} | "
                f"Peak: {crowd_status.peak_count} | "
                f"Zone alerts: {total_zone_alerts}"
            )

finally:
    cap.release()
    writer.release()


# --------------------------------------------------
# 7. FINAL ANALYSIS
# --------------------------------------------------

elapsed = time.perf_counter() - start_time

processing_fps = (
    processed_frames / elapsed if elapsed > 0 else 0
)

print("\n" + "=" * 50)
print("VISIONGUARD AI - VIDEO ANALYSIS COMPLETED")
print("=" * 50)

print("Processed frames:", processed_frames)
print("Total frame-level detections:", total_frame_detections)
print("Unique tracked objects:", len(tracker.unique_track_ids))
print("Unique tracked people:", len(tracker.unique_person_ids))

print("Final crowd status:", crowd_status.status if processed_frames else "N/A")
print("Peak crowd count:", crowd_analyzer.peak_count)
print("Final overcrowding:", crowd_status.overcrowding if processed_frames else "N/A")

print("Total zone entry alerts:", total_zone_alerts)

print(f"Processing time: {elapsed:.2f} seconds")
print(f"Processing FPS: {processing_fps:.2f}")

print("Output video:", OUTPUT_VIDEO)
print("=" * 50)
