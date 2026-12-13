"""End-to-end computer vision and rule-engine orchestration pipeline."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from database.repository import VisionGuardRepository
from src.config import (
    PROCESSED_VIDEOS_DIR,
    AnalysisConfig,
    app_settings,
    load_analysis_config,
)
from src.crowd_analyzer import CrowdAnalyzer, draw_crowd_hud
from src.detector import DetectionItem, ObjectDetector
from src.event_engine import IncidentEventEngine
from src.incident_correlator import IncidentCorrelator
from src.risk_assessor import IncidentRiskAssessor
from src.evidence_manager import EvidenceManager
from src.movement_analyzer import MovementAnalyzer
from src.tracker import MultiObjectTracker, TrackedObject, draw_tracks
from src.video_processor import (
    ProcessedVideoWriter,
    cleanup_stale_files,
    iter_video_frames,
    validate_video_file,
)
from src.zone_monitor import RestrictedZoneMonitor

logger = logging.getLogger(__name__)


def _bbox_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def _merge_detection_and_track_rows(
    frame_number: int,
    timestamp: float,
    detections: List[DetectionItem],
    tracked_objects: List[TrackedObject],
) -> List[Dict[str, Any]]:
    """Persist tracked objects with IDs plus any unconfirmed detections with tracking_id=None."""
    rows: List[Dict[str, Any]] = []
    matched_det_indices = set()

    for trk in tracked_objects:
        trk_box = (trk.x1, trk.y1, trk.x2, trk.y2)
        best_idx = -1
        best_iou = 0.30
        for i, det in enumerate(detections):
            if i in matched_det_indices:
                continue
            iou = _bbox_iou(trk_box, det.bbox)
            if iou > best_iou:
                best_iou = iou
                best_idx = i
        if best_idx >= 0:
            matched_det_indices.add(best_idx)
        rows.append(
            {
                "frame_number": frame_number,
                "timestamp": round(timestamp, 4),
                "class_name": trk.class_name,
                "confidence": round(trk.confidence, 4),
                "x1": round(trk.x1, 2),
                "y1": round(trk.y1, 2),
                "x2": round(trk.x2, 2),
                "y2": round(trk.y2, 2),
                "tracking_id": trk.track_id,
            }
        )

    for i, det in enumerate(detections):
        if i in matched_det_indices:
            continue
        rows.append(
            {
                "frame_number": frame_number,
                "timestamp": round(timestamp, 4),
                "class_name": det.class_name,
                "confidence": round(det.confidence, 4),
                "x1": round(det.x1, 2),
                "y1": round(det.y1, 2),
                "x2": round(det.x2, 2),
                "y2": round(det.y2, 2),
                "tracking_id": None,
            }
        )
    return rows


class VideoAnalysisPipeline:
    """Runs complete frame-by-frame detection, ByteTrack tracking, rules, and persistence."""

    def __init__(self, detector: Optional[ObjectDetector] = None) -> None:
        self.detector = detector

    def run_session(
        self,
        db: Session,
        video_id: int,
        config: Optional[AnalysisConfig] = None,
        max_frames: Optional[int] = None,
        progress_hook: Optional[Callable[[float], None]] = None,
    ) -> Dict[str, Any]:
        """Execute full analysis for a stored VideoSession and persist all outputs."""
        cfg = config or load_analysis_config()
        session = VisionGuardRepository.get_video_session(db, video_id)
        if session is None:
            raise ValueError(f"Video session {video_id} not found.")

        start_wall = time.perf_counter()
        VisionGuardRepository.clear_session_results(db, video_id)
        VisionGuardRepository.update_video_session(
            db, video_id, status="processing", progress=1.0, error_message=""
        )

        processed_writer: Optional[ProcessedVideoWriter] = None
        preview_writer: Optional[ProcessedVideoWriter] = None

        try:
            meta = validate_video_file(session.file_path)
            detector = self.detector or ObjectDetector(
                confidence_threshold=cfg.detection_confidence,
                iou_threshold=cfg.detection_iou,
                target_classes=cfg.target_classes,
            )
            detector.update_parameters(
                confidence_threshold=cfg.detection_confidence,
                iou_threshold=cfg.detection_iou,
                target_classes=cfg.target_classes,
            )
            detector.load_model()

            tracker = MultiObjectTracker(class_names=detector.class_names)
            zone_monitor = RestrictedZoneMonitor(
                zones=cfg.restricted_zones,
                exit_cooldown_seconds=cfg.zone_exit_cooldown_seconds,
            )
            crowd_analyzer = CrowdAnalyzer(crowd_threshold=cfg.crowd_threshold)
            movement_analyzer = MovementAnalyzer(
                unusual_speed_px_per_sec=cfg.unusual_speed_px_per_sec,
                loitering_seconds=cfg.loitering_seconds,
            )
            event_engine = IncidentEventEngine(
                video_session_id=video_id,
                cooldown_seconds=cfg.event_cooldown_seconds,
                crowd_threshold=cfg.crowd_threshold,
                unusual_speed_px_per_sec=cfg.unusual_speed_px_per_sec,
            )
            evidence_manager = EvidenceManager()

            if app_settings.cleanup_temp_files:
                cleanup_stale_files(PROCESSED_VIDEOS_DIR, max_age_hours=72.0)

            effective_fps = max(1.0, meta.fps / max(1, cfg.frame_interval))
            detection_buffer: List[Dict[str, Any]] = []
            processed_frames = 0
            total_people_detections = 0
            last_progress_pct = 1.0

            for pkt in iter_video_frames(
                session.file_path,
                frame_interval=cfg.frame_interval,
                max_width=cfg.resize_width,
                max_height=cfg.resize_height,
            ):
                frame_h, frame_w = pkt.frame.shape[:2]
                if processed_writer is None:
                    processed_writer = ProcessedVideoWriter(
                        PROCESSED_VIDEOS_DIR / f"session_{video_id}_annotated",
                        fps=effective_fps,
                        frame_size=(frame_w, frame_h),
                    )
                    preview_writer = ProcessedVideoWriter(
                        PROCESSED_VIDEOS_DIR / f"session_{video_id}_preview",
                        fps=effective_fps,
                        frame_size=(frame_w, frame_h),
                    )

                detections = detector.detect(pkt.frame)
                tracked = tracker.update(
                    detections,
                    frame=pkt.frame,
                    frame_number=pkt.frame_index,
                    timestamp=pkt.timestamp,
                )

                frame_rows = _merge_detection_and_track_rows(
                    pkt.frame_index, pkt.timestamp, detections, tracked
                )
                detection_buffer.extend(frame_rows)
                total_people_detections += sum(
                    1 for r in frame_rows if r["class_name"].lower() == "person"
                )

                zone_entries = zone_monitor.update(tracked, frame_w, frame_h, pkt.timestamp)
                crowd_obs = crowd_analyzer.update(tracked, pkt.frame_index, pkt.timestamp)
                movement_signals = movement_analyzer.update(
                    tracked, tracker.lifecycles, pkt.timestamp
                )
                interrupted = (
                    tracker.detect_track_interruptions(
                        pkt.timestamp,
                        interruption_seconds=cfg.track_interruption_seconds,
                    )
                    if cfg.enable_track_interruption_events
                    else []
                )

                new_events = event_engine.evaluate_frame(
                    timestamp=pkt.timestamp,
                    zone_entries=zone_entries,
                    crowd_obs=crowd_obs,
                    movement_signals=movement_signals,
                    interrupted_tracks=interrupted,
                )

                vis = zone_monitor.draw_zones(pkt.frame)
                vis = draw_tracks(
                    vis,
                    tracked,
                    tracker.get_trajectories(),
                    show_trajectories=True,
                )
                vis = draw_crowd_hud(
                    vis,
                    people_count=crowd_obs.people_count,
                    crowd_threshold=cfg.crowd_threshold,
                    max_count=crowd_analyzer.max_people_count,
                    unique_people=len(tracker.unique_person_ids),
                    timestamp=pkt.timestamp,
                )

                for ev in new_events:
                    evidence_manager.save_evidence_frame(
                        vis, ev, session_tag=f"session_{video_id}"
                    )

                processed_writer.write(vis)
                if preview_writer is not None:
                    preview_writer.write(pkt.frame)

                processed_frames += 1

                if len(detection_buffer) >= 400:
                    VisionGuardRepository.bulk_insert_detections(db, video_id, detection_buffer)
                    detection_buffer.clear()

                if meta.total_frames > 0 and processed_frames % 10 == 0:
                    pct = min(96.0, max(2.0, (pkt.frame_index + 1) / meta.total_frames * 95.0))
                    if pct - last_progress_pct >= 3.0:
                        last_progress_pct = pct
                        VisionGuardRepository.update_video_session(db, video_id, progress=pct)
                        if progress_hook:
                            progress_hook(pct)

                if max_frames is not None and processed_frames >= max_frames:
                    break

            if detection_buffer:
                VisionGuardRepository.bulk_insert_detections(db, video_id, detection_buffer)
                detection_buffer.clear()

            processed_out_path = processed_writer.close() if processed_writer else None
            preview_out_path = preview_writer.close() if preview_writer else None
            processed_writer = None
            preview_writer = None

            elapsed = max(0.001, time.perf_counter() - start_wall)
            avg_proc_fps = processed_frames / elapsed

            # Persist original incident events.
            events = event_engine.events

            VisionGuardRepository.create_events(
                db,
                video_id,
                [ev.to_dict() for ev in events],
            )

            # Correlate related events involving the same tracked object.
            correlator = IncidentCorrelator(window_seconds=10.0)

            correlated_incidents = correlator.correlate(events)

            if correlated_incidents:
                VisionGuardRepository.create_correlated_incidents(
                    db,
                    video_id,
                    correlated_incidents,
                )

            # Generate explainable risk assessments.
            risk_assessor = IncidentRiskAssessor(
                recency_window_seconds=30.0
            )

            individual_assessments = []
            correlated_assessments = []

            if events:
                reference_timestamp = max(
                    float(event.timestamp) for event in events
                )

                # Assess every original event, including untracked events.
                individual_assessments = [
                    risk_assessor.assess(
                        event,
                        reference_timestamp=reference_timestamp,
                    )
                    for event in events
                ]

                # Assess correlated incident groups separately.
                correlated_assessments = [
                    risk_assessor.assess(
                        incident,
                        reference_timestamp=reference_timestamp,
                    )
                    for incident in correlated_incidents
                ]

                if individual_assessments:
                    VisionGuardRepository.create_risk_assessments(
                        db,
                        video_id,
                        individual_assessments,
                        source_type="event",
                        reference_timestamp=reference_timestamp,
                    )

                if correlated_assessments:
                    VisionGuardRepository.create_risk_assessments(
                        db,
                        video_id,
                        correlated_assessments,
                        source_type="correlated_incident",
                        reference_timestamp=reference_timestamp,
                    )

            total_risk_assessments = (
                len(individual_assessments)
                + len(correlated_assessments)
            )

            VisionGuardRepository.upsert_analysis_metrics(
                db,
                video_id,
                total_frames=meta.total_frames,
                processed_frames=processed_frames,
                total_people=total_people_detections,
                unique_tracks=len(tracker.unique_track_ids),
                total_events=len(event_engine.events),
                average_fps=round(avg_proc_fps, 3),
                processing_duration=round(elapsed, 3),
                max_people_count=crowd_analyzer.max_people_count,
                average_people_count=round(crowd_analyzer.average_people_count, 3),
                people_timeline=[pt.to_dict() for pt in crowd_analyzer.timeline],
                movement_summary=movement_analyzer.summary(),
            )

            VisionGuardRepository.update_video_session(
                db,
                video_id,
                status="completed",
                processed_video_path=str(processed_out_path) if processed_out_path else None,
                preview_video_path=str(preview_out_path) if preview_out_path else None,
                processing_time=round(elapsed, 3),
                completed=True,
            )
            if progress_hook:
                progress_hook(100.0)

            return {
                "video_id": video_id,
                "status": "completed",
                "processed_frames": processed_frames,
                "unique_tracks": len(tracker.unique_track_ids),
                "unique_people": len(tracker.unique_person_ids),
                "total_events": len(event_engine.events),
                "correlated_incidents": len(correlated_incidents),
                "risk_assessments": total_risk_assessments,
                "average_fps": round(avg_proc_fps, 2),
                "processing_time": round(elapsed, 3),
                "processed_video_path": str(processed_out_path) if processed_out_path else None,
            }

        except Exception as exc:
            logger.exception("Analysis pipeline failed for video_id=%s", video_id)
            VisionGuardRepository.update_video_session(
                db,
                video_id,
                status="failed",
                error_message=str(exc),
            )
            raise
        finally:
            if processed_writer is not None:
                processed_writer.close()
            if preview_writer is not None:
                preview_writer.close()
