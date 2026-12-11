"""Interactive configuration page for thresholds, classes, and restricted-zone polygons."""

from __future__ import annotations

from typing import List

import cv2
import numpy as np
import streamlit as st
from pydantic import ValidationError

from app.api_client import ApiError, VisionGuardApiClient
from app.components import render_page_header
from src.config import (
    SAMPLE_VIDEOS_DIR,
    SUPPORTED_TARGET_CLASSES,
    AnalysisConfig,
    RestrictedZoneConfig,
)
from src.zone_monitor import RestrictedZoneMonitor


def _load_preview_canvas(width: int = 720, height: int = 480) -> np.ndarray:
    """Grab frame 0 from the first sample video (or render a clean dark grid canvas)."""
    for f in sorted(SAMPLE_VIDEOS_DIR.iterdir()):
        if f.is_file() and f.suffix.lower() in {".mp4", ".avi", ".mov"}:
            cap = cv2.VideoCapture(str(f))
            try:
                ok, frame = cap.read()
                if ok and frame is not None:
                    return cv2.resize(frame, (width, height))
            finally:
                cap.release()
    canvas = np.full((height, width, 3), (32, 16, 11), dtype=np.uint8)
    for x in range(0, width, 60):
        cv2.line(canvas, (x, 0), (x, height), (50, 35, 25), 1)
    for y in range(0, height, 60):
        cv2.line(canvas, (0, y), (width, y), (50, 35, 25), 1)
    return canvas


def _parse_polygon_text(raw: str) -> List[List[float]]:
    points: List[List[float]] = []
    for part in raw.replace("\n", ";").split(";"):
        part = part.strip()
        if not part:
            continue
        coords = [c.strip() for c in part.split(",")]
        if len(coords) != 2:
            raise ValueError(f"Invalid vertex '{part}'. Expected 'x,y'.")
        points.append([float(coords[0]), float(coords[1])])
    if len(points) < 3:
        raise ValueError("Polygon must have at least 3 vertices separated by ';'.")
    return points


def render_settings_page(client: VisionGuardApiClient) -> None:
    render_page_header(
        title="Pipeline & Threshold Settings",
        subtitle="Configure YOLO detection thresholds, ByteTrack targets, crowd limits, and restricted zones",
        badge_text="Validated Config",
        badge_kind="info",
    )

    try:
        current = client.get_settings()
    except ApiError as exc:
        st.error(str(exc))
        return

    zone = current.restricted_zones[0] if current.restricted_zones else RestrictedZoneConfig()
    default_poly_str = "; ".join(f"{pt[0]:.2f},{pt[1]:.2f}" for pt in zone.polygon)

    col_form, col_preview = st.columns([1.35, 1.0])

    with col_form:
        with st.form("visionguard_settings_form"):
            st.markdown("#### Deep Learning & Frame Processing")
            s1, s2 = st.columns(2)
            with s1:
                conf = st.slider(
                    "Detection Confidence Threshold",
                    min_value=0.10,
                    max_value=0.95,
                    value=float(current.detection_confidence),
                    step=0.05,
                )
                frame_interval = st.number_input(
                    "Processing Frame Interval (every Nth frame)",
                    min_value=1,
                    max_value=30,
                    value=int(current.frame_interval),
                    step=1,
                )
            with s2:
                iou = st.slider(
                    "NMS IoU Threshold",
                    min_value=0.10,
                    max_value=0.95,
                    value=float(current.detection_iou),
                    step=0.05,
                )
                crowd_threshold = st.number_input(
                    "Crowd Alert Threshold (People Count)",
                    min_value=1,
                    max_value=500,
                    value=int(current.crowd_threshold),
                    step=1,
                )

            target_classes = st.multiselect(
                "Target Object Classes",
                options=SUPPORTED_TARGET_CLASSES,
                default=[c for c in current.target_classes if c in SUPPORTED_TARGET_CLASSES] or ["person"],
            )

            st.markdown("#### Incident Engine & Cooldown Rules")
            e1, e2, e3 = st.columns(3)
            with e1:
                event_cooldown = st.number_input(
                    "Event Cooldown (s)",
                    min_value=0.0,
                    max_value=300.0,
                    value=float(current.event_cooldown_seconds),
                    step=1.0,
                )
            with e2:
                zone_exit_cooldown = st.number_input(
                    "Zone Exit Re-entry Cooldown (s)",
                    min_value=0.0,
                    max_value=300.0,
                    value=float(current.zone_exit_cooldown_seconds),
                    step=1.0,
                )
            with e3:
                unusual_speed = st.number_input(
                    "Rapid Speed Threshold (px/s)",
                    min_value=20.0,
                    max_value=5000.0,
                    value=float(current.unusual_speed_px_per_sec),
                    step=10.0,
                )

            enable_interruption = st.checkbox(
                "Emit Tracking Interruption Alerts (experimental rule)",
                value=bool(current.enable_track_interruption_events),
            )

            st.markdown("#### Restricted Zone Polygon")
            z1, z2 = st.columns([1.4, 0.8])
            with z1:
                zone_name = st.text_input("Zone Name", value=zone.name)
            with z2:
                zone_enabled = st.checkbox("Zone Monitoring Enabled", value=bool(zone.enabled))

            poly_text = st.text_area(
                "Polygon Vertices (normalized [0.0..1.0] or pixel coordinates: x1,y1; x2,y2; ...)",
                value=default_poly_str,
                height=80,
                help="Example: 0.55,0.20; 0.95,0.20; 0.95,0.88; 0.55,0.88",
            )

            b1, b2 = st.columns(2)
            save_clicked = b1.form_submit_button("Save Configuration", type="primary", use_container_width=True)
            reset_clicked = b2.form_submit_button("Reset to Defaults", use_container_width=True)

        if save_clicked:
            try:
                pts = _parse_polygon_text(poly_text)
                updated_zone = RestrictedZoneConfig(
                    zone_id=zone.zone_id,
                    name=zone_name.strip() or "Restricted Area A",
                    enabled=zone_enabled,
                    polygon=pts,
                )
                new_cfg = AnalysisConfig(
                    detection_confidence=conf,
                    detection_iou=iou,
                    target_classes=target_classes,
                    frame_interval=int(frame_interval),
                    resize_width=current.resize_width,
                    resize_height=current.resize_height,
                    crowd_threshold=int(crowd_threshold),
                    event_cooldown_seconds=float(event_cooldown),
                    zone_exit_cooldown_seconds=float(zone_exit_cooldown),
                    unusual_speed_px_per_sec=float(unusual_speed),
                    loitering_seconds=current.loitering_seconds,
                    track_interruption_seconds=current.track_interruption_seconds,
                    enable_track_interruption_events=enable_interruption,
                    restricted_zones=[updated_zone],
                )
                client.update_settings(new_cfg)
                st.success("Configuration validated and saved.")
                st.rerun()
            except (ValueError, ValidationError, ApiError) as exc:
                st.error(f"Validation failed: {exc}")

        if reset_clicked:
            try:
                client.update_settings(AnalysisConfig())
                st.success("Configuration restored to factory defaults.")
                st.rerun()
            except ApiError as exc:
                st.error(str(exc))

    with col_preview:
        st.markdown("#### Restricted-Zone Geometry Preview")
        canvas = _load_preview_canvas()
        preview_zone = zone
        try:
            pts = _parse_polygon_text(poly_text)
            preview_zone = RestrictedZoneConfig(
                zone_id=zone.zone_id,
                name=zone_name.strip() or zone.name,
                enabled=zone_enabled,
                polygon=pts,
            )
        except Exception:
            pass

        zm = RestrictedZoneMonitor(zones=[preview_zone])
        rendered = zm.draw_zones(canvas)
        rendered_rgb = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)
        st.image(
            rendered_rgb,
            caption="Active polygon boundary rendered on sample scene",
            use_container_width=True,
        )
        st.info(
            "Normalized coordinates (0.0 to 1.0) automatically adapt to any uploaded video resolution."
        )
