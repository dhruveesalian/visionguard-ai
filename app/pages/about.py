"""About Project page detailing architecture, methodology, ethics, and future roadmap."""

from __future__ import annotations

import streamlit as st

from app.api_client import ApiError, VisionGuardApiClient
from app.components import render_page_header


def render_about_page(client: VisionGuardApiClient) -> None:
    render_page_header(
        title="About VISIONGUARD AI",
        subtitle="See. Understand. Detect. Respond. — Intelligent Video Analytics & Incident Detection Platform",
        badge_text="Architecture & Ethics",
        badge_kind="violet",
    )

    c1, c2 = st.columns([1.3, 1.0])
    with c1:
        st.markdown(
            """
            #### Platform Overview
            **VISIONGUARD AI** automates post-recording and batch video monitoring by turning raw video streams
            into structured bounding-box detections, persistent ByteTrack trajectories, restricted-zone breach events,
            crowd-count timelines, and verifiable JPEG/CSV evidence logs.

            #### Core Pipeline Architecture
            1. **Video Input & Preprocessing (`OpenCV`)**: Validates file integrity, resolution, FPS, and streams frames lazily without loading entire videos into memory.
            2. **Deep Learning Detection (`PyTorch + Ultralytics YOLOv8`)**: Identifies configured classes (`person`, bags, vehicles, electronics) with configurable confidence & IoU thresholds.
            3. **Multi-Object Tracking (`ByteTrack`)**: Assigns persistent tracking IDs across frames, handles brief occlusions, and computes trajectories without double-counting frames.
            4. **Rule-Based Incident Intelligence Engine**:
               - *Restricted-Zone Entry*: Polygon point-in-contour evaluation on ground-plane foot anchors with exit re-entry cooldown.
               - *Crowd Threshold Exceeded*: Frame-level people count against configurable capacity thresholds.
               - *Unusual Movement Pattern*: Pixel-space speed (`px/s`) and dwell duration rules.
               - *Manual Incidents*: Operator-logged annotations with automatic frame snapshot extraction.
            5. **Persistence & REST API (`FastAPI + SQLAlchemy + SQLite`)**: Non-blocking background execution, relational storage upgradeable to PostgreSQL, and CSV/JSON audit exports.
            """
        )

    with c2:
        st.markdown(
            """
            #### Responsible AI & Scientific Integrity
            - **Decision-Support Only**: VISIONGUARD AI surfaces spatial/temporal cues for human review and never claims to infer criminal intent.
            - **No Facial Recognition**: The system never performs biometric identification or personal identity tracking.
            - **Honest Metric Boundaries**:
              - Rule-based alerts are explicitly logged as deterministic rule triggers—never disguised as deep-learning predictions or assigned fabricated confidence scores.
              - Without homography camera calibration, crowd metrics reflect frame/region people counts rather than physical people per square metre.
              - Speed metrics reflect 2D image-plane pixels per second (`px/s`).

            #### Roadmap (Future Work)
            - **Live Analytics (RTSP / Webcam)**: Real-time camera stream ingestion via WebRTC/RTSP workers.
            - **Camera Calibration**: Homography transformation for metric ground-plane speed (`m/s`) and area density (`people/m²`).
            - **PostgreSQL + Docker Compose**: Multi-camera horizontal worker scaling.
            """
        )

        try:
            health = client.health()
            st.success(
                f"Active Runtime: Device=`{health.get('device', 'cpu').upper()}` | "
                f"Model Ready=`{health.get('model_exists')}` | DB Online=`{health.get('database_ok')}`"
            )
        except ApiError:
            st.warning("API backend currently offline.")
