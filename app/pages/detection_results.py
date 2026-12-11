"""Detection Results page exploring per-frame bounding boxes and ByteTrack tracking IDs."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app.api_client import ApiError, VisionGuardApiClient
from app.components import (
    apply_plotly_theme,
    render_empty_state,
    render_kpi_card,
    render_page_header,
)
from src.config import SUPPORTED_TARGET_CLASSES, UI_COLORS


def render_detection_results_page(client: VisionGuardApiClient) -> None:
    render_page_header(
        title="Detection & Tracking Results",
        subtitle="Inspect per-frame YOLO bounding boxes, confidence scores, and ByteTrack ID assignments",
        badge_text="YOLO + ByteTrack",
        badge_kind="info",
    )

    try:
        videos = client.list_videos(status="completed", limit=100)
    except ApiError as exc:
        st.error(str(exc))
        return

    if not videos:
        render_empty_state(
            "No Analyzed Sessions Available",
            "Complete a video analysis session to inspect stored frame-by-frame detections.",
        )
        return

    options = {f"#{v['id']} — {v['filename']}": v["id"] for v in videos}
    selected_lbl = st.selectbox("Select Session", list(options.keys()))
    video_id = options[selected_lbl]

    f1, f2, f3 = st.columns([1.2, 1.0, 1.0])
    with f1:
        class_filter = st.selectbox("Filter Object Class", ["All", *SUPPORTED_TARGET_CLASSES])
    with f2:
        use_frame = st.checkbox("Filter by Specific Frame", value=False)
        frame_num = st.number_input("Frame Number", min_value=0, value=0, step=1, disabled=not use_frame)
    with f3:
        track_filter = st.number_input(
            "Filter Tracking ID (0 = all)", min_value=0, value=0, step=1
        )

    try:
        payload = client.get_detections(
            video_id=video_id,
            frame_number=int(frame_num) if use_frame else None,
            class_name=class_filter,
            limit=2000,
        )
    except ApiError as exc:
        st.error(str(exc))
        return

    rows = payload.get("detections", [])
    if track_filter > 0:
        rows = [r for r in rows if r.get("tracking_id") == int(track_filter)]

    if not rows:
        render_empty_state(
            "No Detections Match Current Filters",
            "Try clearing the frame/track filter or lowering detection confidence in Settings.",
        )
        return

    df = pd.DataFrame(rows)
    unique_tracks = df["tracking_id"].dropna().nunique()
    avg_conf = float(df["confidence"].mean()) if len(df) > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Stored (Session)", payload.get("total_count", len(rows)), "DB detection rows")
    with k2:
        render_kpi_card("Displayed Rows", len(df), "Matching active filters")
    with k3:
        render_kpi_card("Unique Track IDs", int(unique_tracks), "In displayed slice")
    with k4:
        render_kpi_card("Mean Confidence", f"{avg_conf:.3f}", "YOLO inference score", UI_COLORS["accent_primary"])

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    c_table, c_chart = st.columns([1.5, 1.0])
    with c_table:
        display_cols = [
            "frame_number",
            "timestamp",
            "tracking_id",
            "class_name",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
        ]
        st.dataframe(df[display_cols], use_container_width=True, hide_index=True, height=400)

    with c_chart:
        cls_summary = df.groupby("class_name")["confidence"].agg(["count", "mean"]).reset_index()
        cls_summary.columns = ["Class", "Count", "Mean Confidence"]
        fig = px.bar(
            cls_summary,
            x="Class",
            y="Count",
            text="Count",
            color="Mean Confidence",
            color_continuous_scale="Blues",
        )
        st.plotly_chart(apply_plotly_theme(fig, "Filtered Detections by Class", height=400), use_container_width=True)
