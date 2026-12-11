"""Interactive Plotly analytics page displaying crowd, event, object, and FPS telemetry."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.api_client import ApiError, VisionGuardApiClient
from app.components import (
    apply_plotly_theme,
    render_empty_state,
    render_kpi_card,
    render_page_header,
)
from src.config import UI_COLORS


def render_analytics_page(client: VisionGuardApiClient) -> None:
    render_page_header(
        title="Video Intelligence Analytics",
        subtitle="Session-level crowd density curves, incident frequency, class distribution, and inference performance",
        badge_text="Plotly Interactive",
        badge_kind="violet",
    )

    try:
        videos = client.list_videos(status="completed", limit=100)
    except ApiError as exc:
        st.error(str(exc))
        return

    if not videos:
        render_empty_state(
            "No Completed Sessions for Analytics",
            "Run an analysis on the Video Analysis page first to inspect charts and telemetry.",
        )
        return

    options = {f"#{v['id']} — {v['filename']} ({v['duration']:.1f}s)": v["id"] for v in videos}
    selected_lbl = st.selectbox("Select Completed Session", list(options.keys()))
    video_id = options[selected_lbl]

    try:
        ana = client.get_session_analytics(video_id)
    except ApiError as exc:
        st.error(str(exc))
        return

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Peak People Count", ana["max_people_count"], f"Avg: {ana['average_people_count']:.2f} / frame")
    with k2:
        render_kpi_card("Unique Tracked IDs", ana["unique_tracks"], f"{ana['total_people_detections']} person detections")
    with k3:
        render_kpi_card("Total Incidents", ana["total_events"], f"{ana['processed_frames']} frames processed")
    with k4:
        render_kpi_card(
            "Processing Speed",
            f"{ana['average_processing_fps']:.2f} FPS",
            f"Source {ana['fps']:.1f} FPS | {ana['processing_duration_sec']:.2f}s total",
            UI_COLORS["accent_primary"],
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Row 1: Crowd-count timeline + Event frequency
    c1, c2 = st.columns(2)
    with c1:
        timeline = ana.get("people_timeline", [])
        if timeline:
            df_tl = pd.DataFrame(timeline)
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=df_tl["timestamp"],
                    y=df_tl["people_count"],
                    mode="lines+markers",
                    marker=dict(size=4, color=UI_COLORS["accent_primary"]),
                    line=dict(color=UI_COLORS["accent_primary"], width=2),
                    name="People Count",
                )
            )
            if "threshold" in df_tl.columns:
                th = int(df_tl["threshold"].iloc[0])
                fig.add_hline(
                    y=th,
                    line_dash="dash",
                    line_color=UI_COLORS["critical"],
                    annotation_text=f"Threshold ({th})",
                )
            fig.update_xaxes(title_text="Timestamp (s)")
            fig.update_yaxes(title_text="People Count")
            st.plotly_chart(apply_plotly_theme(fig, "Crowd-Count Timeline"), use_container_width=True)
        else:
            render_empty_state("No Crowd Timeline", "No frames recorded in timeline.")

    with c2:
        freq = ana.get("event_frequency", [])
        if freq:
            df_freq = pd.DataFrame(freq)
            fig_freq = px.bar(
                df_freq,
                x="window",
                y="count",
                color_discrete_sequence=[UI_COLORS["warning"]],
            )
            fig_freq.update_xaxes(title_text="Time Window")
            fig_freq.update_yaxes(title_text="Events Triggered")
            st.plotly_chart(apply_plotly_theme(fig_freq, "Event Frequency (5s Windows)"), use_container_width=True)
        else:
            render_empty_state("Zero Events in Session", "No rule triggers occurred during this session.")

    # Row 2: Event Category Distribution + Object Class Analytics
    c3, c4 = st.columns(2)
    with c3:
        cats = ana.get("events_by_category", {})
        if cats:
            df_c = pd.DataFrame({"Category": list(cats.keys()), "Count": list(cats.values())})
            fig_pie = px.pie(
                df_c,
                names="Category",
                values="Count",
                hole=0.45,
                color_discrete_sequence=[
                    UI_COLORS["critical"],
                    UI_COLORS["warning"],
                    UI_COLORS["accent_primary"],
                    UI_COLORS["accent_secondary"],
                    UI_COLORS["success"],
                ],
            )
            st.plotly_chart(apply_plotly_theme(fig_pie, "Event Category Distribution"), use_container_width=True)
        else:
            render_empty_state("No Event Categories", "No incidents triggered in this session.")

    with c4:
        cls_counts = ana.get("detections_by_class", {})
        if cls_counts:
            df_cls = pd.DataFrame({"Class": list(cls_counts.keys()), "Detections": list(cls_counts.values())})
            fig_cls = px.bar(
                df_cls,
                x="Class",
                y="Detections",
                color="Class",
                color_discrete_sequence=[
                    UI_COLORS["accent_primary"],
                    UI_COLORS["accent_secondary"],
                    UI_COLORS["success"],
                    UI_COLORS["warning"],
                ],
            )
            fig_cls.update_layout(showlegend=False)
            st.plotly_chart(apply_plotly_theme(fig_cls, "Object-Count Analytics by Class"), use_container_width=True)
        else:
            render_empty_state("No Detections Stored", "No objects met the configured confidence threshold.")

    # Movement & Performance Telemetry
    st.markdown("#### Processing Performance & Movement Analytics")
    p1, p2, p3, p4 = st.columns(4)
    mv = ana.get("movement_summary", {})
    p1.metric("Tracks Analyzed", mv.get("tracked_objects_analyzed", 0))
    p2.metric("Mean Speed (px/s)", f"{mv.get('average_speed_px_per_sec', 0.0):.1f}")
    p3.metric("Peak Speed (px/s)", f"{mv.get('max_speed_px_per_sec', 0.0):.1f}")
    p4.metric("Mean Track Duration", f"{mv.get('average_track_duration_sec', 0.0):.2f}s")
