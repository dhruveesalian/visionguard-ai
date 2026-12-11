"""Overview dashboard page backed by live database and API records."""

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


def render_overview_page(client: VisionGuardApiClient) -> None:
    render_page_header(
        title="Command Overview",
        subtitle="Real-time operational telemetry across analyzed video sessions and safety rules",
        badge_text="Live DB Telemetry",
        badge_kind="info",
    )

    try:
        health = client.health()
        overview = client.get_overview_analytics()
        videos = client.list_videos(limit=25)
    except ApiError as exc:
        st.error(str(exc))
        return

    # KPI Row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Videos Analysed",
            overview.get("completed_videos", 0),
            f"{overview.get('total_videos', 0)} total registered",
            UI_COLORS["accent_primary"],
        )
    with c2:
        render_kpi_card(
            "People Detections",
            overview.get("total_detected_people", 0),
            f"{overview.get('total_unique_tracked_objects', 0)} unique tracked objects",
            UI_COLORS["accent_secondary"],
        )
    with c3:
        render_kpi_card(
            "Total Incidents",
            overview.get("total_events", 0),
            f"Avg proc. speed: {overview.get('average_processing_fps', 0.0):.1f} FPS",
            UI_COLORS["warning"],
        )
    with c4:
        crit = overview.get("critical_events", 0)
        render_kpi_card(
            "Critical Alerts",
            crit,
            "Restricted-zone / high-crowd triggers",
            UI_COLORS["critical"] if crit > 0 else UI_COLORS["success"],
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # System Processing Status Bar
    st.markdown("#### System Processing Status")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("API & Database", "Online" if health.get("database_ok") else "Degraded")
    s2.metric("YOLO Model", "Loaded / Ready" if health.get("model_exists") else "Missing Weights")
    s3.metric("Inference Device", str(health.get("device", "cpu")).upper())
    s4.metric("Active Background Jobs", int(health.get("active_jobs", 0)))

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # Charts Row
    ch_left, ch_right = st.columns(2)

    with ch_left:
        cat_counts = overview.get("events_by_category", {})
        if cat_counts:
            df_cat = pd.DataFrame(
                {"Category": list(cat_counts.keys()), "Count": list(cat_counts.values())}
            )
            fig_cat = px.bar(
                df_cat,
                x="Category",
                y="Count",
                color="Category",
                color_discrete_sequence=[
                    UI_COLORS["critical"],
                    UI_COLORS["warning"],
                    UI_COLORS["accent_primary"],
                    UI_COLORS["accent_secondary"],
                    UI_COLORS["success"],
                ],
            )
            fig_cat.update_layout(showlegend=False)
            st.plotly_chart(
                apply_plotly_theme(fig_cat, "Event Distribution by Category", height=320),
                use_container_width=True,
            )
        else:
            render_empty_state(
                "No Incident Events Recorded Yet",
                "Analyze a video on the Video Analysis page to populate real event distributions.",
            )

    with ch_right:
        completed_sessions = [v for v in videos if v.get("status") == "completed"]
        if completed_sessions:
            latest = completed_sessions[0]
            try:
                ana = client.get_session_analytics(latest["id"])
                timeline = ana.get("people_timeline", [])
            except ApiError:
                timeline = []

            if timeline:
                df_tl = pd.DataFrame(timeline)
                fig_tl = go.Figure()
                fig_tl.add_trace(
                    go.Scatter(
                        x=df_tl["timestamp"],
                        y=df_tl["people_count"],
                        mode="lines",
                        name="People in Frame",
                        line=dict(color=UI_COLORS["accent_primary"], width=2.5),
                        fill="tozeroy",
                        fillcolor="rgba(56, 189, 248, 0.14)",
                    )
                )
                if "threshold" in df_tl.columns and len(df_tl) > 0:
                    thresh_val = int(df_tl["threshold"].iloc[0])
                    fig_tl.add_hline(
                        y=thresh_val,
                        line_dash="dash",
                        line_color=UI_COLORS["critical"],
                        annotation_text=f"Crowd Threshold ({thresh_val})",
                    )
                fig_tl.update_xaxes(title_text="Video Timestamp (s)")
                fig_tl.update_yaxes(title_text="People Count")
                st.plotly_chart(
                    apply_plotly_theme(
                        fig_tl,
                        f"People-Count Timeline — {latest['filename']} (#{latest['id']})",
                        height=320,
                    ),
                    use_container_width=True,
                )
            else:
                render_empty_state(
                    "No Timeline Data Available",
                    "The most recent completed session contains no tracked frames.",
                )
        else:
            render_empty_state(
                "No Completed Video Sessions Yet",
                "Run an analysis session to display the crowd-density timeline.",
            )

    # Recent Analysis Sessions Table
    st.markdown("#### Recent Analysis Sessions")
    if videos:
        df_videos = pd.DataFrame(
            [
                {
                    "Session ID": v["id"],
                    "Filename": v["filename"],
                    "Status": v["status"],
                    "Progress (%)": round(float(v.get("progress", 0.0)), 1),
                    "Resolution": f"{v['width']}x{v['height']}",
                    "FPS": round(float(v["fps"]), 1),
                    "Duration (s)": round(float(v["duration"]), 2),
                    "Proc. Time (s)": round(float(v["processing_time"]), 2)
                    if v.get("processing_time") is not None
                    else None,
                    "Created At": str(v["created_at"])[:19].replace("T", " "),
                }
                for v in videos
            ]
        )
        st.dataframe(df_videos, use_container_width=True, hide_index=True)
    else:
        render_empty_state(
            "No Video Sessions Found",
            "Navigate to Video Analysis to upload footage or run the included sample pedestrian video.",
        )
