"""Downloadable CSV and JSON incident reports page."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from app.api_client import ApiError, VisionGuardApiClient
from app.components import render_empty_state, render_kpi_card, render_page_header


def render_reports_page(client: VisionGuardApiClient) -> None:
    render_page_header(
        title="Incident & Audit Reports",
        subtitle="Generate structured session summaries and export incident evidence logs in CSV or JSON",
        badge_text="Export Ready",
        badge_kind="ok",
    )

    try:
        videos = client.list_videos(status="completed", limit=100)
    except ApiError as exc:
        st.error(str(exc))
        return

    if not videos:
        render_empty_state(
            "No Completed Sessions Ready for Export",
            "Analyze a video first so session metrics and incident records can be compiled.",
        )
        return

    options = {f"#{v['id']} — {v['filename']} ({v['duration']:.1f}s)": v["id"] for v in videos}
    selected_lbl = st.selectbox("Select Session to Export", list(options.keys()))
    video_id = options[selected_lbl]

    try:
        report_json = client.download_report_json(video_id)
        csv_bytes = client.download_report_csv(video_id)
    except ApiError as exc:
        st.error(str(exc))
        return

    sess = report_json["session"]
    ana = report_json["analytics"]
    events = report_json["events"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Session", f"#{sess['id']}", sess["filename"])
    with k2:
        render_kpi_card("Resolution & FPS", sess["resolution"], f"Source {sess['fps']} FPS")
    with k3:
        render_kpi_card("Unique Tracks", ana["unique_tracks"], f"Peak people: {ana['max_people_count']}")
    with k4:
        render_kpi_card("Logged Incidents", len(events), f"Proc. {sess['processing_time_sec']}s")

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            label="Download CSV Incident Report",
            data=csv_bytes,
            file_name=f"visionguard_report_session_{video_id}.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            label="Download JSON Audit Bundle",
            data=json.dumps(report_json, indent=2).encode("utf-8"),
            file_name=f"visionguard_report_session_{video_id}.json",
            mime="application/json",
            use_container_width=True,
        )

    st.markdown("#### Report Preview — Recorded Incident Entries")
    if events:
        df_ev = pd.DataFrame(events)
        cols = ["event_id", "event_type", "severity", "timestamp", "tracking_id", "description"]
        st.dataframe(df_ev[cols], use_container_width=True, hide_index=True)
    else:
        render_empty_state(
            "Zero Incidents Recorded for This Session",
            "The exported CSV report still includes full session telemetry and verification metadata.",
        )
