"""Event monitoring page with category/severity filters and evidence previews."""

from __future__ import annotations

import html
import json
from pathlib import Path

import streamlit as st

from app.api_client import ApiError, VisionGuardApiClient
from app.components import (
    render_empty_state,
    render_page_header,
    severity_badge_html,
)
from src.event_engine import SUPPORTED_EVENT_CATEGORIES


def render_event_monitoring_page(client: VisionGuardApiClient) -> None:
    render_page_header(
        title="Incident & Event Monitoring",
        subtitle="Audit rule-based alerts, review extracted evidence frames, and filter safety events",
        badge_text="Rule Engine Audit",
        badge_kind="warn",
    )

    try:
        videos = client.list_videos(limit=100)
    except ApiError as exc:
        st.error(str(exc))
        return

    video_map = {v["id"]: v["filename"] for v in videos}
    session_options = {"All Sessions": None}
    for v in videos:
        session_options[f"#{v['id']} — {v['filename']}"] = v["id"]

    f1, f2, f3, f4 = st.columns([1.3, 1.1, 0.9, 1.3])
    with f1:
        selected_sess_lbl = st.selectbox("Video Session", list(session_options.keys()))
        video_id = session_options[selected_sess_lbl]
    with f2:
        selected_cat = st.selectbox("Event Category", ["All", *SUPPORTED_EVENT_CATEGORIES])
    with f3:
        selected_sev = st.selectbox("Severity", ["All", "critical", "high", "medium", "low"])
    with f4:
        search_query = st.text_input("Search Description", placeholder="e.g. Track #3, zone...")

    try:
        events = client.list_events(
            video_id=video_id,
            event_type=selected_cat,
            severity=selected_sev,
            search=search_query.strip() or None,
            limit=300,
        )
    except ApiError as exc:
        st.error(str(exc))
        return

    st.caption(f"Showing {len(events)} matching incident record(s).")

    if not events:
        render_empty_state(
            "No Matching Incident Events",
            "Adjust your filters above or analyze video footage to generate incident evidence.",
        )
        return

    for ev in events:
        vid_id = ev["video_session_id"]
        vid_name = video_map.get(vid_id, f"Session #{vid_id}")
        track_lbl = f"Track #{ev['tracking_id']}" if ev.get("tracking_id") is not None else "Scene-level"

        with st.container():
            left, right = st.columns([1.8, 1.0])
            with left:
                st.markdown(
                    f"""
                    <div class="vg-card">
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;">
                            <span style="font-weight:700;font-size:1.0rem;color:#F8FAFC;">
                                {html.escape(str(ev['event_type']))}
                            </span>
                            {severity_badge_html(ev['severity'])}
                        </div>
                        <div style="font-size:0.84rem;color:#94A3B8;margin-top:0.35rem;">
                            Video: <b>{html.escape(str(vid_name))}</b> (#{int(vid_id)}) &nbsp;|&nbsp;
                            Timestamp: <b>{float(ev['timestamp']):.2f}s</b> &nbsp;|&nbsp;
                            Subject: <b>{html.escape(track_lbl)}</b>
                        </div>
                        <div style="margin-top:0.6rem;color:#F8FAFC;font-size:0.93rem;">
                            {html.escape(str(ev['description']))}
                        </div>
                        <div style="margin-top:0.55rem;font-size:0.78rem;color:#94A3B8;">
                            Event ID: <code>{html.escape(str(ev['id']))}</code>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.expander("Rule Measurements & Metadata"):
                    st.code(json.dumps(ev.get("supporting_metadata") or {}, indent=2), language="json")

            with right:
                ev_path = ev.get("evidence_path")
                if ev_path and Path(ev_path).exists():
                    st.image(ev_path, caption=f"Evidence @ {ev['timestamp']:.2f}s", use_container_width=True)
                else:
                    try:
                        img_bytes = client.get_event_evidence_bytes(ev["id"])
                        st.image(img_bytes, caption=f"Evidence @ {ev['timestamp']:.2f}s", use_container_width=True)
                    except ApiError:
                        st.info("No evidence thumbnail stored for this event.")
