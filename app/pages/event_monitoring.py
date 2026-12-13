
"""Incident monitoring page with events, correlation, and risk assessments."""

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


def _render_events_tab(
    client: VisionGuardApiClient,
    videos: list[dict],
    video_map: dict,
    video_id: int | None,
) -> None:
    f1, f2, f3 = st.columns([1.3, 0.9, 1.3])

    with f1:
        selected_cat = st.selectbox(
            "Event Category",
            ["All", *SUPPORTED_EVENT_CATEGORIES],
            key="event_category_filter",
        )

    with f2:
        selected_sev = st.selectbox(
            "Severity",
            ["All", "critical", "high", "medium", "low"],
            key="event_severity_filter",
        )

    with f3:
        search_query = st.text_input(
            "Search Description",
            placeholder="e.g. Track #3, zone...",
            key="event_search_filter",
        )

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
            "Adjust your filters or analyze video footage to generate incident evidence.",
        )
        return

    for ev in events:
        vid_id = ev["video_session_id"]
        vid_name = video_map.get(vid_id, f"Session #{vid_id}")
        track_lbl = (
            f"Track #{ev['tracking_id']}"
            if ev.get("tracking_id") is not None
            else "Scene-level"
        )

        with st.container():
            left, right = st.columns([1.8, 1.0])

            with left:
                st.markdown(
                    f"""
                    <div class="vg-card">
                        <div style="display:flex;justify-content:space-between;
                        align-items:center;gap:0.5rem;flex-wrap:wrap;">
                            <span style="font-weight:700;font-size:1rem;
                            color:#F8FAFC;">
                                {html.escape(str(ev['event_type']))}
                            </span>
                            {severity_badge_html(ev['severity'])}
                        </div>
                        <div style="font-size:0.84rem;color:#94A3B8;
                        margin-top:0.35rem;">
                            Video: <b>{html.escape(str(vid_name))}</b>
                            (#{int(vid_id)}) &nbsp;|&nbsp;
                            Timestamp: <b>{float(ev['timestamp']):.2f}s</b>
                            &nbsp;|&nbsp;
                            Subject: <b>{html.escape(track_lbl)}</b>
                        </div>
                        <div style="margin-top:0.6rem;color:#F8FAFC;
                        font-size:0.93rem;">
                            {html.escape(str(ev['description']))}
                        </div>
                        <div style="margin-top:0.55rem;font-size:0.78rem;
                        color:#94A3B8;">
                            Event ID: <code>{html.escape(str(ev['id']))}</code>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                with st.expander("Rule Measurements & Metadata"):
                    st.code(
                        json.dumps(
                            ev.get("supporting_metadata") or {},
                            indent=2,
                        ),
                        language="json",
                    )

            with right:
                ev_path = ev.get("evidence_path")

                if ev_path and Path(ev_path).exists():
                    st.image(
                        ev_path,
                        caption=f"Evidence @ {ev['timestamp']:.2f}s",
                        use_container_width=True,
                    )
                else:
                    try:
                        img_bytes = client.get_event_evidence_bytes(ev["id"])
                        st.image(
                            img_bytes,
                            caption=f"Evidence @ {ev['timestamp']:.2f}s",
                            use_container_width=True,
                        )
                    except ApiError:
                        st.info("No evidence thumbnail stored for this event.")


def _render_correlated_tab(
    client: VisionGuardApiClient,
    video_id: int | None,
    video_map: dict,
) -> None:
    if video_id is None:
        st.info("Select a specific video session to view correlated incidents.")
        return

    try:
        incidents = client.get_correlated_incidents(video_id, limit=500)
    except ApiError as exc:
        st.error(str(exc))
        return

    st.caption(f"{len(incidents)} correlated incident group(s) found.")

    if not incidents:
        render_empty_state(
            "No Correlated Incidents",
            "Correlation requires multiple event types associated with the same tracked subject within the configured time window.",
        )
        return

    for incident in incidents:
        start = float(incident["start_timestamp"])
        end = float(incident["end_timestamp"])
        duration = max(0.0, end - start)
        event_types = incident.get("event_types") or []
        event_ids = incident.get("event_ids") or []
        vid_name = video_map.get(video_id, f"Session #{video_id}")

        with st.container(border=True):
            st.markdown(
                f"**Correlated Incident — Track #{incident['tracking_id']}**"
            )
            st.caption(
                f"{vid_name} · {start:.2f}s–{end:.2f}s · "
                f"{duration:.2f}s duration"
            )

            c1, c2, c3 = st.columns(3)
            c1.metric("Events", len(event_ids))
            c2.metric("Event Types", len(event_types))
            c3.metric("Duration", f"{duration:.2f}s")

            st.markdown("**Related event types**")
            st.write(", ".join(map(str, event_types)) or "Not available")

            with st.expander("Underlying Event IDs"):
                for event_id in event_ids:
                    st.code(str(event_id))

            st.caption(f"Correlation ID: {incident['id']}")


def _render_risk_tab(
    client: VisionGuardApiClient,
    video_id: int | None,
) -> None:
    if video_id is None:
        st.info("Select a specific video session to view risk assessments.")
        return

    f1, f2 = st.columns(2)

    with f1:
        source_type = st.selectbox(
            "Assessment Source",
            ["All", "event", "correlated_incident"],
            key="risk_source_filter",
        )

    with f2:
        risk_level = st.selectbox(
            "Risk Level",
            ["All", "LOW", "MODERATE", "HIGH", "CRITICAL"],
            key="risk_level_filter",
        )

    try:
        assessments = client.get_risk_assessments(
            video_id=video_id,
            source_type=source_type,
            risk_level=risk_level,
            limit=500,
        )
    except ApiError as exc:
        st.error(str(exc))
        return

    st.caption(f"{len(assessments)} risk assessment(s) found.")

    if not assessments:
        render_empty_state(
            "No Risk Assessments",
            "Risk assessments will appear after a video has been analyzed.",
        )
        return

    for assessment in assessments:
        score = int(assessment["risk_score"])
        level = str(assessment["risk_level"]).upper()
        factors = assessment.get("contributing_factors") or []
        event_types = assessment.get("event_types") or []
        source = str(assessment["source_type"]).replace("_", " ").title()

        with st.container(border=True):
            st.markdown(
                f"**{source} Risk Assessment**"
                f" · {level}"
            )

            c1, c2, c3 = st.columns(3)
            c1.metric("Risk Score", f"{score}/100")
            c2.metric("Risk Level", level)
            c3.metric("Event Count", int(assessment["event_count"]))

            st.progress(max(0, min(score, 100)) / 100)

            st.markdown("**Contributing Factors**")
            if factors:
                for factor in factors:
                    st.markdown(f"- {html.escape(str(factor))}")
            else:
                st.caption("No contributing factors recorded.")

            st.markdown("**Event Types**")
            st.write(", ".join(map(str, event_types)) or "Not available")

            if assessment.get("tracking_id") is not None:
                st.caption(f"Tracking ID: #{assessment['tracking_id']}")

            st.caption(
                f"Reference timestamp: "
                f"{float(assessment['reference_timestamp']):.2f}s"
            )

            st.caption(f"Source ID: {assessment['source_id']}")

    st.info(
        "Risk scores are rule-based operational prioritization indicators. "
        "They are not validated predictions of danger or human intent."
    )


def render_event_monitoring_page(client: VisionGuardApiClient) -> None:
    render_page_header(
        title="Incident & Event Monitoring",
        subtitle=(
            "Review detected events, correlated incidents, and "
            "explainable risk assessments."
        ),
        badge_text="Incident Intelligence",
        badge_kind="warn",
    )

    try:
        videos = client.list_videos(limit=100)
    except ApiError as exc:
        st.error(str(exc))
        return

    video_map = {v["id"]: v["filename"] for v in videos}

    session_options = {"All Sessions": None}
    for video in videos:
        session_options[
            f"#{video['id']} — {video['filename']}"
        ] = video["id"]

    selected_session = st.selectbox(
        "Video Session",
        list(session_options.keys()),
        key="incident_video_session",
    )
    video_id = session_options[selected_session]

    events_tab, correlated_tab, risk_tab = st.tabs(
        ["Events", "Correlated Incidents", "Risk Assessments"]
    )

    with events_tab:
        _render_events_tab(client, videos, video_map, video_id)

    with correlated_tab:
        _render_correlated_tab(client, video_id, video_map)

    with risk_tab:
        _render_risk_tab(client, video_id)
