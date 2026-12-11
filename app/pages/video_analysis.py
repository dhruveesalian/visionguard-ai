"""Video upload, sample video loading, pipeline execution, and dual preview page."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from app.api_client import ApiError, VisionGuardApiClient
from app.components import (
    render_empty_state,
    render_kpi_card,
    render_page_header,
    status_badge_html,
)
from src.config import SAMPLE_VIDEOS_DIR, UI_COLORS


def _render_video_player(file_path: Optional[str], label: str) -> None:
    st.markdown(f"**{label}**")
    if not file_path:
        st.info(f"{label} not generated yet.")
        return
    p = Path(file_path)
    if not p.exists():
        st.warning(f"Video file missing on disk: {p.name}")
        return
    ext = p.suffix.lower()
    if ext in {".mp4", ".webm", ".ogg"}:
        st.video(str(p))
    else:
        st.info(
            f"Source file `{p.name}` uses `{ext}` container. "
            "Browser preview uses the transcoded WebM proxy when available."
        )


def render_video_analysis_page(client: VisionGuardApiClient) -> None:
    render_page_header(
        title="Video Analysis Workbench",
        subtitle="Upload footage or launch sample pedestrian footage through YOLO + ByteTrack + Rule Engine",
        badge_text="Frame-by-Frame AI",
        badge_kind="info",
    )

    col_up, col_sample = st.columns([1.4, 1.0])

    with col_up:
        st.markdown("##### Upload Video Footage")
        uploaded = st.file_uploader(
            "Select MP4, AVI, or MOV file",
            type=["mp4", "avi", "mov"],
            accept_multiple_files=False,
        )
        if uploaded is not None:
            if st.button("Upload & Validate Video", type="primary", use_container_width=True):
                with st.spinner("Streaming upload and validating video metadata..."):
                    try:
                        session = client.upload_video(uploaded.name, uploaded.getvalue())
                        st.session_state["active_video_id"] = session["id"]
                        st.success(
                            f"Uploaded `{session['filename']}` as Session #{session['id']} "
                            f"({session['width']}x{session['height']} @ {session['fps']:.1f} FPS)."
                        )
                    except ApiError as exc:
                        st.error(str(exc))

    with col_sample:
        st.markdown("##### Quick Sample Testing")
        sample_files = sorted(
            [
                f.name
                for f in SAMPLE_VIDEOS_DIR.iterdir()
                if f.is_file() and f.suffix.lower() in {".mp4", ".avi", ".mov"}
            ]
        )
        if sample_files:
            selected_sample = st.selectbox("Available Sample Dataset", sample_files)
            st.caption("Public Apache-2.0 OpenCV pedestrian test footage for reproducible validation.")
            if st.button("Load Sample Video", use_container_width=True):
                try:
                    session = client.register_sample_video(selected_sample)
                    st.session_state["active_video_id"] = session["id"]
                    st.success(f"Sample loaded as Session #{session['id']}.")
                except ApiError as exc:
                    st.error(str(exc))
        else:
            st.info("No sample videos found in `assets/sample_videos/`.")

    st.divider()

    try:
        videos = client.list_videos(limit=50)
    except ApiError as exc:
        st.error(str(exc))
        return

    if not videos:
        render_empty_state(
            "No Video Sessions Registered",
            "Upload a video or click 'Load Sample Video' above to begin.",
        )
        return

    options = {f"#{v['id']} — {v['filename']} [{v['status']}]": v["id"] for v in videos}
    labels = list(options.keys())
    default_idx = 0
    active_id = st.session_state.get("active_video_id")
    if active_id is not None:
        for idx, lbl in enumerate(labels):
            if options[lbl] == active_id:
                default_idx = idx
                break

    selected_label = st.selectbox("Select Video Session", labels, index=default_idx)
    video_id = options[selected_label]
    st.session_state["active_video_id"] = video_id

    try:
        session = client.get_video(video_id)
    except ApiError as exc:
        st.error(str(exc))
        return

    # Metadata & Control Bar
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        render_kpi_card("Session ID", f"#{session['id']}", session["filename"])
    with m2:
        render_kpi_card("Resolution", f"{session['width']}x{session['height']}", f"{session['fps']:.1f} FPS")
    with m3:
        render_kpi_card("Duration", f"{session['duration']:.1f}s", "Source length")
    with m4:
        st.markdown(
            f"""
            <div class="vg-kpi-card">
                <div class="vg-kpi-label">Pipeline Status</div>
                <div style="margin-top:0.55rem;">{status_badge_html(session['status'])}</div>
                <div class="vg-kpi-sub">Progress: {session.get('progress', 0.0):.0f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m5:
        proc_t = session.get("processing_time")
        render_kpi_card(
            "Processing Time",
            f"{proc_t:.2f}s" if proc_t is not None else "—",
            "Wall-clock latency",
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    c_scope, c_btn = st.columns([1.4, 1.0])
    with c_scope:
        scope = st.radio(
            "Processing Scope",
            ["Full Video", "Quick Evaluation (First 120 frames)"],
            horizontal=True,
            help="Use Quick Evaluation on CPU for fast interactive feedback, or Full Video for complete footage.",
        )
        max_frames = 120 if "Quick" in scope else None
    with c_btn:
        st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
        run_disabled = session["status"] in {"queued", "processing"}
        if st.button(
            "Start AI Analysis",
            type="primary",
            disabled=run_disabled,
            use_container_width=True,
        ):
            try:
                client.analyze_video(video_id=video_id, run_async=True, max_frames=max_frames)
                st.rerun()
            except ApiError as exc:
                st.error(str(exc))

    # Live progress polling if job is active
    if session["status"] in {"queued", "processing"}:
        progress_bar = st.progress(min(1.0, float(session.get("progress", 0.0)) / 100.0))
        status_placeholder = st.empty()
        status_placeholder.info(
            f"Processing Session #{video_id} frame-by-frame ({session.get('progress', 0.0):.1f}%)..."
        )
        time.sleep(1.0)
        st.rerun()

    if session["status"] == "failed":
        st.error(f"Analysis failed: {session.get('error_message') or 'Unknown error'}")

    # Original vs Processed Previews
    st.markdown("#### Visual Verification — Original vs AI-Annotated Output")
    p_left, p_right = st.columns(2)
    with p_left:
        preview_src = session.get("preview_video_path") or session.get("file_path")
        _render_video_player(preview_src, "Original Video Preview")
    with p_right:
        _render_video_player(session.get("processed_video_path"), "Processed AI Video (Detections + ByteTrack + Zones)")

    if session["status"] == "completed":
        try:
            ana = client.get_session_analytics(video_id)
            events = client.list_events(video_id=video_id, limit=200)
        except ApiError as exc:
            st.warning(f"Could not load summary details: {exc}")
            return

        st.markdown("#### Session Results Summary")
        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("Processed Frames", ana["processed_frames"])
        r2.metric("Unique Tracked IDs", ana["unique_tracks"])
        r3.metric("Peak People Count", ana["max_people_count"])
        r4.metric("Incidents Triggered", ana["total_events"])
        r5.metric("Processing FPS", f"{ana['average_processing_fps']:.2f}")

        if events:
            st.markdown("##### Detected Incidents in Session")
            df_ev = pd.DataFrame(
                [
                    {
                        "Timestamp (s)": round(ev["timestamp"], 2),
                        "Category": ev["event_type"],
                        "Severity": ev["severity"].upper(),
                        "Tracking ID": ev.get("tracking_id"),
                        "Description": ev["description"],
                    }
                    for ev in events
                ]
            )
            st.dataframe(df_ev, use_container_width=True, hide_index=True)

        with st.expander("Log Manual Incident on This Video"):
            with st.form(f"manual_incident_form_{video_id}"):
                m_ts = st.number_input(
                    "Timestamp (seconds)",
                    min_value=0.0,
                    max_value=max(0.1, float(session["duration"])),
                    value=0.0,
                    step=0.5,
                )
                m_sev = st.selectbox("Severity", ["low", "medium", "high", "critical"], index=1)
                m_tid = st.number_input("Tracking ID (optional, 0 = none)", min_value=0, value=0, step=1)
                m_desc = st.text_input("Operator Observation", placeholder="Describe observed safety concern...")
                if st.form_submit_button("Record Manual Incident"):
                    if len(m_desc.strip()) < 3:
                        st.warning("Please enter a short description (at least 3 characters).")
                    else:
                        try:
                            client.create_manual_event(
                                video_session_id=video_id,
                                timestamp=float(m_ts),
                                severity=m_sev,
                                description=m_desc.strip(),
                                tracking_id=int(m_tid) if m_tid > 0 else None,
                            )
                            st.success("Manual incident persisted to database with frame snapshot.")
                            st.rerun()
                        except ApiError as exc:
                            st.error(str(exc))
