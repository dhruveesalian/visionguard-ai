"""Navigation router and shared layout shell for the VISIONGUARD AI dashboard."""

from __future__ import annotations

import streamlit as st

from app.api_client import ApiError, VisionGuardApiClient
from app.components import inject_custom_css
from app.pages.about import render_about_page
from app.pages.analytics_page import render_analytics_page
from app.pages.detection_results import render_detection_results_page
from app.pages.event_monitoring import render_event_monitoring_page
from app.pages.overview import render_overview_page
from app.pages.reports import render_reports_page
from app.pages.settings import render_settings_page
from app.pages.video_analysis import render_video_analysis_page
from src.config import UI_COLORS, app_settings

PAGES = {
    "Overview": render_overview_page,
    "Video Analysis": render_video_analysis_page,
    "Event Monitoring": render_event_monitoring_page,
    "Analytics": render_analytics_page,
    "Detection Results": render_detection_results_page,
    "Reports": render_reports_page,
    "Settings": render_settings_page,
    "About Project": render_about_page,
}


def run_dashboard() -> None:
    """Configure Streamlit page, render sidebar navigation, and dispatch active view."""
    st.set_page_config(
        page_title=f"{app_settings.app_name} — Video Analytics",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    client = VisionGuardApiClient()

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 0.4rem 0 1rem 0; border-bottom: 1px solid rgba(148,163,184,0.16); margin-bottom: 1rem;">
                <div style="font-size:1.25rem;font-weight:800;letter-spacing:0.04em;color:{UI_COLORS['text_primary']};">
                    VISION<span style="color:{UI_COLORS['accent_primary']};">GUARD</span> AI
                </div>
                <div style="font-size:0.78rem;color:{UI_COLORS['text_secondary']};margin-top:0.2rem;">
                    {app_settings.app_tagline}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            options=list(PAGES.keys()),
            label_visibility="collapsed",
        )

        st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)
        st.markdown("##### System Connection")
        try:
            h = client.health()
            st.markdown(
                f"""
                <div class="vg-card" style="padding:0.75rem 0.9rem;font-size:0.8rem;">
                    <div><span class="vg-badge vg-badge-ok">API Online</span></div>
                    <div style="margin-top:0.5rem;color:{UI_COLORS['text_secondary']};">
                        Device: <b style="color:{UI_COLORS['text_primary']};">{h.get('device','cpu').upper()}</b><br/>
                        Active Jobs: <b style="color:{UI_COLORS['text_primary']};">{h.get('active_jobs', 0)}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        except ApiError:
            st.markdown(
                f"""
                <div class="vg-card" style="padding:0.75rem 0.9rem;font-size:0.8rem;">
                    <div><span class="vg-badge vg-badge-crit">API Offline</span></div>
                    <div style="margin-top:0.5rem;color:{UI_COLORS['text_secondary']};">
                        Start backend via <code>python run.py</code>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    PAGES[selected_page](client)
