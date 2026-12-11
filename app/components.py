"""Reusable Streamlit UI components, enterprise dark CSS theme, and Plotly helpers."""

from __future__ import annotations

import html
from typing import Any, Dict, Optional

import plotly.graph_objects as go
import streamlit as st

from src.config import UI_COLORS


def inject_custom_css() -> None:
    """Apply clean dark-navy enterprise styling aligned with the VISIONGUARD AI palette."""
    st.markdown(
        f"""
        <style>
            :root {{
                --vg-bg: {UI_COLORS["bg_primary"]};
                --vg-surface: {UI_COLORS["bg_secondary"]};
                --vg-card: {UI_COLORS["bg_card"]};
                --vg-accent: {UI_COLORS["accent_primary"]};
                --vg-violet: {UI_COLORS["accent_secondary"]};
                --vg-success: {UI_COLORS["success"]};
                --vg-warning: {UI_COLORS["warning"]};
                --vg-critical: {UI_COLORS["critical"]};
                --vg-text: {UI_COLORS["text_primary"]};
                --vg-muted: {UI_COLORS["text_secondary"]};
            }}

            .stApp {{
                background-color: var(--vg-bg);
                color: var(--vg-text);
            }}

            section[data-testid="stSidebar"] {{
                background-color: var(--vg-surface);
                border-right: 1px solid rgba(148, 163, 184, 0.14);
            }}

            .block-container {{
                padding-top: 1.5rem;
                padding-bottom: 2.5rem;
                max-width: 1380px;
            }}

            .vg-page-header {{
                background-color: var(--vg-surface);
                border: 1px solid rgba(148, 163, 184, 0.16);
                border-radius: 12px;
                padding: 1.1rem 1.4rem;
                margin-bottom: 1.25rem;
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 1rem;
                flex-wrap: wrap;
            }}

            .vg-page-title {{
                font-size: 1.45rem;
                font-weight: 700;
                letter-spacing: -0.01em;
                color: var(--vg-text);
                margin: 0;
            }}

            .vg-page-subtitle {{
                font-size: 0.9rem;
                color: var(--vg-muted);
                margin-top: 0.25rem;
            }}

            .vg-kpi-card {{
                background-color: var(--vg-card);
                border: 1px solid rgba(148, 163, 184, 0.15);
                border-radius: 12px;
                padding: 1rem 1.15rem;
                height: 100%;
            }}

            .vg-kpi-label {{
                font-size: 0.78rem;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: var(--vg-muted);
                font-weight: 600;
            }}

            .vg-kpi-value {{
                font-size: 1.75rem;
                font-weight: 700;
                color: var(--vg-text);
                margin-top: 0.35rem;
                line-height: 1.15;
            }}

            .vg-kpi-sub {{
                font-size: 0.8rem;
                color: var(--vg-muted);
                margin-top: 0.35rem;
            }}

            .vg-card {{
                background-color: var(--vg-card);
                border: 1px solid rgba(148, 163, 184, 0.15);
                border-radius: 12px;
                padding: 1.1rem 1.25rem;
                margin-bottom: 1rem;
            }}

            .vg-badge {{
                display: inline-block;
                padding: 0.2rem 0.6rem;
                border-radius: 999px;
                font-size: 0.74rem;
                font-weight: 600;
                letter-spacing: 0.03em;
                text-transform: uppercase;
            }}

            .vg-badge-ok {{
                background: rgba(34, 197, 94, 0.15);
                color: #4ADE80;
                border: 1px solid rgba(34, 197, 94, 0.35);
            }}

            .vg-badge-info {{
                background: rgba(56, 189, 248, 0.14);
                color: #38BDF8;
                border: 1px solid rgba(56, 189, 248, 0.35);
            }}

            .vg-badge-warn {{
                background: rgba(245, 158, 11, 0.15);
                color: #FBBF24;
                border: 1px solid rgba(245, 158, 11, 0.35);
            }}

            .vg-badge-crit {{
                background: rgba(239, 68, 68, 0.16);
                color: #F87171;
                border: 1px solid rgba(239, 68, 68, 0.38);
            }}

            .vg-badge-violet {{
                background: rgba(139, 92, 246, 0.16);
                color: #C4B5FD;
                border: 1px solid rgba(139, 92, 246, 0.38);
            }}

            .vg-empty-state {{
                background-color: var(--vg-card);
                border: 1px dashed rgba(148, 163, 184, 0.28);
                border-radius: 12px;
                padding: 2rem 1.5rem;
                text-align: center;
                color: var(--vg-muted);
            }}

            .stButton > button {{
                border-radius: 8px;
                font-weight: 600;
            }}

            div[data-testid="stMetric"] {{
                background-color: var(--vg-card);
                border: 1px solid rgba(148, 163, 184, 0.15);
                border-radius: 10px;
                padding: 0.75rem 1rem;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, badge_text: str = "", badge_kind: str = "info") -> None:
    """Render a consistent enterprise page header card."""
    badge_html = ""
    if badge_text:
        badge_html = f'<span class="vg-badge vg-badge-{html.escape(badge_kind)}">{html.escape(badge_text)}</span>'
    st.markdown(
        f"""
        <div class="vg-page-header">
            <div>
                <div class="vg-page-title">{html.escape(title)}</div>
                <div class="vg-page-subtitle">{html.escape(subtitle)}</div>
            </div>
            <div>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: Any,
    subtext: str = "",
    accent_color: Optional[str] = None,
) -> None:
    """Render a single metric card using the dark-navy design system."""
    color_style = f"color: {accent_color};" if accent_color else ""
    st.markdown(
        f"""
        <div class="vg-kpi-card">
            <div class="vg-kpi-label">{html.escape(str(label))}</div>
            <div class="vg-kpi-value" style="{color_style}">{html.escape(str(value))}</div>
            <div class="vg-kpi-sub">{html.escape(str(subtext))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def severity_badge_html(severity: str) -> str:
    sev = (severity or "medium").lower()
    mapping = {
        "critical": "crit",
        "high": "warn",
        "medium": "info",
        "low": "ok",
    }
    kind = mapping.get(sev, "info")
    return f'<span class="vg-badge vg-badge-{kind}">{html.escape(sev)}</span>'


def status_badge_html(status: str) -> str:
    st_val = (status or "uploaded").lower()
    mapping = {
        "completed": "ok",
        "processing": "info",
        "queued": "violet",
        "failed": "crit",
        "uploaded": "warn",
    }
    kind = mapping.get(st_val, "info")
    return f'<span class="vg-badge vg-badge-{kind}">{html.escape(st_val)}</span>'


def render_empty_state(title: str, message: str) -> None:
    """Render a clean informative empty state."""
    st.markdown(
        f"""
        <div class="vg-empty-state">
            <div style="font-size:1.05rem;font-weight:600;color:{UI_COLORS['text_primary']};margin-bottom:0.4rem;">
                {html.escape(title)}
            </div>
            <div style="font-size:0.9rem;">{html.escape(message)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig: go.Figure, title: str = "", height: int = 340) -> go.Figure:
    """Apply uniform dark-navy Plotly styling across all analytical charts."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=UI_COLORS["text_primary"])),
        height=height,
        margin=dict(l=24, r=20, t=44 if title else 20, b=32),
        paper_bgcolor=UI_COLORS["bg_card"],
        plot_bgcolor=UI_COLORS["bg_card"],
        font=dict(color=UI_COLORS["text_secondary"], size=12),
        xaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.12)",
            zerolinecolor="rgba(148, 163, 184, 0.20)",
        ),
        yaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.12)",
            zerolinecolor="rgba(148, 163, 184, 0.20)",
        ),
        legend=dict(
            bgcolor="rgba(17, 24, 39, 0.65)",
            bordercolor="rgba(148, 163, 184, 0.15)",
            borderwidth=1,
        ),
    )
    return fig
