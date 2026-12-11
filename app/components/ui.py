"""Editorial Design System for the SUS AIH Anomaly Detection & Audit Platform."""

from __future__ import annotations

import base64
import html
import re
from pathlib import Path

import streamlit as st

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
LOGO_SUS_DARK = ASSETS_DIR / "logo_sus_dark.svg"

SEVERITY_COLORS = {
    "Crítico": "#f43f5e",
    "Alto": "#f97316",
    "Moderado": "#f59e0b",
    "Regular": "#10b981",
}

EFFICIENCY_COLORS = {
    "Referência (Eficiente)": "#10b981",
    "Dentro do Padrão": "#38bdf8",
    "Atenção (Acima do Esperado)": "#f59e0b",
    "Crítico (Desvio Sistêmico)": "#f43f5e",
}

PLOTLY_BASE_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(12, 19, 34, 0.55)",
    font=dict(family="Inter, sans-serif", color="#cbd5e1", size=12),
    title_font=dict(family="Plus Jakarta Sans, Inter, sans-serif", size=14, color="#f1f5f9"),
    xaxis=dict(gridcolor="rgba(148, 163, 184, 0.09)", zerolinecolor="rgba(148, 163, 184, 0.16)"),
    yaxis=dict(gridcolor="rgba(148, 163, 184, 0.09)", zerolinecolor="rgba(148, 163, 184, 0.16)"),
    hoverlabel=dict(bgcolor="#0f172a", bordercolor="#334155", font_color="#f8fafc"),
)


def _logo_data_uri() -> str:
    if not LOGO_SUS_DARK.exists():
        return ""
    b64 = base64.b64encode(LOGO_SUS_DARK.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def inject_editorial_css() -> None:
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

            html, body, [class*="css"] {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            }
            h1, h2, h3, .page-title, .kpi-value {
                font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
                letter-spacing: -0.02em;
            }
            .block-container {
                padding-top: 1.4rem !important;
                padding-bottom: 3rem !important;
                max-width: 1380px;
            }

            /* Clean glassmorphic top chrome, hide Deploy button */
            header[data-testid="stHeader"] {
                background: rgba(8, 13, 26, 0.82) !important;
                backdrop-filter: blur(8px);
                border-bottom: 1px solid rgba(148, 163, 184, 0.08);
            }
            [data-testid="stAppDeployButton"] {
                display: none !important;
            }

            /* Sidebar polish */
            section[data-testid="stSidebar"] {
                background-color: #0b1220 !important;
                border-right: 1px solid rgba(148, 163, 184, 0.12);
            }
            section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
                padding: 0.9rem 1rem 0.75rem 1rem !important;
                border-bottom: 1px solid rgba(148, 163, 184, 0.10);
                margin-bottom: 0.25rem;
            }
            section[data-testid="stSidebar"] [data-testid="stLogo"] {
                height: 2.2rem !important;
                width: auto !important;
            }
            section[data-testid="stSidebar"] [data-testid="stSidebarNav"] {
                padding-top: 0.35rem;
            }
            section[data-testid="stSidebar"] [data-testid="stSidebarNavSeparator"] {
                border-color: rgba(148, 163, 184, 0.10) !important;
            }
            section[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] {
                font-size: 0.68rem !important;
                font-weight: 700 !important;
                letter-spacing: 0.10em !important;
                text-transform: uppercase !important;
                color: #64748b !important;
                padding-top: 0.75rem !important;
                padding-bottom: 0.25rem !important;
            }
            section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"] {
                border-radius: 8px !important;
                margin: 2px 6px !important;
                padding: 0.42rem 0.65rem !important;
                font-size: 0.88rem !important;
                font-weight: 500 !important;
                color: #cbd5e1 !important;
                transition: background-color 0.15s ease, color 0.15s ease;
            }
            section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"]:hover {
                background-color: rgba(56, 189, 248, 0.08) !important;
                color: #f8fafc !important;
            }
            section[data-testid="stSidebar"] a[data-testid="stSidebarNavLink"][aria-current="page"] {
                background: linear-gradient(90deg, rgba(14, 165, 233, 0.18) 0%, rgba(14, 165, 233, 0.06) 100%) !important;
                border-left: 2.5px solid #38bdf8 !important;
                color: #f8fafc !important;
                font-weight: 600 !important;
            }
            .sb-section-label {
                font-size: 0.68rem;
                font-weight: 700;
                letter-spacing: 0.10em;
                text-transform: uppercase;
                color: #64748b;
                margin: 14px 0 8px 0;
            }
            .sb-meta-card {
                background: rgba(15, 23, 42, 0.72);
                border: 1px solid rgba(148, 163, 184, 0.12);
                border-radius: 10px;
                padding: 10px 12px;
                margin-top: 12px;
                font-size: 0.76rem;
                color: #94a3b8;
                line-height: 1.58;
            }
            .sb-meta-card b {
                color: #e2e8f0;
            }

            /* Editorial Page Header */
            .page-header {
                display: flex;
                justify-content: space-between;
                align-items: flex-end;
                gap: 20px;
                padding-bottom: 16px;
                margin-bottom: 20px;
                border-bottom: 1px solid rgba(148, 163, 184, 0.14);
            }
            .page-eyebrow {
                font-size: 0.72rem;
                font-weight: 700;
                letter-spacing: 0.11em;
                text-transform: uppercase;
                color: #38bdf8;
                margin-bottom: 6px;
            }
            .page-title {
                font-size: 1.75rem;
                font-weight: 700;
                color: #f8fafc;
                margin: 0;
                line-height: 1.2;
            }
            .page-subtitle {
                font-size: 0.90rem;
                color: #94a3b8;
                margin: 6px 0 0 0;
                max-width: 840px;
                line-height: 1.45;
            }
            .page-logo {
                display: flex;
                flex-direction: column;
                align-items: flex-end;
                flex-shrink: 0;
            }
            .page-logo img {
                height: 36px;
                width: auto;
                opacity: 0.94;
            }
            .page-logo-caption {
                font-size: 0.67rem;
                color: #64748b;
                margin-top: 4px;
                letter-spacing: 0.05em;
                text-transform: uppercase;
            }

            /* Refined KPI Grid Cards — strictly uniform height */
            .kpi-card {
                background: linear-gradient(180deg, rgba(17, 25, 42, 0.94) 0%, rgba(11, 18, 32, 0.94) 100%);
                border: 1px solid rgba(148, 163, 184, 0.13);
                border-radius: 12px;
                padding: 16px 18px;
                min-height: 118px;
                display: flex;
                flex-direction: column;
                justify-content: space-between;
                box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04), 0 4px 18px rgba(0, 0, 0, 0.22);
                transition: border-color 0.2s ease;
            }
            .kpi-card:hover {
                border-color: rgba(56, 189, 248, 0.38);
            }
            .kpi-label {
                font-size: 0.71rem;
                font-weight: 600;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                color: #94a3b8;
                margin-bottom: 6px;
            }
            .kpi-value {
                font-size: 1.54rem;
                font-weight: 700;
                color: #f8fafc;
                font-variant-numeric: tabular-nums;
                line-height: 1.18;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }
            .kpi-sub {
                margin-top: 8px;
                font-size: 0.78rem;
                color: #94a3b8;
                display: flex;
                flex-wrap: wrap;
                align-items: center;
                gap: 6px;
                font-variant-numeric: tabular-nums;
            }
            .kpi-pill {
                display: inline-block;
                padding: 2px 8px;
                border-radius: 999px;
                font-size: 0.73rem;
                font-weight: 600;
            }
            .kpi-pill-pos {
                background: rgba(16, 185, 129, 0.14);
                color: #34d399;
                border: 1px solid rgba(16, 185, 129, 0.28);
            }
            .kpi-pill-neg {
                background: rgba(244, 63, 94, 0.14);
                color: #fb7185;
                border: 1px solid rgba(244, 63, 94, 0.28);
            }
            .kpi-pill-warn {
                background: rgba(245, 158, 11, 0.14);
                color: #fbbf24;
                border: 1px solid rgba(245, 158, 11, 0.28);
            }
            .kpi-pill-neutral {
                background: rgba(56, 189, 248, 0.12);
                color: #7dd3fc;
                border: 1px solid rgba(56, 189, 248, 0.22);
            }

            /* Executive Callout Strip */
            .brief-strip {
                background: rgba(15, 23, 42, 0.65);
                border: 1px solid rgba(148, 163, 184, 0.13);
                border-left: 3px solid #38bdf8;
                border-radius: 10px;
                padding: 14px 18px;
                margin: 16px 0 20px 0;
            }
            .brief-title {
                font-size: 0.72rem;
                font-weight: 700;
                letter-spacing: 0.09em;
                text-transform: uppercase;
                color: #38bdf8;
                margin-bottom: 8px;
            }
            .brief-list {
                margin: 0;
                padding-left: 18px;
                color: #cbd5e1;
                font-size: 0.87rem;
                line-height: 1.6;
            }
            .brief-list b, .brief-list strong {
                color: #f8fafc;
            }

            /* Audit Opinion Card (Parecer Técnico) */
            .parecer-card {
                background: linear-gradient(180deg, rgba(17, 25, 42, 0.96) 0%, rgba(12, 19, 34, 0.96) 100%);
                border: 1px solid rgba(148, 163, 184, 0.14);
                border-left: 3.5px solid #f43f5e;
                border-radius: 12px;
                padding: 16px 20px;
                margin: 10px 0 16px 0;
                box-shadow: 0 4px 18px rgba(0, 0, 0, 0.22);
            }
            .parecer-meta {
                display: flex;
                flex-wrap: wrap;
                align-items: center;
                gap: 10px;
                margin-bottom: 10px;
            }
            .parecer-badge {
                display: inline-block;
                padding: 3px 10px;
                border-radius: 999px;
                font-size: 0.72rem;
                font-weight: 700;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                color: #fff;
            }
            .parecer-tag {
                font-size: 0.78rem;
                color: #94a3b8;
                background: rgba(148, 163, 184, 0.10);
                border: 1px solid rgba(148, 163, 184, 0.16);
                padding: 2px 10px;
                border-radius: 999px;
            }
            .parecer-body {
                color: #e2e8f0;
                font-size: 0.92rem;
                line-height: 1.6;
            }

            /* Structured 3-column Dossier Cards */
            .dossier-card {
                background: rgba(13, 21, 38, 0.72);
                border: 1px solid rgba(148, 163, 184, 0.12);
                border-radius: 12px;
                padding: 15px 17px;
                height: 100%;
                min-height: 215px;
            }
            .dossier-title {
                font-size: 0.71rem;
                font-weight: 700;
                letter-spacing: 0.09em;
                text-transform: uppercase;
                color: #38bdf8;
                margin-bottom: 10px;
                padding-bottom: 8px;
                border-bottom: 1px solid rgba(148, 163, 184, 0.10);
            }
            .dossier-row {
                display: flex;
                justify-content: space-between;
                gap: 12px;
                padding: 4px 0;
                font-size: 0.82rem;
                line-height: 1.4;
                border-bottom: 1px dashed rgba(148, 163, 184, 0.07);
            }
            .dossier-row:last-child {
                border-bottom: none;
            }
            .dossier-key {
                color: #94a3b8;
                flex-shrink: 0;
            }
            .dossier-val {
                color: #f1f5f9;
                font-weight: 500;
                text-align: right;
                font-variant-numeric: tabular-nums;
            }

            /* Clean Tabs */
            div[data-baseweb="tab-list"] {
                gap: 6px !important;
                border-bottom: 1px solid rgba(148, 163, 184, 0.14) !important;
                margin-bottom: 14px !important;
            }
            button[data-baseweb="tab"] {
                background: transparent !important;
                border: none !important;
                border-bottom: 2px solid transparent !important;
                border-radius: 0 !important;
                padding: 10px 16px !important;
                font-size: 0.88rem !important;
                font-weight: 500 !important;
                color: #94a3b8 !important;
            }
            button[data-baseweb="tab"][aria-selected="true"] {
                color: #f8fafc !important;
                font-weight: 600 !important;
                border-bottom-color: #38bdf8 !important;
            }

            /* Section Heading */
            .section-heading {
                font-family: 'Plus Jakarta Sans', sans-serif;
                font-size: 1.04rem;
                font-weight: 600;
                color: #f1f5f9;
                margin: 6px 0 4px 0;
            }
            .section-caption {
                font-size: 0.83rem;
                color: #94a3b8;
                margin: 0 0 12px 0;
            }

            /* Framed chart & table surfaces */
            [data-testid="stPlotlyChart"] {
                border-radius: 12px;
                overflow: hidden;
                border: 1px solid rgba(148, 163, 184, 0.12);
                background: rgba(11, 18, 32, 0.55);
            }
            [data-testid="stDataFrame"] {
                border-radius: 10px;
                overflow: hidden;
                border: 1px solid rgba(148, 163, 184, 0.12);
            }

            /* Hide default Streamlit footer noise */
            footer, [data-testid="stStatusWidget"] {
                visibility: hidden;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(eyebrow: str, title: str, subtitle: str, show_sus_logo: bool = True) -> None:
    logo_html = ""
    if show_sus_logo:
        uri = _logo_data_uri()
        if uri:
            logo_html = (
                f'<div class="page-logo">'
                f'<img src="{uri}" alt="SUS">'
                f'<div class="page-logo-caption">SIH · CNES · SIGTAP</div>'
                f'</div>'
            )
    st.markdown(
        f'<div class="page-header">'
        f'<div>'
        f'<div class="page-eyebrow">{eyebrow}</div>'
        f'<h1 class="page-title">{title}</h1>'
        f'<p class="page-subtitle">{subtitle}</p>'
        f'</div>'
        f'{logo_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    pill_text: str = "",
    pill_tone: str = "neutral",
) -> None:
    pill_html = f'<span class="kpi-pill kpi-pill-{pill_tone}">{pill_text}</span>' if pill_text else ""
    sub_html = f'<span>{subtext}</span>' if subtext else ""
    footer_html = f'<div class="kpi-sub">{pill_html}{sub_html}</div>' if (pill_html or sub_html) else ""
    safe_val = html.escape(str(value))
    st.markdown(
        f'<div class="kpi-card">'
        f'<div>'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value" title="{safe_val}">{safe_val}</div>'
        f'</div>'
        f'{footer_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_executive_brief(title: str, bullets: list[str], accent: str = "#38bdf8") -> None:
    items_html = []
    for b in bullets:
        html_b = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", b)
        items_html.append(f"<li>{html_b}</li>")
    st.markdown(
        f'<div class="brief-strip" style="border-left-color: {accent};">'
        f'<div class="brief-title" style="color: {accent};">{title}</div>'
        f'<ul class="brief-list">{"".join(items_html)}</ul>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_parecer_card(severity: str, score: float, typology: str, aih_id: str, body: str) -> None:
    sev_color = SEVERITY_COLORS.get(severity, "#f43f5e")
    st.markdown(
        f'<div class="parecer-card" style="border-left-color: {sev_color};">'
        f'<div class="parecer-meta">'
        f'<span class="parecer-badge" style="background: {sev_color};">{html.escape(severity)} · Score {score:.3f}</span>'
        f'<span class="parecer-tag">AIH {html.escape(str(aih_id))}</span>'
        f'<span class="parecer-tag">{html.escape(str(typology))}</span>'
        f'</div>'
        f'<div class="parecer-body">{html.escape(str(body))}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_dossier_card(title: str, rows: list[tuple[str, str]]) -> None:
    rows_html = "".join(
        f'<div class="dossier-row">'
        f'<span class="dossier-key">{html.escape(k)}</span>'
        f'<span class="dossier-val">{html.escape(v)}</span>'
        f'</div>'
        for k, v in rows
    )
    st.markdown(
        f'<div class="dossier-card">'
        f'<div class="dossier-title">{html.escape(title)}</div>'
        f'{rows_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_section_heading(title: str, caption: str = "") -> None:
    cap_html = f'<p class="section-caption">{caption}</p>' if caption else ""
    st.markdown(f'<div class="section-heading">{title}</div>{cap_html}', unsafe_allow_html=True)
