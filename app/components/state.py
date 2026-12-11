"""Shared sidebar scope filters and active context for the SUS AIH Audit platform."""

from __future__ import annotations

import streamlit as st

from app.components.data_loader import load_hospital_benchmark, load_metadata, load_monthly_summary
from src.utils.formatting import format_competencia


def fmt_int(val: float | int) -> str:
    return f"{int(round(float(val or 0))):,}".replace(",", ".")


def render_sidebar_controls() -> dict:
    """Render concise global audit scope controls cleanly below st.navigation."""
    meta = load_metadata()
    monthly = load_monthly_summary()
    hosp = load_hospital_benchmark()

    uf = meta.get("uf", "RS")
    comps = meta.get("competencias", []) or (
        sorted(monthly["COMPETENCIA"].dropna().unique().tolist()) if not monthly.empty else []
    )
    portes = sorted(monthly["PORTE_HOSPITAL"].dropna().unique().tolist()) if not monthly.empty else []

    if "audit_comps" not in st.session_state:
        st.session_state["audit_comps"] = list(comps)
    if "audit_portes" not in st.session_state:
        st.session_state["audit_portes"] = list(portes)

    with st.sidebar:
        st.markdown('<div class="sb-section-label">Recorte Analítico</div>', unsafe_allow_html=True)

        sel_comps = st.multiselect(
            "Competências SIH-SUS",
            options=comps,
            default=st.session_state["audit_comps"] or comps,
            format_func=format_competencia,
            key="sb_audit_comps",
        )
        sel_portes = st.multiselect(
            "Porte hospitalar (CNES)",
            options=portes,
            default=st.session_state["audit_portes"] or portes,
            key="sb_audit_portes",
        )

        active_comps = sel_comps or comps
        active_portes = sel_portes or portes
        st.session_state["audit_comps"] = active_comps
        st.session_state["audit_portes"] = active_portes

        total_aihs = int(monthly["AIHS"].sum()) if not monthly.empty else 0
        n_hosp = len(hosp) if not hosp.empty else 0
        r2_shap = float(meta.get("shap_meta", {}).get("surrogate_r2", 0.0) or 0.0)
        comps_fmt = ", ".join(format_competencia(c) for c in active_comps) if active_comps else "N/D"

        st.markdown(
            f'<div class="sb-meta-card">'
            f'<div><b>UF:</b> Rio Grande do Sul ({uf})</div>'
            f'<div><b>Período:</b> {comps_fmt}</div>'
            f'<div><b>Base SIH:</b> {fmt_int(total_aihs)} AIHs · {fmt_int(n_hosp)} hospitais</div>'
            f'<div><b>Motor:</b> Ensemble + TreeSHAP (R² {r2_shap:.4f})</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    ctx = {
        "uf": uf,
        "meta": meta,
        "all_comps": comps,
        "all_portes": portes,
        "sel_comps": active_comps,
        "sel_portes": active_portes,
        "comps_fmt": comps_fmt,
    }
    st.session_state["audit_ctx"] = ctx
    return ctx


def get_active_context() -> dict:
    if "audit_ctx" in st.session_state:
        return st.session_state["audit_ctx"]
    return render_sidebar_controls()
