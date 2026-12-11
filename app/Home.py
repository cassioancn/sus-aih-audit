"""Entrypoint & Navigation Router for the SUS AIH Anomaly Detection & Audit Platform."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from app.components.state import render_sidebar_controls
from app.components.ui import LOGO_SUS_DARK, inject_editorial_css

st.set_page_config(
    page_title="Auditoria AIH-SUS — Detecção de Anomalias",
    page_icon=str(LOGO_SUS_DARK) if LOGO_SUS_DARK.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_editorial_css()

if LOGO_SUS_DARK.exists():
    st.logo(str(LOGO_SUS_DARK), size="large")

pages = {
    "Monitoramento": [
        st.Page("views/executivo.py", title="Visão Executiva", icon=":material/monitoring:", default=True),
        st.Page("views/fila.py", title="Fila de Auditoria", icon=":material/fact_check:"),
    ],
    "Investigação": [
        st.Page("views/upcoding.py", title="Upcoding & SIGTAP", icon=":material/gavel:"),
        st.Page("views/benchmark.py", title="Benchmark Hospitalar", icon=":material/local_hospital:"),
    ],
    "Governança": [
        st.Page("views/validacao.py", title="Validação & Método", icon=":material/verified_user:"),
    ],
}

pg = st.navigation(pages, position="sidebar")

# Shared global scope controls below navigation
render_sidebar_controls()

pg.run()
