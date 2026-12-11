"""Vista 3 — Detector de Upcoding & Incompatibilidades Clínicas (SIH × SIGTAP)."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from app.components.data_loader import load_cid_incompat_summary, load_upcoding_summary
from app.components.state import fmt_int, get_active_context
from app.components.ui import (
    PLOTLY_BASE_LAYOUT,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)
from src.utils.formatting import format_brl_compact

ctx = get_active_context()
up_df = load_upcoding_summary()
cid_df = load_cid_incompat_summary()

render_page_header(
    eyebrow=f"Regras Regulatórias · SIH-SUS × Tabela SIGTAP ({ctx['uf']})",
    title="Detector de Upcoding & Incompatibilidades Clínicas",
    subtitle="Identifica trocas de procedimento (Solicitado → Realizado) com ganho financeiro na tabela SIGTAP e combinações inválidas na matriz Procedimento × CID-10.",
)

# 4 top summary KPIs uniting Upcoding + CID×SIGTAP
n_up_pairs = len(up_df)
n_up_aihs = int(up_df["OCORRENCIAS"].sum()) if not up_df.empty else 0
up_gain_brl = float(up_df["GANHO_TOTAL_SIGTAP_BRL"].sum()) if not up_df.empty else 0.0
up_ratio = float(up_df["RATIO_MEDIO"].mean()) if not up_df.empty else 0.0

n_cid_pairs = len(cid_df)
n_cid_aihs = int(cid_df["OCORRENCIAS"].sum()) if not cid_df.empty else 0
cid_val_brl = float(cid_df["VALOR_TOTAL_BRL"].sum()) if not cid_df.empty else 0.0

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        label="Pares de troca (upcoding)",
        value=fmt_int(n_up_pairs),
        pill_text=f"{fmt_int(n_up_aihs)} AIHs",
        pill_tone="warn" if n_up_pairs > 0 else "pos",
        subtext="top pares consolidados",
    )
with k2:
    render_kpi_card(
        label="Ganho teórico SIGTAP",
        value=format_brl_compact(up_gain_brl),
        pill_text=f"{up_ratio:.2f}x médio",
        pill_tone="neg" if up_gain_brl > 0 else "pos",
        subtext="realizado vs. solicitado",
    )
with k3:
    render_kpi_card(
        label="Combinações CID × Proc inválidas",
        value=fmt_int(n_cid_pairs),
        pill_text=f"{fmt_int(n_cid_aihs)} AIHs",
        pill_tone="neg" if n_cid_pairs > 0 else "pos",
        subtext="fora da matriz SIGTAP",
    )
with k4:
    render_kpi_card(
        label="Valor com incompatibilidade CID",
        value=format_brl_compact(cid_val_brl),
        pill_text="Regra determinística",
        pill_tone="neutral",
        subtext="validação SIGTAP oficial",
    )

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

tab_up, tab_cid = st.tabs([
    f"Trocas de Procedimento ({fmt_int(n_up_pairs)})",
    f"Incompatibilidades CID-10 × SIGTAP ({fmt_int(n_cid_pairs)})",
])

with tab_up:
    if up_df.empty:
        st.info("Nenhum padrão de troca de procedimento com ganho financeiro identificado no recorte.")
    else:
        top15 = up_df.head(15).copy()
        top15["PAR_LABEL"] = (
            top15["NO_PROCEDIMENTO_SOLIC"].str.slice(0, 26)
            + " → "
            + top15["NO_PROCEDIMENTO_REA"].str.slice(0, 26)
        )
        top15_plot = top15.iloc[::-1]
        fig_up = px.bar(
            top15_plot,
            x="GANHO_TOTAL_SIGTAP_BRL",
            y="PAR_LABEL",
            orientation="h",
            color="RATIO_MEDIO",
            color_continuous_scale=["#0284c7", "#f59e0b", "#f43f5e"],
            text=[
                f"{format_brl_compact(v)} ({int(o)}x)"
                for v, o in zip(top15_plot["GANHO_TOTAL_SIGTAP_BRL"], top15_plot["OCORRENCIAS"])
            ],
            title="Top 15 Pares de Troca (Solicitado → Realizado) por Ganho Agregado SIGTAP",
            labels={"GANHO_TOTAL_SIGTAP_BRL": "Ganho agregado SIGTAP (R$)", "PAR_LABEL": "", "RATIO_MEDIO": "Multiplicador"},
        )
        fig_up.update_traces(textposition="outside", textfont=dict(color="#e2e8f0", size=11))
        fig_up.update_layout(
            **PLOTLY_BASE_LAYOUT,
            height=470,
            margin=dict(l=12, r=80, t=48, b=38),
            coloraxis_showscale=False,
        )
        fig_up.update_yaxes(showgrid=False)
        st.plotly_chart(fig_up, width="stretch")

        c_q, c_dl = st.columns([3.0, 1.0])
        with c_q:
            q_up = st.text_input("Filtrar tabela por código ou procedimento", placeholder="Digite código ou descrição...", key="search_up")
        view_up = up_df.copy()
        if q_up.strip():
            ql = q_up.strip().lower()
            view_up = view_up[
                view_up["NO_PROCEDIMENTO_SOLIC"].str.lower().str.contains(ql, na=False)
                | view_up["NO_PROCEDIMENTO_REA"].str.lower().str.contains(ql, na=False)
                | view_up["PROC_SOLIC"].str.contains(ql, na=False)
                | view_up["PROC_REA"].str.contains(ql, na=False)
            ]

        up_export = view_up.rename(
            columns={
                "PROC_SOLIC": "Cód. Solicitado",
                "NO_PROCEDIMENTO_SOLIC": "Procedimento Solicitado",
                "PROC_REA": "Cód. Realizado",
                "NO_PROCEDIMENTO_REA": "Procedimento Realizado",
                "OCORRENCIAS": "AIHs",
                "HOSPITAIS": "Hospitais",
                "GANHO_TOTAL_SIGTAP_BRL": "Ganho Total SIGTAP (R$)",
                "GANHO_MEDIO_SIGTAP_BRL": "Ganho Médio (R$)",
                "RATIO_MEDIO": "Multiplicador",
                "VALOR_FATURADO_TOTAL_BRL": "Valor Faturado (R$)",
                "SCORE_MEDIO": "Score Médio",
            }
        )
        with c_dl:
            st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
            st.download_button(
                label="Exportar CSV",
                icon=":material/download:",
                data=up_export.to_csv(index=False, sep=";").encode("utf-8-sig"),
                file_name=f"upcoding_pares_{ctx['uf']}.csv",
                mime="text/csv",
                width="stretch",
            )

        st.dataframe(up_export, width="stretch", hide_index=True, height=400)

with tab_cid:
    if cid_df.empty:
        st.success("Nenhuma incompatibilidade oficial Procedimento × CID-10 detectada frente à tabela SIGTAP.")
    else:
        top_cid = cid_df.head(15).copy()
        top_cid["LABEL"] = top_cid["DIAG_PRINC"] + " × " + top_cid["NO_PROCEDIMENTO_REA"].str.slice(0, 42)
        top_cid_plot = top_cid.iloc[::-1]
        fig_cid = px.bar(
            top_cid_plot,
            x="VALOR_TOTAL_BRL",
            y="LABEL",
            orientation="h",
            color="OCORRENCIAS",
            color_continuous_scale=["#0c4a6e", "#f59e0b", "#f43f5e"],
            text=[format_brl_compact(v) for v in top_cid_plot["VALOR_TOTAL_BRL"]],
            title="Top 15 Incompatibilidades Procedimento × CID-10 por Valor Faturado",
            labels={"VALOR_TOTAL_BRL": "Valor faturado (R$)", "LABEL": "", "OCORRENCIAS": "AIHs"},
        )
        fig_cid.update_traces(textposition="outside", textfont=dict(color="#e2e8f0", size=11))
        fig_cid.update_layout(
            **PLOTLY_BASE_LAYOUT,
            height=450,
            margin=dict(l=12, r=68, t=48, b=38),
            coloraxis_showscale=False,
        )
        fig_cid.update_yaxes(showgrid=False)
        st.plotly_chart(fig_cid, width="stretch")

        cid_export = cid_df.rename(
            columns={
                "PROC_REA": "Cód. Procedimento",
                "NO_PROCEDIMENTO_REA": "Procedimento Realizado",
                "DIAG_PRINC": "CID-10",
                "NO_CID_PRINC": "Diagnóstico Principal",
                "OCORRENCIAS": "AIHs",
                "HOSPITAIS": "Hospitais",
                "VALOR_TOTAL_BRL": "Valor Total (R$)",
                "SCORE_MEDIO": "Score Médio",
            }
        )
        h_l, h_r = st.columns([3.0, 1.0])
        with h_l:
            render_section_heading(
                "Detalhamento das Combinações Inválidas (SIGTAP)",
                "Combinações ausentes da relação oficial rl_procedimento_cid da tabela unificada SIGTAP.",
            )
        with h_r:
            st.download_button(
                label="Exportar CSV",
                icon=":material/download:",
                data=cid_export.to_csv(index=False, sep=";").encode("utf-8-sig"),
                file_name=f"incompatibilidade_cid_sigtap_{ctx['uf']}.csv",
                mime="text/csv",
                width="stretch",
            )
        st.dataframe(cid_export, width="stretch", hide_index=True, height=400)
