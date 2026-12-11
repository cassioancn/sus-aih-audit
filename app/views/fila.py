"""Vista 2 — Fila Priorizada de Auditoria (Worklist) & Inspetor TreeSHAP."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.data_loader import load_worklist
from app.components.shap_plots import build_aih_vs_stratum_chart, build_shap_bar_chart
from app.components.state import fmt_int, get_active_context
from app.components.ui import (
    render_dossier_card,
    render_kpi_card,
    render_page_header,
    render_parecer_card,
    render_section_heading,
)
from src.utils.formatting import format_brl, format_brl_compact, format_competencia

ctx = get_active_context()
wl = load_worklist()

render_page_header(
    eyebrow=f"Priorização de Contas · Worklist & TreeSHAP ({ctx['uf']})",
    title="Fila de Auditoria Priorizada",
    subtitle="Ranqueamento das AIHs por risco combinado (normalização intra-estrato + regras SIGTAP/CNES + ensemble ML) com parecer técnico automático e decomposição SHAP.",
)

if wl.empty:
    st.error("Fila de auditoria não encontrada em data/gold/audit_worklist_top.parquet.")
    st.stop()

# Base slice aligned with global sidebar scope (competências & porte)
wl_scoped = wl[
    wl["COMPETENCIA"].isin(ctx["sel_comps"])
    & wl["PORTE_HOSPITAL"].isin(ctx["sel_portes"])
].copy()

sevs_order = ["Crítico", "Alto", "Moderado", "Regular"]
avail_sevs = [s for s in sevs_order if s in wl_scoped["SEVERIDADE"].unique()]
default_sevs = [s for s in ("Crítico", "Alto") if s in avail_sevs] or avail_sevs
tipos = sorted(wl_scoped["TIPO_ANOMALIA_PRINCIPAL"].dropna().unique().tolist())
hosp_list = ["Todos"] + sorted(wl_scoped["NOME_HOSPITAL"].dropna().unique().tolist())

# Single streamlined toolbar row + st.popover for advanced filters
tb1, tb2, tb3 = st.columns([2.1, 1.8, 0.95])
with tb1:
    search_txt = st.text_input(
        "Buscar conta, hospital, procedimento ou CID",
        placeholder="Ex.: 4326..., parto, I21, Porto Alegre...",
    )
with tb2:
    sel_sevs = st.multiselect(
        "Severidade",
        options=avail_sevs,
        default=default_sevs,
    )
with tb3:
    st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
    with st.popover("Filtros", icon=":material/tune:", width="stretch"):
        sel_tipos = st.multiselect("Tipologia de risco", options=tipos, default=tipos)
        sel_hosp = st.selectbox("Hospital (CNES)", options=hosp_list)
        min_val = float(st.number_input("Valor mínimo da AIH (R$)", min_value=0.0, value=0.0, step=500.0))

df = wl_scoped[
    wl_scoped["SEVERIDADE"].isin(sel_sevs or avail_sevs)
    & wl_scoped["TIPO_ANOMALIA_PRINCIPAL"].isin(sel_tipos or tipos)
    & (wl_scoped["VAL_TOT"] >= min_val)
].copy()

if sel_hosp != "Todos":
    df = df[df["NOME_HOSPITAL"] == sel_hosp]

if search_txt.strip():
    q = search_txt.strip().lower()
    mask = (
        df["N_AIH"].astype(str).str.lower().str.contains(q, na=False)
        | df["NO_PROCEDIMENTO_REA"].astype(str).str.lower().str.contains(q, na=False)
        | df["PROC_REA"].astype(str).str.lower().str.contains(q, na=False)
        | df["DIAG_PRINC"].astype(str).str.lower().str.contains(q, na=False)
        | df["NO_CID_PRINC"].astype(str).str.lower().str.contains(q, na=False)
        | df["MUNICIPIO_NOME"].astype(str).str.lower().str.contains(q, na=False)
        | df["NOME_HOSPITAL"].astype(str).str.lower().str.contains(q, na=False)
    )
    df = df[mask]

df = df.sort_values(["SCORE_ANOMALIA", "EXCESSO_CUSTO_BRL", "VAL_TOT"], ascending=[False, False, False]).reset_index(drop=True)

# 4 uniform KPI cards
tot_val = float(df["VAL_TOT"].sum()) if not df.empty else 0.0
tot_exc = float(df["EXCESSO_CUSTO_BRL"].sum()) if not df.empty else 0.0
avg_sc = float(df["SCORE_ANOMALIA"].mean()) if not df.empty else 0.0
n_crit_f = int((df["SEVERIDADE"] == "Crítico").sum()) if not df.empty else 0

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        label="AIHs na fila filtrada",
        value=fmt_int(len(df)),
        pill_text=f"{fmt_int(n_crit_f)} críticas",
        pill_tone="neg" if n_crit_f > 0 else "neutral",
        subtext="ordenadas por risco",
    )
with k2:
    render_kpi_card(
        label="Valor faturado na fila",
        value=format_brl_compact(tot_val),
        pill_text=f"{df['CNES'].nunique() if not df.empty else 0} hospitais",
        pill_tone="neutral",
    )
with k3:
    render_kpi_card(
        label="Excesso vs. mediana",
        value=format_brl_compact(tot_exc),
        pill_text=f"{(tot_exc / max(tot_val, 1.0)) * 100:.1f}% do valor",
        pill_tone="warn" if tot_exc > 0 else "pos",
        subtext="desvio intra-estrato",
    )
with k4:
    render_kpi_card(
        label="Score médio da fila",
        value=f"{avg_sc:.3f}",
        pill_text="Crítico" if avg_sc >= 0.90 else ("Alto" if avg_sc >= 0.75 else "Moderado"),
        pill_tone="neg" if avg_sc >= 0.90 else ("warn" if avg_sc >= 0.75 else "neutral"),
        subtext="escala 0 a 1",
    )

if df.empty:
    st.warning("Nenhuma AIH corresponde aos filtros selecionados.")
    st.stop()

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

tab_queue, tab_inspect = st.tabs([
    f"Fila Priorizada ({fmt_int(len(df))})",
    "Inspetor da AIH (Parecer & SHAP)",
])

with tab_queue:
    csv_bytes = df[
        [
            "COMPETENCIA", "N_AIH", "CNES", "NOME_HOSPITAL", "MUNICIPIO_NOME", "PORTE_HOSPITAL",
            "SCORE_ANOMALIA", "SEVERIDADE", "TIPO_ANOMALIA_PRINCIPAL",
            "PROC_SOLIC", "PROC_REA", "NO_PROCEDIMENTO_REA", "DIAG_PRINC", "NO_CID_PRINC",
            "VAL_TOT", "VAL_SEM_UTI", "MEDIANA_CUSTO", "RAZAO_CUSTO_MEDIANA",
            "DIAS_PERM", "MEDIANA_DIAS", "UTI_MES_TO", "DELTA_VALOR_UPCODING", "PARECER_AUDITORIA",
        ]
    ].to_csv(index=False, sep=";").encode("utf-8-sig")

    h_l, h_r = st.columns([3.0, 1.0])
    with h_l:
        render_section_heading(
            "Contas Ranqueadas para Auditoria",
            "Exibe até as 300 contas de maior risco no recorte atual. Exporte o CSV completo para a equipe de auditoria.",
        )
    with h_r:
        st.download_button(
            label="Exportar CSV",
            icon=":material/download:",
            data=csv_bytes,
            file_name="fila_auditoria_aih_sus.csv",
            mime="text/csv",
            width="stretch",
        )

    display_df = pd.DataFrame({
        "Score": df["SCORE_ANOMALIA"].round(3),
        "Severidade": df["SEVERIDADE"],
        "N_AIH": df["N_AIH"],
        "Competência": df["COMPETENCIA"].apply(format_competencia),
        "Hospital": df["NOME_HOSPITAL"],
        "Município": df["MUNICIPIO_NOME"],
        "Procedimento": df["NO_PROCEDIMENTO_REA"].str.slice(0, 48),
        "CID-10": df["DIAG_PRINC"],
        "Valor Total (R$)": df["VAL_TOT"].round(2),
        "Custo/Mediana": df["RAZAO_CUSTO_MEDIANA"].map(lambda x: f"{x:.1f}x"),
        "Dias": df["DIAS_PERM"],
        "Tipologia": df["TIPO_ANOMALIA_PRINCIPAL"],
    })
    st.dataframe(display_df.head(300), width="stretch", hide_index=True, height=460)

with tab_inspect:
    options = [
        f"#{i + 1} · Score {r['SCORE_ANOMALIA']:.3f} ({r['SEVERIDADE']}) · AIH {r['N_AIH']} · {str(r['NOME_HOSPITAL'])[:36]} · {format_brl(r['VAL_TOT'])}"
        for i, r in df.head(200).iterrows()
    ]
    sel_idx = st.selectbox(
        "Selecione uma AIH da fila para auditar em detalhe",
        options=range(len(options)),
        format_func=lambda i: options[i],
    )
    row = df.iloc[sel_idx]

    render_parecer_card(
        severity=str(row["SEVERIDADE"]),
        score=float(row["SCORE_ANOMALIA"]),
        typology=str(row["TIPO_ANOMALIA_PRINCIPAL"]),
        aih_id=str(row["N_AIH"]),
        body=str(row["PARECER_AUDITORIA"]),
    )

    sexo_txt = "Masculino" if str(row["SEXO"]) == "1" else "Feminino"
    obito_txt = "Sim" if int(row["MORTE"]) == 1 else "Não"

    d1, d2, d3 = st.columns(3)
    with d1:
        render_dossier_card(
            "Estabelecimento & CNES",
            [
                ("Hospital", str(row["NOME_HOSPITAL"])[:34]),
                ("CNES", str(row["CNES"])),
                ("Município", str(row["MUNICIPIO_NOME"])),
                ("Porte CNES", str(row["PORTE_HOSPITAL"])),
                ("Leitos SUS / UTI", f"{int(row['LEITOS_SUS_TOTAL'])} / {int(row['LEITOS_UTI_SUS'])}"),
                ("Ocupação UTI mês", f"{float(row['TAXA_OCUPACAO_UTI_MES']) * 100:.0f}%"),
            ],
        )
    with d2:
        render_dossier_card(
            "Dados Clínicos & SIGTAP",
            [
                ("Proc. Realizado", f"{row['PROC_REA']} — {str(row['NO_PROCEDIMENTO_REA'])[:28]}"),
                ("Proc. Solicitado", f"{row['PROC_SOLIC']} — {str(row['NO_PROCEDIMENTO_SOLIC'])[:28]}"),
                ("CID Principal", f"{row['DIAG_PRINC']} — {str(row['NO_CID_PRINC'])[:28]}"),
                ("Paciente", f"{row['IDADE_ANOS']:.0f} anos · {sexo_txt}"),
                ("Óbito", obito_txt),
                ("Permanência", f"{int(row['DIAS_PERM'])}d (Med. {row['MEDIANA_DIAS']:.0f}d · SIGTAP {int(row['DIAS_PERM_SIGTAP'])}d)"),
            ],
        )
    with d3:
        render_dossier_card(
            "Composição Financeira",
            [
                ("Valor Total AIH", format_brl(row["VAL_TOT"])),
                ("Base s/ UTI", format_brl(row["VAL_SEM_UTI"])),
                ("Mediana Estrato", f"{format_brl(row['MEDIANA_CUSTO'])} ({row['RAZAO_CUSTO_MEDIANA']:.1f}x)"),
                ("VAL_SH / VAL_SP", f"{format_brl(row['VAL_SH'])} / {format_brl(row['VAL_SP'])}"),
                ("UTI / UCI", f"{format_brl(row['VAL_UTI_TOTAL'])} ({int(row['UTI_MES_TO'])} diárias)"),
                ("Ref. SIGTAP (Rea/Sol)", f"{format_brl(row['VL_TOTAL_SIGTAP_REA'])} / {format_brl(row['VL_TOTAL_SIGTAP_SOLIC'])}"),
            ],
        )

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    g_left, g_right = st.columns([1.25, 1.0])
    with g_left:
        fig_shap = build_shap_bar_chart(
            shap_json=str(row.get("SHAP_TOP_FACTORS_JSON", "")),
            base_value=float(row.get("SHAP_BASE_VALUE", 0.5)),
            final_score=float(row.get("SCORE_ANOMALIA", 0.0)),
        )
        st.plotly_chart(fig_shap, width="stretch")

    with g_right:
        fig_comp = build_aih_vs_stratum_chart(row)
        st.plotly_chart(fig_comp, width="stretch")
