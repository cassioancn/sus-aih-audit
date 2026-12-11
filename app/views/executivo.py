"""Vista 1 — Visão Executiva de Auditoria AIH-SUS."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components.data_loader import (
    load_hospital_benchmark,
    load_monthly_summary,
    load_municipality_summary,
    load_score_distribution,
)
from app.components.state import fmt_int, get_active_context
from app.components.ui import (
    PLOTLY_BASE_LAYOUT,
    SEVERITY_COLORS,
    render_executive_brief,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)
from src.utils.formatting import format_brl_compact, format_competencia

ctx = get_active_context()
meta = ctx["meta"]
monthly = load_monthly_summary()
hosp = load_hospital_benchmark()
muni = load_municipality_summary()
hist = load_score_distribution()

if not meta or monthly.empty:
    st.error("Camada Gold não encontrada. Execute `python -m src.cli --uf RS --months 3` para gerar os dados.")
    st.stop()

uf = ctx["uf"]
df_f = monthly[
    monthly["COMPETENCIA"].isin(ctx["sel_comps"])
    & monthly["PORTE_HOSPITAL"].isin(ctx["sel_portes"])
].copy()

render_page_header(
    eyebrow=f"Auditoria Hospitalar · Rio Grande do Sul ({uf}) · {ctx['comps_fmt']}",
    title="Visão Executiva de Anomalias em AIHs",
    subtitle="Monitoramento de contas hospitalares SIH-SUS com normalização intra-estrato (Procedimento × Porte CNES × UTI), regras SIGTAP e explicabilidade TreeSHAP.",
)

total_aihs = int(df_f["AIHS"].sum())
total_brl = float(df_f["VALOR_TOTAL_BRL"].sum())
crit_df = df_f[df_f["SEVERIDADE"] == "Crítico"]
crit_aihs = int(crit_df["AIHS"].sum())
crit_brl = float(crit_df["VALOR_TOTAL_BRL"].sum())
crit_pct = (crit_aihs / max(total_aihs, 1)) * 100.0
excesso_brl = float(df_f["EXCESSO_CUSTO_BRL"].sum())
upcoding_n = int(df_f["UPCODING_COUNT"].sum())
upcoding_brl = float(df_f["GANHO_UPCODING_BRL"].sum())
hosp_crit = int((hosp["CLASSIFICACAO_EFICIENCIA"] == "Crítico (Desvio Sistêmico)").sum()) if not hosp.empty else 0

# 4 clean, strictly equal-height KPI cards
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        label="AIHs auditadas no recorte",
        value=fmt_int(total_aihs),
        pill_text=format_brl_compact(total_brl),
        pill_tone="neutral",
        subtext="volume faturado SUS",
    )
with k2:
    render_kpi_card(
        label="AIHs críticas (score ≥ 0,90)",
        value=fmt_int(crit_aihs),
        pill_text=f"{crit_pct:.2f}% do volume",
        pill_tone="neg" if crit_pct >= 1.0 else "warn",
        subtext="prioridade máxima",
    )
with k3:
    render_kpi_card(
        label="Valor em AIHs críticas",
        value=format_brl_compact(crit_brl),
        pill_text=f"{(crit_brl / max(total_brl, 1.0)) * 100:.1f}% do gasto",
        pill_tone="neg",
        subtext=f"excesso: {format_brl_compact(excesso_brl)}",
    )
with k4:
    render_kpi_card(
        label="Suspeitas de upcoding",
        value=fmt_int(upcoding_n),
        pill_text=f"+{format_brl_compact(upcoding_brl)}",
        pill_tone="warn" if upcoding_n > 0 else "pos",
        subtext="diferença tabela SIGTAP",
    )

# Executive synthesis strip
tipo_agg = (
    df_f[df_f["SEVERIDADE"].isin(["Crítico", "Alto"])]
    .groupby("TIPO_ANOMALIA_PRINCIPAL", as_index=False)
    .agg(AIHS=("AIHS", "sum"), VALOR_TOTAL_BRL=("VALOR_TOTAL_BRL", "sum"))
    .sort_values("AIHS", ascending=False)
)
top_tipo_str = (
    f"**{tipo_agg.iloc[0]['TIPO_ANOMALIA_PRINCIPAL']}** lidera os alertas críticos/altos com "
    f"**{fmt_int(tipo_agg.iloc[0]['AIHS'])} AIHs** ({format_brl_compact(tipo_agg.iloc[0]['VALOR_TOTAL_BRL'])})."
    if not tipo_agg.empty
    else "Nenhuma anomalia crítica ou alta no recorte atual."
)
top_muni_str = (
    f"**{muni.iloc[0]['MUNICIPIO_NOME']}** concentra o maior volume financeiro em AIHs críticas "
    f"(**{format_brl_compact(muni.iloc[0]['VALOR_CRITICO_BRL'])}**, taxa crítica de **{muni.iloc[0]['TAXA_CRITICOS_PCT']:.2f}%**)."
    if not muni.empty
    else ""
)

brief_bullets = [
    f"**Foco da Auditoria:** Apenas **{crit_pct:.2f}%** das contas concentram **{format_brl_compact(crit_brl)}** em risco crítico — permitindo priorização cirúrgica em vez de amostragem aleatória.",
    f"**Tipologia Predominante:** {top_tipo_str}",
    f"**Comportamento Sistêmico:** **{hosp_crit} hospitais** operam em desvio sistêmico de custo/permanência no benchmark ajustado por case-mix. {top_muni_str}".strip(),
]
render_executive_brief("Síntese Executiva", brief_bullets)

tab_risk, tab_geo, tab_porte = st.tabs([
    "Distribuição & Tipologias",
    "Evolução & Território",
    "Risco por Porte CNES",
])

with tab_risk:
    col_g1, col_g2 = st.columns([1.15, 1.0])
    with col_g1:
        if not hist.empty:
            fig_hist = go.Figure(
                go.Bar(
                    x=(hist["bin_start"] + hist["bin_end"]) / 2.0,
                    y=hist["count"],
                    marker=dict(
                        color=[
                            SEVERITY_COLORS["Crítico"]
                            if b >= 0.90
                            else (
                                SEVERITY_COLORS["Alto"]
                                if b >= 0.75
                                else (SEVERITY_COLORS["Moderado"] if b >= 0.60 else "#38bdf8")
                            )
                            for b in hist["bin_start"]
                        ],
                        line=dict(width=0),
                    ),
                    hovertemplate="Score: <b>%{x:.2f}</b><br>AIHs: <b>%{y:,}</b><extra></extra>",
                )
            )
            fig_hist.add_vline(x=0.60, line_dash="dot", line_color="#f59e0b", annotation_text="Moderado (0,60)", annotation_font_color="#fbbf24")
            fig_hist.add_vline(x=0.75, line_dash="dot", line_color="#f97316", annotation_text="Alto (0,75)", annotation_font_color="#fb923c")
            fig_hist.add_vline(x=0.90, line_dash="dash", line_color="#f43f5e", annotation_text="Crítico (0,90)", annotation_font_color="#fb7185")
            fig_hist.update_layout(
                **PLOTLY_BASE_LAYOUT,
                title="Distribuição do Score Híbrido de Anomalia (0 a 1)",
                xaxis_title="Score final de anomalia",
                yaxis_title="Quantidade de AIHs",
                height=390,
                margin=dict(l=12, r=18, t=48, b=38),
            )
            st.plotly_chart(fig_hist, width="stretch")

    with col_g2:
        if not tipo_agg.empty:
            plot_tipo = tipo_agg.sort_values("AIHS", ascending=True)
            fig_tipo = px.bar(
                plot_tipo,
                x="AIHS",
                y="TIPO_ANOMALIA_PRINCIPAL",
                orientation="h",
                text=plot_tipo["AIHS"].map(fmt_int),
                color="VALOR_TOTAL_BRL",
                color_continuous_scale=["#0284c7", "#f59e0b", "#f43f5e"],
                title="Focos de Risco Crítico e Alto por Tipologia",
                labels={"AIHS": "AIHs críticas/altas", "TIPO_ANOMALIA_PRINCIPAL": "", "VALOR_TOTAL_BRL": "Valor (R$)"},
            )
            fig_tipo.update_traces(textposition="outside", textfont=dict(color="#e2e8f0", size=11))
            fig_tipo.update_layout(
                **PLOTLY_BASE_LAYOUT,
                height=390,
                margin=dict(l=12, r=52, t=48, b=38),
                coloraxis_showscale=False,
            )
            fig_tipo.update_yaxes(showgrid=False)
            st.plotly_chart(fig_tipo, width="stretch")

with tab_geo:
    col_g3, col_g4 = st.columns([1.0, 1.2])
    with col_g3:
        evol = df_f.groupby(["COMPETENCIA", "SEVERIDADE"], as_index=False)["AIHS"].sum()
        evol["Competência"] = evol["COMPETENCIA"].apply(format_competencia)
        fig_evol = px.bar(
            evol,
            x="Competência",
            y="AIHS",
            color="SEVERIDADE",
            color_discrete_map=SEVERITY_COLORS,
            category_orders={"SEVERIDADE": ["Regular", "Moderado", "Alto", "Crítico"]},
            barmode="stack",
            title="Evolução Mensal por Severidade",
            labels={"AIHS": "Quantidade de AIHs", "SEVERIDADE": ""},
        )
        fig_evol.update_layout(
            **PLOTLY_BASE_LAYOUT,
            height=390,
            margin=dict(l=12, r=14, t=48, b=38),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        )
        fig_evol.update_xaxes(showgrid=False)
        st.plotly_chart(fig_evol, width="stretch")

    with col_g4:
        if not muni.empty:
            top_m = muni.head(12).iloc[::-1]
            fig_m = px.bar(
                top_m,
                x="VALOR_CRITICO_BRL",
                y="MUNICIPIO_NOME",
                orientation="h",
                color="TAXA_CRITICOS_PCT",
                color_continuous_scale=["#0c4a6e", "#f59e0b", "#f43f5e"],
                text=[format_brl_compact(v) for v in top_m["VALOR_CRITICO_BRL"]],
                title="Top 12 Municípios por Valor em AIHs Críticas",
                labels={"VALOR_CRITICO_BRL": "Valor em AIHs críticas (R$)", "MUNICIPIO_NOME": "", "TAXA_CRITICOS_PCT": "% Críticas"},
            )
            fig_m.update_traces(textposition="outside", textfont=dict(color="#e2e8f0", size=11))
            fig_m.update_layout(
                **PLOTLY_BASE_LAYOUT,
                height=390,
                margin=dict(l=12, r=64, t=48, b=38),
                coloraxis_showscale=False,
            )
            fig_m.update_yaxes(showgrid=False)
            st.plotly_chart(fig_m, width="stretch")

with tab_porte:
    porte_tbl = (
        df_f.groupby("PORTE_HOSPITAL", as_index=False)
        .agg(
            AIHs=("AIHS", "sum"),
            Valor_Total=("VALOR_TOTAL_BRL", "sum"),
            Excesso_Custo=("EXCESSO_CUSTO_BRL", "sum"),
            Upcoding=("UPCODING_COUNT", "sum"),
            CID_Incomp=("CID_INCOMP_COUNT", "sum"),
            UTI_Sem_Leito=("UTI_SEM_LEITO_COUNT", "sum"),
        )
    )
    crit_by_porte = crit_df.groupby("PORTE_HOSPITAL", as_index=False)["AIHS"].sum().rename(columns={"AIHS": "AIHs_Criticas"})
    porte_tbl = porte_tbl.merge(crit_by_porte, on="PORTE_HOSPITAL", how="left").fillna(0)
    porte_tbl["Taxa_Criticos_%"] = (porte_tbl["AIHs_Criticas"] / porte_tbl["AIHs"].clip(lower=1) * 100.0).round(2)
    porte_export = porte_tbl.rename(
        columns={
            "PORTE_HOSPITAL": "Porte Hospitalar",
            "Valor_Total": "Valor Total (R$)",
            "Excesso_Custo": "Excesso vs Mediana (R$)",
            "AIHs_Criticas": "AIHs Críticas",
            "Taxa_Criticos_%": "% Críticas",
            "CID_Incomp": "CID Incompatível",
            "UTI_Sem_Leito": "UTI s/ Leito CNES",
        }
    )

    h_l, h_r = st.columns([3.0, 1.0])
    with h_l:
        render_section_heading(
            "Distribuição de Risco por Porte Hospitalar (CNES)",
            "Consolidação de volume faturado, excesso frente à mediana do estrato e alertas regulatórios por porte.",
        )
    with h_r:
        st.download_button(
            label="Exportar CSV",
            icon=":material/download:",
            data=porte_export.to_csv(index=False, sep=";").encode("utf-8-sig"),
            file_name=f"resumo_porte_aih_{uf}.csv",
            mime="text/csv",
            width="stretch",
        )

    st.dataframe(porte_export, width="stretch", hide_index=True)
