"""Vista 4 — Benchmarking de Eficiência Hospitalar (Case-Mix Adjusted • CNES)."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from app.components.data_loader import load_hospital_benchmark, load_hospital_proc_benchmark
from app.components.state import fmt_int, get_active_context
from app.components.ui import (
    EFFICIENCY_COLORS,
    PLOTLY_BASE_LAYOUT,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)
from src.utils.formatting import format_brl_compact

ctx = get_active_context()
hosp = load_hospital_benchmark()
hosp_proc = load_hospital_proc_benchmark()

render_page_header(
    eyebrow=f"Eficiência Sistêmica · Case-Mix Adjusted ({ctx['uf']})",
    title="Benchmarking de Eficiência Hospitalar",
    subtitle="Compara hospitais do mesmo porte ajustando pelo mix exato de procedimentos atendidos: Índice de Custo Ajustado (ICA), Permanência Ajustada (IPA) e capacidade UTI CNES.",
)

if hosp.empty:
    st.error("Tabela hospital_benchmark.parquet não encontrada.")
    st.stop()

classes = sorted(hosp["CLASSIFICACAO_EFICIENCIA"].dropna().unique().tolist())

# Single clean toolbar row + popover for classification filter
tb1, tb2 = st.columns([2.6, 1.0])
with tb1:
    min_aihs = st.slider("Volume mínimo de AIHs no período", min_value=10, max_value=500, value=50, step=10)
with tb2:
    st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
    with st.popover("Classificação", icon=":material/tune:", width="stretch"):
        sel_classes = st.multiselect("Classificação de eficiência", options=classes, default=classes)

df_h = hosp[
    hosp["PORTE_HOSPITAL"].isin(ctx["sel_portes"])
    & (hosp["TOTAL_AIHS"] >= min_aihs)
    & hosp["CLASSIFICACAO_EFICIENCIA"].isin(sel_classes or classes)
].copy()

n_hosp_f = len(df_h)
med_ica = float(df_h["INDICE_CUSTO_AJUSTADO"].median()) if not df_h.empty else 0.0
med_ipa = float(df_h["INDICE_PERM_AJUSTADO"].median()) if not df_h.empty else 0.0
n_uti_alert = int(((df_h["OCUPACAO_UTI_MAX_PCT"] > 105) | (df_h["AIHS_UTI_SEM_LEITO"] > 0)).sum()) if not df_h.empty else 0
n_crit_hosp = int((df_h["CLASSIFICACAO_EFICIENCIA"] == "Crítico (Desvio Sistêmico)").sum()) if not df_h.empty else 0

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        label="Hospitais no comparativo",
        value=fmt_int(n_hosp_f),
        pill_text=f"{n_crit_hosp} críticos",
        pill_tone="neg" if n_crit_hosp > 0 else "pos",
        subtext=f"mín. {min_aihs} AIHs",
    )
with k2:
    render_kpi_card(
        label="ICA mediano (custo)",
        value=f"{med_ica:.2f}x" if n_hosp_f else "N/D",
        pill_text="1,00x = padrão",
        pill_tone="pos" if med_ica <= 1.05 else "warn",
        subtext="observado / esperado",
    )
with k3:
    render_kpi_card(
        label="IPA mediano (permanência)",
        value=f"{med_ipa:.2f}x" if n_hosp_f else "N/D",
        pill_text="1,00x = padrão",
        pill_tone="pos" if med_ipa <= 1.05 else "warn",
        subtext="dias ajustados",
    )
with k4:
    render_kpi_card(
        label="Alertas de UTI (CNES)",
        value=fmt_int(n_uti_alert),
        pill_text=">105% ou s/ leito",
        pill_tone="neg" if n_uti_alert > 0 else "pos",
        subtext="diárias vs. leitos CNES",
    )

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

tab_quad, tab_rank, tab_comp = st.tabs([
    "Quadrante ICA × IPA",
    "Ranking & Capacidade UTI",
    "Comparador Direto (Hospital A × B)",
])

with tab_quad:
    render_section_heading(
        "Quadrante de Eficiência Hospitalar (Case-Mix Adjusted)",
        "1,00 representa o custo e a permanência esperados para o mix exato de procedimentos do hospital. O quadrante superior direito concentra desvio conjunto.",
    )
    if df_h.empty:
        st.info("Nenhum hospital atende aos filtros selecionados.")
    else:
        plot_df = df_h.copy()
        plot_df["ICA_PLOT"] = plot_df["INDICE_CUSTO_AJUSTADO"].clip(0.4, 2.5)
        plot_df["IPA_PLOT"] = plot_df["INDICE_PERM_AJUSTADO"].clip(0.4, 2.5)
        fig_q = px.scatter(
            plot_df,
            x="ICA_PLOT",
            y="IPA_PLOT",
            size="VALOR_TOTAL_BRL",
            color="CLASSIFICACAO_EFICIENCIA",
            color_discrete_map=EFFICIENCY_COLORS,
            hover_name="NOME_HOSPITAL",
            hover_data={
                "MUNICIPIO_NOME": True,
                "PORTE_HOSPITAL": True,
                "TOTAL_AIHS": ":,",
                "INDICE_CUSTO_AJUSTADO": ":.2f",
                "INDICE_PERM_AJUSTADO": ":.2f",
                "TAXA_CRITICOS_PCT": ":.2f",
                "VALOR_CRITICO_BRL": ":,.0f",
                "ICA_PLOT": False,
                "IPA_PLOT": False,
            },
            labels={
                "ICA_PLOT": "Índice de Custo Ajustado (Observado / Esperado)",
                "IPA_PLOT": "Índice de Permanência Ajustada (Observado / Esperado)",
                "CLASSIFICACAO_EFICIENCIA": "",
            },
            size_max=42,
        )
        fig_q.add_vline(x=1.0, line_dash="dash", line_color="#64748b", annotation_text="Custo padrão (1,0x)", annotation_font_color="#94a3b8")
        fig_q.add_hline(y=1.0, line_dash="dash", line_color="#64748b", annotation_text="Permanência padrão (1,0x)", annotation_font_color="#94a3b8")
        fig_q.update_layout(
            **PLOTLY_BASE_LAYOUT,
            height=470,
            margin=dict(l=12, r=20, t=22, b=42),
            legend=dict(orientation="h", yanchor="bottom", y=-0.24, xanchor="center", x=0.5, bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_q, width="stretch")

with tab_rank:
    view_mode = st.segmented_control(
        "Visão da tabela",
        options=["ranking", "uti"],
        default="ranking",
        format_func=lambda m: "Ranking por Valor sob Risco Crítico" if m == "ranking" else "Alertas de Capacidade UTI (CNES × SIH)",
        label_visibility="collapsed",
    )
    if not view_mode:
        view_mode = "ranking"

    if view_mode == "ranking":
        rank_df = df_h[
            [
                "NOME_HOSPITAL", "MUNICIPIO_NOME", "PORTE_HOSPITAL", "TOTAL_AIHS",
                "INDICE_CUSTO_AJUSTADO", "INDICE_PERM_AJUSTADO", "TAXA_CRITICOS_PCT",
                "VALOR_CRITICO_BRL", "CLASSIFICACAO_EFICIENCIA",
            ]
        ].rename(
            columns={
                "NOME_HOSPITAL": "Hospital",
                "MUNICIPIO_NOME": "Município",
                "PORTE_HOSPITAL": "Porte",
                "TOTAL_AIHS": "AIHs",
                "INDICE_CUSTO_AJUSTADO": "ICA",
                "INDICE_PERM_AJUSTADO": "IPA",
                "TAXA_CRITICOS_PCT": "% Críticas",
                "VALOR_CRITICO_BRL": "Valor Crítico (R$)",
                "CLASSIFICACAO_EFICIENCIA": "Classificação",
            }
        )
        h_l, h_r = st.columns([3.0, 1.0])
        with h_l:
            render_section_heading(
                f"Ranking de Hospitais ({fmt_int(len(rank_df))} estabelecimentos)",
                "Ordenado por exposição financeira em AIHs críticas e índices ajustados pelo case-mix.",
            )
        with h_r:
            st.download_button(
                label="Exportar CSV",
                icon=":material/download:",
                data=rank_df.to_csv(index=False, sep=";").encode("utf-8-sig"),
                file_name=f"benchmark_hospitais_{ctx['uf']}.csv",
                mime="text/csv",
                width="stretch",
            )
        st.dataframe(rank_df, width="stretch", hide_index=True, height=430)
    else:
        uti_alerts = hosp[
            (hosp["OCUPACAO_UTI_MAX_PCT"] > 100.0) | (hosp["AIHS_UTI_SEM_LEITO"] > 0)
        ].sort_values(["AIHS_UTI_SEM_LEITO", "OCUPACAO_UTI_MAX_PCT"], ascending=[False, False])
        if uti_alerts.empty:
            st.success("Nenhum hospital excedeu 100% da capacidade cadastrada de leitos de UTI SUS no CNES.")
        else:
            uti_export = uti_alerts[
                [
                    "CNES", "NOME_HOSPITAL", "MUNICIPIO_NOME", "LEITOS_UTI_SUS",
                    "DIARIAS_UTI_TOTAL", "OCUPACAO_UTI_MAX_PCT", "AIHS_UTI_SEM_LEITO",
                ]
            ].rename(
                columns={
                    "NOME_HOSPITAL": "Hospital",
                    "MUNICIPIO_NOME": "Município",
                    "LEITOS_UTI_SUS": "Leitos UTI CNES",
                    "DIARIAS_UTI_TOTAL": "Diárias UTI (período)",
                    "OCUPACAO_UTI_MAX_PCT": "Pico Ocupação UTI (%)",
                    "AIHS_UTI_SEM_LEITO": "AIHs UTI s/ Leito",
                }
            )
            h_l, h_r = st.columns([3.0, 1.0])
            with h_l:
                render_section_heading(
                    f"Raio-X de Capacidade UTI ({fmt_int(len(uti_export))} alertas)",
                    "Hospitais faturando diárias de UTI acima da capacidade física cadastrada ou sem leitos de UTI SUS no CNES.",
                )
            with h_r:
                st.download_button(
                    label="Exportar CSV",
                    icon=":material/download:",
                    data=uti_export.to_csv(index=False, sep=";").encode("utf-8-sig"),
                    file_name=f"alertas_uti_cnes_{ctx['uf']}.csv",
                    mime="text/csv",
                    width="stretch",
                )
            st.dataframe(uti_export, width="stretch", hide_index=True, height=430)

with tab_comp:
    if hosp_proc.empty or len(hosp) < 2:
        st.info("Base de procedimentos por hospital indisponível para comparação direta.")
    else:
        hosp_names = sorted(hosp_proc["NOME_HOSPITAL"].dropna().unique().tolist())
        col_ha, col_hb = st.columns(2)
        with col_ha:
            hosp_a = st.selectbox("Hospital A", hosp_names, index=0)
        with col_hb:
            hosp_b = st.selectbox("Hospital B", hosp_names, index=min(1, len(hosp_names) - 1))

        if hosp_a == hosp_b:
            st.info("Selecione dois hospitais diferentes para comparar os mesmos procedimentos lado a lado.")
        else:
            pa = hosp_proc[hosp_proc["NOME_HOSPITAL"] == hosp_a]
            pb = hosp_proc[hosp_proc["NOME_HOSPITAL"] == hosp_b]
            common = pa.merge(pb, on=["PROC_REA", "NO_PROCEDIMENTO_REA"], suffixes=("_A", "_B"))
            if common.empty:
                st.info("Esses dois hospitais não possuem procedimentos em comum com pelo menos 5 AIHs cada no período.")
            else:
                common["DIFF_CUSTO_PCT"] = (
                    (common["CUSTO_MEDIO_SEM_UTI_A"] - common["CUSTO_MEDIO_SEM_UTI_B"])
                    / common["CUSTO_MEDIO_SEM_UTI_B"].clip(lower=1.0)
                    * 100.0
                ).round(1)
                common = common.sort_values("AIHS_A", ascending=False)

                avg_diff_cost = float(common["DIFF_CUSTO_PCT"].mean())
                avg_diff_days = float((common["DIAS_MEDIOS_A"] - common["DIAS_MEDIOS_B"]).mean())
                vol_common = int(common["AIHS_A"].sum() + common["AIHS_B"].sum())

                m1, m2, m3 = st.columns(3)
                with m1:
                    render_kpi_card(
                        label="Procedimentos em comum",
                        value=fmt_int(len(common)),
                        pill_text=f"{fmt_int(vol_common)} AIHs",
                        pill_tone="neutral",
                        subtext="mín. 5 AIHs em cada",
                    )
                with m2:
                    render_kpi_card(
                        label="Diferença média de custo (A vs B)",
                        value=f"{avg_diff_cost:+.1f}%",
                        pill_text="A mais caro" if avg_diff_cost > 5 else ("A mais econômico" if avg_diff_cost < -5 else "Equivalente"),
                        pill_tone="neg" if avg_diff_cost > 5 else ("pos" if avg_diff_cost < -5 else "neutral"),
                        subtext="base sem UTI",
                    )
                with m3:
                    render_kpi_card(
                        label="Diferença média de permanência",
                        value=f"{avg_diff_days:+.1f} dias",
                        pill_text="A vs. B",
                        pill_tone="warn" if abs(avg_diff_days) >= 1.5 else "neutral",
                        subtext="mesmo mix clínico",
                    )

                st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
                st.dataframe(
                    common[
                        [
                            "PROC_REA", "NO_PROCEDIMENTO_REA",
                            "AIHS_A", "CUSTO_MEDIO_SEM_UTI_A", "DIAS_MEDIOS_A",
                            "AIHS_B", "CUSTO_MEDIO_SEM_UTI_B", "DIAS_MEDIOS_B",
                            "DIFF_CUSTO_PCT",
                        ]
                    ].rename(
                        columns={
                            "PROC_REA": "Código",
                            "NO_PROCEDIMENTO_REA": "Procedimento",
                            "AIHS_A": "AIHs (A)",
                            "CUSTO_MEDIO_SEM_UTI_A": "Custo Médio A (R$)",
                            "DIAS_MEDIOS_A": "Dias Médios A",
                            "AIHS_B": "AIHs (B)",
                            "CUSTO_MEDIO_SEM_UTI_B": "Custo Médio B (R$)",
                            "DIAS_MEDIOS_B": "Dias Médios B",
                            "DIFF_CUSTO_PCT": "Dif. Custo A vs B (%)",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                    height=380,
                )
