"""Vista 5 — Validação Científica (Sem Labels de Fraude) & Arquitetura Técnica."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components.state import fmt_int, get_active_context
from app.components.ui import (
    PLOTLY_BASE_LAYOUT,
    render_executive_brief,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)

ctx = get_active_context()
meta = ctx["meta"]

render_page_header(
    eyebrow="Governança de Modelo · Validação Sem Labels de Fraude",
    title="Validação Científica & Metodologia",
    subtitle="Evidência empírica de que a normalização intra-estrato captura anomalias operacionais reais sem disparar falsos positivos em cirurgias cardíacas, OPME ou UTI legítima.",
)

if not meta:
    st.error("Metadados de validação não encontrados.")
    st.stop()

val = meta.get("validation", {})
syn = val.get("synthetic_benchmark", {})
afp = val.get("anti_false_positive", {})
tmp = val.get("temporal_stability", {})
shap_meta = meta.get("shap_meta", {})

naive_fpr = float(afp.get("naive_false_alarm_rate_pct", 0.0))
hybrid_fpr = float(afp.get("hybrid_false_alarm_rate_pct", 0.0))
fpr_delta = hybrid_fpr - naive_fpr
r2_val = float(shap_meta.get("surrogate_r2", 0.0))
spearman_val = tmp.get("hospital_risk_spearman")

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        label="Falso alarme (IsoForest ingênuo)",
        value=f"{naive_fpr:.1f}%",
        pill_text="VAL_TOT bruto",
        pill_tone="neg",
        subtext="contas caras legítimas",
    )
with k2:
    render_kpi_card(
        label="Falso alarme (modelo híbrido)",
        value=f"{hybrid_fpr:.1f}%",
        pill_text=f"{fpr_delta:+.1f} p.p.",
        pill_tone="pos",
        subtext="normalizado intra-estrato",
    )
with k3:
    render_kpi_card(
        label="Fidelidade TreeSHAP (R²)",
        value=f"{r2_val:.4f}",
        pill_text="Surrogate LGBM",
        pill_tone="pos" if r2_val >= 0.95 else "neutral",
        subtext="explicabilidade fiel",
    )
with k4:
    render_kpi_card(
        label="Estabilidade temporal (Spearman)",
        value=f"{spearman_val:.3f}" if spearman_val is not None else "N/D",
        pill_text="Ranking hospitais",
        pill_tone="pos" if (spearman_val or 0) >= 0.6 else "neutral",
        subtext="entre meses analisados",
    )

render_executive_brief(
    "Prova Científica de Robustez",
    [
        f"**Zero Falsos Positivos Óbvios:** Em **{fmt_int(afp.get('n_legit_expensive_aihs', 0))} contas caras legítimas** (UTI ≥ 7d / alta complexidade dentro do padrão do procedimento), o Isolation Forest ingênuo gera **{naive_fpr:.1f}%** de falso alarme contra **{hybrid_fpr:.1f}%** do modelo híbrido normalizado.",
        f"**Alta Detecção no Benchmark Sintético:** Sobre **{fmt_int(syn.get('injected_anomalies', 0))} anomalias injetadas** em {fmt_int(syn.get('sample_size', 0))} AIHs, o modelo híbrido atinge **ROC-AUC de {syn.get('hybrid_roc_auc', 0) * 100:.1f}%** e **Recall @ Top 5% de {syn.get('hybrid_recall_top5_pct', 0):.1f}%** (vs. {syn.get('naive_recall_top5_pct', 0):.1f}% no modelo ingênuo).",
    ],
    accent="#10b981",
)

tab_afp, tab_shap, tab_arch = st.tabs([
    "Prova Anti-Falso-Positivo & Benchmark",
    "Recall por Tipologia & SHAP Global",
    "Arquitetura & Transferibilidade",
])

with tab_afp:
    col_v1, col_v2 = st.columns(2)
    with col_v1:
        comp_afp = pd.DataFrame({
            "Grupo": [
                f"Contas Caras Legítimas<br>(n={fmt_int(afp.get('n_legit_expensive_aihs', 0))})",
                f"Cirurgia Cardíaca / Transplante<br>(n={fmt_int(afp.get('n_legit_cardio_transplant', 0))})",
            ],
            "Ingênuo": [naive_fpr, float(afp.get("naive_cardio_false_alarm_pct", 0.0))],
            "Híbrido": [hybrid_fpr, float(afp.get("hybrid_cardio_false_alarm_pct", 0.0))],
        })
        fig_afp = go.Figure()
        fig_afp.add_trace(
            go.Bar(
                name="Isolation Forest ingênuo (bruto)",
                x=comp_afp["Grupo"],
                y=comp_afp["Ingênuo"],
                marker_color="#f43f5e",
                text=[f"{v:.1f}%" for v in comp_afp["Ingênuo"]],
                textposition="outside",
                textfont=dict(color="#fda4af"),
            )
        )
        fig_afp.add_trace(
            go.Bar(
                name="Modelo híbrido normalizado",
                x=comp_afp["Grupo"],
                y=comp_afp["Híbrido"],
                marker_color="#10b981",
                text=[f"{v:.1f}%" for v in comp_afp["Híbrido"]],
                textposition="outside",
                textfont=dict(color="#6ee7b7"),
            )
        )
        fig_afp.update_layout(
            **PLOTLY_BASE_LAYOUT,
            barmode="group",
            title="Falso Alarme (%) em Contas Caras Legítimas — Menor é Melhor",
            yaxis_title="% sinalizadas no Top 5%",
            yaxis_range=[0, max(50.0, float(comp_afp["Ingênuo"].max()) * 1.2)],
            height=385,
            margin=dict(l=12, r=14, t=48, b=38),
            legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5, bgcolor="rgba(0,0,0,0)"),
        )
        fig_afp.update_xaxes(showgrid=False)
        st.plotly_chart(fig_afp, width="stretch")

    with col_v2:
        comp_syn = pd.DataFrame({
            "Métrica": ["ROC-AUC", "PR-AUC", "Recall @ Top 5%"],
            "Ingênuo": [
                syn.get("naive_roc_auc", 0) * 100.0,
                syn.get("naive_pr_auc", 0) * 100.0,
                syn.get("naive_recall_top5_pct", 0),
            ],
            "Híbrido": [
                syn.get("hybrid_roc_auc", 0) * 100.0,
                syn.get("hybrid_pr_auc", 0) * 100.0,
                syn.get("hybrid_recall_top5_pct", 0),
            ],
        })
        fig_syn = go.Figure()
        fig_syn.add_trace(
            go.Bar(
                name="Isolation Forest ingênuo",
                x=comp_syn["Métrica"],
                y=comp_syn["Ingênuo"],
                marker_color="#64748b",
                text=[f"{v:.1f}%" for v in comp_syn["Ingênuo"]],
                textposition="outside",
                textfont=dict(color="#cbd5e1"),
            )
        )
        fig_syn.add_trace(
            go.Bar(
                name="Modelo híbrido normalizado",
                x=comp_syn["Métrica"],
                y=comp_syn["Híbrido"],
                marker_color="#38bdf8",
                text=[f"{v:.1f}%" for v in comp_syn["Híbrido"]],
                textposition="outside",
                textfont=dict(color="#7dd3fc"),
            )
        )
        fig_syn.update_layout(
            **PLOTLY_BASE_LAYOUT,
            barmode="group",
            title=f"Benchmark Sintético ({fmt_int(syn.get('injected_anomalies', 0))} anomalias injetadas) — Maior é Melhor",
            yaxis_title="Desempenho (%)",
            yaxis_range=[0, 112],
            height=385,
            margin=dict(l=12, r=14, t=48, b=38),
            legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5, bgcolor="rgba(0,0,0,0)"),
        )
        fig_syn.update_xaxes(showgrid=False)
        st.plotly_chart(fig_syn, width="stretch")

with tab_shap:
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        r_by_type = syn.get("recall_by_type_top5_pct", {})
        if r_by_type:
            df_rt = pd.DataFrame([{"Tipologia": k, "Recall (%)": v} for k, v in r_by_type.items()]).sort_values("Recall (%)")
            fig_rt = px.bar(
                df_rt,
                x="Recall (%)",
                y="Tipologia",
                orientation="h",
                text=[f"{v:.1f}%" for v in df_rt["Recall (%)"]],
                color="Recall (%)",
                color_continuous_scale=["#0c4a6e", "#0ea5e9", "#10b981"],
                range_x=[0, 114],
                title="Recall @ Top 5% por Tipologia de Anomalia Injetada",
                labels={"Tipologia": ""},
            )
            fig_rt.update_traces(textposition="outside", textfont=dict(color="#e2e8f0", size=11))
            fig_rt.update_layout(
                **PLOTLY_BASE_LAYOUT,
                height=385,
                coloraxis_showscale=False,
                margin=dict(l=12, r=32, t=48, b=36),
            )
            fig_rt.update_yaxes(showgrid=False)
            st.plotly_chart(fig_rt, width="stretch")

    with col_r2:
        imp = shap_meta.get("global_feature_importance", [])
        if imp:
            df_imp = pd.DataFrame(imp[:12]).iloc[::-1]
            fig_imp = px.bar(
                df_imp,
                x="mean_abs_shap",
                y="label",
                orientation="h",
                color="mean_abs_shap",
                color_continuous_scale=["#0c4a6e", "#38bdf8"],
                title="Importância Global das Variáveis (Mean |SHAP|)",
                labels={"mean_abs_shap": "Impacto médio absoluto (|SHAP|)", "label": ""},
            )
            fig_imp.update_layout(
                **PLOTLY_BASE_LAYOUT,
                height=385,
                coloraxis_showscale=False,
                margin=dict(l=12, r=24, t=48, b=36),
            )
            fig_imp.update_yaxes(showgrid=False)
            st.plotly_chart(fig_imp, width="stretch")

with tab_arch:
    c_a1, c_a2 = st.columns(2)
    with c_a1:
        render_section_heading(
            "Arquitetura em 4 Camadas (DATASUS → TreeSHAP)",
            "Por que não basta rodar um Isolation Forest diretamente sobre o valor da conta.",
        )
        st.markdown(
            """
            1. **Normalização Robusta Intra-Estrato (Mediana/MAD):** Custos sem UTI (`VAL_SEM_UTI`) e tempo de internação (`DIAS_PERM`) são padronizados dentro de cada grupo `PROC_REA × Porte CNES × Uso de UTI`, com fallback hierárquico quando o estrato tem poucos casos.
            2. **Regras Regulatórias Oficiais (SIGTAP + CNES):** Validação determinística de incompatibilidade `PROC_REA × CID-10`, trocas de procedimento com ganho financeiro (`PROC_SOLIC → PROC_REA`) e diárias de UTI frente aos leitos físicos cadastrados no CNES.
            3. **Ensemble Não-Supervisionado + Score Híbrido:** Combina `Isolation Forest`, `Local Outlier Factor` e escore estatístico robusto com os sinais regulatórios em uma escala calibrada de `0` a `1`.
            4. **Explicabilidade Auditável (TreeSHAP):** Modelo surrogate `LightGBM` com alta fidelidade gera contribuições SHAP por conta e parecer textual em português para cada AIH priorizada.
            """
        )
    with c_a2:
        render_section_heading(
            "Transferibilidade para o Setor Privado",
            "A mesma espinha dorsal de engenharia de features e explicabilidade resolve problemas equivalentes em outros segmentos.",
        )
        st.markdown(
            """
            - **Operadoras de Saúde (TISS/TUSS):** Auditoria de guias de internação, uso de OPME e sinistros fora da curva normalizados por prestador, tabela TUSS e porte hospitalar.
            - **Auditoria de Fornecedores & Procurement:** Detecção de notas fiscais superfaturadas normalizadas por categoria de insumo, região e porte do fornecedor.
            - **Varejo & Prevenção a Perdas:** Sinalização de descontos, devoluções ou cancelamentos anômalos normalizados por loja, departamento e perfil de ticket médio.
            """
        )
