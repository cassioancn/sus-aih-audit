"""Minimalist editorial Plotly charts for SHAP explanations and AIH stratum comparison."""

from __future__ import annotations

import json
from typing import Dict, List

import pandas as pd
import plotly.graph_objects as go

from app.components.ui import PLOTLY_BASE_LAYOUT


def build_shap_bar_chart(shap_json: str, base_value: float, final_score: float) -> go.Figure:
    """Gráfico de contribuições SHAP da AIH selecionada (coral = eleva risco, ciano = reduz risco)."""
    try:
        factors: List[Dict] = json.loads(shap_json) if shap_json else []
    except Exception:
        factors = []

    if not factors:
        fig = go.Figure()
        fig.update_layout(
            **PLOTLY_BASE_LAYOUT,
            title="Contribuições SHAP indisponíveis para esta AIH",
            height=300,
        )
        return fig

    df = pd.DataFrame(factors).iloc[::-1]
    colors = ["#f43f5e" if v > 0 else "#38bdf8" for v in df["shap_value"]]
    hover_text = [
        f"<b>{r['label']}</b><br>Valor observado: {r['feature_value']:.2f}<br>Impacto SHAP no score: {r['shap_value']:+.4f}"
        for _, r in df.iterrows()
    ]

    fig = go.Figure(
        go.Bar(
            x=df["shap_value"],
            y=df["label"],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:+.3f}" for v in df["shap_value"]],
            textposition="outside",
            textfont=dict(color="#e2e8f0", size=11),
            hovertext=hover_text,
            hoverinfo="text",
        )
    )
    fig.add_vline(x=0, line_width=1.4, line_color="#64748b")
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=f"Decomposição TreeSHAP (Base {base_value:.2f} → Score {final_score:.2f})",
        xaxis_title="Impacto na pontuação de anomalia (SHAP)",
        yaxis_title="",
        height=360,
        margin=dict(l=12, r=48, t=48, b=38),
    )
    fig.update_yaxes(showgrid=False)
    return fig


def build_aih_vs_stratum_chart(row: pd.Series) -> go.Figure:
    """Compara o valor base sem UTI e os dias de permanência da AIH contra a Mediana e P90/P95 do mesmo estrato."""
    fig = go.Figure()

    categories = ["Custo Base s/ UTI (R$)", "Dias de Permanência"]
    obs_vals = [float(row.get("VAL_SEM_UTI", 0.0)), float(row.get("DIAS_PERM", 0.0))]
    med_vals = [float(row.get("MEDIANA_CUSTO", 0.0)), float(row.get("MEDIANA_DIAS", 0.0))]
    p90_vals = [float(row.get("P90_CUSTO", 0.0)), float(row.get("P95_DIAS", 0.0))]

    obs_ratio = [o / max(m, 1.0) for o, m in zip(obs_vals, med_vals)]
    p90_ratio = [p / max(m, 1.0) for p, m in zip(p90_vals, med_vals)]

    fig.add_trace(
        go.Bar(
            name="Mediana do estrato (1,0x)",
            x=categories,
            y=[1.0, 1.0],
            marker_color="#10b981",
            text=[f"R$ {med_vals[0]:,.0f}".replace(",", "."), f"{med_vals[1]:.0f} d"],
            textposition="auto",
            textfont=dict(color="#080d1a", weight="bold"),
        )
    )
    fig.add_trace(
        go.Bar(
            name="Referência P90 / P95",
            x=categories,
            y=p90_ratio,
            marker_color="#f59e0b",
            text=[f"R$ {p90_vals[0]:,.0f}".replace(",", "."), f"{p90_vals[1]:.0f} d"],
            textposition="auto",
            textfont=dict(color="#080d1a", weight="bold"),
        )
    )
    fig.add_trace(
        go.Bar(
            name="AIH auditada",
            x=categories,
            y=obs_ratio,
            marker_color="#f43f5e",
            text=[
                f"R$ {obs_vals[0]:,.0f} ({obs_ratio[0]:.1f}x)".replace(",", "."),
                f"{obs_vals[1]:.0f} d ({obs_ratio[1]:.1f}x)",
            ],
            textposition="auto",
            textfont=dict(color="#f8fafc", weight="bold"),
        )
    )
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        barmode="group",
        title="AIH vs. Padrão do Mesmo Procedimento & Porte",
        yaxis_title="Múltiplo da mediana (x)",
        height=360,
        margin=dict(l=12, r=14, t=48, b=38),
        legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5, bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(showgrid=False)
    return fig
