import json
import pandas as pd

from app.components.shap_plots import build_aih_vs_stratum_chart, build_shap_bar_chart
from src.utils.formatting import format_brl, format_brl_compact, format_competencia


def test_formatting_helpers():
    assert format_brl(1234.5) == "R$ 1.234,50"
    assert format_brl_compact(2_500_000) == "R$ 2,50 mi"
    assert format_competencia("202609") == "Set/2026"


def test_plotly_charts_build_cleanly():
    shap_json = json.dumps([
        {"feature": "Z_CUSTO", "label": "Desvio de custo sem UTI", "shap_value": 0.24, "feature_value": 4.2},
        {"feature": "DELTA_VALOR_UPCODING", "label": "Upcoding", "shap_value": 0.15, "feature_value": 1500.0},
        {"feature": "Z_DIAS", "label": "Permanência", "shap_value": -0.04, "feature_value": -0.5},
    ])
    fig1 = build_shap_bar_chart(shap_json, base_value=0.50, final_score=0.92)
    assert len(fig1.data) == 1

    row = pd.Series({
        "VAL_SEM_UTI": 4500.0,
        "MEDIANA_CUSTO": 1200.0,
        "P90_CUSTO": 2100.0,
        "DIAS_PERM": 12,
        "MEDIANA_DIAS": 4,
        "P95_DIAS": 9,
    })
    fig2 = build_aih_vs_stratum_chart(row)
    assert len(fig2.data) == 3


def test_streamlit_navigation_and_views_render_without_exceptions():
    import pytest
    from streamlit.testing.v1 import AppTest
    from src.config import GOLD_DIR, PROJECT_ROOT

    if not (GOLD_DIR / "validation_metrics.json").exists():
        pytest.skip("Gold layer not built")

    home_path = PROJECT_ROOT / "app" / "Home.py"
    assert home_path.exists()

    # Default view (Visão Executiva) via st.navigation
    at = AppTest.from_file(str(home_path), default_timeout=30).run()
    assert not at.exception, f"Erro ao renderizar app/Home.py: {at.exception}"

    # Navigate across all remaining registered views
    views = [
        "views/fila.py",
        "views/upcoding.py",
        "views/benchmark.py",
        "views/validacao.py",
    ]
    for rel in views:
        abs_v = PROJECT_ROOT / "app" / rel
        assert abs_v.exists(), f"Missing view: app/{rel}"
        at = at.switch_page(rel).run()
        assert not at.exception, f"Erro ao renderizar {rel} via st.navigation: {at.exception}"
