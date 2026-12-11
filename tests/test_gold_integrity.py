import json
import pandas as pd
import pytest

from src.config import GOLD_DIR


@pytest.mark.skipif(not (GOLD_DIR / "validation_metrics.json").exists(), reason="Gold layer not built yet")
def test_gold_layer_files_and_size_for_streamlit_cloud():
    expected = [
        "audit_worklist_top.parquet",
        "hospital_benchmark.parquet",
        "monthly_summary.parquet",
        "municipality_summary.parquet",
        "upcoding_summary.parquet",
        "cid_incompat_summary.parquet",
        "hospital_proc_benchmark.parquet",
        "score_distribution.parquet",
        "validation_metrics.json",
    ]
    total_bytes = 0
    for fname in expected:
        p = GOLD_DIR / fname
        assert p.exists(), f"Missing gold file: {fname}"
        assert p.stat().st_size > 0, f"Empty gold file: {fname}"
        total_bytes += p.stat().st_size

    # Deve permanecer leve (< 25 MB) para deploy imediato no GitHub + Streamlit Cloud
    assert total_bytes < 25 * 1024 * 1024

    wl = pd.read_parquet(GOLD_DIR / "audit_worklist_top.parquet")
    assert len(wl) > 100
    assert {"N_AIH", "SCORE_ANOMALIA", "SEVERIDADE", "SHAP_TOP_FACTORS_JSON", "PARECER_AUDITORIA"}.issubset(wl.columns)
    assert wl["SCORE_ANOMALIA"].between(0.0, 1.0).all()

    bench = pd.read_parquet(GOLD_DIR / "hospital_benchmark.parquet")
    assert len(bench) >= 50
    assert {"CNES", "NOME_HOSPITAL", "INDICE_CUSTO_AJUSTADO", "INDICE_PERM_AJUSTADO"}.issubset(bench.columns)

    with open(GOLD_DIR / "validation_metrics.json", "r", encoding="utf-8") as fp:
        meta = json.load(fp)
    syn = meta["validation"]["synthetic_benchmark"]
    afp = meta["validation"]["anti_false_positive"]
    assert syn["hybrid_pr_auc"] > syn["naive_pr_auc"]
    assert afp["hybrid_false_alarm_rate_pct"] < afp["naive_false_alarm_rate_pct"]
