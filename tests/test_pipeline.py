import numpy as np
import pandas as pd
import pytest

from src.ingestion.sigtap_loader import parse_sigtap_layout
from src.modeling.anomaly_detector import HybridAnomalyDetector
from src.modeling.benchmarking import build_hospital_benchmark
from src.modeling.explainability import explain_top_anomalies
from src.modeling.rules_engine import apply_audit_rules
from src.transform.feature_engineering import engineer_features


def _make_sample_enriched_df(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for i in range(n):
        is_cardio = i < 40
        is_hosp_a = (i % 2 == 0)
        proc = "0406010110" if is_cardio else "0301060088"
        val_base = float(rng.normal(12000, 900)) if is_cardio else float(rng.normal(900, 120))
        val_uti = float(rng.normal(4000, 300)) if is_cardio else 0.0
        uti_dias = 5 if is_cardio else 0
        dias = int(max(1, round(rng.normal(9, 1.5)))) if is_cardio else int(max(1, round(rng.normal(3, 1.0))))
        rows.append({
            "COMPETENCIA": "202609",
            "UF": "RS",
            "N_AIH": f"43261000{i:05d}",
            "CNES": "2237601" if is_hosp_a else "2237253",
            "NOME_HOSPITAL": "Hospital A" if is_hosp_a else "Hospital B",
            "MUNICIPIO_NOME": "Porto Alegre",
            "MUNIC_MOV": "431490",
            "TIPO_UNIDADE_DESC": "Hospital Geral",
            "PORTE_HOSPITAL": "Grande Porte (150-499 leitos)",
            "LEITOS_SUS_TOTAL": 250,
            "LEITOS_UTI_SUS": 30,
            "TEM_UTI_SUS_CNES": 1,
            "DT_INTER": "20260901",
            "DT_SAIDA": "20260905",
            "IDADE_ANOS": 58.0,
            "SEXO": "1",
            "MORTE": 0,
            "CAR_INT": "02",
            "COMPLEX": "03" if is_cardio else "02",
            "FINANC": "04" if is_cardio else "06",
            "COBRANCA": "12",
            "PROC_REA": proc,
            "NO_PROCEDIMENTO_REA": "Cirurgia Cardiaca" if is_cardio else "Tratamento Clinico",
            "PROC_SOLIC": proc,
            "NO_PROCEDIMENTO_SOLIC": "Cirurgia Cardiaca" if is_cardio else "Tratamento Clinico",
            "GRUPO_PROC": proc[:2],
            "SUBGRUPO_PROC": proc[:4],
            "DIAG_PRINC": "I219" if is_cardio else "J189",
            "NO_CID_PRINC": "Infarto" if is_cardio else "Pneumonia",
            "VAL_SH": round(val_base * 0.75, 2),
            "VAL_SP": round(val_base * 0.25, 2),
            "VAL_UTI": round(val_uti, 2),
            "VAL_UCI": 0.0,
            "VAL_TOT": round(val_base + val_uti, 2),
            "UTI_MES_TO": uti_dias,
            "DIAS_PERM": dias,
            "VL_TOTAL_SIGTAP_REA": 11500.0 if is_cardio else 850.0,
            "VL_TOTAL_SIGTAP_SOLIC": 11500.0 if is_cardio else 850.0,
            "DIAS_PERM_SIGTAP": 8 if is_cardio else 4,
            "IDADE_MIN_SIGTAP": 0.0,
            "IDADE_MAX_SIGTAP": 130.0,
            "TP_SEXO_SIGTAP": "I",
            "TP_COMPLEXIDADE_SIGTAP": "3" if is_cardio else "2",
            "CO_FINANCIAMENTO_SIGTAP": "04" if is_cardio else "06",
            "PROC_TEM_RESTRICAO_CID": 1,
            "CID_COMPATIVEL_SIGTAP": 1,
        })

    df = pd.DataFrame(rows)
    # Injeta 3 anomalias claras:
    # 1) Superfaturamento extremo no procedimento barato (sem UTI)
    df.loc[100, "VAL_SH"] = 4800.0
    df.loc[100, "VAL_SP"] = 1200.0
    df.loc[100, "VAL_TOT"] = 6000.0
    # 2) Upcoding + CID incompatível
    df.loc[101, "PROC_SOLIC"] = "0301010072"
    df.loc[101, "VL_TOTAL_SIGTAP_SOLIC"] = 200.0
    df.loc[101, "VL_TOTAL_SIGTAP_REA"] = 3500.0
    df.loc[101, "CID_COMPATIVEL_SIGTAP"] = 0
    # 3) Cobrança de UTI sem leito de UTI cadastrado no CNES
    df.loc[102, "LEITOS_UTI_SUS"] = 0
    df.loc[102, "UTI_MES_TO"] = 6
    df.loc[102, "VAL_UTI"] = 4800.0
    df.loc[102, "VAL_TOT"] = df.loc[102, "VAL_TOT"] + 4800.0
    return df


def test_parse_sigtap_layout():
    layout = """Coluna,Tamanho,Inicio,Fim,Tipo
CO_PROCEDIMENTO,10,1,10,VARCHAR2
NO_PROCEDIMENTO,250,11,260,VARCHAR2
VL_SH,10,283,292,NUMBER
"""
    specs = parse_sigtap_layout(layout)
    assert specs == [
        ("CO_PROCEDIMENTO", 0, 10),
        ("NO_PROCEDIMENTO", 10, 260),
        ("VL_SH", 282, 292),
    ]


def test_feature_engineering_normalizes_expensive_legit_procedures():
    df = _make_sample_enriched_df()
    feat = engineer_features(df)
    # Cirurgias cardíacas legítimas (índices 0..39) devem ter Z_CUSTO próximo de 0 (não outliers!)
    cardio_z = feat.loc[:39, "Z_CUSTO"].abs().median()
    assert cardio_z < 1.2
    # Conta clínica superfaturada (índice 100) deve ter Z_CUSTO e RAZAO_CUSTO_MEDIANA muito altos
    assert feat.loc[100, "Z_CUSTO"] > 4.0
    assert feat.loc[100, "RAZAO_CUSTO_MEDIANA"] > 4.0
    # Flags regulatórias corretas
    assert feat.loc[101, "FLAG_CID_INCOMPATIVEL"] == 1
    assert feat.loc[101, "DELTA_VALOR_UPCODING"] == pytest.approx(3300.0)
    assert feat.loc[102, "FLAG_UTI_SEM_LEITO_CNES"] == 1


def test_hybrid_detector_ranks_injected_anomalies_above_legit_cardio():
    df = _make_sample_enriched_df()
    feat = engineer_features(df)
    rules = apply_audit_rules(feat)
    detector = HybridAnomalyDetector(random_state=42, n_estimators=80, max_samples=64)
    scored, summary = detector.fit_score(rules)

    assert summary["total_aihs"] == len(df)
    # As 3 anomalias injetadas devem ficar com score muito superior à mediana das cirurgias cardíacas legítimas
    med_cardio_score = scored.loc[:39, "SCORE_ANOMALIA"].median()
    for idx in (100, 101, 102):
        assert scored.loc[idx, "SCORE_ANOMALIA"] > med_cardio_score + 0.30
    assert scored.loc[101, "SEVERIDADE"] == "Crítico"
    assert scored.loc[102, "SEVERIDADE"] == "Crítico"

    # Testa explicabilidade SHAP + parecer em português e benchmark hospitalar
    wl, shap_meta = explain_top_anomalies(scored, top_n=20)
    assert len(wl) == 20
    assert shap_meta["surrogate_r2"] > 0.70
    assert all(isinstance(p, str) and "AIH #" in p for p in wl["PARECER_AUDITORIA"])

    bench = build_hospital_benchmark(scored)
    assert len(bench) == 2
    assert "INDICE_CUSTO_AJUSTADO" in bench.columns
    assert "INDICE_PERM_AJUSTADO" in bench.columns
