from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from src.config import SEVERITY_THRESHOLDS

# Features normalizadas usadas pelo ensemble de ML (NUNCA incluir VAL_TOT ou DIAS_PERM brutos!)
ML_FEATURES: List[str] = [
    "Z_CUSTO",
    "Z_VAL_SH",
    "Z_VAL_SP",
    "Z_DIAS",
    "RAZAO_CUSTO_MEDIANA",
    "RAZAO_DIAS_MEDIANA",
    "RATIO_VAL_SIGTAP",
    "DELTA_VALOR_UPCODING",
    "RATIO_VALOR_UPCODING",
    "RARIDADE_CID_PROC",
    "RAZAO_CUSTO_VS_CID",
    "RATIO_DIAS_SIGTAP",
    "TAXA_OCUPACAO_UTI_MES",
    "TAXA_OCUPACAO_LEITOS_MES",
    "TAXA_UPCODING_HOSP_MES",
    "VAL_SP_PROP",
    "FLAG_CID_INCOMPATIVEL",
    "FLAG_IDADE_INCOMPATIVEL",
    "FLAG_SEXO_INCOMPATIVEL",
    "FLAG_ALTA_PRECOCE_SUSPEITA",
    "FLAG_PERM_EXCESSIVA_SEM_UTI",
    "FLAG_UTI_SEM_LEITO_CNES",
    "FLAG_SUPERLOTACAO_UTI_CNES",
    "FLAG_ALTA_COMP_PEQUENO_PORTE",
]

# Features contínuas principais para o componente estatístico multi-feature (MAD/L2 direcional)
DIRECTIONAL_Z_FEATURES: List[str] = [
    "Z_CUSTO",
    "Z_VAL_SH",
    "Z_VAL_SP",
    "Z_DIAS",
    "RARIDADE_CID_PROC",
]


def _percentile_calibrate(values: np.ndarray) -> np.ndarray:
    """Converte scores brutos para [0, 1] via percentil empírico (robusto a escala)."""
    n = len(values)
    if n <= 1:
        return np.zeros(n, dtype=float)
    ranks = rankdata(values, method="average")
    return (ranks - 1.0) / (n - 1.0)


def _prepare_feature_matrix(df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)
    return X


def classify_severity(scores: np.ndarray) -> np.ndarray:
    return np.select(
        [
            scores >= SEVERITY_THRESHOLDS["Crítico"],
            scores >= SEVERITY_THRESHOLDS["Alto"],
            scores >= SEVERITY_THRESHOLDS["Moderado"],
        ],
        ["Crítico", "Alto", "Moderado"],
        default="Regular",
    )


class HybridAnomalyDetector:
    """
    Detector Híbrido em 2 estágios (ML Não-Supervisionado + Regras SIGTAP/CNES):
      1. Isolation Forest sobre features normalizadas intra-estrato (PROC_REA x Porte x UTI)
      2. Escore Estatístico Multivariado Direcional (penaliza desvios extremos positivos de custo/upcoding/permanência)
      3. Combinação calibrada com o motor determinístico SIGTAP/CNES (RULE_RISK_SCORE)
    """

    def __init__(self, random_state: int = 42, n_estimators: int = 250, max_samples: int = 2048):
        self.random_state = random_state
        self.scaler = RobustScaler()
        self.iso_forest = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            contamination="auto",
            random_state=random_state,
            n_jobs=-1,
        )
        self.feature_cols = list(ML_FEATURES)
        self._is_fitted = False

    def fit_score(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
        """Treina o ensemble e anexa SCORE_ISO, SCORE_MAD, SCORE_ML, SCORE_ANOMALIA e SEVERIDADE."""
        out = df.copy()
        X_raw = _prepare_feature_matrix(out, self.feature_cols)
        X_scaled = np.clip(self.scaler.fit_transform(X_raw), -10.0, 15.0)

        # Componente 1: Isolation Forest (decision_function menor = mais anômalo -> invertemos o sinal)
        self.iso_forest.fit(X_scaled)
        self._is_fitted = True
        iso_raw = -self.iso_forest.score_samples(X_scaled)
        score_iso = _percentile_calibrate(iso_raw)

        # Componente 2: Escore Estatístico Direcional (evita penalizar contas *mais baratas* que a mediana como fraude!)
        # Combina excesso de custo (Z_CUSTO+), desvios absolutos de permanência (|Z_DIAS|), upcoding e raridade clínica
        z_custo_pos = np.clip(out["Z_CUSTO"].to_numpy(dtype=float), 0.0, 12.0)
        z_sh_pos = np.clip(out["Z_VAL_SH"].to_numpy(dtype=float), 0.0, 12.0)
        z_dias_abs = np.abs(np.clip(out["Z_DIAS"].to_numpy(dtype=float), -8.0, 12.0))
        upcode_log = np.log1p(np.clip(out["DELTA_VALOR_UPCODING"].to_numpy(dtype=float), 0.0, 50000.0))
        raridade = np.clip(out["RARIDADE_CID_PROC"].to_numpy(dtype=float), 0.0, 10.0)
        ocup_uti_exc = np.clip(out["TAXA_OCUPACAO_UTI_MES"].to_numpy(dtype=float) - 1.0, 0.0, 4.0) * 3.0

        mad_raw = np.sqrt(
            (1.35 * z_custo_pos) ** 2
            + (1.00 * z_sh_pos) ** 2
            + (0.95 * z_dias_abs) ** 2
            + (0.75 * upcode_log) ** 2
            + (0.55 * raridade) ** 2
            + (1.20 * ocup_uti_exc) ** 2
        )
        score_mad = _percentile_calibrate(mad_raw)

        # Ensemble ML calibrado
        score_ml = _percentile_calibrate(0.55 * score_iso + 0.45 * score_mad)

        # Combinação Híbrida (ML + Regras Determinísticas SIGTAP/CNES)
        rule_score = out["RULE_RISK_SCORE"].to_numpy(dtype=float)
        has_crit_rule = out["HAS_CRITICAL_RULE"].to_numpy(dtype=int) == 1

        # Combina percentil do ML com boost determinístico de regras sem perder a ordenação fina
        combined_raw = 0.62 * score_ml + 0.38 * rule_score + 0.12 * has_crit_rule.astype(float)
        # Normaliza para [0, 1] mantendo separação clara para o topo crítico
        score_final = np.clip(
            0.55 * _percentile_calibrate(combined_raw) + 0.45 * np.clip(combined_raw, 0.0, 1.0),
            0.0,
            0.999,
        )
        # Garante piso crítico (>= 0.90) para violações regulatórias duras + excesso financeiro
        hard_floor = np.where(has_crit_rule, np.maximum(score_final, 0.91), score_final)
        score_final = np.round(np.clip(hard_floor, 0.0, 0.999), 4)

        out["SCORE_ISO"] = np.round(score_iso, 4)
        out["SCORE_MAD"] = np.round(score_mad, 4)
        out["SCORE_ML"] = np.round(score_ml, 4)
        out["SCORE_ANOMALIA"] = score_final
        out["SEVERIDADE"] = classify_severity(score_final)

        summary = {
            "total_aihs": int(len(out)),
            "criticos": int((out["SEVERIDADE"] == "Crítico").sum()),
            "altos": int((out["SEVERIDADE"] == "Alto").sum()),
            "moderados": int((out["SEVERIDADE"] == "Moderado").sum()),
            "regulares": int((out["SEVERIDADE"] == "Regular").sum()),
            "valor_total_brl": round(float(out["VAL_TOT"].sum()), 2),
            "valor_critico_brl": round(float(out.loc[out["SEVERIDADE"] == "Crítico", "VAL_TOT"].sum()), 2),
        }
        return out, summary
