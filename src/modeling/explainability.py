import json
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import r2_score

from src.modeling.anomaly_detector import ML_FEATURES
from src.utils.formatting import FEATURE_LABELS_PT, format_brl


EXPLAIN_FEATURES: List[str] = ML_FEATURES + ["RULE_RISK_SCORE"]


def _build_audit_narrative(row: pd.Series, top_factors: List[Dict]) -> str:
    """Traduz os flags determinísticos + top fatores SHAP em um parecer claro de auditoria médica."""
    reasons: List[str] = []

    if int(row.get("FLAG_UTI_SEM_LEITO_CNES", 0)) == 1:
        reasons.append(
            f"Cobrança de UTI ({int(row.get('UTI_MES_TO', 0))} diárias / {format_brl(row.get('VAL_UTI_TOTAL', 0))}) "
            f"em estabelecimento sem leito de UTI SUS cadastrado no CNES"
        )
    if int(row.get("FLAG_SUPERLOTACAO_UTI_CNES", 0)) == 1:
        occ = float(row.get("TAXA_OCUPACAO_UTI_MES", 0)) * 100.0
        reasons.append(
            f"Hospital faturou taxa estimada de ocupação de UTI de {occ:.0f}% no mês (acima da capacidade física CNES)"
        )
    if int(row.get("FLAG_SEXO_INCOMPATIVEL", 0)) == 1:
        reasons.append(
            f"Sexo do paciente incompatível com o procedimento na tabela SIGTAP (esperado: {row.get('TP_SEXO_SIGTAP')})"
        )
    if int(row.get("FLAG_IDADE_INCOMPATIVEL", 0)) == 1:
        reasons.append(
            f"Idade ({row.get('IDADE_ANOS', 0):.0f} anos) fora da faixa permitida no SIGTAP "
            f"({row.get('IDADE_MIN_SIGTAP', 0):.0f} a {row.get('IDADE_MAX_SIGTAP', 130):.0f} anos)"
        )
    if int(row.get("FLAG_CID_INCOMPATIVEL", 0)) == 1:
        reasons.append(
            f"Diagnóstico principal ({row.get('DIAG_PRINC')}) incompatível com o procedimento {row.get('PROC_REA')} na matriz oficial SIGTAP"
        )
    if int(row.get("RULE_UPCODING_FORTE", 0)) == 1 or float(row.get("DELTA_VALOR_UPCODING", 0)) >= 350.0:
        reasons.append(
            f"Possível upcoding: procedimento realizado ({row.get('PROC_REA')}) difere do solicitado ({row.get('PROC_SOLIC')}), "
            f"elevando a referência SIGTAP em +{format_brl(row.get('DELTA_VALOR_UPCODING', 0))} ({row.get('RATIO_VALOR_UPCODING', 1):.1f}x)"
        )
    if float(row.get("RAZAO_CUSTO_MEDIANA", 1.0)) >= 2.0 and float(row.get("EXCESSO_CUSTO_BRL", 0.0)) >= 300.0:
        uti_note = "sem diárias de UTI" if int(row.get("TEM_UTI", 0)) == 0 else "mesmo descontando UTI"
        reasons.append(
            f"Custo base ({format_brl(row.get('VAL_SEM_UTI', 0))}) é {row.get('RAZAO_CUSTO_MEDIANA', 1):.1f}x acima da mediana "
            f"({format_brl(row.get('MEDIANA_CUSTO', 0))}) para este procedimento em {row.get('PORTE_HOSPITAL')}, {uti_note}"
        )
    if int(row.get("FLAG_ALTA_PRECOCE_SUSPEITA", 0)) == 1:
        reasons.append(
            f"Alta precoce suspeita: cirurgia com permanência de {int(row.get('DIAS_PERM', 0))} dia(s) sem óbito/transferência "
            f"(referência SIGTAP: {int(row.get('DIAS_PERM_SIGTAP', 0))} dias)"
        )
    elif int(row.get("FLAG_PERM_EXCESSIVA_SEM_UTI", 0)) == 1 or float(row.get("RAZAO_DIAS_MEDIANA", 1.0)) >= 3.0:
        reasons.append(
            f"Permanência de {int(row.get('DIAS_PERM', 0))} dias está {row.get('RAZAO_DIAS_MEDIANA', 1):.1f}x acima da mediana "
            f"({row.get('MEDIANA_DIAS', 0):.0f} dias) para o procedimento"
        )
    if int(row.get("FLAG_ALTA_COMP_PEQUENO_PORTE", 0)) == 1:
        reasons.append(
            f"Procedimento de alta complexidade faturado por hospital de pequeno porte ({int(row.get('LEITOS_SUS_TOTAL', 0))} leitos SUS)"
        )

    # Fallback para fatores SHAP caso seja uma anomalia puramente multivariada
    if not reasons and top_factors:
        for f in top_factors[:3]:
            if f["shap_value"] > 0:
                reasons.append(f"{f['label']} (valor={f['feature_value']:.2f}, impacto SHAP=+{f['shap_value']:.3f})")

    if not reasons:
        reasons.append("Combinação multivariada atípica de custo, permanência e perfil hospitalar.")

    header = f"AIH #{row.get('N_AIH')} — Score {float(row.get('SCORE_ANOMALIA', 0)):.2f} ({row.get('SEVERIDADE')}). Motivos:"
    numbered = "; ".join(f"({i+1}) {txt}" for i, txt in enumerate(reasons[:4]))
    return f"{header} {numbered}."


def explain_top_anomalies(
    df_scored: pd.DataFrame,
    top_n: int = 3500,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Treina modelo surrogate LightGBM sobre o SCORE_ANOMALIA para explicabilidade TreeSHAP rápida e fiel.
    Computa contribuições SHAP exatas + parecer em português para o Top N da fila de auditoria.
    """
    X_all = (
        df_scored[EXPLAIN_FEATURES]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .astype(np.float32)
    )
    y_all = df_scored["SCORE_ANOMALIA"].to_numpy(dtype=np.float32)

    # Amostra estratificada para treinar o surrogate rápido (até 80k linhas, sempre incluindo o topo crítico!)
    if len(df_scored) > 80_000:
        crit_idx = df_scored.index[df_scored["SCORE_ANOMALIA"] >= 0.85].to_numpy()
        other_idx = df_scored.index[df_scored["SCORE_ANOMALIA"] < 0.85].to_numpy()
        rng = np.random.default_rng(random_state)
        sample_other = rng.choice(other_idx, size=max(10_000, 80_000 - len(crit_idx)), replace=False)
        fit_idx = np.concatenate([crit_idx, sample_other])
    else:
        fit_idx = df_scored.index.to_numpy()

    surrogate = lgb.LGBMRegressor(
        n_estimators=220,
        learning_rate=0.06,
        num_leaves=31,
        max_depth=6,
        subsample_for_bin=50000,
        colsample_bytree=0.85,
        subsample=0.85,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )
    surrogate.fit(X_all.loc[fit_idx], y_all[df_scored.index.get_indexer(fit_idx)])

    y_pred_sample = surrogate.predict(X_all.loc[fit_idx])
    surrogate_r2 = float(r2_score(y_all[df_scored.index.get_indexer(fit_idx)], y_pred_sample))
    print(f"[SHAP] Surrogate LightGBM treinado com fidelidade R2 = {surrogate_r2:.4f}")

    # Seleciona Top N mais críticos para compor a Fila Priorizada com explicabilidade completa
    worklist = df_scored.sort_values(
        by=["SCORE_ANOMALIA", "EXCESSO_CUSTO_BRL", "VAL_TOT"],
        ascending=[False, False, False],
    ).head(min(top_n, len(df_scored))).copy()

    X_top = (
        worklist[EXPLAIN_FEATURES]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .astype(np.float32)
    )

    explainer = shap.TreeExplainer(surrogate)
    shap_values = explainer.shap_values(X_top)
    expected_val = float(np.atleast_1d(explainer.expected_value)[0])

    # Importância global SHAP no Top N (para gráfico no app)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    global_importance = sorted(
        [
            {
                "feature": feat,
                "label": FEATURE_LABELS_PT.get(feat, feat),
                "mean_abs_shap": round(float(val), 5),
            }
            for feat, val in zip(EXPLAIN_FEATURES, mean_abs_shap)
        ],
        key=lambda d: d["mean_abs_shap"],
        reverse=True,
    )

    # Serializa Top 6 fatores SHAP por AIH + gera parecer legível em português
    shap_json_list: List[str] = []
    narratives: List[str] = []
    top_factor_label: List[str] = []

    X_top_np = X_top.to_numpy(dtype=float)
    for row_i, (_, row) in enumerate(worklist.iterrows()):
        sv = shap_values[row_i]
        fv = X_top_np[row_i]
        order = np.argsort(-np.abs(sv))[:6]
        factors = []
        for fi in order:
            feat_name = EXPLAIN_FEATURES[fi]
            factors.append({
                "feature": feat_name,
                "label": FEATURE_LABELS_PT.get(feat_name, feat_name),
                "shap_value": round(float(sv[fi]), 4),
                "feature_value": round(float(fv[fi]), 3),
            })
        shap_json_list.append(json.dumps(factors, ensure_ascii=False))
        top_factor_label.append(factors[0]["label"] if factors else "")
        narratives.append(_build_audit_narrative(row, factors))

    worklist["SHAP_BASE_VALUE"] = round(expected_val, 4)
    worklist["SHAP_TOP_FACTORS_JSON"] = shap_json_list
    worklist["PRINCIPAL_FATOR_SHAP"] = top_factor_label
    worklist["PARECER_AUDITORIA"] = narratives

    meta = {
        "surrogate_r2": round(surrogate_r2, 4),
        "shap_base_value": round(expected_val, 4),
        "worklist_size": int(len(worklist)),
        "global_feature_importance": global_importance[:15],
    }
    return worklist, meta
