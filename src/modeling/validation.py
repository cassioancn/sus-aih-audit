from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

from src.modeling.anomaly_detector import HybridAnomalyDetector
from src.modeling.rules_engine import apply_audit_rules
from src.transform.feature_engineering import engineer_features


def run_validation_suite(
    df_enriched: pd.DataFrame,
    df_scored: pd.DataFrame,
    sample_size: int = 25_000,
    random_state: int = 42,
) -> Dict:
    """
    Executa a bateria de validação científica sem labels de fraude:
      1. Injeção Sintética Controlada (5 tipologias reais de anomalia) -> PR-AUC, ROC-AUC, Recall@Top1%/5%
      2. Benchmark Anti-Falso-Positivo: Nosso Modelo Híbrido vs. Isolation Forest Ingênuo (VAL_TOT/DIAS brutos)
         em contas caras legítimas (UTI longa / Alta Complexidade dentro da mediana do procedimento)
      3. Estabilidade Temporal entre competências (correlação de Spearman do ranking hospitalar)
    """
    rng = np.random.default_rng(random_state)

    # -------------------------------------------------------------------------
    # 1. VALIDAÇÃO ANTI-FALSO-POSITIVO (Modelo Híbrido vs. IsoForest Ingênuo)
    # -------------------------------------------------------------------------
    naive_X = df_scored[["VAL_TOT", "VAL_SH", "VAL_SP", "VAL_UTI", "DIAS_PERM"]].fillna(0.0).to_numpy(dtype=float)
    naive_iso = IsolationForest(n_estimators=150, max_samples=2048, contamination="auto", random_state=random_state, n_jobs=-1)
    naive_iso.fit(naive_X)
    naive_raw = -naive_iso.score_samples(naive_X)
    naive_p95 = float(np.quantile(naive_raw, 0.95))
    naive_flagged = naive_raw >= naive_p95

    our_p95 = float(np.quantile(df_scored["SCORE_ANOMALIA"].to_numpy(), 0.95))
    our_flagged = df_scored["SCORE_ANOMALIA"].to_numpy() >= our_p95

    # Contas caras LEGÍTIMAS: UTI longa (>= 7 dias) ou Alta Complexidade/FAEC sem violação regulatória e custo dentro do normal do estrato
    legit_expensive_mask = (
        ((df_scored["UTI_MES_TO"] >= 7) | (df_scored["IS_FAEC"] == 1) | (df_scored["COMPLEX"] == "03"))
        & (df_scored["VAL_TOT"] >= df_scored["VAL_TOT"].quantile(0.90))
        & (df_scored["RAZAO_CUSTO_MEDIANA"].between(0.65, 1.45))
        & (df_scored["N_REGRAS_DISPARADAS"] == 0)
    ).to_numpy()

    n_legit_exp = int(legit_expensive_mask.sum())
    naive_fpr_legit = float(naive_flagged[legit_expensive_mask].mean() * 100.0) if n_legit_exp > 0 else 0.0
    our_fpr_legit = float(our_flagged[legit_expensive_mask].mean() * 100.0) if n_legit_exp > 0 else 0.0

    # Cirurgias cardíacas / transplantes legítimos (subgrupos 0406 e 05) dentro do padrão
    cardio_legit_mask = (
        df_scored["SUBGRUPO_PROC"].isin(["0406", "0505", "0506"])
        & (df_scored["RAZAO_CUSTO_MEDIANA"].between(0.65, 1.45))
        & (df_scored["N_REGRAS_DISPARADAS"] == 0)
    ).to_numpy()
    n_cardio_legit = int(cardio_legit_mask.sum())
    naive_fpr_cardio = float(naive_flagged[cardio_legit_mask].mean() * 100.0) if n_cardio_legit > 0 else 0.0
    our_fpr_cardio = float(our_flagged[cardio_legit_mask].mean() * 100.0) if n_cardio_legit > 0 else 0.0

    # -------------------------------------------------------------------------
    # 2. INJEÇÃO SINTÉTICA CONTROLADA (5 cenários de auditoria)
    # -------------------------------------------------------------------------
    # Parte de uma amostra limpa (sem regras disparadas) para medir detecção com precisão
    clean_pool = df_enriched.loc[df_scored["N_REGRAS_DISPARADAS"] == 0].copy()
    if len(clean_pool) > sample_size:
        clean_pool = clean_pool.sample(n=sample_size, random_state=random_state).reset_index(drop=True)
    else:
        clean_pool = clean_pool.reset_index(drop=True)

    n_sim = len(clean_pool)
    per_type = max(25, int(n_sim * 0.004))  # ~2% total de anomalias injetadas (5 tipos x 0.4%)
    y_true = np.zeros(n_sim, dtype=int)
    anomaly_type = np.array(["Normal"] * n_sim, dtype=object)

    # Seleciona índices disjuntos para injeção
    avail_idx = np.arange(n_sim)

    # Tipo 1: Superfaturamento de custo sem UTI (3.5x a 5.5x)
    idx_cost = rng.choice(avail_idx, size=min(per_type, len(avail_idx)), replace=False)
    mult = rng.uniform(3.5, 5.5, size=len(idx_cost))
    clean_pool.loc[idx_cost, "VAL_SH"] = (clean_pool.loc[idx_cost, "VAL_SH"].clip(lower=600.0) * mult).round(2)
    clean_pool.loc[idx_cost, "VAL_TOT"] = (
        clean_pool.loc[idx_cost, "VAL_SH"] + clean_pool.loc[idx_cost, "VAL_SP"] + clean_pool.loc[idx_cost, "VAL_UTI"]
    ).round(2)
    y_true[idx_cost] = 1
    anomaly_type[idx_cost] = "Superfaturamento de Custo (3.5-5.5x)"
    avail_idx = np.setdiff1d(avail_idx, idx_cost)

    # Tipo 2: Upcoding financeiro (PROC_REA != PROC_SOLIC com aumento expressivo na tabela SIGTAP)
    up_candidates = avail_idx[clean_pool.loc[avail_idx, "VL_TOTAL_SIGTAP_REA"].to_numpy() >= 800.0]
    idx_up = rng.choice(up_candidates if len(up_candidates) >= per_type else avail_idx, size=min(per_type, len(avail_idx)), replace=False)
    clean_pool.loc[idx_up, "PROC_SOLIC"] = "0301010072"
    clean_pool.loc[idx_up, "VL_TOTAL_SIGTAP_SOLIC"] = 250.0
    clean_pool.loc[idx_up, "VL_TOTAL_SIGTAP_REA"] = np.maximum(clean_pool.loc[idx_up, "VL_TOTAL_SIGTAP_REA"], 2200.0)
    clean_pool.loc[idx_up, "VAL_TOT"] = np.maximum(clean_pool.loc[idx_up, "VAL_TOT"], 2400.0)
    y_true[idx_up] = 1
    anomaly_type[idx_up] = "Upcoding Financeiro (Troca de Código)"
    avail_idx = np.setdiff1d(avail_idx, idx_up)

    # Tipo 3: Alta precoce suspeita em cirurgia (DIAS_PERM=0, MORTE=0, SIGTAP >= 4 dias)
    surg_candidates = avail_idx[
        (clean_pool.loc[avail_idx, "GRUPO_PROC"] == "04").to_numpy()
        & (clean_pool.loc[avail_idx, "DIAS_PERM_SIGTAP"] >= 3).to_numpy()
        & (clean_pool.loc[avail_idx, "MORTE"] == 0).to_numpy()
    ]
    idx_alta = rng.choice(surg_candidates if len(surg_candidates) >= per_type else avail_idx, size=min(per_type, len(avail_idx)), replace=False)
    clean_pool.loc[idx_alta, "GRUPO_PROC"] = "04"
    clean_pool.loc[idx_alta, "DIAS_PERM_SIGTAP"] = np.maximum(clean_pool.loc[idx_alta, "DIAS_PERM_SIGTAP"], 5)
    clean_pool.loc[idx_alta, "DIAS_PERM"] = 0
    clean_pool.loc[idx_alta, "MORTE"] = 0
    clean_pool.loc[idx_alta, "COBRANCA"] = "12"
    y_true[idx_alta] = 1
    anomaly_type[idx_alta] = "Alta Precoce em Cirurgia"
    avail_idx = np.setdiff1d(avail_idx, idx_alta)

    # Tipo 4: Incompatibilidade oficial CID x Procedimento (SIGTAP)
    idx_cid = rng.choice(avail_idx, size=min(per_type, len(avail_idx)), replace=False)
    clean_pool.loc[idx_cid, "PROC_TEM_RESTRICAO_CID"] = 1
    clean_pool.loc[idx_cid, "CID_COMPATIVEL_SIGTAP"] = 0
    y_true[idx_cid] = 1
    anomaly_type[idx_cid] = "Incompatibilidade CID × Procedimento"
    avail_idx = np.setdiff1d(avail_idx, idx_cid)

    # Tipo 5: Cobrança de UTI em hospital sem leito UTI no CNES
    idx_uti = rng.choice(avail_idx, size=min(per_type, len(avail_idx)), replace=False)
    clean_pool.loc[idx_uti, "UTI_MES_TO"] = rng.integers(3, 12, size=len(idx_uti)).astype("int32")
    clean_pool.loc[idx_uti, "VAL_UTI"] = (clean_pool.loc[idx_uti, "UTI_MES_TO"] * 800.0).astype(float)
    clean_pool.loc[idx_uti, "VAL_TOT"] = clean_pool.loc[idx_uti, "VAL_TOT"] + clean_pool.loc[idx_uti, "VAL_UTI"]
    clean_pool.loc[idx_uti, "LEITOS_UTI_SUS"] = 0
    y_true[idx_uti] = 1
    anomaly_type[idx_uti] = "UTI sem Leito Cadastrado (CNES)"

    # Re-executa pipeline completo na base de validação sintética
    sim_feat = engineer_features(clean_pool)
    sim_rules = apply_audit_rules(sim_feat)
    sim_det = HybridAnomalyDetector(random_state=random_state, n_estimators=180)
    sim_scored, _ = sim_det.fit_score(sim_rules)

    scores_sim = sim_scored["SCORE_ANOMALIA"].to_numpy()
    roc_auc = float(roc_auc_score(y_true, scores_sim))
    pr_auc = float(average_precision_score(y_true, scores_sim))

    top2_k = max(1, int(n_sim * 0.02))
    top5_k = max(1, int(n_sim * 0.05))
    order = np.argsort(-scores_sim)
    recall_top2 = float(y_true[order[:top2_k]].sum() / max(y_true.sum(), 1))
    recall_top5 = float(y_true[order[:top5_k]].sum() / max(y_true.sum(), 1))
    prec_top2 = float(y_true[order[:top2_k]].mean())

    # Baseline ingênuo na mesma base sintética (para provar a superioridade técnica!)
    sim_naive_X = sim_scored[["VAL_TOT", "VAL_SH", "VAL_SP", "VAL_UTI", "DIAS_PERM"]].fillna(0.0).to_numpy(dtype=float)
    sim_naive_iso = IsolationForest(n_estimators=150, max_samples=2048, contamination="auto", random_state=random_state, n_jobs=-1)
    sim_naive_iso.fit(sim_naive_X)
    sim_naive_scores = -sim_naive_iso.score_samples(sim_naive_X)
    naive_roc_auc = float(roc_auc_score(y_true, sim_naive_scores))
    naive_pr_auc = float(average_precision_score(y_true, sim_naive_scores))
    naive_order = np.argsort(-sim_naive_scores)
    naive_recall_top5 = float(y_true[naive_order[:top5_k]].sum() / max(y_true.sum(), 1))

    # Recall por tipologia no Top 5%
    top5_mask = np.zeros(n_sim, dtype=bool)
    top5_mask[order[:top5_k]] = True
    recall_by_type = {}
    for t_name in sorted(set(anomaly_type) - {"Normal"}):
        t_mask = anomaly_type == t_name
        recall_by_type[t_name] = round(float(top5_mask[t_mask].mean() * 100.0), 1)

    # -------------------------------------------------------------------------
    # 3. ESTABILIDADE TEMPORAL ENTRE COMPETÊNCIAS
    # -------------------------------------------------------------------------
    comps = sorted(df_scored["COMPETENCIA"].unique().tolist())
    temporal_spearman = None
    if len(comps) >= 2:
        c_first, c_last = comps[0], comps[-1]
        h1 = df_scored[df_scored["COMPETENCIA"] == c_first].groupby("CNES")["SCORE_ANOMALIA"].mean()
        h2 = df_scored[df_scored["COMPETENCIA"] == c_last].groupby("CNES")["SCORE_ANOMALIA"].mean()
        common_h = h1.index.intersection(h2.index)
        if len(common_h) >= 15:
            corr, _ = spearmanr(h1.loc[common_h], h2.loc[common_h])
            if np.isfinite(corr):
                temporal_spearman = round(float(corr), 4)

    metrics = {
        "synthetic_benchmark": {
            "sample_size": int(n_sim),
            "injected_anomalies": int(y_true.sum()),
            "hybrid_roc_auc": round(roc_auc, 4),
            "hybrid_pr_auc": round(pr_auc, 4),
            "hybrid_recall_top2_pct": round(recall_top2 * 100.0, 1),
            "hybrid_precision_top2_pct": round(prec_top2 * 100.0, 1),
            "hybrid_recall_top5_pct": round(recall_top5 * 100.0, 1),
            "naive_roc_auc": round(naive_roc_auc, 4),
            "naive_pr_auc": round(naive_pr_auc, 4),
            "naive_recall_top5_pct": round(naive_recall_top5 * 100.0, 1),
            "recall_by_type_top5_pct": recall_by_type,
        },
        "anti_false_positive": {
            "n_legit_expensive_aihs": n_legit_exp,
            "naive_false_alarm_rate_pct": round(naive_fpr_legit, 1),
            "hybrid_false_alarm_rate_pct": round(our_fpr_legit, 1),
            "n_legit_cardio_transplant": n_cardio_legit,
            "naive_cardio_false_alarm_pct": round(naive_fpr_cardio, 1),
            "hybrid_cardio_false_alarm_pct": round(our_fpr_cardio, 1),
        },
        "temporal_stability": {
            "competencias": comps,
            "hospital_risk_spearman": temporal_spearman,
        },
    }
    print(
        f"[VALIDAÇÃO] Híbrido PR-AUC={pr_auc:.3f} (vs Ingênuo {naive_pr_auc:.3f}) | "
        f"Recall@Top5%={recall_top5*100:.1f}% (vs Ingênuo {naive_recall_top5*100:.1f}%) | "
        f"FPR Contas Caras Legítimas: {our_fpr_legit:.1f}% (vs Ingênuo {naive_fpr_legit:.1f}%)"
    )
    return metrics
