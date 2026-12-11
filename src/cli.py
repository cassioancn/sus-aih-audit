import argparse
import json
from datetime import datetime, timezone
from typing import Dict, List

import pandas as pd

from src.config import DEFAULT_N_MONTHS, DEFAULT_UF, GOLD_DIR, SILVER_DIR, ensure_dirs
from src.ingestion.cnes_loader import ingest_cnes
from src.ingestion.datasus_ftp import discover_latest_common_competencias
from src.ingestion.sigtap_loader import ingest_sigtap
from src.ingestion.sih_loader import ingest_sih_rd
from src.modeling.anomaly_detector import HybridAnomalyDetector
from src.modeling.benchmarking import build_hospital_benchmark
from src.modeling.explainability import explain_top_anomalies
from src.modeling.rules_engine import apply_audit_rules
from src.modeling.validation import run_validation_suite
from src.transform.feature_engineering import run_feature_engineering
from src.transform.silver_pipeline import build_enriched_silver


WORKLIST_KEEP_COLS: List[str] = [
    "COMPETENCIA", "UF", "N_AIH", "CNES", "NOME_HOSPITAL", "MUNICIPIO_NOME",
    "PORTE_HOSPITAL", "TIPO_UNIDADE_DESC", "LEITOS_SUS_TOTAL", "LEITOS_UTI_SUS",
    "DT_INTER", "DT_SAIDA", "IDADE_ANOS", "SEXO", "MORTE", "CAR_INT",
    "PROC_REA", "NO_PROCEDIMENTO_REA", "PROC_SOLIC", "NO_PROCEDIMENTO_SOLIC",
    "GRUPO_PROC", "GRUPO_PROC_DESC", "DIAG_PRINC", "NO_CID_PRINC",
    "VAL_TOT", "VAL_SH", "VAL_SP", "VAL_UTI_TOTAL", "VAL_SEM_UTI",
    "VL_TOTAL_SIGTAP_REA", "VL_TOTAL_SIGTAP_SOLIC", "MEDIANA_CUSTO", "P90_CUSTO",
    "EXCESSO_CUSTO_BRL", "RAZAO_CUSTO_MEDIANA", "RATIO_VAL_SIGTAP",
    "DIAS_PERM", "DIAS_PERM_SIGTAP", "MEDIANA_DIAS", "P95_DIAS", "RAZAO_DIAS_MEDIANA",
    "UTI_MES_TO", "TEM_UTI", "IS_FAEC",
    "FLAG_PROC_ALTERADO", "DELTA_VALOR_UPCODING", "RATIO_VALOR_UPCODING",
    "FLAG_CID_INCOMPATIVEL", "FLAG_IDADE_INCOMPATIVEL", "FLAG_SEXO_INCOMPATIVEL",
    "FLAG_ALTA_PRECOCE_SUSPEITA", "FLAG_PERM_EXCESSIVA_SEM_UTI",
    "FLAG_UTI_SEM_LEITO_CNES", "FLAG_SUPERLOTACAO_UTI_CNES", "FLAG_ALTA_COMP_PEQUENO_PORTE",
    "TAXA_OCUPACAO_UTI_MES", "TAXA_OCUPACAO_LEITOS_MES", "TAXA_UPCODING_HOSP_MES",
    "RULE_UPCODING_FORTE", "RULE_CUSTO_EXTREMO", "RULE_RISK_SCORE",
    "N_REGRAS_DISPARADAS", "HAS_CRITICAL_RULE", "TIPO_ANOMALIA_PRINCIPAL",
    "Z_CUSTO", "Z_DIAS", "RARIDADE_CID_PROC",
    "SCORE_ISO", "SCORE_MAD", "SCORE_ML", "SCORE_ANOMALIA", "SEVERIDADE",
    "SHAP_BASE_VALUE", "SHAP_TOP_FACTORS_JSON", "PRINCIPAL_FATOR_SHAP", "PARECER_AUDITORIA",
]


def _save_gold_aggregations(
    df_scored: pd.DataFrame,
    worklist: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    exec_meta: Dict,
) -> None:
    """Grava toda a camada Gold compactada (<5MB) otimizada para Streamlit Cloud."""
    ensure_dirs()

    # 1. Fila priorizada com SHAP e parecer em português
    wl_cols = [c for c in WORKLIST_KEEP_COLS if c in worklist.columns]
    worklist[wl_cols].to_parquet(GOLD_DIR / "audit_worklist_top.parquet", index=False, compression="zstd")

    # 2. Benchmark de hospitais (Case-Mix Adjusted)
    benchmark_df.to_parquet(GOLD_DIR / "hospital_benchmark.parquet", index=False, compression="zstd")

    # 3. Resumo mensal (Competência x Porte x Severidade x Tipo Anomalia)
    monthly = (
        df_scored.groupby(
            ["COMPETENCIA", "PORTE_HOSPITAL", "SEVERIDADE", "TIPO_ANOMALIA_PRINCIPAL", "GRUPO_PROC_DESC"],
            as_index=False,
        )
        .agg(
            AIHS=("N_AIH", "count"),
            VALOR_TOTAL_BRL=("VAL_TOT", "sum"),
            VALOR_SEM_UTI_BRL=("VAL_SEM_UTI", "sum"),
            EXCESSO_CUSTO_BRL=("EXCESSO_CUSTO_BRL", "sum"),
            DIAS_PERM_TOTAL=("DIAS_PERM", "sum"),
            DIARIAS_UTI_TOTAL=("UTI_MES_TO", "sum"),
            OBITOS=("MORTE", "sum"),
            UPCODING_COUNT=("RULE_UPCODING_FORTE", "sum"),
            GANHO_UPCODING_BRL=("DELTA_VALOR_UPCODING", "sum"),
            CID_INCOMP_COUNT=("FLAG_CID_INCOMPATIVEL", "sum"),
            UTI_SEM_LEITO_COUNT=("FLAG_UTI_SEM_LEITO_CNES", "sum"),
            SCORE_SOMA=("SCORE_ANOMALIA", "sum"),
        )
    )
    monthly.to_parquet(GOLD_DIR / "monthly_summary.parquet", index=False, compression="zstd")

    # 4. Resumo por município
    muni = (
        df_scored.groupby(["MUNICIPIO_NOME"], as_index=False)
        .agg(
            HOSPITAIS=("CNES", "nunique"),
            TOTAL_AIHS=("N_AIH", "count"),
            VALOR_TOTAL_BRL=("VAL_TOT", "sum"),
            AIHS_CRITICAS=("SEVERIDADE", lambda s: int((s == "Crítico").sum())),
            VALOR_CRITICO_BRL=("VAL_TOT", lambda s: float(s[df_scored.loc[s.index, "SEVERIDADE"] == "Crítico"].sum())),
            AIHS_UPCODING=("RULE_UPCODING_FORTE", "sum"),
            GANHO_UPCODING_BRL=("DELTA_VALOR_UPCODING", "sum"),
            SCORE_MEDIO=("SCORE_ANOMALIA", "mean"),
        )
        .sort_values("VALOR_CRITICO_BRL", ascending=False)
    )
    muni["TAXA_CRITICOS_PCT"] = (muni["AIHS_CRITICAS"] / muni["TOTAL_AIHS"].clip(lower=1) * 100.0).round(2)
    muni.to_parquet(GOLD_DIR / "municipality_summary.parquet", index=False, compression="zstd")

    # 5. Ranking de pares de Upcoding (PROC_SOLIC -> PROC_REA)
    up_df = df_scored[df_scored["DELTA_VALOR_UPCODING"] > 0]
    if not up_df.empty:
        up_summary = (
            up_df.groupby(
                ["PROC_SOLIC", "NO_PROCEDIMENTO_SOLIC", "PROC_REA", "NO_PROCEDIMENTO_REA"],
                as_index=False,
            )
            .agg(
                OCORRENCIAS=("N_AIH", "count"),
                HOSPITAIS=("CNES", "nunique"),
                GANHO_TOTAL_SIGTAP_BRL=("DELTA_VALOR_UPCODING", "sum"),
                GANHO_MEDIO_SIGTAP_BRL=("DELTA_VALOR_UPCODING", "mean"),
                RATIO_MEDIO=("RATIO_VALOR_UPCODING", "mean"),
                VALOR_FATURADO_TOTAL_BRL=("VAL_TOT", "sum"),
                SCORE_MEDIO=("SCORE_ANOMALIA", "mean"),
            )
            .sort_values("GANHO_TOTAL_SIGTAP_BRL", ascending=False)
            .head(500)
        )
    else:
        up_summary = pd.DataFrame(columns=[
            "PROC_SOLIC", "NO_PROCEDIMENTO_SOLIC", "PROC_REA", "NO_PROCEDIMENTO_REA",
            "OCORRENCIAS", "HOSPITAIS", "GANHO_TOTAL_SIGTAP_BRL", "GANHO_MEDIO_SIGTAP_BRL",
            "RATIO_MEDIO", "VALOR_FATURADO_TOTAL_BRL", "SCORE_MEDIO",
        ])
    up_summary.to_parquet(GOLD_DIR / "upcoding_summary.parquet", index=False, compression="zstd")

    # 6. Ranking de Incompatibilidades Oficiais CID x Procedimento (SIGTAP)
    cid_df = df_scored[df_scored["FLAG_CID_INCOMPATIVEL"] == 1]
    if not cid_df.empty:
        cid_summary = (
            cid_df.groupby(
                ["PROC_REA", "NO_PROCEDIMENTO_REA", "DIAG_PRINC", "NO_CID_PRINC"],
                as_index=False,
            )
            .agg(
                OCORRENCIAS=("N_AIH", "count"),
                HOSPITAIS=("CNES", "nunique"),
                VALOR_TOTAL_BRL=("VAL_TOT", "sum"),
                SCORE_MEDIO=("SCORE_ANOMALIA", "mean"),
            )
            .sort_values("VALOR_TOTAL_BRL", ascending=False)
            .head(500)
        )
    else:
        cid_summary = pd.DataFrame(columns=[
            "PROC_REA", "NO_PROCEDIMENTO_REA", "DIAG_PRINC", "NO_CID_PRINC",
            "OCORRENCIAS", "HOSPITAIS", "VALOR_TOTAL_BRL", "SCORE_MEDIO",
        ])
    cid_summary.to_parquet(GOLD_DIR / "cid_incompat_summary.parquet", index=False, compression="zstd")

    # 7. Comparador Hospital A vs Hospital B nos procedimentos mais relevantes (n >= 5 por hospital)
    hosp_proc = (
        df_scored.groupby(
            ["CNES", "NOME_HOSPITAL", "PORTE_HOSPITAL", "PROC_REA", "NO_PROCEDIMENTO_REA"],
            as_index=False,
        )
        .agg(
            AIHS=("N_AIH", "count"),
            CUSTO_MEDIO_SEM_UTI=("VAL_SEM_UTI", "mean"),
            CUSTO_MEDIANO_ESTRATO=("MEDIANA_CUSTO", "median"),
            DIAS_MEDIOS=("DIAS_PERM", "mean"),
            DIAS_MEDIANOS_ESTRATO=("MEDIANA_DIAS", "median"),
            SCORE_MEDIO=("SCORE_ANOMALIA", "mean"),
        )
    )
    hosp_proc = hosp_proc[hosp_proc["AIHS"] >= 5].copy()
    hosp_proc["RAZAO_CUSTO_HOSP"] = (hosp_proc["CUSTO_MEDIO_SEM_UTI"] / hosp_proc["CUSTO_MEDIANO_ESTRATO"].clip(lower=1.0)).round(3)
    hosp_proc.to_parquet(GOLD_DIR / "hospital_proc_benchmark.parquet", index=False, compression="zstd")

    # 8. Distribuição de scores (histograma fino de 50 bins para a Home)
    counts, edges = pd.cut(df_scored["SCORE_ANOMALIA"], bins=50, retbins=True)
    hist_df = pd.DataFrame({
        "bin_start": [round(float(edges[i]), 3) for i in range(len(edges) - 1)],
        "bin_end": [round(float(edges[i + 1]), 3) for i in range(len(edges) - 1)],
        "count": [int(c) for c in counts.value_counts(sort=False).values],
    })
    hist_df.to_parquet(GOLD_DIR / "score_distribution.parquet", index=False, compression="zstd")

    # 9. Metadados + Validação JSON
    with open(GOLD_DIR / "validation_metrics.json", "w", encoding="utf-8") as fp:
        json.dump(exec_meta, fp, ensure_ascii=False, indent=2)

    total_mb = sum(p.stat().st_size for p in GOLD_DIR.glob("*")) / (1024 * 1024)
    print(f"[GOLD] Camada Gold salva em {GOLD_DIR} — Tamanho total compactado: {total_mb:.2f} MB")


def run_full_pipeline(
    uf: str = DEFAULT_UF,
    n_months: int = DEFAULT_N_MONTHS,
    competencias: List[str] | None = None,
    skip_ingest: bool = False,
    force_download: bool = False,
    worklist_top_n: int = 3500,
) -> Dict:
    ensure_dirs()
    uf_u = uf.upper().strip()

    if not skip_ingest:
        comps = competencias or discover_latest_common_competencias(uf_u, n_months=n_months)
        print(f"=== FASE 1: INGESTÃO DATASUS | UF={uf_u} | Competências={comps} ===")
        ingest_sih_rd(uf_u, comps, force=force_download)
        ingest_cnes(uf_u, comps, force=force_download)
        ingest_sigtap(target_competencia=comps[-1], force=force_download)
    else:
        print("=== PULANDO INGESTÃO (usando data/silver/ existente) ===")
        comps = competencias or []

    print("\n=== FASE 2: SILVER ENRICHED + ENGENHARIA DE FEATURES ===")
    build_enriched_silver()
    _, df_feat = run_feature_engineering()
    if not comps:
        comps = sorted(df_feat["COMPETENCIA"].unique().tolist())

    print("\n=== FASE 3: MOTOR DE REGRAS + ENSEMBLE ML + SHAP ===")
    df_rules = apply_audit_rules(df_feat)
    detector = HybridAnomalyDetector(random_state=42, n_estimators=250)
    df_scored, score_summary = detector.fit_score(df_rules)
    print(f"[ML] Resumo: {score_summary}")

    worklist, shap_meta = explain_top_anomalies(df_scored, top_n=worklist_top_n)

    print("\n=== FASE 4: BENCHMARK HOSPITALAR + VALIDAÇÃO SEM RÓTULOS ===")
    benchmark_df = build_hospital_benchmark(df_scored)
    df_enriched = pd.read_parquet(SILVER_DIR / "aih_enriched.parquet")
    validation_metrics = run_validation_suite(df_enriched=df_enriched, df_scored=df_scored)

    exec_meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "uf": uf_u,
        "competencias": comps,
        "score_summary": score_summary,
        "shap_meta": shap_meta,
        "validation": validation_metrics,
        "hospital_count": int(len(benchmark_df)),
    }

    _save_gold_aggregations(
        df_scored=df_scored,
        worklist=worklist,
        benchmark_df=benchmark_df,
        exec_meta=exec_meta,
    )
    print("\n=== PIPELINE COMPLETO FINALIZADO COM SUCESSO! ===")
    return exec_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline de Auditoria e Detecção de Anomalias em AIHs do SUS")
    parser.add_argument("--uf", default=DEFAULT_UF, help="Sigla da UF (ex: RS, SP, MG)")
    parser.add_argument("--months", type=int, default=DEFAULT_N_MONTHS, help="Últimos N meses consolidados")
    parser.add_argument("--competencias", default="", help="Lista explícita YYYYMM separada por vírgula (opcional)")
    parser.add_argument("--skip-ingest", action="store_true", help="Reutiliza arquivos da camada silver sem baixar")
    parser.add_argument("--force-download", action="store_true", help="Força re-download dos arquivos brutos")
    parser.add_argument("--worklist-top", type=int, default=3500, help="Tamanho da fila priorizada com SHAP")
    args = parser.parse_args()

    comps = [c.strip() for c in args.competencias.split(",") if c.strip()] if args.competencias else None
    run_full_pipeline(
        uf=args.uf,
        n_months=args.months,
        competencias=comps,
        skip_ingest=args.skip_ingest,
        force_download=args.force_download,
        worklist_top_n=args.worklist_top,
    )


if __name__ == "__main__":
    main()
