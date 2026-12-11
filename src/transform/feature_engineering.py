from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from src.config import SIGTAP_GROUPS, SILVER_DIR


def _compute_group_robust_stats(
    df: pd.DataFrame,
    group_cols: list[str],
    value_col: str,
    prefix: str,
) -> pd.DataFrame:
    """Calcula mediana, MAD, P90, P95 e contagem por estrato."""
    grouped = df.groupby(group_cols, observed=True)[value_col]
    med = grouped.median()
    cnt = grouped.size()
    p90 = grouped.quantile(0.90)
    p95 = grouped.quantile(0.95)

    # MAD = median(|x - median|)
    med_mapped = df.set_index(group_cols).index.map(med)
    abs_dev = pd.Series(np.abs(df[value_col].to_numpy() - np.asarray(med_mapped, dtype=float)), index=df.index)
    mad = abs_dev.groupby([df[c] for c in group_cols], observed=True).median()

    stats = pd.DataFrame({
        f"{prefix}_med": med,
        f"{prefix}_mad": mad,
        f"{prefix}_p90": p90,
        f"{prefix}_p95": p95,
        f"{prefix}_n": cnt,
    }).reset_index()
    return stats


def _hierarchical_robust_normalize(
    df: pd.DataFrame,
    value_col: str,
    log_col: str,
    strata_levels: list[list[str]],
    min_counts: list[int],
    out_prefix: str,
) -> pd.DataFrame:
    """
    Normalização robusta hierárquica (Mediana + MAD em escala log1p) com fallback por estrato.
    Evita falsos positivos em procedimentos caros/raros e imita a lógica real de auditoria médica.
    """
    n_rows = len(df)
    final_med_raw = np.full(n_rows, np.nan, dtype=float)
    final_p90_raw = np.full(n_rows, np.nan, dtype=float)
    final_p95_raw = np.full(n_rows, np.nan, dtype=float)
    final_med_log = np.full(n_rows, np.nan, dtype=float)
    final_mad_log = np.full(n_rows, np.nan, dtype=float)
    final_n = np.zeros(n_rows, dtype=int)

    for cols, min_n in zip(strata_levels, min_counts):
        st_raw = _compute_group_robust_stats(df, cols, value_col, "r")
        st_log = _compute_group_robust_stats(df, cols, log_col, "l")
        st = st_raw.merge(st_log[cols + ["l_med", "l_mad"]], on=cols, how="left")

        joined = df[cols].merge(st, on=cols, how="left")
        mask = np.isnan(final_med_log) & (joined["r_n"].fillna(0).to_numpy() >= min_n)

        final_med_raw[mask] = joined["r_med"].to_numpy()[mask]
        final_p90_raw[mask] = joined["r_p90"].to_numpy()[mask]
        final_p95_raw[mask] = joined["r_p95"].to_numpy()[mask]
        final_med_log[mask] = joined["l_med"].to_numpy()[mask]
        final_mad_log[mask] = joined["l_mad"].to_numpy()[mask]
        final_n[mask] = joined["r_n"].fillna(0).astype(int).to_numpy()[mask]

    # Fallback global para estratos ultrarraros
    still_nan = np.isnan(final_med_log)
    if still_nan.any():
        final_med_raw[still_nan] = float(df[value_col].median())
        final_p90_raw[still_nan] = float(df[value_col].quantile(0.90))
        final_p95_raw[still_nan] = float(df[value_col].quantile(0.95))
        final_med_log[still_nan] = float(df[log_col].median())
        final_mad_log[still_nan] = float(np.median(np.abs(df[log_col] - df[log_col].median())))
        final_n[still_nan] = len(df)

    # Robust Z-Score com piso mínimo de dispersão (evita explosão quando MAD=0 em procedimentos tabelados fixos)
    scale = np.maximum(1.4826 * final_mad_log, 0.12)
    z_robusto = (df[log_col].to_numpy() - final_med_log) / scale
    z_robusto = np.clip(z_robusto, -10.0, 15.0)

    out = pd.DataFrame(index=df.index)
    out[f"Z_{out_prefix}"] = np.round(z_robusto, 4)
    out[f"MEDIANA_{out_prefix}"] = np.round(final_med_raw, 2)
    out[f"P90_{out_prefix}"] = np.round(final_p90_raw, 2)
    out[f"P95_{out_prefix}"] = np.round(final_p95_raw, 2)
    out[f"N_ESTRATO_{out_prefix}"] = final_n
    return out


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Constrói toda a matriz de features anti-falso-positivo para auditoria de AIHs do SUS.
    Função pura (recebe DataFrame enriquecido, retorna DataFrame com features) — fácil de testar e reutilizar na validação sintética!
    """
    df = df.copy()

    # 1. Decomposição financeira limpa (separa UTI/UCI legítima do custo base da internação)
    df["VAL_UTI_TOTAL"] = (df["VAL_UTI"].clip(lower=0.0) + df["VAL_UCI"].clip(lower=0.0)).round(2)
    df["VAL_SEM_UTI"] = (df["VAL_TOT"] - df["VAL_UTI_TOTAL"]).clip(lower=0.0).round(2)
    df["TEM_UTI"] = ((df["UTI_MES_TO"] > 0) | (df["VAL_UTI_TOTAL"] > 0)).astype("int8")
    df["PROP_UTI"] = np.where(df["VAL_TOT"] > 0, df["VAL_UTI_TOTAL"] / df["VAL_TOT"], 0.0).clip(0.0, 1.0).round(4)
    df["VAL_SH_POR_DIA"] = (df["VAL_SH"] / np.maximum(df["DIAS_PERM"], 1)).round(2)
    df["VAL_SP_PROP"] = np.where(df["VAL_TOT"] > 0, df["VAL_SP"] / df["VAL_TOT"], 0.0).clip(0.0, 1.0).round(4)

    # Identifica FAEC / OPME / Alta Complexidade legítima
    df["IS_FAEC"] = ((df["FINANC"] == "04") | (df["CO_FINANCIAMENTO_SIGTAP"] == "04")).astype("int8")
    df["GRUPO_PROC_DESC"] = df["GRUPO_PROC"].map(SIGTAP_GROUPS).fillna("Outros Procedimentos")

    # Razão contra o valor de referência oficial do SIGTAP (somente quando referência > 0)
    has_sigtap_ref = df["VL_TOTAL_SIGTAP_REA"] > 0
    df["RATIO_VAL_SIGTAP"] = np.where(
        has_sigtap_ref,
        (df["VAL_SEM_UTI"] / np.maximum(df["VL_TOTAL_SIGTAP_REA"], 1.0)).clip(0.0, 25.0),
        1.0,
    ).round(3)

    # Escala log para normalização robusta
    df["_LOG_VAL_SEM_UTI"] = np.log1p(df["VAL_SEM_UTI"].clip(lower=0.0))
    df["_LOG_VAL_SH"] = np.log1p(df["VAL_SH"].clip(lower=0.0))
    df["_LOG_VAL_SP"] = np.log1p(df["VAL_SP"].clip(lower=0.0))
    df["_LOG_DIAS"] = np.log1p(df["DIAS_PERM"].clip(lower=0.0))

    # 2. Normalização Robusta Hierárquica Intra-Estrato (PROC_REA x PORTE x TEM_UTI)
    cost_strata = [
        ["PROC_REA", "PORTE_HOSPITAL", "TEM_UTI"],
        ["PROC_REA", "TEM_UTI"],
        ["SUBGRUPO_PROC", "PORTE_HOSPITAL", "TEM_UTI"],
        ["GRUPO_PROC", "TEM_UTI"],
    ]
    cost_min_n = [25, 15, 15, 10]

    cost_stats = _hierarchical_robust_normalize(df, "VAL_SEM_UTI", "_LOG_VAL_SEM_UTI", cost_strata, cost_min_n, "CUSTO")
    sh_stats = _hierarchical_robust_normalize(df, "VAL_SH", "_LOG_VAL_SH", cost_strata, cost_min_n, "VAL_SH")
    sp_stats = _hierarchical_robust_normalize(df, "VAL_SP", "_LOG_VAL_SP", cost_strata, cost_min_n, "VAL_SP")

    # Para dias de permanência, estratificamos também por MORTE (óbito precoce não é alta indevida!)
    dias_strata = [
        ["PROC_REA", "MORTE", "TEM_UTI"],
        ["PROC_REA", "TEM_UTI"],
        ["SUBGRUPO_PROC", "MORTE", "TEM_UTI"],
        ["GRUPO_PROC", "TEM_UTI"],
    ]
    dias_stats = _hierarchical_robust_normalize(df, "DIAS_PERM", "_LOG_DIAS", dias_strata, [25, 15, 15, 10], "DIAS")

    df = pd.concat(
        [
            df,
            cost_stats,
            sh_stats[["Z_VAL_SH"]],
            sp_stats[["Z_VAL_SP"]],
            dias_stats,
        ],
        axis=1,
    )

    df["RAZAO_CUSTO_MEDIANA"] = (df["VAL_SEM_UTI"] / np.maximum(df["MEDIANA_CUSTO"], 1.0)).clip(0.0, 30.0).round(3)
    df["RAZAO_DIAS_MEDIANA"] = (df["DIAS_PERM"] / np.maximum(df["MEDIANA_DIAS"], 1.0)).clip(0.0, 30.0).round(3)
    df["EXCESSO_CUSTO_BRL"] = (df["VAL_SEM_UTI"] - df["MEDIANA_CUSTO"]).clip(lower=0.0).round(2)

    # 3. Sinais de Upcoding & Compatibilidade Clínica (SIH x SIGTAP)
    df["FLAG_PROC_ALTERADO"] = (
        (df["PROC_REA"] != df["PROC_SOLIC"])
        & (df["PROC_SOLIC"].str.len() == 10)
        & (df["PROC_SOLIC"] != "0000000000")
    ).astype("int8")

    both_sigtap_valid = (df["FLAG_PROC_ALTERADO"] == 1) & (df["VL_TOTAL_SIGTAP_REA"] > 0) & (df["VL_TOTAL_SIGTAP_SOLIC"] > 0)
    df["DELTA_VALOR_UPCODING"] = np.where(
        both_sigtap_valid,
        (df["VL_TOTAL_SIGTAP_REA"] - df["VL_TOTAL_SIGTAP_SOLIC"]).clip(lower=0.0),
        0.0,
    ).round(2)
    df["RATIO_VALOR_UPCODING"] = np.where(
        both_sigtap_valid,
        (df["VL_TOTAL_SIGTAP_REA"] / np.maximum(df["VL_TOTAL_SIGTAP_SOLIC"], 1.0)).clip(0.0, 20.0),
        1.0,
    ).round(3)

    # Incompatibilidade oficial SIGTAP Procedimento x CID-10
    df["FLAG_CID_INCOMPATIVEL"] = (
        (df["PROC_TEM_RESTRICAO_CID"] == 1) & (df["CID_COMPATIVEL_SIGTAP"] == 0)
    ).astype("int8")

    # Raridade empírica P(PROC_REA | DIAG_PRINC) e desvio de custo dentro do mesmo CID
    cid_counts = df.groupby("DIAG_PRINC")["N_AIH"].transform("count")
    cid_proc_counts = df.groupby(["DIAG_PRINC", "PROC_REA"])["N_AIH"].transform("count")
    prob_proc_given_cid = (cid_proc_counts / np.maximum(cid_counts, 1)).clip(lower=1e-5)
    df["RARIDADE_CID_PROC"] = np.where(cid_counts >= 15, -np.log(prob_proc_given_cid), 0.0).clip(0.0, 10.0).round(3)

    med_val_cid = df.groupby("DIAG_PRINC")["VAL_SEM_UTI"].transform("median")
    df["RAZAO_CUSTO_VS_CID"] = np.where(
        cid_counts >= 15,
        (df["VAL_SEM_UTI"] / np.maximum(med_val_cid, 1.0)).clip(0.0, 25.0),
        1.0,
    ).round(3)

    # Violação de idade e sexo frente à tabela SIGTAP (tolerância de 0.5 ano nas bordas)
    df["FLAG_IDADE_INCOMPATIVEL"] = (
        (df["IDADE_ANOS"] < (df["IDADE_MIN_SIGTAP"] - 0.5))
        | (df["IDADE_ANOS"] > (df["IDADE_MAX_SIGTAP"] + 0.5))
    ).astype("int8")

    # No SIH-SUS: SEXO '1' = Masculino, '3' (ou '2' em versões antigas) = Feminino
    # No SIGTAP: TP_SEXO_SIGTAP 'M' = Masculino, 'F' = Feminino, 'I'/'N' = Indiferente
    df["FLAG_SEXO_INCOMPATIVEL"] = (
        ((df["TP_SEXO_SIGTAP"] == "M") & (df["SEXO"].isin(["2", "3", "F"])))
        | ((df["TP_SEXO_SIGTAP"] == "F") & (df["SEXO"].isin(["1", "M"])))
    ).astype("int8")

    # 4. Sinais de Permanência Anômala
    df["RATIO_DIAS_SIGTAP"] = np.where(
        df["DIAS_PERM_SIGTAP"] > 0,
        (df["DIAS_PERM"] / np.maximum(df["DIAS_PERM_SIGTAP"], 1)).clip(0.0, 25.0),
        1.0,
    ).round(3)

    # Cobrança que inicia com '3' indica transferência para outro estabelecimento (não é alta precoce)
    is_transferencia = df["COBRANCA"].astype(str).str.startswith("3")
    df["FLAG_ALTA_PRECOCE_SUSPEITA"] = (
        (df["GRUPO_PROC"] == "04")
        & (df["DIAS_PERM_SIGTAP"] >= 3)
        & (df["DIAS_PERM"] <= 1)
        & (df["MORTE"] == 0)
        & (~is_transferencia)
    ).astype("int8")

    df["FLAG_PERM_EXCESSIVA_SEM_UTI"] = (
        (df["DIAS_PERM"] > df["P95_DIAS"])
        & (df["DIAS_PERM"] >= 15)
        & (df["TEM_UTI"] == 0)
    ).astype("int8")

    # 5. Sinais Estruturais e Sistêmicos (SIH x CNES por hospital e competência)
    hosp_mes = (
        df.groupby(["COMPETENCIA", "CNES"], as_index=False)
        .agg(
            AIHS_HOSP_MES=("N_AIH", "count"),
            DIARIAS_UTI_HOSP_MES=("UTI_MES_TO", "sum"),
            DIARIAS_GERAL_HOSP_MES=("DIAS_PERM", "sum"),
            UPCODING_POS_HOSP_MES=("DELTA_VALOR_UPCODING", lambda s: int((s > 200.0).sum())),
            LEITOS_UTI_REF=("LEITOS_UTI_SUS", "max"),
            LEITOS_SUS_REF=("LEITOS_SUS_TOTAL", "max"),
        )
    )
    hosp_mes["TAXA_OCUPACAO_UTI_MES"] = np.where(
        hosp_mes["LEITOS_UTI_REF"] > 0,
        hosp_mes["DIARIAS_UTI_HOSP_MES"] / (hosp_mes["LEITOS_UTI_REF"] * 30.0),
        np.where(hosp_mes["DIARIAS_UTI_HOSP_MES"] > 0, 2.0, 0.0),
    ).clip(0.0, 5.0).round(3)

    hosp_mes["TAXA_OCUPACAO_LEITOS_MES"] = np.where(
        hosp_mes["LEITOS_SUS_REF"] > 0,
        hosp_mes["DIARIAS_GERAL_HOSP_MES"] / (hosp_mes["LEITOS_SUS_REF"] * 30.0),
        0.0,
    ).clip(0.0, 5.0).round(3)

    hosp_mes["TAXA_UPCODING_HOSP_MES"] = (
        hosp_mes["UPCODING_POS_HOSP_MES"] / np.maximum(hosp_mes["AIHS_HOSP_MES"], 1)
    ).round(4)

    df = df.merge(
        hosp_mes[
            [
                "COMPETENCIA", "CNES", "AIHS_HOSP_MES", "DIARIAS_UTI_HOSP_MES",
                "TAXA_OCUPACAO_UTI_MES", "TAXA_OCUPACAO_LEITOS_MES", "TAXA_UPCODING_HOSP_MES",
            ]
        ],
        on=["COMPETENCIA", "CNES"],
        how="left",
    )

    df["FLAG_UTI_SEM_LEITO_CNES"] = ((df["TEM_UTI"] == 1) & (df["LEITOS_UTI_SUS"] == 0)).astype("int8")
    df["FLAG_SUPERLOTACAO_UTI_CNES"] = ((df["TEM_UTI"] == 1) & (df["TAXA_OCUPACAO_UTI_MES"] > 1.08)).astype("int8")
    df["FLAG_ALTA_COMP_PEQUENO_PORTE"] = (
        (df["LEITOS_SUS_TOTAL"] > 0)
        & (df["LEITOS_SUS_TOTAL"] < 50)
        & ((df["COMPLEX"] == "03") | (df["TP_COMPLEXIDADE_SIGTAP"] == "3"))
    ).astype("int8")

    # Remove colunas temporárias de log
    df = df.drop(columns=["_LOG_VAL_SEM_UTI", "_LOG_VAL_SH", "_LOG_VAL_SP", "_LOG_DIAS"])
    return df


def run_feature_engineering() -> Tuple[Path, pd.DataFrame]:
    in_path = SILVER_DIR / "aih_enriched.parquet"
    out_path = SILVER_DIR / "aih_features.parquet"
    df = pd.read_parquet(in_path)
    df_feat = engineer_features(df)
    df_feat.to_parquet(out_path, index=False, compression="snappy")
    print(
        f"[FEATURES] aih_features.parquet salvo ({len(df_feat):,} AIHs, {len(df_feat.columns)} colunas) | "
        f"Proc alterado: {df_feat['FLAG_PROC_ALTERADO'].sum():,} | "
        f"CID incompatível: {df_feat['FLAG_CID_INCOMPATIVEL'].sum():,} | "
        f"Alta precoce: {df_feat['FLAG_ALTA_PRECOCE_SUSPEITA'].sum():,} | "
        f"UTI sem leito CNES: {df_feat['FLAG_UTI_SEM_LEITO_CNES'].sum():,}"
    )
    return out_path, df_feat
