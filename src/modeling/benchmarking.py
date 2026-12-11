import numpy as np
import pandas as pd


def build_hospital_benchmark(df_scored: pd.DataFrame) -> pd.DataFrame:
    """
    Constrói tabela de Benchmarking de Eficiência Hospitalar (Case-Mix Adjusted) por CNES.
    Permite comparar hospitais do mesmo porte controlando pelo mix exato de procedimentos atendidos.
    """
    g = (
        df_scored.groupby(
            ["CNES", "NOME_HOSPITAL", "MUNICIPIO_NOME", "PORTE_HOSPITAL", "TIPO_UNIDADE_DESC"],
            as_index=False,
        )
        .agg(
            TOTAL_AIHS=("N_AIH", "count"),
            COMPETENCIAS_ATIVAS=("COMPETENCIA", "nunique"),
            LEITOS_SUS_TOTAL=("LEITOS_SUS_TOTAL", "max"),
            LEITOS_UTI_SUS=("LEITOS_UTI_SUS", "max"),
            VALOR_TOTAL_BRL=("VAL_TOT", "sum"),
            VALOR_SEM_UTI_OBS=("VAL_SEM_UTI", "sum"),
            VALOR_SEM_UTI_ESP=("MEDIANA_CUSTO", "sum"),
            EXCESSO_CUSTO_BRL=("EXCESSO_CUSTO_BRL", "sum"),
            DIAS_PERM_OBS=("DIAS_PERM", "sum"),
            DIAS_PERM_ESP=("MEDIANA_DIAS", "sum"),
            DIARIAS_UTI_TOTAL=("UTI_MES_TO", "sum"),
            AIHS_CRITICAS=("SEVERIDADE", lambda s: int((s == "Crítico").sum())),
            AIHS_ALTAS=("SEVERIDADE", lambda s: int((s == "Alto").sum())),
            VALOR_CRITICO_BRL=("VAL_TOT", lambda s: float(s[df_scored.loc[s.index, "SEVERIDADE"] == "Crítico"].sum())),
            AIHS_UPCODING=("RULE_UPCODING_FORTE", "sum"),
            GANHO_UPCODING_BRL=("DELTA_VALOR_UPCODING", "sum"),
            AIHS_CID_INCOMP=("FLAG_CID_INCOMPATIVEL", "sum"),
            AIHS_ALTA_PRECOCE=("FLAG_ALTA_PRECOCE_SUSPEITA", "sum"),
            AIHS_UTI_SEM_LEITO=("FLAG_UTI_SEM_LEITO_CNES", "sum"),
            SCORE_MEDIO=("SCORE_ANOMALIA", "mean"),
            SCORE_P90=("SCORE_ANOMALIA", lambda s: float(np.quantile(s, 0.90))),
            TAXA_MORTALIDADE_PCT=("MORTE", lambda s: float(s.mean() * 100.0)),
            OCUPACAO_UTI_MAX_PCT=("TAXA_OCUPACAO_UTI_MES", lambda s: float(s.max() * 100.0)),
            OCUPACAO_LEITOS_MEDIA_PCT=("TAXA_OCUPACAO_LEITOS_MES", lambda s: float(s.mean() * 100.0)),
        )
    )

    # Índices Case-Mix Adjusted (1.00 = exatamente na mediana esperada para o perfil de procedimentos do hospital)
    g["INDICE_CUSTO_AJUSTADO"] = (g["VALOR_SEM_UTI_OBS"] / np.maximum(g["VALOR_SEM_UTI_ESP"], 1.0)).round(3)
    g["INDICE_PERM_AJUSTADO"] = (g["DIAS_PERM_OBS"] / np.maximum(g["DIAS_PERM_ESP"], 1.0)).round(3)
    g["TICKET_MEDIO_BRL"] = (g["VALOR_TOTAL_BRL"] / np.maximum(g["TOTAL_AIHS"], 1)).round(2)
    g["PERMANENCIA_MEDIA_DIAS"] = (g["DIAS_PERM_OBS"] / np.maximum(g["TOTAL_AIHS"], 1)).round(2)
    g["TAXA_CRITICOS_PCT"] = (g["AIHS_CRITICAS"] / np.maximum(g["TOTAL_AIHS"], 1) * 100.0).round(2)
    g["TAXA_UPCODING_PCT"] = (g["AIHS_UPCODING"] / np.maximum(g["TOTAL_AIHS"], 1) * 100.0).round(2)
    g["SCORE_MEDIO"] = g["SCORE_MEDIO"].round(4)
    g["SCORE_P90"] = g["SCORE_P90"].round(4)
    g["TAXA_MORTALIDADE_PCT"] = g["TAXA_MORTALIDADE_PCT"].round(2)
    g["OCUPACAO_UTI_MAX_PCT"] = g["OCUPACAO_UTI_MAX_PCT"].round(1)
    g["OCUPACAO_LEITOS_MEDIA_PCT"] = g["OCUPACAO_LEITOS_MEDIA_PCT"].round(1)

    for col in ("VALOR_TOTAL_BRL", "VALOR_SEM_UTI_OBS", "VALOR_SEM_UTI_ESP", "EXCESSO_CUSTO_BRL", "VALOR_CRITICO_BRL", "GANHO_UPCODING_BRL"):
        g[col] = g[col].round(2)

    # Classificação executiva de eficiência/risco
    conds = [
        (g["TAXA_CRITICOS_PCT"] >= 5.0) | (g["INDICE_CUSTO_AJUSTADO"] >= 1.35) | (g["AIHS_UTI_SEM_LEITO"] > 0),
        (g["TAXA_CRITICOS_PCT"] >= 2.5) | (g["INDICE_CUSTO_AJUSTADO"] >= 1.15) | (g["INDICE_PERM_AJUSTADO"] >= 1.30),
        (g["INDICE_CUSTO_AJUSTADO"] <= 0.98) & (g["INDICE_PERM_AJUSTADO"] <= 1.05) & (g["TAXA_CRITICOS_PCT"] < 1.5),
    ]
    choices = [
        "Crítico (Desvio Sistêmico)",
        "Atenção (Acima do Esperado)",
        "Referência (Eficiente)",
    ]
    g["CLASSIFICACAO_EFICIENCIA"] = np.select(conds, choices, default="Dentro do Padrão")

    g = g.sort_values(by=["VALOR_CRITICO_BRL", "TAXA_CRITICOS_PCT"], ascending=[False, False]).reset_index(drop=True)
    return g
