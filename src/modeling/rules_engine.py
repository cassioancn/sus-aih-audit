import numpy as np
import pandas as pd


def apply_audit_rules(df: pd.DataFrame) -> pd.DataFrame:
    """
    Camada 1 — Motor de Regras Determinísticas de Auditoria (SIGTAP + CNES + Regras Clínicas).
    Produz flags auditáveis claras, categoria principal da anomalia e RULE_RISK_SCORE em [0, 1].
    """
    out = df.copy()

    # Regras de alto impacto / violações regulatórias e operacionais
    r_uti_sem_leito = (out["FLAG_UTI_SEM_LEITO_CNES"] == 1)
    r_superlot_uti = (out["FLAG_SUPERLOTACAO_UTI_CNES"] == 1)
    r_cid_incomp = (out["FLAG_CID_INCOMPATIVEL"] == 1)
    r_sexo_incomp = (out["FLAG_SEXO_INCOMPATIVEL"] == 1)
    r_idade_incomp = (out["FLAG_IDADE_INCOMPATIVEL"] == 1)
    r_alta_precoce = (out["FLAG_ALTA_PRECOCE_SUSPEITA"] == 1)
    r_perm_excessiva = (out["FLAG_PERM_EXCESSIVA_SEM_UTI"] == 1)
    r_peq_porte_alta = (out["FLAG_ALTA_COMP_PEQUENO_PORTE"] == 1)

    # Upcoding financeiro expressivo: troca de código com ganho >= R$ 350 e >= +40%
    r_upcoding_forte = (
        (out["FLAG_PROC_ALTERADO"] == 1)
        & (out["DELTA_VALOR_UPCODING"] >= 350.0)
        & (out["RATIO_VALOR_UPCODING"] >= 1.40)
    )
    # Desvio extremo de custo sem UTI (dentro do mesmo procedimento e porte!)
    # Ignora FAEC/OPME isoladamente se o ratio vs mediana do próprio procedimento não passar de 2.8x
    r_custo_extremo = (
        (out["Z_CUSTO"] >= 3.5)
        & (out["RAZAO_CUSTO_MEDIANA"] >= 2.5)
        & (out["EXCESSO_CUSTO_BRL"] >= 500.0)
    )

    out["RULE_UPCODING_FORTE"] = r_upcoding_forte.astype("int8")
    out["RULE_CUSTO_EXTREMO"] = r_custo_extremo.astype("int8")

    # Pontuação determinística ponderada (cap em 1.0)
    rule_score = (
        0.55 * r_uti_sem_leito.astype(float)
        + 0.45 * r_sexo_incomp.astype(float)
        + 0.40 * r_cid_incomp.astype(float)
        + 0.35 * r_superlot_uti.astype(float)
        + 0.30 * r_idade_incomp.astype(float)
        + 0.40 * r_upcoding_forte.astype(float)
        + 0.35 * r_custo_extremo.astype(float)
        + 0.30 * r_alta_precoce.astype(float)
        + 0.25 * r_perm_excessiva.astype(float)
        + 0.25 * r_peq_porte_alta.astype(float)
    )
    out["RULE_RISK_SCORE"] = np.clip(rule_score, 0.0, 1.0).round(4)

    # Contagem de regras disparadas e flag de violação crítica determinística
    out["N_REGRAS_DISPARADAS"] = (
        r_uti_sem_leito.astype(int)
        + r_superlot_uti.astype(int)
        + r_cid_incomp.astype(int)
        + r_sexo_incomp.astype(int)
        + r_idade_incomp.astype(int)
        + r_upcoding_forte.astype(int)
        + r_custo_extremo.astype(int)
        + r_alta_precoce.astype(int)
        + r_perm_excessiva.astype(int)
        + r_peq_porte_alta.astype(int)
    ).astype("int16")

    out["HAS_CRITICAL_RULE"] = (
        r_uti_sem_leito | r_sexo_incomp | r_cid_incomp | (r_upcoding_forte & (out["DELTA_VALOR_UPCODING"] >= 1500.0))
    ).astype("int8")

    # Classificação da tipologia principal de risco (útil para filtros da equipe de auditoria)
    conditions = [
        r_uti_sem_leito | r_superlot_uti | r_peq_porte_alta,
        r_upcoding_forte | r_cid_incomp,
        r_sexo_incomp | r_idade_incomp,
        r_custo_extremo,
        r_alta_precoce | r_perm_excessiva,
    ]
    choices = [
        "Inconsistência Estrutural (CNES)",
        "Suspeita de Upcoding / SIGTAP",
        "Inconsistência Cadastral (SIGTAP)",
        "Desvio de Custo Intra-Estrato",
        "Desvio de Permanência",
    ]
    out["TIPO_ANOMALIA_PRINCIPAL"] = np.select(conditions, choices, default="Padrão Multivariado (ML)")
    return out
