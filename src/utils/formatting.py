def format_brl(value: float) -> str:
    if value is None:
        return "R$ 0,00"
    formatted = f"{float(value):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"R$ {formatted}"


def format_brl_compact(value: float) -> str:
    v = float(value or 0.0)
    if abs(v) >= 1_000_000_000:
        return f"R$ {v / 1_000_000_000:.2f} bi".replace(".", ",")
    if abs(v) >= 1_000_000:
        return f"R$ {v / 1_000_000:.2f} mi".replace(".", ",")
    if abs(v) >= 1_000:
        return f"R$ {v / 1_000:.1f} mil".replace(".", ",")
    return format_brl(v)


def format_competencia(comp: str) -> str:
    s = str(comp or "").strip()
    if len(s) == 6 and s.isdigit():
        months = {
            "01": "Jan", "02": "Fev", "03": "Mar", "04": "Abr",
            "05": "Mai", "06": "Jun", "07": "Jul", "08": "Ago",
            "09": "Set", "10": "Out", "11": "Nov", "12": "Dez",
        }
        return f"{months.get(s[4:6], s[4:6])}/{s[:4]}"
    return s


FEATURE_LABELS_PT = {
    "Z_CUSTO": "Desvio de custo sem UTI vs. estrato",
    "Z_VAL_SH": "Desvio de serviços hospitalares (VAL_SH)",
    "Z_VAL_SP": "Desvio de serviços profissionais (VAL_SP)",
    "Z_DIAS": "Desvio de dias de permanência",
    "RAZAO_CUSTO_MEDIANA": "Razão custo observado / mediana do estrato",
    "RAZAO_DIAS_MEDIANA": "Razão permanência / mediana do estrato",
    "RATIO_VAL_SIGTAP": "Razão valor cobrado / tabela SIGTAP",
    "DELTA_VALOR_UPCODING": "Ganho financeiro por troca de código (Upcoding)",
    "RATIO_VALOR_UPCODING": "Multiplicador de valor (Realizado / Solicitado)",
    "RARIDADE_CID_PROC": "Raridade clínica da combinação CID × Procedimento",
    "RAZAO_CUSTO_VS_CID": "Custo acima da mediana para o mesmo CID-10",
    "RATIO_DIAS_SIGTAP": "Permanência vs. média oficial SIGTAP",
    "TAXA_OCUPACAO_UTI_MES": "Taxa de ocupação mensal de UTI (CNES)",
    "TAXA_OCUPACAO_LEITOS_MES": "Taxa de ocupação mensal de leitos SUS (CNES)",
    "TAXA_UPCODING_HOSP_MES": "Taxa mensal de upcoding do hospital",
    "FLAG_CID_INCOMPATIVEL": "Incompatibilidade oficial CID × Procedimento (SIGTAP)",
    "FLAG_IDADE_INCOMPATIVEL": "Idade fora da faixa permitida (SIGTAP)",
    "FLAG_SEXO_INCOMPATIVEL": "Sexo incompatível com o procedimento (SIGTAP)",
    "FLAG_ALTA_PRECOCE_SUSPEITA": "Alta precoce em cirurgia sem óbito",
    "FLAG_PERM_EXCESSIVA_SEM_UTI": "Permanência prolongada sem registro de UTI",
    "FLAG_UTI_SEM_LEITO_CNES": "Cobrança de UTI sem leito UTI cadastrado no CNES",
    "FLAG_SUPERLOTACAO_UTI_CNES": "Faturamento de UTI acima da capacidade CNES (>108%)",
    "FLAG_ALTA_COMP_PEQUENO_PORTE": "Alta complexidade em hospital de pequeno porte",
    "VAL_SP_PROP": "Proporção de serviços profissionais na conta",
    "RULE_RISK_SCORE": "Score de violações determinísticas (SIGTAP/CNES)",
}
