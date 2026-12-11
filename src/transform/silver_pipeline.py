from pathlib import Path
import duckdb

from src.config import SILVER_DIR


def build_enriched_silver() -> Path:
    """
    Executa o join analítico em DuckDB unificando:
      - SIH-SUS (sih_rd.parquet)
      - CNES Estabelecimentos + Leitos (cnes_hospitais.parquet)
      - SIGTAP Procedimentos (para PROC_REA e PROC_SOLIC)
      - SIGTAP CID-10 (descrição do diagnóstico principal)
      - SIGTAP Relação Oficial Procedimento x CID-10 (compatibilidade clínica)
    Salva data/silver/aih_enriched.parquet.
    """
    sih_p = (SILVER_DIR / "sih_rd.parquet").as_posix()
    cnes_p = (SILVER_DIR / "cnes_hospitais.parquet").as_posix()
    proc_p = (SILVER_DIR / "sigtap_procedimentos.parquet").as_posix()
    cid_p = (SILVER_DIR / "sigtap_cid.parquet").as_posix()
    rel_p = (SILVER_DIR / "sigtap_proc_cid.parquet").as_posix()
    out_path = SILVER_DIR / "aih_enriched.parquet"

    con = duckdb.connect()
    try:
        query = f"""
        WITH sih AS (
            SELECT * FROM read_parquet('{sih_p}')
        ),
        cnes_by_comp AS (
            SELECT * FROM read_parquet('{cnes_p}')
        ),
        cnes_latest AS (
            SELECT * EXCLUDE (rn) FROM (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY CNES ORDER BY COMPETENCIA DESC) AS rn
                FROM cnes_by_comp
            ) WHERE rn = 1
        ),
        proc AS (
            SELECT * FROM read_parquet('{proc_p}')
        ),
        cid AS (
            SELECT * FROM read_parquet('{cid_p}')
        ),
        rel_proc_cid AS (
            SELECT DISTINCT CO_PROCEDIMENTO, CO_CID FROM read_parquet('{rel_p}')
        ),
        procs_com_restricao_cid AS (
            SELECT DISTINCT CO_PROCEDIMENTO, 1 AS PROC_TEM_RESTRICAO_CID
            FROM rel_proc_cid
        )
        SELECT
            s.*,
            COALESCE(c1.NOME_HOSPITAL, c2.NOME_HOSPITAL, 'Hospital CNES ' || s.CNES) AS NOME_HOSPITAL,
            COALESCE(c1.MUNICIPIO_NOME, c2.MUNICIPIO_NOME, s.MUNIC_MOV) AS MUNICIPIO_NOME,
            COALESCE(c1.TIPO_UNIDADE_DESC, c2.TIPO_UNIDADE_DESC, 'Não Informado') AS TIPO_UNIDADE_DESC,
            COALESCE(c1.PORTE_HOSPITAL, c2.PORTE_HOSPITAL, 'Sem Leitos / Não Informado') AS PORTE_HOSPITAL,
            COALESCE(c1.LEITOS_EXIST_TOTAL, c2.LEITOS_EXIST_TOTAL, 0) AS LEITOS_EXIST_TOTAL,
            COALESCE(c1.LEITOS_SUS_TOTAL, c2.LEITOS_SUS_TOTAL, 0) AS LEITOS_SUS_TOTAL,
            COALESCE(c1.LEITOS_UTI_EXIST, c2.LEITOS_UTI_EXIST, 0) AS LEITOS_UTI_EXIST,
            COALESCE(c1.LEITOS_UTI_SUS, c2.LEITOS_UTI_SUS, 0) AS LEITOS_UTI_SUS,
            COALESCE(c1.TEM_UTI_SUS, c2.TEM_UTI_SUS, 0) AS TEM_UTI_SUS_CNES,
            COALESCE(c1.TP_GESTAO, c2.TP_GESTAO, '') AS TP_GESTAO_CNES,

            COALESCE(pr.NO_PROCEDIMENTO, 'Procedimento ' || s.PROC_REA) AS NO_PROCEDIMENTO_REA,
            COALESCE(pr.VL_SH, 0.0) AS VL_SH_SIGTAP_REA,
            COALESCE(pr.VL_SP, 0.0) AS VL_SP_SIGTAP_REA,
            COALESCE(pr.VL_TOTAL_SIGTAP, 0.0) AS VL_TOTAL_SIGTAP_REA,
            COALESCE(pr.DIAS_PERM_SIGTAP, 0) AS DIAS_PERM_SIGTAP,
            COALESCE(pr.IDADE_MIN_ANOS, 0.0) AS IDADE_MIN_SIGTAP,
            COALESCE(pr.IDADE_MAX_ANOS, 130.0) AS IDADE_MAX_SIGTAP,
            COALESCE(pr.TP_SEXO_SIGTAP, 'I') AS TP_SEXO_SIGTAP,
            COALESCE(pr.TP_COMPLEXIDADE_SIGTAP, '') AS TP_COMPLEXIDADE_SIGTAP,
            COALESCE(pr.CO_FINANCIAMENTO_SIGTAP, '') AS CO_FINANCIAMENTO_SIGTAP,

            COALESCE(ps.NO_PROCEDIMENTO, 'Procedimento ' || s.PROC_SOLIC) AS NO_PROCEDIMENTO_SOLIC,
            COALESCE(ps.VL_TOTAL_SIGTAP, 0.0) AS VL_TOTAL_SIGTAP_SOLIC,

            COALESCE(cd.NO_CID, 'CID ' || s.DIAG_PRINC) AS NO_CID_PRINC,

            COALESCE(prc.PROC_TEM_RESTRICAO_CID, 0) AS PROC_TEM_RESTRICAO_CID,
            CASE
                WHEN rel_exact.CO_CID IS NOT NULL OR rel_prefix.CO_CID IS NOT NULL THEN 1
                ELSE 0
            END AS CID_COMPATIVEL_SIGTAP
        FROM sih s
        LEFT JOIN cnes_by_comp c1 ON s.CNES = c1.CNES AND s.COMPETENCIA = c1.COMPETENCIA
        LEFT JOIN cnes_latest c2 ON s.CNES = c2.CNES
        LEFT JOIN proc pr ON s.PROC_REA = pr.CO_PROCEDIMENTO
        LEFT JOIN proc ps ON s.PROC_SOLIC = ps.CO_PROCEDIMENTO
        LEFT JOIN cid cd ON s.DIAG_PRINC = cd.CO_CID
        LEFT JOIN procs_com_restricao_cid prc ON s.PROC_REA = prc.CO_PROCEDIMENTO
        LEFT JOIN rel_proc_cid rel_exact ON s.PROC_REA = rel_exact.CO_PROCEDIMENTO AND s.DIAG_PRINC = rel_exact.CO_CID
        LEFT JOIN rel_proc_cid rel_prefix ON s.PROC_REA = rel_prefix.CO_PROCEDIMENTO AND SUBSTR(s.DIAG_PRINC, 1, 3) = rel_prefix.CO_CID
        """
        con.execute(f"COPY ({query}) TO '{out_path.as_posix()}' (FORMAT PARQUET, COMPRESSION SNAPPY)")
        stats = con.execute(
            f"SELECT COUNT(*), COUNT(DISTINCT CNES), SUM(VAL_TOT), AVG(CASE WHEN VL_TOTAL_SIGTAP_REA > 0 THEN 1.0 ELSE 0.0 END) FROM read_parquet('{out_path.as_posix()}')"
        ).fetchone()
    finally:
        con.close()

    print(
        f"[SILVER] aih_enriched.parquet criado: {stats[0]:,} AIHs | {stats[1]} hospitais | "
        f"R$ {stats[2]:,.2f} | Cobertura SIGTAP: {stats[3]*100:.1f}%"
    )
    return out_path
