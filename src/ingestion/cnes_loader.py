from pathlib import Path
from typing import Dict, List
import duckdb
import pandas as pd
import pysus
import requests

from src.config import (
    CNES_UTI_LEITO_CODES,
    RAW_DIR,
    SILVER_DIR,
    classify_hospital_size,
    ensure_dirs,
)


UF_TO_IBGE = {
    "RO": 11, "AC": 12, "AM": 13, "RR": 14, "PA": 15, "AP": 16, "TO": 17,
    "MA": 21, "PI": 22, "CE": 23, "RN": 24, "PB": 25, "PE": 26, "AL": 27,
    "SE": 28, "BA": 29, "MG": 31, "ES": 32, "RJ": 33, "SP": 35, "PR": 41,
    "SC": 42, "RS": 43, "MS": 50, "MT": 51, "GO": 52, "DF": 53,
}

TP_UNID_MAP = {
    "05": "Hospital Geral",
    "07": "Hospital Especializado",
    "20": "Pronto Socorro Geral",
    "21": "Pronto Socorro Especializado",
    "62": "Hospital/Dia - Isolado",
    "73": "Pronto Atendimento",
}

ST_KEEP_COLS = [
    "CNES", "CODUFMUN", "TP_UNID", "TP_GESTAO", "ESFERA_A", "NAT_JUR",
    "VINC_SUS", "QTLEITP1", "QTLEITP2", "QTLEITP3", "LEITHOSP",
    "URGEMERG", "ATENDHOS", "CENTRCIR", "CENTROBS", "CENTRNEO",
]

LT_KEEP_COLS = ["CNES", "CODUFMUN", "TP_LEITO", "CODLEITO", "QT_EXIST", "QT_CONTR", "QT_SUS", "QT_NSUS"]


def _read_pysus_parquets(files, cache_dir: Path) -> pd.DataFrame:
    if isinstance(files, pd.DataFrame):
        return files
    if hasattr(files, "to_dataframe"):
        return files.to_dataframe()
    if isinstance(files, (str, Path)):
        files = [files]
    paths: List[str] = []
    for f in files:
        if hasattr(f, "path"):
            p = Path(f.path)
        else:
            p = Path(str(f))
        if not p.exists():
            matches = list(cache_dir.rglob(p.name))
            if matches:
                p = matches[0]
        paths.append(p.as_posix())
    con = duckdb.connect()
    try:
        file_list_sql = ", ".join(f"'{p}'" for p in paths)
        return con.execute(f"SELECT * FROM read_parquet([{file_list_sql}])").df()
    finally:
        con.close()


def _fetch_ibge_municipalities(uf: str) -> Dict[str, str]:
    uf_code = UF_TO_IBGE.get(uf.upper())
    if not uf_code:
        return {}
    try:
        resp = requests.get(
            f"https://servicodados.ibge.gov.br/api/v1/localidades/estados/{uf_code}/municipios",
            timeout=15,
        )
        if resp.status_code == 200:
            return {str(m["id"])[:6]: str(m["nome"]).strip() for m in resp.json()}
    except Exception:
        pass
    return {}


def _fetch_cnes_hospital_names(uf: str, target_cnes: List[str]) -> Dict[str, str]:
    """Busca nomes fantasia oficiais via API Dados Abertos do Ministério da Saúde (página de 20 itens)."""
    uf_code = UF_TO_IBGE.get(uf.upper())
    if not uf_code:
        return {}
    names: Dict[str, str] = {}
    for tipo in (5, 7, 62):
        offset = 0
        limit = 20
        for _ in range(35):
            try:
                resp = requests.get(
                    "https://apidadosabertos.saude.gov.br/cnes/estabelecimentos",
                    params={
                        "codigo_uf": uf_code,
                        "codigo_tipo_unidade": tipo,
                        "limit": limit,
                        "offset": offset,
                    },
                    timeout=10,
                )
                if resp.status_code != 200:
                    break
                batch = (resp.json() or {}).get("estabelecimentos", []) or []
                if not batch:
                    break
                for est in batch:
                    code = str(est.get("codigo_cnes") or "").strip().zfill(7)
                    nome = (est.get("nome_fantasia") or est.get("nome_razao_social") or "").strip()
                    if code and nome:
                        names[code] = nome.title()
                if len(batch) < limit:
                    break
                offset += limit
            except Exception:
                break
    return names


def ingest_cnes(uf: str, competencias: List[str], force: bool = False) -> Path:
    """
    Baixa CNES-ST (estabelecimentos) e CNES-LT (leitos) via PySUS 2.x HTTPS,
    consolida capacidade instalada (leitos SUS totais e de UTI SUS), porte hospitalar,
    nome do município (IBGE) e nome fantasia (API Dados Abertos MS).
    """
    ensure_dirs()
    cache_dir = RAW_DIR / "pysus_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pysus.set_cache(str(cache_dir))

    uf_u = uf.upper().strip()
    out_path = SILVER_DIR / "cnes_hospitais.parquet"
    if out_path.exists() and not force:
        existing = pd.read_parquet(out_path, columns=["COMPETENCIA", "UF"])
        if set(competencias).issubset(set(existing["COMPETENCIA"].unique())) and uf_u in set(existing["UF"].unique()):
            print(f"[CNES] Usando cache Silver existente em {out_path} ({len(existing):,} linhas).")
            return out_path

    mun_map = _fetch_ibge_municipalities(uf_u)
    frames: List[pd.DataFrame] = []

    for comp in competencias:
        yr, mo = int(comp[:4]), int(comp[4:6])
        print(f"[CNES] Baixando ST e LT {uf_u} ({comp}) via PySUS HTTPS...")
        st_files = pysus.ftp.cnes(state=uf_u, year=yr, month=mo, group="ST")
        lt_files = pysus.ftp.cnes(state=uf_u, year=yr, month=mo, group="LT")

        df_st = _read_pysus_parquets(st_files, cache_dir)
        df_lt = _read_pysus_parquets(lt_files, cache_dir)

        df_st.columns = [c.upper().strip() for c in df_st.columns]
        df_lt.columns = [c.upper().strip() for c in df_lt.columns]

        for col in ST_KEEP_COLS:
            if col not in df_st.columns:
                df_st[col] = None
        df_st = df_st[ST_KEEP_COLS].copy()
        df_st["CNES"] = df_st["CNES"].astype(str).str.strip().str.zfill(7)
        df_st["CODUFMUN"] = df_st["CODUFMUN"].astype(str).str.strip().str[:6]
        df_st["TP_UNID"] = df_st["TP_UNID"].astype(str).str.strip().str.zfill(2)
        df_st["TP_GESTAO"] = df_st["TP_GESTAO"].fillna("").astype(str).str.strip()
        df_st["NAT_JUR"] = df_st["NAT_JUR"].fillna("").astype(str).str.strip()
        for col in ("QTLEITP1", "QTLEITP2", "QTLEITP3", "LEITHOSP", "VINC_SUS", "URGEMERG", "ATENDHOS", "CENTRCIR", "CENTROBS", "CENTRNEO"):
            df_st[col] = pd.to_numeric(df_st[col], errors="coerce").fillna(0).astype("int32")

        df_lt["CNES"] = df_lt["CNES"].astype(str).str.strip().str.zfill(7)
        df_lt["CODLEITO"] = df_lt["CODLEITO"].astype(str).str.strip().str.zfill(2)
        for col in ("QT_EXIST", "QT_CONTR", "QT_SUS", "QT_NSUS"):
            df_lt[col] = pd.to_numeric(df_lt[col], errors="coerce").fillna(0).astype("int32")

        df_lt["IS_UTI"] = df_lt["CODLEITO"].isin(CNES_UTI_LEITO_CODES)

        leitos_agg = (
            df_lt.groupby("CNES", as_index=False)
            .agg(
                LEITOS_EXIST_TOTAL=("QT_EXIST", "sum"),
                LEITOS_SUS_TOTAL=("QT_SUS", "sum"),
                LEITOS_NSUS_TOTAL=("QT_NSUS", "sum"),
            )
        )
        uti_agg = (
            df_lt[df_lt["IS_UTI"]]
            .groupby("CNES", as_index=False)
            .agg(
                LEITOS_UTI_EXIST=("QT_EXIST", "sum"),
                LEITOS_UTI_SUS=("QT_SUS", "sum"),
            )
        )

        merged = df_st.merge(leitos_agg, on="CNES", how="left").merge(uti_agg, on="CNES", how="left")
        for col in ("LEITOS_EXIST_TOTAL", "LEITOS_SUS_TOTAL", "LEITOS_NSUS_TOTAL", "LEITOS_UTI_EXIST", "LEITOS_UTI_SUS"):
            merged[col] = merged[col].fillna(0).astype("int32")

        merged = merged[(merged["LEITOS_EXIST_TOTAL"] > 0) | (merged["TP_UNID"].isin(["05", "07", "20", "21", "62"]))].copy()
        merged["COMPETENCIA"] = comp
        merged["UF"] = uf_u
        merged["TEM_UTI_SUS"] = (merged["LEITOS_UTI_SUS"] > 0).astype("int8")
        merged["PORTE_HOSPITAL"] = merged["LEITOS_SUS_TOTAL"].apply(classify_hospital_size)
        merged["TIPO_UNIDADE_DESC"] = merged["TP_UNID"].map(TP_UNID_MAP).fillna("Outro Estabelecimento")
        merged["MUNICIPIO_NOME"] = merged["CODUFMUN"].map(mun_map).fillna(merged["CODUFMUN"])
        frames.append(merged)
        print(
            f"      -> {len(merged):,} estabelecimentos hospitalares | "
            f"Leitos SUS: {merged['LEITOS_SUS_TOTAL'].sum():,} | UTI SUS: {merged['LEITOS_UTI_SUS'].sum():,}"
        )

    full_cnes = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["COMPETENCIA", "CNES"])

    unique_cnes = full_cnes["CNES"].unique().tolist()
    print(f"[CNES] Enriquecendo nomes oficiais para {len(unique_cnes)} hospitais via API Dados Abertos MS...")
    names_map = _fetch_cnes_hospital_names(uf_u, unique_cnes)
    full_cnes["NOME_HOSPITAL"] = full_cnes["CNES"].map(names_map)
    full_cnes["NOME_HOSPITAL"] = full_cnes["NOME_HOSPITAL"].fillna(
        "Hospital CNES " + full_cnes["CNES"] + " (" + full_cnes["MUNICIPIO_NOME"] + ")"
    )
    print(f"      -> Nomes oficiais resolvidos: {len(names_map)}/{len(unique_cnes)}")

    full_cnes.to_parquet(out_path, index=False, compression="snappy")
    print(f"[CNES] Silver salvo em {out_path} ({len(full_cnes):,} linhas).")
    return out_path
