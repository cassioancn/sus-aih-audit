from pathlib import Path
from typing import List

import duckdb
import pandas as pd
import pysus

from src.config import RAW_DIR, SIH_KEEP_COLUMNS, SILVER_DIR, ensure_dirs


NUMERIC_FLOAT_COLS = ["VAL_SH", "VAL_SP", "VAL_TOT", "VAL_UTI", "VAL_UCI", "US_TOT"]
NUMERIC_INT_COLS = ["UTI_MES_TO", "UTI_INT_TO", "DIAR_ACOM", "QT_DIARIAS", "IDADE", "DIAS_PERM", "MORTE"]


def _clean_sih_df(df: pd.DataFrame, uf: str, competencia: str) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.upper().strip() for c in df.columns]

    for col in SIH_KEEP_COLUMNS:
        if col not in df.columns:
            df[col] = None

    df = df[SIH_KEEP_COLUMNS].copy()

    df["N_AIH"] = df["N_AIH"].astype(str).str.strip()
    df["CNES"] = df["CNES"].astype(str).str.strip().str.zfill(7)
    df["PROC_REA"] = df["PROC_REA"].astype(str).str.strip().str.zfill(10)
    df["PROC_SOLIC"] = df["PROC_SOLIC"].astype(str).str.strip().str.zfill(10)
    df["DIAG_PRINC"] = df["DIAG_PRINC"].astype(str).str.strip().str.upper()
    df["DIAG_SECUN"] = df["DIAG_SECUN"].fillna("").astype(str).str.strip().str.upper()
    df["MUNIC_MOV"] = df["MUNIC_MOV"].astype(str).str.strip().str[:6]
    df["MUNIC_RES"] = df["MUNIC_RES"].astype(str).str.strip().str[:6]
    df["SEXO"] = df["SEXO"].astype(str).str.strip()
    df["COD_IDADE"] = df["COD_IDADE"].astype(str).str.strip()
    df["CAR_INT"] = df["CAR_INT"].astype(str).str.strip().str.zfill(2)
    df["COMPLEX"] = df["COMPLEX"].astype(str).str.strip().str.zfill(2)
    df["FINANC"] = df["FINANC"].astype(str).str.strip().str.zfill(2)
    df["MARCA_UTI"] = df["MARCA_UTI"].fillna("00").astype(str).str.strip().str.zfill(2)
    df["MARCA_UCI"] = df["MARCA_UCI"].fillna("00").astype(str).str.strip().str.zfill(2)
    df["COBRANCA"] = df["COBRANCA"].fillna("").astype(str).str.strip()

    for col in NUMERIC_FLOAT_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype("float64")
    for col in NUMERIC_INT_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int32")

    # Converte idade para anos completos (COD_IDADE: 2=dias, 3=meses, 4=anos, 5=anos>100)
    idade_anos = df["IDADE"].astype("float64").copy()
    idade_anos = idade_anos.where(df["COD_IDADE"] != "2", df["IDADE"] / 365.25)
    idade_anos = idade_anos.where(df["COD_IDADE"] != "3", df["IDADE"] / 12.0)
    idade_anos = idade_anos.where(df["COD_IDADE"] != "5", df["IDADE"] + 100.0)
    df["IDADE_ANOS"] = idade_anos.clip(lower=0.0, upper=120.0).round(2)

    df["UF"] = uf.upper()
    df["COMPETENCIA"] = competencia
    df["GRUPO_PROC"] = df["PROC_REA"].str[:2]
    df["SUBGRUPO_PROC"] = df["PROC_REA"].str[:4]
    df["FORMA_ORG_PROC"] = df["PROC_REA"].str[:6]
    df["IDENT"] = df["IDENT"].astype(str).str.strip()
    return df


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


def ingest_sih_rd(uf: str, competencias: List[str], force: bool = False) -> Path:
    """
    Baixa SIH-SUS (RD) das competências via PySUS 2.x (HTTPS Parquet mirror),
    padroniza os campos e salva em data/silver/sih_rd.parquet.
    """
    ensure_dirs()
    cache_dir = RAW_DIR / "pysus_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pysus.set_cache(str(cache_dir))

    uf_u = uf.upper().strip()
    out_path = SILVER_DIR / "sih_rd.parquet"
    if out_path.exists() and not force:
        existing = pd.read_parquet(out_path, columns=["COMPETENCIA", "UF"])
        if set(competencias).issubset(set(existing["COMPETENCIA"].unique())) and uf_u in set(existing["UF"].unique()):
            print(f"[SIH] Usando cache Silver existente em {out_path} ({len(existing):,} AIHs).")
            return out_path

    frames: List[pd.DataFrame] = []
    for comp in competencias:
        yr, mo = int(comp[:4]), int(comp[4:6])
        print(f"[SIH] Baixando RD {uf_u} ({comp}) via PySUS HTTPS...")
        files = pysus.ftp.sih(state=uf_u, year=yr, month=mo, group="RD")
        df_raw = _read_pysus_parquets(files, cache_dir)
        df_clean = _clean_sih_df(df_raw, uf=uf_u, competencia=comp)
        print(f"      -> {len(df_clean):,} AIHs carregadas | Total R$ {df_clean['VAL_TOT'].sum():,.2f}")
        frames.append(df_clean)

    full_df = pd.concat(frames, ignore_index=True)
    full_df = full_df.drop_duplicates(subset=["COMPETENCIA", "N_AIH", "DT_INTER", "PROC_REA", "VAL_TOT"])
    full_df.to_parquet(out_path, index=False, compression="snappy")
    print(f"[SIH] Silver salvo em {out_path} ({len(full_df):,} linhas).")
    return out_path
