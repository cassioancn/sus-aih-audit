import ftplib
import io
import re
import shutil
import subprocess
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.config import (
    FTP_SIGTAP_HOST,
    FTP_SIGTAP_PATH,
    RAW_SIGTAP_DIR,
    SILVER_DIR,
    ensure_dirs,
)


class _PasvSafeFTP(ftplib.FTP):
    """
    Subclasse de ftplib.FTP equivalente ao `curl --ftp-skip-pasv-ip`:
    ignora eventuais IPs privados retornados pelo servidor DATASUS no comando PASV
    e reutiliza o IP real da conexão de controle.
    """

    def makepasv(self):
        _, port = super().makepasv()
        peer_ip = self.sock.getpeername()[0]
        return peer_ip, port


def _discover_sigtap_zip(target_competencia: str | None = None, retries: int = 4) -> Tuple[str, str]:
    cur_yr = datetime.now().year
    years = [cur_yr, cur_yr - 1]
    if target_competencia and len(target_competencia) >= 4:
        t_yr = int(target_competencia[:4])
        if t_yr not in years:
            years.insert(0, t_yr)

    zips: List[str] = []
    last_err = None
    for attempt in range(retries):
        try:
            curl_bin = shutil.which("curl.exe") or shutil.which("curl")
            if curl_bin:
                proc = subprocess.run(
                    [curl_bin, "--ftp-skip-pasv-ip", "--connect-timeout", "6", "--retry", "4", "--retry-delay", "1", "--silent", "--show-error", "--max-time", "30", "--list-only", f"ftp://{FTP_SIGTAP_HOST}{FTP_SIGTAP_PATH}/"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                found = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().lower().endswith(".zip")]
                zips = [f for f in found if f.startswith("TabelaUnificada_2")]
            else:
                ftp = _PasvSafeFTP(FTP_SIGTAP_HOST, timeout=30)
                try:
                    ftp.login()
                    ftp.cwd(FTP_SIGTAP_PATH)
                    for yr in years:
                        try:
                            found = ftp.nlst(f"TabelaUnificada_{yr}*")
                            zips.extend([Path(f).name for f in found if f.lower().endswith(".zip")])
                        except Exception:
                            pass
                finally:
                    try:
                        ftp.quit()
                    except Exception:
                        pass
            if zips:
                break
        except Exception as exc:
            last_err = exc
            time.sleep(2 * (attempt + 1))

    if not zips:
        raise RuntimeError(f"Nenhum arquivo TabelaUnificada_*.zip encontrado no FTP do SIGTAP: {last_err}")

    if target_competencia:
        matched = [f for f in zips if f"TabelaUnificada_{target_competencia}" in f]
        if matched:
            return sorted(matched)[-1], target_competencia

    chosen = sorted(set(zips))[-1]
    m = re.search(r"TabelaUnificada_(\d{6})", chosen)
    return chosen, (m.group(1) if m else "latest")


def _download_sigtap_zip(filename: str, dest_path: Path, force: bool = False, retries: int = 4) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0 and not force:
        return dest_path

    tmp_path = dest_path.with_suffix(".zip.part")
    last_err = None
    curl_bin = shutil.which("curl.exe") or shutil.which("curl")

    for attempt in range(retries):
        try:
            if curl_bin:
                url = f"ftp://{FTP_SIGTAP_HOST}{FTP_SIGTAP_PATH}/{filename}"
                subprocess.run(
                    [curl_bin, "--ftp-skip-pasv-ip", "--connect-timeout", "6", "--retry", "4", "--retry-delay", "1", "--silent", "--show-error", "--max-time", "90", "-o", str(tmp_path), url],
                    check=True,
                )
            else:
                ftp = _PasvSafeFTP(FTP_SIGTAP_HOST, timeout=60)
                try:
                    ftp.login()
                    ftp.cwd(FTP_SIGTAP_PATH)
                    with open(tmp_path, "wb") as fp:
                        ftp.retrbinary(f"RETR {filename}", fp.write, blocksize=65536)
                finally:
                    try:
                        ftp.quit()
                    except Exception:
                        pass
            if tmp_path.exists() and tmp_path.stat().st_size > 0:
                tmp_path.replace(dest_path)
                return dest_path
        except Exception as exc:
            last_err = exc
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except Exception:
                    pass
            time.sleep(2 * (attempt + 1))

    raise RuntimeError(f"Falha ao baixar SIGTAP {filename}: {last_err}")


def parse_sigtap_layout(layout_text: str) -> List[Tuple[str, int, int]]:
    """
    Lê o arquivo *_layout.txt oficial do ZIP do SIGTAP (CSV: Coluna,Tamanho,Inicio,Fim,Tipo)
    e retorna lista de (nome_coluna, inicio_0_based, fim_exclusivo).
    """
    specs: List[Tuple[str, int, int]] = []
    lines = [ln.strip() for ln in layout_text.splitlines() if ln.strip()]
    for ln in lines[1:]:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 4:
            continue
        col_name = parts[0].upper()
        try:
            start_1 = int(parts[2])
            end_1 = int(parts[3])
        except ValueError:
            continue
        specs.append((col_name, start_1 - 1, end_1))
    return specs


def parse_fixed_width_from_zip(zf: zipfile.ZipFile, data_filename: str, layout_filename: str) -> pd.DataFrame:
    """Extrai tabela posicional oficial do SIGTAP usando seu próprio arquivo de layout."""
    names_map = {n.lower(): n for n in zf.namelist()}
    data_key = names_map.get(data_filename.lower())
    layout_key = names_map.get(layout_filename.lower())
    if not data_key or not layout_key:
        raise FileNotFoundError(f"Arquivos {data_filename} / {layout_filename} não encontrados no ZIP do SIGTAP.")

    layout_text = zf.read(layout_key).decode("latin1", errors="replace")
    specs = parse_sigtap_layout(layout_text)
    col_names = [s[0] for s in specs]
    colspecs = [(s[1], s[2]) for s in specs]

    with zf.open(data_key) as fp:
        raw_bytes = fp.read()
    text_stream = io.StringIO(raw_bytes.decode("latin1", errors="replace"))
    df = pd.read_fwf(text_stream, colspecs=colspecs, names=col_names, dtype=str)
    for col in df.columns:
        df[col] = df[col].fillna("").astype(str).str.strip()
    return df


def ingest_sigtap(target_competencia: str | None = None, force: bool = False) -> Dict[str, Path]:
    """
    Baixa o ZIP oficial da Tabela Unificada do SIGTAP e gera 3 tabelas Silver em Parquet:
      - sigtap_procedimentos.parquet
      - sigtap_cid.parquet
      - sigtap_proc_cid.parquet
    """
    ensure_dirs()
    out_proc = SILVER_DIR / "sigtap_procedimentos.parquet"
    out_cid = SILVER_DIR / "sigtap_cid.parquet"
    out_rel = SILVER_DIR / "sigtap_proc_cid.parquet"

    if out_proc.exists() and out_cid.exists() and out_rel.exists() and not force:
        print(f"[SIGTAP] Usando cache Silver existente em {SILVER_DIR}.")
        return {"procedimentos": out_proc, "cid": out_cid, "proc_cid": out_rel}

    local_zips = sorted(RAW_SIGTAP_DIR.glob(f"TabelaUnificada_{target_competencia or ''}*.zip"))
    if local_zips and not force:
        zip_path = local_zips[-1]
        zip_name = zip_path.name
        comp = target_competencia or "local"
        print(f"[SIGTAP] Usando ZIP local em cache: {zip_name}...")
    else:
        zip_name, comp = _discover_sigtap_zip(target_competencia=target_competencia)
        zip_path = RAW_SIGTAP_DIR / zip_name
        print(f"[SIGTAP] Baixando/lendo {zip_name} (competência {comp})...")
        _download_sigtap_zip(zip_name, zip_path, force=force)

    with zipfile.ZipFile(zip_path, "r") as zf:
        df_proc = parse_fixed_width_from_zip(zf, "tb_procedimento.txt", "tb_procedimento_layout.txt")
        df_cid = parse_fixed_width_from_zip(zf, "tb_cid.txt", "tb_cid_layout.txt")
        df_rel = parse_fixed_width_from_zip(zf, "rl_procedimento_cid.txt", "rl_procedimento_cid_layout.txt")

    df_proc["CO_PROCEDIMENTO"] = df_proc["CO_PROCEDIMENTO"].str.zfill(10)
    for val_col in ("VL_SH", "VL_SA", "VL_SP"):
        if val_col in df_proc.columns:
            df_proc[val_col] = pd.to_numeric(df_proc[val_col], errors="coerce").fillna(0.0) / 100.0
        else:
            df_proc[val_col] = 0.0
    df_proc["VL_TOTAL_SIGTAP"] = (df_proc["VL_SH"] + df_proc["VL_SP"]).round(2)

    for int_col in ("QT_DIAS_PERMANENCIA", "VL_IDADE_MINIMA", "VL_IDADE_MAXIMA", "QT_MAXIMA_EXECUCAO"):
        if int_col in df_proc.columns:
            df_proc[int_col] = pd.to_numeric(df_proc[int_col], errors="coerce").fillna(9999).astype("int32")

    df_proc["IDADE_MIN_ANOS"] = df_proc["VL_IDADE_MINIMA"].apply(lambda x: 0.0 if x >= 9999 or x < 0 else round(x / 12.0, 2))
    df_proc["IDADE_MAX_ANOS"] = df_proc["VL_IDADE_MAXIMA"].apply(lambda x: 130.0 if x >= 9999 or x <= 0 else round(x / 12.0, 2))
    df_proc["DIAS_PERM_SIGTAP"] = df_proc["QT_DIAS_PERMANENCIA"].apply(lambda x: 0 if x >= 9999 or x < 0 else int(x))
    df_proc["TP_SEXO_SIGTAP"] = df_proc.get("TP_SEXO", "I").replace({"": "I"})
    df_proc["TP_COMPLEXIDADE_SIGTAP"] = df_proc.get("TP_COMPLEXIDADE", "").astype(str).str.strip()
    df_proc["CO_FINANCIAMENTO_SIGTAP"] = df_proc.get("CO_FINANCIAMENTO", "").astype(str).str.strip()

    keep_proc = [
        "CO_PROCEDIMENTO", "NO_PROCEDIMENTO", "TP_COMPLEXIDADE_SIGTAP", "TP_SEXO_SIGTAP",
        "DIAS_PERM_SIGTAP", "IDADE_MIN_ANOS", "IDADE_MAX_ANOS",
        "VL_SH", "VL_SP", "VL_SA", "VL_TOTAL_SIGTAP", "CO_FINANCIAMENTO_SIGTAP",
    ]
    df_proc = df_proc[[c for c in keep_proc if c in df_proc.columns]].drop_duplicates(subset=["CO_PROCEDIMENTO"])

    df_cid["CO_CID"] = df_cid["CO_CID"].str.upper().str.strip()
    df_cid = df_cid[["CO_CID", "NO_CID"]].drop_duplicates(subset=["CO_CID"])

    df_rel["CO_PROCEDIMENTO"] = df_rel["CO_PROCEDIMENTO"].str.zfill(10)
    df_rel["CO_CID"] = df_rel["CO_CID"].str.upper().str.strip()
    df_rel = df_rel[["CO_PROCEDIMENTO", "CO_CID"]].drop_duplicates()

    df_proc.to_parquet(out_proc, index=False, compression="snappy")
    df_cid.to_parquet(out_cid, index=False, compression="snappy")
    df_rel.to_parquet(out_rel, index=False, compression="snappy")

    print(
        f"[SIGTAP] Silver salvo: {len(df_proc):,} procedimentos | "
        f"{len(df_cid):,} CIDs | {len(df_rel):,} relações Proc x CID."
    )
    return {"procedimentos": out_proc, "cid": out_cid, "proc_cid": out_rel}
