from pathlib import Path
from typing import List
import re

import pandas as pd
import pysus

from src.config import RAW_DIR, ensure_dirs


def _init_pysus_cache() -> Path:
    ensure_dirs()
    cache_dir = RAW_DIR / "pysus_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pysus.set_cache(str(cache_dir))
    return cache_dir


def _extract_ym_from_name(filename: str, prefix: str, uf: str) -> str | None:
    base = Path(str(filename)).name
    m = re.match(
        rf"^{re.escape(prefix)}{re.escape(uf.upper())}(\d{{2}})(\d{{2}})[a-z]?\.",
        base,
        re.IGNORECASE,
    )
    if not m:
        return None
    yy, mm = int(m.group(1)), int(m.group(2))
    if not (1 <= mm <= 12):
        return None
    yyyy = 1900 + yy if yy >= 90 else 2000 + yy
    return f"{yyyy:04d}{mm:02d}"


def _list_pysus_competencias(dataset: str, group: str, uf: str, years: List[int]) -> set[str]:
    _init_pysus_cache()
    listing = pysus.ftp.list_files(dataset, state=uf.upper(), group=group, year=years)
    names = (
        listing["name"].tolist()
        if isinstance(listing, pd.DataFrame) and "name" in listing.columns
        else list(listing)
    )
    out = set()
    for n in names:
        ym = _extract_ym_from_name(str(n), group, uf)
        if ym:
            out.add(ym)
    return out


def discover_latest_common_competencias(uf: str, n_months: int = 3) -> List[str]:
    """
    Descobre rapidamente via PySUS 2.x (espelho HTTPS Parquet oficial) as últimas N competências
    disponíveis simultaneamente no SIH-SUS (RD), CNES-ST e CNES-LT para a UF informada.
    """
    uf_u = uf.upper().strip()
    years = [2024, 2025, 2026]

    sih_ym = _list_pysus_competencias("sih", "RD", uf_u, years)
    st_ym = _list_pysus_competencias("cnes", "ST", uf_u, years)
    lt_ym = _list_pysus_competencias("cnes", "LT", uf_u, years)

    common = sorted(sih_ym & st_ym & lt_ym)
    if not common:
        raise RuntimeError(f"Nenhuma competência comum encontrada no PySUS para UF={uf_u}.")
    return common[-n_months:]
