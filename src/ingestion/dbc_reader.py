from pathlib import Path
from typing import Iterable, Optional
import tempfile

import pandas as pd
from dbfread import DBF
import pyreaddbc


def read_dbc_to_dataframe(
    dbc_path: Path,
    columns: Optional[Iterable[str]] = None,
    encoding: str = "latin1",
) -> pd.DataFrame:
    """
    Descompacta um arquivo .dbc do DATASUS para .dbf temporário via pyreaddbc
    e lê com dbfread para DataFrame Pandas mantendo apenas as colunas desejadas.
    """
    keep_set = {c.upper() for c in columns} if columns else None

    with tempfile.TemporaryDirectory() as tmp_dir:
        dbf_path = Path(tmp_dir) / (dbc_path.stem + ".dbf")
        pyreaddbc.dbc2dbf(str(dbc_path), str(dbf_path))

        table = DBF(
            str(dbf_path),
            encoding=encoding,
            ignore_missing_memofile=True,
            char_decode_errors="replace",
        )
        if keep_set is not None:
            rows = [
                {k: v for k, v in rec.items() if k.upper() in keep_set}
                for rec in table
            ]
        else:
            rows = list(table)

    return pd.DataFrame(rows)
