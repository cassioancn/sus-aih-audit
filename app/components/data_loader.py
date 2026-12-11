import json
from typing import Dict

import pandas as pd
import streamlit as st

from src.config import GOLD_DIR


@st.cache_data(show_spinner=False)
def load_metadata() -> Dict:
    path = GOLD_DIR / "validation_metrics.json"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


@st.cache_data(show_spinner=False)
def load_worklist() -> pd.DataFrame:
    path = GOLD_DIR / "audit_worklist_top.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_hospital_benchmark() -> pd.DataFrame:
    path = GOLD_DIR / "hospital_benchmark.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_monthly_summary() -> pd.DataFrame:
    path = GOLD_DIR / "monthly_summary.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_municipality_summary() -> pd.DataFrame:
    path = GOLD_DIR / "municipality_summary.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_upcoding_summary() -> pd.DataFrame:
    path = GOLD_DIR / "upcoding_summary.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_cid_incompat_summary() -> pd.DataFrame:
    path = GOLD_DIR / "cid_incompat_summary.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_hospital_proc_benchmark() -> pd.DataFrame:
    path = GOLD_DIR / "hospital_proc_benchmark.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_score_distribution() -> pd.DataFrame:
    path = GOLD_DIR / "score_distribution.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()
