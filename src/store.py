"""Cached access to processed tables for the dashboard.  The app never reads raw CSVs."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from . import config as C
from . import analysis as A


@st.cache_data(show_spinner=False)
def table(name: str) -> pd.DataFrame:
    return A.load(name)


@st.cache_data(show_spinner=False)
def meta_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(C.METADATA_DIR / f"{name}.csv")


@st.cache_data(show_spinner=False)
def meta_json(name: str) -> dict:
    return json.loads((C.METADATA_DIR / f"{name}.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def findings() -> dict:
    return json.loads((C.PROCESSED_DIR / "findings.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def state_regions() -> dict[str, str]:
    m = meta_csv("state_mapping")
    return dict(zip(m["state"], m["region"]))


def data_ready() -> bool:
    need = ["ember_monthly", "demand_daily", "weather_daily", "findings"]
    return all((C.PROCESSED_DIR / (n + (".json" if n == "findings" else ".parquet"))).exists() for n in need)
