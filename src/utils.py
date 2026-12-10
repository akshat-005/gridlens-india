"""Shared helpers: name normalisation, state mapping, unit conversion, validation."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Canonical geography
# ---------------------------------------------------------------------------
DNHDD = "Dadra and Nagar Haveli and Daman and Diu"

# 36 states/UTs, using Ember's labels as the canonical spelling.
CANONICAL_STATES = [
    "Andaman and Nicobar", "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar",
    "Chandigarh", "Chhattisgarh", DNHDD, "Delhi", "Goa", "Gujarat", "Haryana",
    "Himachal Pradesh", "Jammu and Kashmir", "Jharkhand", "Karnataka", "Kerala",
    "Ladakh", "Lakshadweep", "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya",
    "Mizoram", "Nagaland", "Odisha", "Puducherry", "Punjab", "Rajasthan", "Sikkim",
    "Tamil Nadu", "Telangana", "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal",
]

UNION_TERRITORIES = {
    "Andaman and Nicobar", "Chandigarh", DNHDD, "Delhi", "Jammu and Kashmir",
    "Ladakh", "Lakshadweep", "Puducherry",
}

# Operational regions as listed in the CEA station report (dgr2), plus the two
# UTs that have no CEA stations (assigned to the geographically obvious region).
REGION_OVERRIDES = {"Chandigarh": "Northern", DNHDD: "Western"}

# Demand-file column -> canonical state.  Entities that are not states are kept
# separate on purpose (they are never added into state totals).
DEMAND_STATE_MAP = {
    "Andaman and Nicobar Islands": "Andaman and Nicobar",
    "Dadra and Nagar Haveli": DNHDD,
    "Daman and Diu": DNHDD,
    **{s: s for s in CANONICAL_STATES if s not in ("Andaman and Nicobar", DNHDD, "Ladakh")},
}
DEMAND_NON_STATE = {
    "AMNSIL": "non_state_entity",
    "Damodar Valley Corporation": "non_state_entity",
    "Total": "national_total",
}
# Demand-file columns that exist but carry no data at all.
DEMAND_EXPECTED_EMPTY = {"Andaman and Nicobar Islands", "Lakshadweep"}

EMBER_NON_STATE = {"India Total": "national_total", "Others": "placeholder"}

WEATHER_FILE_MAP = {
    "NCT_of_Delhi": "Delhi",
    "Dadra_and_Nagar_Haveli": DNHDD,
    "Daman_and_Diu": DNHDD,
}
CEA_STATE_MAP = {
    "CHHATISGARH": "Chhattisgarh",
    "ANDAMAN & NICOBAR ISLANDS": "Andaman and Nicobar",
}
CEA_NON_STATE = {"BHUTAN": "import"}


def norm_key(text: str) -> str:
    """Lower-case, '&'->'and', strip punctuation/underscores/extra spaces."""
    t = str(text).lower().replace("&", " and ").replace("_", " ")
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


_CANON_BY_KEY = {norm_key(s): s for s in CANONICAL_STATES}


def map_weather_label(file_stem: str) -> str | None:
    if file_stem in WEATHER_FILE_MAP:
        return WEATHER_FILE_MAP[file_stem]
    return _CANON_BY_KEY.get(norm_key(file_stem))


def map_cea_label(label: str) -> str | None:
    if label in CEA_STATE_MAP:
        return CEA_STATE_MAP[label]
    return _CANON_BY_KEY.get(norm_key(label))


def map_demand_label(label: str) -> str | None:
    return DEMAND_STATE_MAP.get(label)


def entity_type(label: str) -> str:
    if label in DEMAND_NON_STATE:
        return DEMAND_NON_STATE[label]
    if label in DEMAND_STATE_MAP:
        return "state_ut"
    return "unmapped"


def state_table() -> pd.DataFrame:
    """One row per canonical state with every source label that maps to it."""
    rows = []
    for s in CANONICAL_STATES:
        demand = sorted(k for k, v in DEMAND_STATE_MAP.items() if v == s)
        weather = sorted(k for k, v in WEATHER_FILE_MAP.items() if v == s)
        if not weather:
            weather = [s.replace(" ", "_")] if s not in (DNHDD, "Ladakh") else []
        rows.append({
            "state": s,
            "type": "Union territory" if s in UNION_TERRITORIES else "State",
            "ember_label": s,
            "demand_labels": "; ".join(demand),
            "weather_files": "; ".join(weather),
            "cea_label": next((k for k, v in CEA_STATE_MAP.items() if v == s), s.upper()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Column / date helpers
# ---------------------------------------------------------------------------
def normalize_col(name: str) -> str:
    t = str(name).strip().lower()
    t = t.replace("%", "pct").replace("/", "_per_")
    t = re.sub(r"[^a-z0-9]+", "_", t)
    return t.strip("_")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={c: normalize_col(c) for c in df.columns})


def parse_dates(values: pd.Series, fmt: str | None = None) -> tuple[pd.Series, int]:
    """Parse to datetime, coercing failures to NaT. Returns (parsed, n_failed)."""
    parsed = pd.to_datetime(values, format=fmt, errors="coerce")
    failed = int(parsed.isna().sum() - values.isna().sum())
    return parsed, failed


def month_start(dates: pd.Series) -> pd.Series:
    return dates.dt.to_period("M").dt.to_timestamp()


def days_in_month(dates: pd.Series) -> pd.Series:
    return dates.dt.days_in_month


# ---------------------------------------------------------------------------
# Units.  1 MU (million units) = 1 GWh.  MW is power, MU/GWh/MWh are energy and
# must never be added to each other.
# ---------------------------------------------------------------------------
MU_PER_GWH = 1.0
KELVIN_OFFSET = 273.15


def mu_to_gwh(x):
    return x * MU_PER_GWH


def gwh_to_twh(x):
    return x / 1000.0


def mw_to_gw(x):
    return x / 1000.0


def kelvin_to_celsius(x):
    return x - KELVIN_OFFSET


def load_factor(energy_mu: pd.Series, peak_mw: pd.Series) -> pd.Series:
    """Daily load factor = energy / (peak power x 24 h).  MU -> MWh is x1000."""
    return safe_ratio(energy_mu * 1000.0, peak_mw * 24.0)


def capacity_factor(gen_gwh: pd.Series, cap_mw: pd.Series, days: pd.Series | float) -> pd.Series:
    """Implied capacity factor = GWh / (MW x hours / 1000)."""
    return safe_ratio(gen_gwh, cap_mw * days * 24.0 / 1000.0)


def co2_intensity_g_per_kwh(emissions_kt: pd.Series, gen_gwh: pd.Series) -> pd.Series:
    """kt CO2 / GWh -> g CO2 / kWh : (1e9 g)/(1e6 kWh) = x1000."""
    return safe_ratio(emissions_kt, gen_gwh) * 1000.0


def safe_ratio(num, den):
    """num/den with 0 and missing denominators returned as NaN (never inf)."""
    if isinstance(den, (pd.Series, pd.DataFrame)):
        return num / den.where(den != 0)
    return np.nan if (pd.isna(den) or den == 0) else num / den


def share(part, total) -> pd.Series:
    """Percentage share = sum(part)/sum(total) is the caller's job; this is row-wise."""
    return safe_ratio(part, total) * 100.0


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def duplicate_count(df: pd.DataFrame, keys: list[str]) -> int:
    return int(df.duplicated(subset=keys).sum())


def assert_unique(df: pd.DataFrame, keys: list[str], name: str = "table") -> None:
    n = duplicate_count(df, keys)
    if n:
        raise ValueError(f"{name}: {n} duplicate rows on key {keys}")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def full_daily_index(dates: pd.Series) -> pd.DatetimeIndex:
    return pd.date_range(dates.min(), dates.max(), freq="D")


# Weather file stem -> the matching demand-file column label
WEATHER_ENTITY_ALIAS = {
    "NCT_of_Delhi": "Delhi",
    "Andaman_and_Nicobar": "Andaman and Nicobar Islands",
}


def weather_entity(file_stem: str) -> str:
    return WEATHER_ENTITY_ALIAS.get(file_stem, file_stem.replace("_", " "))
