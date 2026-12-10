"""Read-only loaders for every raw input.  Raw files are never modified."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import xlrd

from . import config as C
from .utils import map_cea_label, sha256_file


# ---------------------------------------------------------------------------
# Ember
# ---------------------------------------------------------------------------
def load_ember_monthly() -> pd.DataFrame:
    return pd.read_csv(C.EMBER_DIR / C.EMBER_MONTHLY)


def load_ember_yearly() -> pd.DataFrame:
    return pd.read_csv(C.EMBER_DIR / C.EMBER_YEARLY)


# ---------------------------------------------------------------------------
# Demand (wide: one row per reported date, one column per entity)
# ---------------------------------------------------------------------------
def load_demand_wide(kind: str, raw_original: bool = False) -> pd.DataFrame:
    files = C.DEMAND_RAW_COMPARISON if raw_original else C.DEMAND_FILES
    return pd.read_csv(C.DEMAND_DIR / files[kind])


# ---------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------
def weather_state_files() -> list[Path]:
    """State weather files = per-state CSVs (capitalised) in the demand folder."""
    skip_prefix = ("corrected_", "daily_", "peak_", "weighted_")
    return sorted(
        p for p in C.DEMAND_DIR.glob("*.csv")
        if p.stem[0].isupper() and not p.stem.startswith(skip_prefix)
    )


def load_weather_state(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def load_weather_national() -> pd.DataFrame:
    return pd.read_csv(C.DEMAND_DIR / C.WEATHER_NATIONAL)


# ---------------------------------------------------------------------------
# CEA daily generation reports (snapshots)
# ---------------------------------------------------------------------------
def _sheet(name: str) -> xlrd.sheet.Sheet:
    return xlrd.open_workbook(C.CEA_DIR / C.CEA_FILES[name]).sheet_by_index(0)


def _num(v):
    return float(v) if isinstance(v, (int, float)) and v != "" else np.nan


def _find_date(text: str) -> pd.Timestamp | None:
    m = re.search(r"(\d{1,2})[/-]([A-Za-z]{3}|\d{1,2})[/-](\d{4})", text)
    if not m:
        return None
    d, mon, y = m.groups()
    fmt = "%d-%b-%Y" if mon.isalpha() else "%d-%m-%Y"
    try:
        return pd.to_datetime(f"{d}-{mon}-{y}", format=fmt)
    except ValueError:
        return None


def cea_report_date(name: str) -> pd.Timestamp | None:
    s = _sheet(name)
    for r in range(min(8, s.nrows)):
        for c in range(s.ncols):
            v = s.cell_value(r, c)
            if isinstance(v, str) and re.search(r"\d{2}[/-](?:[A-Za-z]{3}|\d{2})[/-]\d{4}", v):
                d = _find_date(v)
                if d is not None:
                    return d
    return None


def cea_retrieved_at(name: str) -> str | None:
    s = _sheet(name)
    for r in range(s.nrows - 1, max(0, s.nrows - 8), -1):
        v = str(s.cell_value(r, 1))
        m = re.search(r"npp\.gov\.in\s+(\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2})", v)
        if m:
            return m.group(1)
    return None


def parse_dgr17() -> pd.DataFrame:
    """Category/fuel-wise generation, national, one reporting date."""
    s = _sheet("dgr17")
    rdate = cea_report_date("dgr17")
    out = []
    for r in range(7, s.nrows):
        label = str(s.cell_value(r, 1)).strip()
        if not label or label.startswith(("Remarks", "Report", "http")):
            continue
        vals = [_num(s.cell_value(r, c)) for c in range(4, 11)]
        if all(np.isnan(vals)):
            continue
        out.append({
            "report_date": rdate, "particulars": label,
            "monitored_capacity_mw": vals[0],
            "today_program_mu": vals[1], "today_actual_mu": vals[2],
            "month_program_mu": vals[3], "month_actual_mu": vals[4],
            "fytd_program_mu": vals[5], "fytd_actual_mu": vals[6],
        })
    return pd.DataFrame(out)


def parse_dgr3() -> pd.DataFrame:
    """Capacity availability by operating region."""
    s = _sheet("dgr3")
    rdate = cea_report_date("dgr3")
    out = []
    for r in range(6, s.nrows):
        label = str(s.cell_value(r, 1)).strip()
        if label in ("Northern", "Western", "Southern", "Eastern", "North Eastern", "Total"):
            v = [_num(s.cell_value(r, c)) for c in range(4, 10)]
            out.append({
                "report_date": rdate, "region": label, "monitored_capacity_mw": v[0],
                "planned_maintenance_mw": v[1], "forced_outage_mw": v[2],
                "other_reasons_mw": v[3], "under_maintenance_mw": v[4],
                "capacity_online_mw": v[5],
            })
    return pd.DataFrame(out)


REGIONS = {"NORTHERN": "Northern", "WESTERN": "Western", "SOUTHERN": "Southern",
           "EASTERN": "Eastern", "NORTH EASTERN": "North Eastern", "BHUTAN IMP.": "Bhutan import"}


def parse_dgr2() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Station-level generation report.

    Returns (stations, totals).  The hierarchy REGION > STATE > SECTOR > TYPE >
    STATION > UNIT is carried forward row by row.  Unit rows are folded into the
    station row (their numbers add up to the station figure); STATE/REGION TOTAL
    rows go to ``totals`` and are used only for validating the parsed sums.
    """
    s = _sheet("dgr2")
    rdate = cea_report_date("dgr2")
    region = state = state_raw = sector = ptype = None
    stations, totals = [], []
    for r in range(5, s.nrows):
        c0 = str(s.cell_value(r, 0)).strip()
        c4 = str(s.cell_value(r, 4)).strip()
        nxt = str(s.cell_value(r + 1, 0)).strip() if r + 1 < s.nrows else ""
        nums = [_num(s.cell_value(r, c)) for c in (7, 8, 9, 10, 11)]
        coal_stock = _num(s.cell_value(r, 12))
        outage = _num(s.cell_value(r, 13))
        rec = {
            "report_date": rdate, "monitored_capacity_mw": nums[0],
            "today_program_mu": nums[1], "today_actual_mu": nums[2],
            "fytd_program_mu": nums[3], "fytd_actual_mu": nums[4],
            "coal_stock_days": coal_stock, "outage_mw": outage,
        }
        if c0.startswith(("Remarks", "Report Version")):
            break
        if c0 == "REGION TOTAL":
            totals.append({**rec, "level": "region", "region": region, "state_raw": None})
            continue
        if c0 == "STATE TOTAL":
            totals.append({**rec, "level": "state", "region": region, "state_raw": state_raw})
            continue
        if c0 in REGIONS and nxt == "REGION TOTAL":
            region = REGIONS[c0]
            continue
        if nxt == "STATE TOTAL":
            state_raw = c0
            state = map_cea_label(c0)
            continue
        if c0.startswith("SECTOR"):
            sector = c4.title()
            continue
        if c0.startswith("TYPE"):
            ptype = c4
            continue
        if c0 == "Unit":
            continue  # folded into the parent station (unit rows sum to the station row)
        if c0 and not np.isnan(nums[0]):
            stations.append({**rec, "region": region, "state_raw": state_raw, "state": state,
                             "sector": sector, "plant_type": ptype, "station": c0})
    return pd.DataFrame(stations), pd.DataFrame(totals)


# ---------------------------------------------------------------------------
# Raw inventory (proves raw data is untouched: SHA-256 + size recorded)
# ---------------------------------------------------------------------------
def raw_file_inventory() -> pd.DataFrame:
    rows = []
    for p in sorted(C.RAW_DIR.rglob("*")):
        if p.is_file() and "synthetic" not in p.relative_to(C.RAW_DIR).parts:
            rows.append({
                "file": str(p.relative_to(C.RAW_DIR)).replace("\\", "/"),
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            })
    return pd.DataFrame(rows)
