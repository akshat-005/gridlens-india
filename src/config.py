"""Project-wide paths, constants and the shared colour system.

Paths are resolved relative to the repository root so the pipeline and the
dashboard behave identically regardless of the working directory.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "datasets"  # raw data: never modified by any script
EMBER_DIR = RAW_DIR / "Ember"
DEMAND_DIR = RAW_DIR / "Electricity_Demand"
CEA_DIR = RAW_DIR / "CEA"

PROCESSED_DIR = ROOT / "data" / "processed"
METADATA_DIR = ROOT / "data" / "metadata"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# --- raw file names ---------------------------------------------------------
EMBER_MONTHLY = "india_monthly_full_release_long_format.csv"
EMBER_YEARLY = "india_yearly_full_release_long_format.csv"
DEMAND_FILES = {
    "energy_met_mu": "corrected_daily_energy_met_MU.csv",
    "peak_met_mw": "corrected_peak_met_MW.csv",
    "peak_unmet_mw": "peak_unmet_MW.csv",
}
DEMAND_RAW_COMPARISON = {  # uncorrected originals, used only to document corrections
    "energy_met_mu": "daily_energy_met_MU.csv",
    "peak_met_mw": "peak_met_MW.csv",
}
WEATHER_NATIONAL = "weighted_daily_mean_utci_india.csv"
CEA_FILES = {
    "dgr2": "dgr2-2026-10-26.xls",
    "dgr3": "dgr3-2026-10-26.xls",
    "dgr17": "dgr17-2026-10-26.xls",
}

# Weather is only needed where demand data exists; earlier years are not loaded.
WEATHER_START = "2013-01-01"

# --- analysis thresholds (documented in the audit and methodology page) -----
MIN_MONTH_COVERAGE = 0.90      # monthly daily-rate metrics need >=90 % of days
SPIKE_ROBUST_Z = 8.0           # |value - local median| > 8 * scaled MAD
SPIKE_WINDOW_DAYS = 31         # centred rolling window for the local median
ORDER_OF_MAGNITUDE_RATIO = 5.0  # value/local median >= 5 or <= 1/5 => typo flag
UTCI_PLAUSIBLE_K = (240.0, 330.0)

# --- fuel taxonomy (Ember "Fuel" sub-category) ------------------------------
FUELS = [
    "coal", "gas", "other_fossil", "nuclear", "hydro",
    "solar", "wind", "bioenergy", "other_renewables",
]
FUEL_LABELS = {
    "coal": "Coal", "gas": "Gas", "other_fossil": "Other fossil",
    "nuclear": "Nuclear", "hydro": "Hydro", "solar": "Solar", "wind": "Wind",
    "bioenergy": "Bioenergy", "other_renewables": "Other renewables",
}
FOSSIL_FUELS = ["coal", "gas", "other_fossil"]
RENEWABLE_FUELS = ["hydro", "solar", "wind", "bioenergy", "other_renewables"]  # Ember "Renewables"
WIND_SOLAR = ["wind", "solar"]
CLEAN_FUELS = RENEWABLE_FUELS + ["nuclear"]  # Ember "Clean"

# --- colour system ----------------------------------------------------------
NAVY = "#14243A"
DEEP_BLUE = "#1D3557"
TEAL = "#16A085"
EMERALD = "#2E8B57"
BG = "#F5F7FA"
CARD = "#FFFFFF"
TEXT = "#172334"
TEXT_2 = "#5B6B80"
BORDER = "#E2E8F0"
WARNING = "#E9A23B"
DANGER = "#D9534F"
NEUTRAL = "#94A3B8"
TEAL_TEXT = "#0B7A63"   # teal for text and primary UI: >= 4.5:1 on white and on the page background
RENEWABLE = "#1F7A4D"   # the renewables GROUP; deliberately not the wind teal, so group and fuel never share a colour
DEMAND = "#4C78A8"      # demand-side series (peak power, energy met when compared with generation)

FUEL_COLORS = {
    "coal": "#2F3B4C",
    "gas": "#6B7A8F",
    "other_fossil": "#A9B4C2",
    "nuclear": "#8E6BBF",
    "hydro": "#2F6DB5",
    "solar": "#E9A23B",
    "wind": "#16A085",
    "bioenergy": "#7BB661",
    "other_renewables": "#C4CF7A",
}
GROUP_COLORS = {
    "Fossil": "#2F3B4C",
    "Renewables": RENEWABLE,
    "Nuclear": "#8E6BBF",
    "Clean": EMERALD,
    "Wind + solar": "#E9A23B",
}
REGION_COLORS = {
    "Northern": "#1D3557", "Western": "#E9A23B", "Southern": "#16A085",
    "Eastern": "#8E6BBF", "North Eastern": "#D9534F",
}
CATEGORICAL = ["#1D3557", "#16A085", "#E9A23B", "#8E6BBF", "#D9534F", "#2F6DB5",
               "#7BB661", "#6B7A8F", "#C4CF7A", "#2F3B4C"]

# Seasons are a categorical variable with no good/bad meaning, so they get their own muted set
SEASON_COLORS = {"Winter": "#4C78A8", "Summer": "#B5446E", "Monsoon": "#7A9E3B", "Post-monsoon": "#9C755F"}

# Plotly colour scales built from the brand ramp (sequential magnitude, warning intensity, signed correlation)
SEQ_NAVY = [[0.0, "#EEF3F8"], [0.5, "#6F8FB5"], [1.0, "#14243A"]]
SEQ_WARN = [[0.0, "#FFF8EA"], [0.5, "#F0C070"], [1.0, "#A35F0A"]]
DIV_RED_TEAL = [[0.0, "#D9534F"], [0.5, "#F5F7FA"], [1.0, "#0B7A63"]]

SEASONS = {  # IMD meteorological seasons
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Summer", 4: "Summer", 5: "Summer",
    6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
    10: "Post-monsoon", 11: "Post-monsoon",
}
SEASON_ORDER = ["Winter", "Summer", "Monsoon", "Post-monsoon"]
