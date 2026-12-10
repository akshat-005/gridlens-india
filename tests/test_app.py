"""Run every dashboard page headlessly with Streamlit's AppTest, including empty selections,
filter persistence across pages and the reset control."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402

pytestmark = pytest.mark.skipif(not (C.PROCESSED_DIR / "ember_monthly.parquet").exists(), reason="run `python -m src.pipeline` first")
PAGES = sorted((ROOT / "pages").glob("*.py"))


def run(path: Path | str, timeout: int = 180) -> AppTest:
    return AppTest.from_file(str(path), default_timeout=timeout).run()


@pytest.mark.parametrize("page", PAGES, ids=[p.name for p in PAGES])
def test_page_renders_without_exception(page):
    at = run(page)
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_full_app_router_loads_overview():
    at = run(ROOT / "app.py")
    assert not at.exception, [e.value for e in at.exception]
    assert any("Grid" in m.value for m in at.markdown)          # sidebar wordmark rendered


def test_overview_empty_state_selection_shows_message_not_crash():
    at = run(ROOT / "pages" / "1_Overview.py")
    at.radio(key="w_scope").set_value("Selected states").run()
    at.multiselect(key="w_states").set_value([]).run()
    assert not at.exception
    assert any("at least one" in i.value.lower() or "no data" in i.value.lower() for i in at.info)


def test_filters_change_kpis_and_persist_across_pages():
    at = run(ROOT / "pages" / "1_Overview.py")
    before = " ".join(m.value for m in at.markdown if "gl-kpi" in m.value)
    at.radio(key="w_scope").set_value("Selected states").run()
    at.multiselect(key="w_states").set_value(["Gujarat"]).run()
    after = " ".join(m.value for m in at.markdown if "gl-kpi" in m.value)
    assert before != after and "1 selected state" in after
    assert at.session_state["g_states"] == ["Gujarat"] and at.session_state["g_scope"] == "Selected states"


def test_reset_button_restores_defaults_and_remounts_widgets():
    at = run(ROOT / "pages" / "1_Overview.py")
    at.radio(key="w_scope").set_value("Selected states").run()
    assert at.session_state["g_scope"] == "Selected states"
    at.button(key="reset_overview").click().run()
    assert not at.exception
    assert "g_scope" not in at.session_state or at.session_state["g_scope"] == "All India"
    # Reset must remount every filter widget under a new key; deleting the old key alone leaves the browser
    # showing the old value (the radio kept saying "Selected states" while the data was All India).
    assert at.session_state["reset_epoch"] == 1
    radio = [r for r in at.radio if r.label == "Geography"][0]
    assert radio.key == "w_scope__1" and radio.value == "All India"
    assert [s for s in at.select_slider if s.label == "Period"][0].key == "w_ember_range__1"


def test_demand_page_selected_states_and_empty_states():
    at = run(ROOT / "pages" / "4_Demand_and_Peak_Power.py")
    at.radio(key="w_demand_scope").set_value("Selected states").run()
    assert not at.exception
    at.multiselect(key="w_demand_states").set_value([]).run()
    assert not at.exception and any("at least one state" in i.value.lower() for i in at.info)


def test_generation_page_no_fuels_selected_is_handled():
    at = run(ROOT / "pages" / "2_Generation_Explorer.py")
    at.multiselect(key="w_gen_fuels").set_value([]).run()
    assert not at.exception and at.info


def test_state_comparison_demand_dataset_and_weather_state_switch():
    at = run(ROOT / "pages" / "6_State_Comparison.py")
    at.radio(key="w_cmp_dataset").set_value("Demand and peak").run()
    assert not at.exception, [e.value for e in at.exception]
    at = run(ROOT / "pages" / "8_Weather_Relationships.py")
    at.selectbox(key="w_wx_entity").set_value("Jammu and Kashmir").run()
    assert not at.exception, [e.value for e in at.exception]


def test_stale_filter_value_of_another_type_does_not_crash():
    import pandas as pd
    at = AppTest.from_file(str(ROOT / "pages" / "4_Demand_and_Peak_Power.py"), default_timeout=180)
    at.session_state["g_demand_range"] = (pd.Timestamp("2021-05-01"), pd.Timestamp("2024-04-01"))   # Timestamps, not dates
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    at = AppTest.from_file(str(ROOT / "pages" / "6_State_Comparison.py"), default_timeout=180)
    at.session_state["g_cmp_demand_months"] = (pd.Timestamp("2000-01-01").date(), pd.Timestamp("2000-02-01").date())  # wrong type and out of range
    at.session_state["g_ember_range"] = ("garbage", 3)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    at.radio(key="w_cmp_dataset").set_value("Demand and peak").run()
    assert not at.exception, [e.value for e in at.exception]


def test_overview_demand_delta_only_when_windows_match():
    import re
    at = run(ROOT / "pages" / "1_Overview.py")      # default: Dec 2022 - Nov 2025 clips to 17 demand months -> no valid comparison
    kpis = " ".join(m.value for m in at.markdown if "gl-kpi" in m.value)
    card = re.search(r"Electricity supplied.*?</div></div>", kpis, flags=re.S).group(0)
    assert "gl-delta" not in card
