import dataclasses

import numpy as np
import pytest
from conftest import make_daily

from plant_insights import kpi
from plant_insights.config import KPIConfig


def row(table, plant):
    return table[table["plant"] == plant].iloc[0]


def test_ratios_are_ratio_of_sums(small_daily, kpi_config):
    alpha = row(kpi.plant_kpis(small_daily, kpi_config, "2025-01"), "Plant Alpha")
    assert alpha["production_units"] == 180
    assert alpha["attainment_pct"] == pytest.approx(90.0)
    assert alpha["material_efficiency_pct"] == pytest.approx(180 * 2 / 400 * 100)
    assert alpha["downtime_pct"] == pytest.approx(2.4 / 48 * 100)


def test_composite_score_by_hand(small_daily, kpi_config):
    alpha = row(kpi.plant_kpis(small_daily, kpi_config, "2025-01"), "Plant Alpha")
    expected = 100 * (0.5 * (90 - 70) / 35 + 0.3 * (90 - 75) / 23 + 0.2 * (1 - 5 / 15))
    assert alpha["composite_score"] == pytest.approx(expected)


def test_composite_score_is_clipped_to_0_100(kpi_config):
    daily = make_daily(
        [
            ("Great", "2025-01-01", 200, 100, 400.0, 0.0),
            ("Awful", "2025-01-01", 10, 100, 100.0, 24.0),
        ]
    )
    table = kpi.plant_kpis(daily, kpi_config)
    assert row(table, "Great")["composite_score"] == pytest.approx(100)
    assert row(table, "Awful")["composite_score"] == pytest.approx(0)
    assert list(table["plant"]) == ["Great", "Awful"]
    assert list(table["rank"]) == [1, 2]


def test_zero_raw_material_gives_missing_not_infinite(kpi_config):
    table = kpi.plant_kpis(make_daily([("Idle", "2025-01-01", 0, 100, 0.0, 24.0)]), kpi_config)
    assert np.isnan(table.iloc[0]["material_efficiency_pct"])
    assert table.iloc[0]["composite_score"] == 0
    assert kpi.kpi_record(table.iloc[0])["material_efficiency_pct"] is None


def test_enterprise_weights_by_volume_and_plant_days(small_daily, kpi_config):
    enterprise = kpi.enterprise_kpis(small_daily, kpi_config, "2025-01")
    assert enterprise["attainment_pct"] == pytest.approx(230 / 300 * 100)
    assert enterprise["downtime_pct"] == pytest.approx(14.4 / 72 * 100)


def test_month_over_month(small_daily, kpi_config):
    monthly = kpi.monthly_kpis(small_daily, kpi_config)
    january, february = (row for _, row in monthly[monthly["plant"] == "Plant Alpha"].iterrows())
    assert np.isnan(january["attainment_change_pp"])
    assert february["attainment_change_pp"] == pytest.approx(9.0)
    assert february["production_change_pct"] == pytest.approx((99 / 180 - 1) * 100)
    assert february["daily_production_change_pct"] == pytest.approx(10.0)
    assert february["downtime_change_pp"] == pytest.approx(0.0)


def test_no_change_reported_across_a_missing_month(kpi_config):
    daily = make_daily(
        [("A", "2025-01-01", 90, 100, 200.0, 1.0), ("A", "2025-03-01", 95, 100, 200.0, 1.0)]
    )
    assert kpi.monthly_kpis(daily, kpi_config)["attainment_change_pp"].isna().all()
    assert kpi.period_change(daily, kpi_config, "A") is None


def test_period_change_defaults_to_latest_month(small_daily, kpi_config):
    change = kpi.period_change(small_daily, kpi_config, "Plant Bravo")
    assert (change["period"], change["compared_with"]) == ("2025-02", "2025-01")
    assert change["attainment_change_points"] == 10.0
    assert change["downtime_change_points"] == -25.0
    assert change["daily_production_change_pct"] == 20.0
    assert kpi.period_change(small_daily, kpi_config, "Plant Bravo", "2025-01") is None


def test_quarter_filter(synthetic, kpi_config):
    quarter = kpi.filter_period(synthetic, "2025-q2")
    assert sorted(quarter["date"].dt.month.unique()) == [4, 5, 6]


@pytest.mark.parametrize("bad", ["March", "2025-13", "2025-Q5", "2025"])
def test_invalid_period(small_daily, bad):
    with pytest.raises(ValueError):
        kpi.filter_period(small_daily, bad)


def test_period_without_data(small_daily):
    with pytest.raises(ValueError, match="Data covers 2025-01 to 2025-02"):
        kpi.filter_period(small_daily, "2030-01")


def test_missing_values_are_rejected(small_daily, kpi_config):
    broken = small_daily.copy()
    broken.loc[0, "raw_material_kg"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        kpi.plant_kpis(broken, kpi_config)


def test_weights_must_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        dataclasses.replace(KPIConfig(), weight_attainment=0.9)


def test_synthetic_data_shows_the_intended_stories(synthetic, kpi_config):
    monthly = kpi.monthly_kpis(synthetic, kpi_config).set_index(["plant", "month"])
    attainment = monthly["attainment_pct"]
    assert attainment["Plant Bravo", "2025-12"] > attainment["Plant Bravo", "2025-01"] + 8
    assert attainment["Plant Charlie", "2025-12"] < attainment["Plant Charlie", "2025-01"] - 8
    assert monthly["downtime_pct"]["Plant Echo"].idxmax() == "2025-07"
    table = kpi.plant_kpis(synthetic, kpi_config)
    assert table.set_index("plant")["material_efficiency_pct"].idxmin() == "Plant Delta"
