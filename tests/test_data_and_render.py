import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from plant_insights import kpi
from plant_insights.database import generate_daily_data, load_daily_data, write_database
from plant_insights.grounding import check_answer
from plant_insights.render import render_result, render_summary
from plant_insights.tools import PlantTools


def test_generator_is_deterministic_and_complete(config, synthetic):
    pd.testing.assert_frame_equal(synthetic, generate_daily_data(config))
    assert synthetic["plant"].nunique() == 5
    assert synthetic["date"].dt.to_period("M").nunique() == 12
    assert len(synthetic) == 5 * 365


def test_database_round_trip_and_no_silent_overwrite(tmp_path, synthetic):
    path = write_database(synthetic, tmp_path / "plants.db")
    loaded = load_daily_data(path)
    assert len(loaded) == len(synthetic)
    assert loaded["production_units"].sum() == synthetic["production_units"].sum()
    with pytest.raises(FileExistsError):
        write_database(synthetic, path)


def test_schema_rejects_impossible_values(tmp_path, synthetic):
    path = write_database(synthetic, tmp_path / "plants.db")
    with closing(sqlite3.connect(path)) as conn, pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO daily_metrics VALUES (1, '2030-01-01', 1, 1, 1.0, 25.0)")


def test_kpis_match_independent_sql(tmp_path, synthetic, kpi_config):
    path = write_database(synthetic, tmp_path / "plants.db")
    query = """
        SELECT p.name,
               100.0 * SUM(production_units) / SUM(target_units),
               100.0 * SUM(production_units) * 2.0 / SUM(raw_material_kg),
               100.0 * SUM(downtime_hours) / (24 * COUNT(*))
        FROM daily_metrics JOIN plants p USING (plant_id) GROUP BY p.name
    """
    table = kpi.plant_kpis(load_daily_data(path), kpi_config).set_index("plant")
    with closing(sqlite3.connect(path)) as conn:
        for name, attainment, efficiency, downtime in conn.execute(query):
            assert table.loc[name, "attainment_pct"] == pytest.approx(attainment)
            assert table.loc[name, "material_efficiency_pct"] == pytest.approx(efficiency)
            assert table.loc[name, "downtime_pct"] == pytest.approx(downtime)


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("compare_plants", {"plants": ["alpha", "delta"], "period": "2025-Q2"}),
        ("get_trend", {"plant": "echo", "metric": "downtime_pct"}),
        ("get_trend", {"plant": "echo", "metric": "production_units"}),
        ("top_n_plants", {"metric": "production_units", "period": "2025-07"}),
        ("get_plant_detail", {"plant": "bravo"}),
    ],
)
def test_code_built_answers_pass_their_own_check(synthetic, kpi_config, name, arguments):
    tools = PlantTools(synthetic, kpi_config)
    result = tools.execute(name, arguments)
    assert check_answer(render_result(name, result), result, tools.plants) == []


def test_code_built_summary_passes_its_own_check(synthetic, kpi_config):
    payload = kpi.summary_payload(synthetic, kpi_config)
    plants = sorted(synthetic["plant"].unique())
    assert check_answer(render_summary(payload), payload, plants) == []
