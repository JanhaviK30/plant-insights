import json

import pytest

from plant_insights.tools import TOOL_SCHEMAS, PlantTools


@pytest.fixture
def tools(small_daily, kpi_config):
    return PlantTools(small_daily, kpi_config)


def test_schemas_match_implemented_methods(tools):
    names = {s["function"]["name"] for s in TOOL_SCHEMAS}
    assert names == {"compare_plants", "get_trend", "top_n_plants", "get_plant_detail"}
    assert all(callable(getattr(tools, name)) for name in names)


@pytest.mark.parametrize("name", ["Plant Alpha", "alpha", "  plant ALPHA ", "Plant A"])
def test_plant_name_forms(tools, name):
    assert tools.resolve_plant(name) == "Plant Alpha"


def test_compare(tools):
    result = tools.execute("compare_plants", {"plants": '["alpha", "bravo"]', "period": "2025-01"})
    gap = result["comparison"]["attainment_pct"]
    assert (gap["best"], gap["worst"]) == ("Plant Alpha", "Plant Bravo")
    assert gap["gap_between_best_and_worst"] == 40.0
    assert result["comparison"]["downtime_pct"]["best"] == "Plant Alpha"


def test_trend_direction_respects_lower_is_better(tools):
    result = tools.execute("get_trend", {"plant": "bravo", "metric": "downtime_pct"})
    assert result["direction_first_to_last"] == "improved"
    assert result["change_first_to_last"] == -25.0
    assert result["highest"] == {"month": "2025-01", "value": 50.0}


def test_top_n_orders(tools):
    best = tools.execute("top_n_plants", {"metric": "downtime_pct", "n": "1"})
    worst = tools.execute("top_n_plants", {"metric": "downtime_pct", "n": 1, "order": "worst"})
    assert best["results"][0]["plant"] == "Plant Alpha"
    assert worst["results"][0]["plant"] == "Plant Bravo"


def test_plant_detail_is_json_serialisable(tools):
    result = tools.execute("get_plant_detail", {"plant": "bravo", "extra": 1, "period": None})
    assert result["rank_by_composite_score"] == 2
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "name, arguments, message",
    [
        ("delete_everything", {}, "Unknown tool"),
        ("get_trend", {"plant": "alpha"}, "Missing arguments"),
        ("get_trend", {"plant": "zulu", "metric": "downtime_pct"}, "Unknown plant"),
        ("top_n_plants", {"metric": "profit"}, "Unknown metric"),
        ("top_n_plants", {"metric": "downtime_pct", "n": 0}, "at least 1"),
        ("compare_plants", {"plants": ["alpha", "Plant A"]}, "two different"),
        ("compare_plants", {"plants": 5}, "list"),
        ("get_plant_detail", {"plant": "alpha", "period": "2030-01"}, "Data covers"),
    ],
)
def test_bad_calls_return_errors(tools, name, arguments, message):
    assert message in tools.execute(name, arguments)["error"]
