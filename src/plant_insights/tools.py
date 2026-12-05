"""The four tools the model may call, their schemas, validation and execution.

Every value the model might want to mention (gaps, changes, leaders, ranks) is computed
here, so the model never has a reason to do arithmetic.
"""

from __future__ import annotations

import json

import pandas as pd

from . import kpi
from .config import KPIConfig

METRIC_NAMES = list(kpi.METRICS)


class ToolError(ValueError):
    """A bad tool call. The message is sent back to the model so it can correct itself."""


def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


_PERIOD = {
    "type": "string",
    "description": "'all' (default), a month 'YYYY-MM' or a quarter 'YYYY-Qn'",
}
_PLANT = {"type": "string", "description": "Plant name, e.g. 'Plant Alpha'"}
_METRIC = {
    "type": "string",
    "enum": METRIC_NAMES,
    "description": (
        "composite_score, attainment_pct, material_efficiency_pct (lower means more waste), "
        "downtime_pct (lower is better), or production_units (units produced)"
    ),
}

TOOL_SCHEMAS = [
    _schema(
        "compare_plants",
        "Compare two or more named plants side by side on all KPIs. The result's best and "
        "worst fields already account for metric direction; lower downtime is better.",
        {"plants": {"type": "array", "items": {"type": "string"}}, "period": _PERIOD},
        ["plants"],
    ),
    _schema(
        "get_trend",
        "Month-by-month history of ONE metric for ONE plant. Use for trend, over time, "
        "improving or declining questions, not for current rankings.",
        {
            "plant": _PLANT,
            "metric": _METRIC,
            "months": {"type": "integer", "description": "How many latest months (default 12)"},
        },
        ["plant", "metric"],
    ),
    _schema(
        "top_n_plants",
        "Rank plants on one metric. Use for highest/lowest production or efficiency and "
        "ranked lists; set n and order to the request. Lower material efficiency means more "
        "material waste, so use order='worst' for waste. For one named plant's rank, use "
        "get_plant_detail.",
        {
            "metric": _METRIC,
            "n": {"type": "integer", "description": "How many plants (default 3)"},
            "order": {"type": "string", "enum": ["best", "worst"]},
            "period": _PERIOD,
        },
        ["metric"],
    ),
    _schema(
        "get_plant_detail",
        "All KPIs for ONE plant, its rank, its change versus the previous period and the "
        "enterprise figures. Use for 'how is X doing', 'why' and rank questions about one "
        "named plant. An unqualified rank is the composite-score rank.",
        {"plant": _PLANT, "period": _PERIOD},
        ["plant"],
    ),
]


class PlantTools:
    def __init__(self, daily: pd.DataFrame, config: KPIConfig):
        self.daily = daily
        self.config = config
        self.plants = sorted(daily["plant"].unique())

    # -- argument handling --------------------------------------------------

    def resolve_plant(self, name) -> str:
        """Accept 'Plant Alpha', 'alpha' or 'Plant A' as long as it is unambiguous."""
        wanted = " ".join(str(name).lower().split()).removeprefix("plant ").strip()
        short = {p: p.lower().removeprefix("plant ") for p in self.plants}
        matches = [p for p, s in short.items() if wanted in (s, p.lower())]
        if not matches and len(wanted) == 1:
            matches = [p for p, s in short.items() if s.startswith(wanted)]
        if len(matches) != 1:
            raise ToolError(f"Unknown plant {name!r}. Valid plants: {', '.join(self.plants)}")
        return matches[0]

    @staticmethod
    def _metric(metric) -> str:
        if metric not in kpi.METRICS:
            raise ToolError(f"Unknown metric {metric!r}. Valid: {', '.join(METRIC_NAMES)}")
        return metric

    @staticmethod
    def _positive_int(value, name: str) -> int:
        try:
            number = int(value)
        except (TypeError, ValueError):
            raise ToolError(f"{name} must be a whole number, got {value!r}") from None
        if number < 1:
            raise ToolError(f"{name} must be at least 1")
        return number

    def _table(self, period) -> tuple[pd.DataFrame, str]:
        try:
            table = kpi.plant_kpis(self.daily, self.config, period)
            return table, kpi.period_label(kpi.parse_period(period))
        except ValueError as error:
            raise ToolError(str(error)) from None

    # -- tools ----------------------------------------------------------------

    def compare_plants(self, plants, period="all") -> dict:
        if isinstance(plants, str):  # small models sometimes send a string, not a list
            try:
                plants = json.loads(plants)
            except json.JSONDecodeError:
                plants = plants.split(",")
        if not isinstance(plants, list):
            raise ToolError("plants must be a list of plant names")
        names = list(dict.fromkeys(self.resolve_plant(p) for p in plants))
        if len(names) < 2:
            raise ToolError("compare_plants needs at least two different plants")

        table, label = self._table(period)
        rows = table.set_index("plant")
        missing = [n for n in names if n not in rows.index]
        if missing:
            raise ToolError(f"No data for {', '.join(missing)} in {label}")
        records = {n: kpi.kpi_record(rows.loc[n]) for n in names}

        comparison = {}
        for metric, (_, unit, higher_is_better) in kpi.METRICS.items():
            values = rows.loc[names, metric].dropna().sort_values(ascending=not higher_is_better)
            if values.empty:
                continue
            gap = abs(values.iloc[0] - values.iloc[-1])
            comparison[metric] = {
                "best": values.index[0],
                "worst": values.index[-1],
                "gap_between_best_and_worst": kpi.clean(gap),
                "gap_unit": "percentage points" if unit == "%" else unit,
            }
        return {"period": label, "plants": records, "comparison": comparison}

    def get_trend(self, plant, metric, months=12) -> dict:
        plant = self.resolve_plant(plant)
        metric = self._metric(metric)
        months = self._positive_int(months, "months")

        monthly = kpi.monthly_kpis(self.daily, self.config)
        series = monthly[monthly["plant"] == plant].tail(months).dropna(subset=[metric])
        if series.empty:
            raise ToolError(f"No {metric} values for {plant}")
        values = series.set_index("month")[metric]
        label, unit, higher_is_better = kpi.METRICS[metric]

        change = values.iloc[-1] - values.iloc[0]
        if len(values) < 2:
            direction = "not enough data"
        elif kpi.clean(change) == 0:
            direction = "unchanged"
        else:
            direction = "improved" if (change > 0) == higher_is_better else "worsened"

        def point(month) -> dict:
            return {"month": month, "value": kpi.clean(values[month])}

        return {
            "plant": plant,
            "metric": label,
            "unit": unit,
            "month_count": len(values),
            "series": [point(m) for m in values.index],
            "first": point(values.index[0]),
            "last": point(values.index[-1]),
            "change_first_to_last": kpi.clean(change),
            "change_unit": "percentage points" if unit == "%" else unit,
            "direction_first_to_last": direction,
            "highest": point(values.idxmax()),
            "lowest": point(values.idxmin()),
        }

    def top_n_plants(self, metric, n=3, order="best", period="all") -> dict:
        metric = self._metric(metric)
        n = self._positive_int(n, "n")
        if order not in ("best", "worst"):
            raise ToolError("order must be 'best' or 'worst'")
        table, label = self._table(period)
        metric_label, unit, higher_is_better = kpi.METRICS[metric]
        ascending = higher_is_better == (order == "worst")
        ranked = table.dropna(subset=[metric]).sort_values(
            [metric, "plant"], ascending=[ascending, True]
        )
        result = {
            "period": label,
            "metric": metric_label,
            "unit": unit,
            "order": f"{order} first",
            "lower_is_better": not higher_is_better,
            "results": [
                {"position": i, "plant": row["plant"], "value": kpi.clean(row[metric])}
                for i, (_, row) in enumerate(ranked.head(n).iterrows(), start=1)
            ],
        }
        if metric != "production_units":  # a total is not comparable with one plant
            enterprise = kpi.enterprise_kpis(self.daily, self.config, period)
            result["enterprise_value"] = kpi.clean(enterprise[metric])
        return result

    def get_plant_detail(self, plant, period="all") -> dict:
        plant = self.resolve_plant(plant)
        table, label = self._table(period)
        match = table[table["plant"] == plant]
        if match.empty:
            raise ToolError(f"No data for {plant} in {label}")
        row = match.iloc[0]
        enterprise = kpi.kpi_record(kpi.enterprise_kpis(self.daily, self.config, period))
        compared = ("attainment_pct", "material_efficiency_pct", "downtime_pct", "composite_score")
        return {
            "plant": plant,
            "period": label,
            "rank_by_composite_score": int(row["rank"]),
            "plant_count": len(table),
            "kpis": kpi.kpi_record(row),
            "enterprise": {m: enterprise[m] for m in compared},
            "plant_minus_enterprise": {
                m: kpi.clean(row[m] - enterprise[m]) for m in compared if enterprise[m] is not None
            },
            "change_vs_previous_period": kpi.period_change(self.daily, self.config, plant, period),
        }

    # -- dispatch -------------------------------------------------------------

    def execute(self, name: str, arguments) -> dict:
        """Run a tool by name. Always returns a dict; failures come back as ``error``."""
        handlers = {s["function"]["name"]: s["function"] for s in TOOL_SCHEMAS}
        if name not in handlers:
            return {"error": f"Unknown tool {name!r}. Available: {', '.join(handlers)}"}
        parameters = handlers[name]["parameters"]
        # Drop invented arguments and nulls, which small models produce now and then.
        args = {
            k: v
            for k, v in dict(arguments or {}).items()
            if k in parameters["properties"] and v is not None
        }
        missing = [k for k in parameters["required"] if k not in args]
        if missing:
            return {"error": f"Missing arguments for {name}: {', '.join(missing)}"}
        try:
            return getattr(self, name)(**args)
        except ToolError as error:
            return {"error": str(error)}
