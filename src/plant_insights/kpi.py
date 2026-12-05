"""KPI calculations. This module is the only place where business arithmetic happens.

Definitions (always ratio of sums over the period, never a mean of daily ratios):

* target attainment %   = production / target * 100
* material efficiency % = production * standard kg per unit / raw material kg * 100
* downtime %            = downtime hours / (24 * recorded days) * 100
* composite score       = 0-100 weighted blend of the three, each scaled between fixed bounds
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import KPIConfig

SUM_COLUMNS = ["production_units", "target_units", "raw_material_kg", "downtime_hours"]

#: metric name -> (human label, unit, higher is better)
METRICS: dict[str, tuple[str, str, bool]] = {
    "composite_score": ("composite score", "points", True),
    "attainment_pct": ("target attainment", "%", True),
    "material_efficiency_pct": ("material efficiency", "%", True),
    "downtime_pct": ("downtime", "%", False),
    "production_units": ("production", "units", True),
}


def aggregate(daily: pd.DataFrame, by: list[str], config: KPIConfig) -> pd.DataFrame:
    """Sum raw columns per group and derive the KPIs (unrounded)."""
    missing = {"plant", "date", *SUM_COLUMNS} - set(daily.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if daily[SUM_COLUMNS].isna().any().any():
        raise ValueError("Daily data contains missing values")

    grouped = daily.groupby(by, sort=True)
    out = grouped[SUM_COLUMNS].sum()
    out["days"] = grouped.size()  # plant-days, so enterprise downtime is correct too
    out["attainment_pct"] = _ratio(out["production_units"], out["target_units"]) * 100
    out["material_efficiency_pct"] = (
        _ratio(
            out["production_units"] * config.standard_material_kg_per_unit,
            out["raw_material_kg"],
        )
        * 100
    )
    out["downtime_pct"] = _ratio(out["downtime_hours"], out["days"] * 24) * 100
    out["composite_score"] = composite_score(out, config)
    return out.reset_index()


def _ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Division that yields NaN, not infinity, for a zero denominator."""
    return numerator / denominator.where(denominator != 0, np.nan)


def composite_score(kpis: pd.DataFrame, config: KPIConfig) -> pd.Series:
    """Weighted 0-100 score. A metric that cannot be computed contributes zero."""

    def scale(values: pd.Series, floor: float, ceiling: float) -> pd.Series:
        return ((values - floor) / (ceiling - floor)).clip(0, 1).fillna(0)

    attainment = scale(
        kpis["attainment_pct"], config.attainment_floor_pct, config.attainment_ceiling_pct
    )
    efficiency = scale(
        kpis["material_efficiency_pct"],
        config.efficiency_floor_pct,
        config.efficiency_ceiling_pct,
    )
    availability = (1 - kpis["downtime_pct"] / config.downtime_max_pct).clip(0, 1).fillna(0)
    return 100 * (
        config.weight_attainment * attainment
        + config.weight_efficiency * efficiency
        + config.weight_availability * availability
    )


# --- Periods -----------------------------------------------------------------


def available_months(daily: pd.DataFrame) -> list[str]:
    return [str(p) for p in sorted(daily["date"].dt.to_period("M").unique())]


def parse_period(period: str | None) -> pd.Period | None:
    """``None``/``"all"``, a month ``"2025-03"`` or a quarter ``"2025-Q2"``."""
    if period is None or str(period).strip().lower() in {"", "all"}:
        return None
    text = str(period).strip().upper()
    try:
        if len(text) == 7 and text[4:6] == "-Q" and text[6] in "1234":
            return pd.Period(f"{text[:4]}Q{text[6]}", freq="Q")
        if len(text) == 7 and text[4] == "-" and text[5:].isdigit():
            return pd.Period(text, freq="M")
    except ValueError:
        pass
    raise ValueError(f"Invalid period {period!r}. Use 'all', 'YYYY-MM' or 'YYYY-Qn'.")


def period_label(period: pd.Period | None) -> str:
    if period is None:
        return "all"
    if period.freqstr.startswith("Q"):
        return f"{period.year}-Q{period.quarter}"
    return str(period)


def filter_period(daily: pd.DataFrame, period: str | None) -> pd.DataFrame:
    parsed = parse_period(period)
    if parsed is None:
        return daily
    subset = daily[daily["date"].dt.to_period(parsed.freq) == parsed]
    if subset.empty:
        months = available_months(daily)
        raise ValueError(f"No data for {period}. Data covers {months[0]} to {months[-1]}.")
    return subset


# --- Views -------------------------------------------------------------------


def monthly_kpis(daily: pd.DataFrame, config: KPIConfig) -> pd.DataFrame:
    """KPIs per plant and month, with month-over-month change.

    ``*_change_pp`` is a difference in percentage points. Production change is given
    both for totals and per day, because months have different lengths.
    """
    monthly = aggregate(
        daily.assign(month=daily["date"].dt.to_period("M")), ["plant", "month"], config
    )
    monthly["avg_daily_production"] = monthly["production_units"] / monthly["days"]
    grouped = monthly.groupby("plant")

    # Only compare with the immediately preceding calendar month, never across a gap.
    previous_is_adjacent = grouped["month"].shift() == monthly["month"] - 1

    for column, name in (
        ("production_units", "production_change_pct"),
        ("avg_daily_production", "daily_production_change_pct"),
    ):
        previous = grouped[column].shift()
        monthly[name] = (_ratio(monthly[column], previous) - 1).mul(100)
    for column, name in (
        ("attainment_pct", "attainment_change_pp"),
        ("material_efficiency_pct", "efficiency_change_pp"),
        ("downtime_pct", "downtime_change_pp"),
        ("composite_score", "score_change"),
    ):
        monthly[name] = monthly[column] - grouped[column].shift()

    change_columns = [c for c in monthly.columns if "_change" in c]
    monthly.loc[~previous_is_adjacent, change_columns] = np.nan
    monthly["month"] = monthly["month"].astype(str)
    return monthly


def plant_kpis(daily: pd.DataFrame, config: KPIConfig, period: str | None = None) -> pd.DataFrame:
    """One row per plant for a period, ranked by composite score (1 = best)."""
    out = aggregate(filter_period(daily, period), ["plant"], config)
    out = out.sort_values(["composite_score", "plant"], ascending=[False, True])
    out["rank"] = range(1, len(out) + 1)
    return out.reset_index(drop=True)


def enterprise_kpis(daily: pd.DataFrame, config: KPIConfig, period: str | None = None) -> dict:
    """KPIs for all plants combined. The score is computed from the combined ratios."""
    subset = filter_period(daily, period).assign(scope="enterprise")
    return aggregate(subset, ["scope"], config).iloc[0].to_dict()


def period_change(
    daily: pd.DataFrame, config: KPIConfig, plant: str, period: str | None = None
) -> dict | None:
    """Change against the preceding period of the same length.

    With no period, compares the latest month with the month before it.
    Returns ``None`` when there is no earlier data.
    """
    current = parse_period(period) or daily["date"].max().to_period("M")
    previous = current - 1
    rows = daily[daily["plant"] == plant]
    periods = rows["date"].dt.to_period(current.freq)
    now, before = rows[periods == current], rows[periods == previous]
    if now.empty or before.empty:
        return None
    a = aggregate(now, ["plant"], config).iloc[0]
    b = aggregate(before, ["plant"], config).iloc[0]
    daily_now, daily_before = a["production_units"] / a["days"], b["production_units"] / b["days"]
    return {
        "period": period_label(current),
        "compared_with": period_label(previous),
        "daily_production_change_pct": clean(
            (daily_now / daily_before - 1) * 100 if daily_before else np.nan
        ),
        "attainment_change_points": clean(a["attainment_pct"] - b["attainment_pct"]),
        "efficiency_change_points": clean(
            a["material_efficiency_pct"] - b["material_efficiency_pct"]
        ),
        "downtime_change_points": clean(a["downtime_pct"] - b["downtime_pct"]),
        "score_change": clean(a["composite_score"] - b["composite_score"]),
    }


# --- JSON helpers --------------------------------------------------------------


def clean(value, digits: int = 1):
    """Round for presentation and turn NaN into ``None`` so it is valid JSON."""
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits) + 0.0  # + 0.0 removes negative zero


def kpi_record(row) -> dict:
    """The presentation form of one aggregated KPI row."""
    return {
        "production_units": int(row["production_units"]),
        "target_units": int(row["target_units"]),
        "attainment_pct": clean(row["attainment_pct"]),
        "material_efficiency_pct": clean(row["material_efficiency_pct"]),
        "downtime_pct": clean(row["downtime_pct"]),
        "downtime_hours": clean(row["downtime_hours"]),
        "composite_score": clean(row["composite_score"]),
    }


def summary_payload(daily: pd.DataFrame, config: KPIConfig) -> dict:
    """Compact, fully pre-computed JSON for the enterprise summary."""
    months = available_months(daily)
    plants = plant_kpis(daily, config)
    return {
        "data_from": months[0],
        "data_to": months[-1],
        "month_count": len(months),
        "plant_count": len(plants),
        "enterprise": kpi_record(enterprise_kpis(daily, config)),
        "best_plant_by_score": plants.iloc[0]["plant"],
        "weakest_plant_by_score": plants.iloc[-1]["plant"],
        "plants_ranked_by_score": [
            {
                "rank": int(row["rank"]),
                "plant": row["plant"],
                **kpi_record(row),
                "latest_month_change": period_change(daily, config, row["plant"]),
            }
            for _, row in plants.iterrows()
        ],
    }
