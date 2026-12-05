"""Deterministic plain-text rendering, used when the model's answer cannot be trusted."""

from __future__ import annotations


def _value(value, unit: str = "") -> str:
    if value is None:
        return "n/a"
    if unit == "%":
        return f"{value}%"
    if unit == "units":
        return f"{int(value):,} units"
    return f"{value} {unit}".strip()


def _kpi_line(name: str, k: dict) -> str:
    return (
        f"- **{name}**: score {_value(k['composite_score'])}, "
        f"attainment {_value(k['attainment_pct'], '%')}, "
        f"material efficiency {_value(k['material_efficiency_pct'], '%')}, "
        f"downtime {_value(k['downtime_pct'], '%')}, "
        f"production {_value(k['production_units'], 'units')}"
    )


def _period(period: str) -> str:
    return "the full period" if period == "all" else period


def render_result(tool: str, result: dict) -> str:
    if "error" in result:
        return result["error"]
    if tool == "compare_plants":
        lines = [f"Comparison for {_period(result['period'])}:"]
        lines += [_kpi_line(name, k) for name, k in result["plants"].items()]
        score = result["comparison"].get("composite_score")
        if score:
            lines.append(f"\nHighest composite score: {score['best']}.")
        return "\n".join(lines)
    if tool == "get_trend":
        unit = result["unit"]
        lines = [
            f"{result['plant']} {result['metric']} {result['direction_first_to_last']}: "
            f"{_value(result['first']['value'], unit)} ({result['first']['month']}) to "
            f"{_value(result['last']['value'], unit)} ({result['last']['month']}).",
        ]
        lines += [f"- {p['month']}: {_value(p['value'], unit)}" for p in result["series"]]
        return "\n".join(lines)
    if tool == "top_n_plants":
        lines = [f"By {result['metric']} for {_period(result['period'])} ({result['order']}):"]
        lines += [
            f"{r['position']}. {r['plant']}: {_value(r['value'], result['unit'])}"
            for r in result["results"]
        ]
        return "\n".join(lines)
    if tool == "get_plant_detail":
        lines = [
            f"{result['plant']} ranks {result['rank_by_composite_score']} of "
            f"{result['plant_count']} for {_period(result['period'])}.",
            _kpi_line(result["plant"], result["kpis"]),
        ]
        return "\n".join(lines)
    return str(result)


def render_summary(payload: dict) -> str:
    e = payload["enterprise"]
    lines = [
        f"Across {payload['plant_count']} plants from {payload['data_from']} to "
        f"{payload['data_to']}, output was {e['production_units']:,} units, "
        f"{e['attainment_pct']}% of target, with material efficiency of "
        f"{_value(e['material_efficiency_pct'], '%')} and downtime of {e['downtime_pct']}%.",
        "",
        f"Best by composite score: **{payload['best_plant_by_score']}**. "
        f"Needs most attention: **{payload['weakest_plant_by_score']}**.",
        "",
    ]
    lines += [_kpi_line(p["plant"], p) for p in payload["plants_ranked_by_score"]]
    return "\n".join(lines)
