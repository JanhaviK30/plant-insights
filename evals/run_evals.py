"""Measure the live model: tool choice, arguments, number verification and latency.

python evals/run_evals.py                 # model from config.yaml
OLLAMA_MODEL=qwen2.5:7b python evals/run_evals.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import yaml

from plant_insights import kpi
from plant_insights.assistant import PlantAssistant
from plant_insights.config import load_config
from plant_insights.database import load_or_create
from plant_insights.llm import OllamaModel
from plant_insights.tools import PlantTools

HERE = Path(__file__).parent


def args_match(expected: dict, actual: dict, tools: PlantTools) -> bool:
    for key, want in expected.items():
        got = actual.get(key)
        try:
            if key == "plant":
                got = tools.resolve_plant(got)
            elif key == "plants":
                got, want = sorted(map(tools.resolve_plant, got)), sorted(want)
            elif key == "period":
                got = kpi.period_label(kpi.parse_period(got))
            elif key == "order":
                got = got or "best"
            elif key in ("n", "months"):
                got = int(got)
        except (TypeError, ValueError):
            return False
        if str(got) != str(want):
            return False
    return True


def main() -> int:
    config = load_config()
    model = OllamaModel(config.model)
    ready, message = model.status()
    if not ready:
        print(message, file=sys.stderr)
        return 1
    daily = load_or_create(config)
    cases = yaml.safe_load((HERE / "cases.yaml").read_text(encoding="utf-8"))

    rows = []
    for case in cases:
        assistant = PlantAssistant(daily, config, model)  # fresh history per case
        started = time.perf_counter()
        answer = assistant.ask(case["q"])
        seconds = time.perf_counter() - started
        first = answer.tool_calls[0] if answer.tool_calls else None
        tool_ok = bool(first) and first.name == case["tool"]
        row = {
            "question": case["q"],
            "tool_ok": tool_ok,
            "args_ok": tool_ok and args_match(case["args"], first.arguments, assistant.tools),
            "source": answer.source,
            "first_draft_verified": answer.source == "model" and not answer.rejected,
            "seconds": round(seconds, 1),
            "answer": answer.text,
        }
        rows.append(row)
        print(
            f"{'PASS' if row['args_ok'] else 'FAIL'}  {row['source']:8}  "
            f"{row['seconds']:6.1f}s  {case['q']}"
        )

    total = len(rows)
    print(f"\nModel: {config.model.name}  ({total} cases)")
    for label, count in (
        ("Correct tool", sum(r["tool_ok"] for r in rows)),
        ("Correct tool and arguments", sum(r["args_ok"] for r in rows)),
        ("Verified on first draft", sum(r["first_draft_verified"] for r in rows)),
        ("Fell back to code-built answer", sum(r["source"] == "fallback" for r in rows)),
    ):
        print(f"{label:32} {count}/{total}")
    print(f"{'Mean latency':32} {sum(r['seconds'] for r in rows) / total:.1f}s")
    (HERE / "results.json").write_text(
        json.dumps({"model": config.model.name, "cases": rows}, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
