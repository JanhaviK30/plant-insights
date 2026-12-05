"""Command line interface: generate data, print KPIs, summarise and ask."""

from __future__ import annotations

import argparse
import sys

from . import kpi
from .assistant import Answer, PlantAssistant
from .config import load_config
from .database import generate_daily_data, load_or_create, write_database
from .llm import create_model


def _print_answer(answer: Answer, show_tools: bool = False) -> None:
    if show_tools:
        for call in answer.tool_calls:
            print(f"[tool] {call.name}({call.arguments})")
    print(answer.text)
    if answer.note:
        print(f"\nNote: {answer.note}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="plant-insights", description=__doc__)
    parser.add_argument("--config", help="path to config.yaml")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="create the synthetic SQLite database")
    generate.add_argument("--force", action="store_true", help="replace an existing database")
    kpis = commands.add_parser("kpis", help="print the KPI scorecard (no model needed)")
    kpis.add_argument("--period", default="all", help="all, YYYY-MM or YYYY-Qn")
    commands.add_parser("summary", help="write the enterprise summary")
    ask = commands.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        if args.command == "generate":
            path = write_database(
                generate_daily_data(config), config.data.db_path, overwrite=args.force
            )
            print(f"Wrote {path}")
            return 0
        daily = load_or_create(config)
        if args.command == "kpis":
            table = kpi.plant_kpis(daily, config.kpi, args.period)
            columns = ["rank", "plant", *kpi.METRICS]
            print(table[columns].round(1).to_string(index=False))
            return 0
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    assistant = PlantAssistant(daily, config, create_model(config.model))
    if args.command == "summary":
        _print_answer(assistant.summarize())
    else:
        _print_answer(assistant.ask(args.question), show_tools=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
