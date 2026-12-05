import ollama
import pandas as pd
import pytest

from plant_insights.config import KPIConfig, load_config
from plant_insights.database import generate_daily_data


def make_daily(rows):
    """rows: (plant, date, production, target, raw_kg, downtime_hours)"""
    frame = pd.DataFrame(
        rows,
        columns=[
            "plant",
            "date",
            "production_units",
            "target_units",
            "raw_material_kg",
            "downtime_hours",
        ],
    )
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


@pytest.fixture
def kpi_config():
    return KPIConfig()


@pytest.fixture
def small_daily():
    """Two plants, two months, round numbers that can be checked by hand."""
    return make_daily(
        [
            ("Plant Alpha", "2025-01-01", 80, 100, 200.0, 2.4),
            ("Plant Alpha", "2025-01-02", 100, 100, 200.0, 0.0),
            ("Plant Alpha", "2025-02-01", 99, 100, 220.0, 1.2),
            ("Plant Bravo", "2025-01-01", 50, 100, 125.0, 12.0),
            ("Plant Bravo", "2025-02-01", 60, 100, 150.0, 6.0),
        ]
    )


@pytest.fixture(scope="session")
def config():
    return load_config()


@pytest.fixture(scope="session")
def synthetic(config):
    return generate_daily_data(config)


class FakeModel:
    """Plays back scripted replies using the real Ollama message types."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def chat(self, messages, tools=None):
        self.requests.append((list(messages), tools))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def say(text):
    return ollama.Message(role="assistant", content=text)


def call(name, **arguments):
    function = ollama.Message.ToolCall.Function(name=name, arguments=arguments)
    return ollama.Message(
        role="assistant", content="", tool_calls=[ollama.Message.ToolCall(function=function)]
    )
