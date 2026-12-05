"""Smoke test of the Streamlit UI with a stand-in for Ollama."""

from pathlib import Path

import streamlit as st
from conftest import call, say
from streamlit.testing.v1 import AppTest

from plant_insights.llm import OllamaModel

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_summary_then_follow_up(monkeypatch):
    replies = [
        say("Five plants were reviewed."),
        call("get_plant_detail", plant="Plant Alpha"),
        say("Plant Alpha is performing well."),
    ]
    monkeypatch.setattr(OllamaModel, "status", lambda self: (True, "ready"))
    monkeypatch.setattr(OllamaModel, "chat", lambda self, messages, tools=None: replies.pop(0))
    st.cache_resource.clear()

    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert "Five plants were reviewed." in [m.value for m in app.markdown]

    app.chat_input[0].set_value("How is Alpha?").run()
    assert not app.exception
    assert "Plant Alpha is performing well." in [m.value for m in app.markdown]
