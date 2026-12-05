from types import SimpleNamespace

import ollama
import pytest

from plant_insights.config import ModelConfig
from plant_insights.llm import GeminiModel, LLMError, _to_openai_messages


class FakeCompletions:
    def __init__(self, response):
        self.response = response
        self.request = None

    def create(self, **request):
        self.request = request
        return self.response


def response_message(content="", tool_calls=None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=tool_calls or [])
            )
        ]
    )


def test_gemini_tool_call_converts_to_assistant_message():
    function = SimpleNamespace(
        name="get_plant_detail",
        arguments='{"plant": "Plant Alpha"}',
    )
    completion = FakeCompletions(
        response_message(tool_calls=[SimpleNamespace(function=function)])
    )
    model = GeminiModel(ModelConfig(provider="gemini", name="gemini-test"), "test-key")
    model._client = SimpleNamespace(chat=SimpleNamespace(completions=completion))

    reply = model.chat(
        [{"role": "user", "content": "How is Alpha?"}],
        tools=[{"type": "function", "function": {"name": "get_plant_detail"}}],
    )

    assert isinstance(reply, ollama.Message)
    assert reply.tool_calls[0].function.name == "get_plant_detail"
    assert dict(reply.tool_calls[0].function.arguments) == {"plant": "Plant Alpha"}
    assert completion.request["model"] == "gemini-test"
    assert completion.request["tool_choice"] == "auto"


def test_tool_results_match_synthetic_call_ids():
    tool_call = ollama.Message.ToolCall(
        function=ollama.Message.ToolCall.Function(
            name="get_plant_detail",
            arguments={"plant": "Plant Alpha"},
        )
    )
    converted = _to_openai_messages(
        [
            {"role": "user", "content": "How is Alpha?"},
            ollama.Message(role="assistant", content="", tool_calls=[tool_call]),
            {
                "role": "tool",
                "tool_name": "get_plant_detail",
                "content": '{"plant": "Plant Alpha"}',
            },
        ]
    )

    assert converted[1]["tool_calls"][0]["id"] == converted[2]["tool_call_id"]
    assert converted[2]["role"] == "tool"


def test_tool_result_without_call_is_reported():
    with pytest.raises(LLMError, match="no matching Gemini tool call"):
        _to_openai_messages([{"role": "tool", "tool_name": "unknown", "content": "{}"}])


def test_invalid_tool_arguments_are_reported():
    function = SimpleNamespace(name="get_plant_detail", arguments="{")
    completion = FakeCompletions(
        response_message(tool_calls=[SimpleNamespace(function=function)])
    )
    model = GeminiModel(ModelConfig(provider="gemini"), "test-key")
    model._client = SimpleNamespace(chat=SimpleNamespace(completions=completion))

    with pytest.raises(LLMError, match="invalid arguments"):
        model.chat([{"role": "user", "content": "How is Alpha?"}])


def test_gemini_status_requires_api_key():
    model = GeminiModel(ModelConfig(provider="gemini"), "")
    ready, message = model.status()
    assert not ready
    assert "GEMINI_API_KEY" in message
