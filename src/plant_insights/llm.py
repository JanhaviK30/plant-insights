"""Model adapters for local Ollama and Google's OpenAI-compatible Gemini API."""

from __future__ import annotations

import json
import os
from collections import defaultdict, deque
from typing import Protocol

import httpx
import ollama
from openai import OpenAI, OpenAIError

from .config import ModelConfig

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class LLMError(RuntimeError):
    """The model could not be reached or returned an error."""


class ChatModel(Protocol):
    def chat(self, messages: list, tools: list | None = None) -> ollama.Message: ...

    def status(self) -> tuple[bool, str]: ...


class OllamaModel:
    def __init__(self, config: ModelConfig):
        self.config = config
        self._client = ollama.Client(host=config.host, timeout=config.timeout_seconds)

    def chat(self, messages: list, tools: list | None = None) -> ollama.Message:
        try:
            response = self._client.chat(
                model=self.config.name,
                messages=messages,
                tools=tools,
                options={
                    "temperature": self.config.temperature,
                    "num_ctx": self.config.num_ctx,
                },
            )
        except (ollama.ResponseError, ConnectionError, httpx.HTTPError) as error:
            raise LLMError(self._explain(error)) from error
        return response.message

    def status(self) -> tuple[bool, str]:
        """``(ready, message)`` describing whether the server and model are available."""
        try:
            installed = {m.model for m in self._client.list().models}
        except (ollama.ResponseError, ConnectionError, httpx.HTTPError) as error:
            return False, self._explain(error)
        name = self.config.name
        if name not in installed and f"{name}:latest" not in installed:
            return False, f"Model not downloaded. Run: ollama pull {name}"
        return True, f"{name} is ready"

    def _explain(self, error: Exception) -> str:
        return (
            f"Could not use Ollama at {self.config.host} with model {self.config.name}: "
            f"{error}. Is 'ollama serve' running and the model pulled?"
        )


class GeminiModel:
    """Gemini API adapter using Google's OpenAI-compatible Chat Completions endpoint."""

    def __init__(self, config: ModelConfig, api_key: str | None = None):
        self.config = config
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self._client = (
            OpenAI(
                api_key=self.api_key,
                base_url=GEMINI_OPENAI_BASE_URL,
                timeout=config.timeout_seconds,
            )
            if self.api_key
            else None
        )

    def chat(self, messages: list, tools: list | None = None) -> ollama.Message:
        if self._client is None:
            raise LLMError("GEMINI_API_KEY is missing. Add it to the app's Streamlit Secrets.")

        request = {
            "model": self.config.name,
            "messages": _to_openai_messages(messages),
            "temperature": self.config.temperature,
        }
        if tools is not None:
            request["tools"] = tools
            request["tool_choice"] = "auto"
        try:
            response = self._client.chat.completions.create(**request)
        except OpenAIError as error:
            message = f"Gemini API request failed for model {self.config.name}: {error}"
            raise LLMError(message) from error

        if not response.choices:
            raise LLMError("Gemini API returned no response choices.")
        message = response.choices[0].message
        tool_calls = []
        for call in message.tool_calls or []:
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError as error:
                message = f"Gemini returned invalid arguments for {call.function.name}."
                raise LLMError(message) from error
            if not isinstance(arguments, dict):
                raise LLMError(f"Gemini returned non-object arguments for {call.function.name}.")
            tool_calls.append(
                ollama.Message.ToolCall(
                    function=ollama.Message.ToolCall.Function(
                        name=call.function.name,
                        arguments=arguments,
                    )
                )
            )
        return ollama.Message(
            role="assistant",
            content=message.content or "",
            tool_calls=tool_calls or None,
        )

    def status(self) -> tuple[bool, str]:
        if self._client is None:
            return False, "GEMINI_API_KEY is missing. Add it to the app's Streamlit Secrets."
        message = (
            f"Gemini API key configured for {self.config.name}; "
            "connection is checked on use."
        )
        return True, message


def _to_openai_messages(messages: list) -> list[dict]:
    """Translate the assistant's Ollama-style history to OpenAI-compatible tool messages."""
    pending_ids: dict[str, deque[str]] = defaultdict(deque)
    converted = []
    call_number = 0

    for message in messages:
        if isinstance(message, ollama.Message):
            output = {"role": message.role, "content": message.content or ""}
            converted_calls = []
            for call in message.tool_calls or []:
                call_id = f"plant_insights_call_{call_number}"
                call_number += 1
                name = call.function.name
                pending_ids[name].append(call_id)
                converted_calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(dict(call.function.arguments)),
                        },
                    }
                )
            if converted_calls:
                output["tool_calls"] = converted_calls
            converted.append(output)
            continue

        role = message.get("role")
        if role == "tool":
            name = message.get("tool_name")
            if not pending_ids[name]:
                raise LLMError(f"Tool result for {name!r} has no matching Gemini tool call.")
            converted.append(
                {
                    "role": "tool",
                    "tool_call_id": pending_ids[name].popleft(),
                    "content": message.get("content", ""),
                }
            )
        else:
            converted.append({"role": role, "content": message.get("content")})
    return converted


def create_model(config: ModelConfig, api_key: str | None = None) -> ChatModel:
    """Create the configured model adapter."""
    if config.provider == "ollama":
        return OllamaModel(config)
    if config.provider == "gemini":
        return GeminiModel(config, api_key)
    raise ValueError(f"Unsupported model provider {config.provider!r}. Choose ollama or gemini.")
