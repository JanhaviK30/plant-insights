"""Thin wrapper around the Ollama client, so the rest of the code can be tested without it."""

from __future__ import annotations

from typing import Protocol

import httpx
import ollama

from .config import ModelConfig


class LLMError(RuntimeError):
    """The model could not be reached or returned an error."""


class ChatModel(Protocol):
    def chat(self, messages: list, tools: list | None = None) -> ollama.Message: ...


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
