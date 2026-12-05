import ollama
import pytest

from plant_insights import cli
from plant_insights.config import ModelConfig, load_config
from plant_insights.llm import LLMError, OllamaModel


@pytest.fixture
def temp_config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("data:\n  db_path: plants.db\n", encoding="utf-8")
    return path


def test_db_path_is_relative_to_config_and_env_overrides_model(temp_config, monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "other:1b")
    config = load_config(temp_config)
    assert config.data.db_path == temp_config.parent / "plants.db"
    assert config.model.name == "other:1b"


def test_gemini_provider_uses_gemini_model_override(temp_config, monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    config = load_config(temp_config)
    assert config.model.provider == "gemini"
    assert config.model.name == "gemini-test"


def test_missing_config(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_cli_generate_and_kpis(temp_config, capsys):
    base = ["--config", str(temp_config)]
    assert cli.main([*base, "generate"]) == 0
    assert cli.main([*base, "generate"]) == 1  # no silent overwrite
    assert cli.main([*base, "generate", "--force"]) == 0
    assert cli.main([*base, "kpis", "--period", "2025-07"]) == 0
    assert "Plant Echo" in capsys.readouterr().out
    assert cli.main([*base, "kpis", "--period", "soon"]) == 1


class StubClient:
    def __init__(self, installed=(), error=None):
        self.installed, self.error = installed, error

    def list(self):
        if self.error:
            raise self.error
        models = [ollama.ListResponse.Model(model=name) for name in self.installed]
        return ollama.ListResponse(models=models)

    def chat(self, **kwargs):
        raise self.error


@pytest.mark.parametrize(
    "client, ready, text",
    [
        (StubClient(installed=["qwen2.5:3b"]), True, "ready"),
        (StubClient(installed=["llama3:8b"]), False, "ollama pull qwen2.5:3b"),
        (StubClient(error=ConnectionError("refused")), False, "refused"),
    ],
)
def test_model_status(client, ready, text):
    model = OllamaModel(ModelConfig())
    model._client = client
    status, message = model.status()
    assert status is ready and text in message


def test_server_errors_become_llm_errors():
    model = OllamaModel(ModelConfig())
    model._client = StubClient(error=ollama.ResponseError("model not found"))
    with pytest.raises(LLMError, match="model not found"):
        model.chat([])
