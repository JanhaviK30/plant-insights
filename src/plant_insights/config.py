"""Load and validate ``config.yaml``."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.yaml"


@dataclass(frozen=True)
class ModelConfig:
    provider: str = "ollama"
    name: str = "qwen2.5:3b"
    host: str = "http://localhost:11434"
    temperature: float = 0.0
    num_ctx: int = 8192
    timeout_seconds: float = 180.0


@dataclass(frozen=True)
class DataConfig:
    db_path: Path = Path("data/plant_insights.db")
    auto_generate: bool = True
    seed: int = 42
    end_month: str = "2025-12"
    months: int = 12


@dataclass(frozen=True)
class KPIConfig:
    standard_material_kg_per_unit: float = 2.0
    weight_attainment: float = 0.5
    weight_efficiency: float = 0.3
    weight_availability: float = 0.2
    attainment_floor_pct: float = 70.0
    attainment_ceiling_pct: float = 105.0
    efficiency_floor_pct: float = 75.0
    efficiency_ceiling_pct: float = 98.0
    downtime_max_pct: float = 15.0

    def __post_init__(self) -> None:
        weights = (self.weight_attainment, self.weight_efficiency, self.weight_availability)
        if any(w < 0 for w in weights) or abs(sum(weights) - 1.0) > 1e-9:
            raise ValueError(f"KPI weights must be non-negative and sum to 1, got {weights}")
        if self.attainment_ceiling_pct <= self.attainment_floor_pct:
            raise ValueError("attainment_ceiling_pct must exceed attainment_floor_pct")
        if self.efficiency_ceiling_pct <= self.efficiency_floor_pct:
            raise ValueError("efficiency_ceiling_pct must exceed efficiency_floor_pct")
        if self.downtime_max_pct <= 0 or self.standard_material_kg_per_unit <= 0:
            raise ValueError("downtime_max_pct and standard_material_kg_per_unit must be positive")


@dataclass(frozen=True)
class AssistantConfig:
    max_tool_rounds: int = 3
    max_retries: int = 1
    history_turns: int = 3


@dataclass(frozen=True)
class Config:
    model: ModelConfig
    data: DataConfig
    kpi: KPIConfig
    assistant: AssistantConfig


def load_config(path: str | os.PathLike | None = None) -> Config:
    """Read the YAML config.

    The path comes from the argument, then ``PLANT_INSIGHTS_CONFIG``, then the repo root.
    ``MODEL_PROVIDER`` selects a model provider. ``OLLAMA_MODEL`` and ``OLLAMA_HOST``
    override Ollama settings; ``GEMINI_MODEL`` overrides the Gemini model.
    """
    path = Path(path or os.environ.get("PLANT_INSIGHTS_CONFIG") or DEFAULT_CONFIG_PATH).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    model = dict(raw.get("model") or {})
    if os.environ.get("MODEL_PROVIDER"):
        model["provider"] = os.environ["MODEL_PROVIDER"]
    provider = model.get("provider", ModelConfig.provider)
    if provider == "gemini" and os.environ.get("GEMINI_MODEL"):
        model["name"] = os.environ["GEMINI_MODEL"]
    elif provider == "ollama" and os.environ.get("OLLAMA_MODEL"):
        model["name"] = os.environ["OLLAMA_MODEL"]
    if provider == "ollama" and os.environ.get("OLLAMA_HOST"):
        model["host"] = os.environ["OLLAMA_HOST"]

    data = dict(raw.get("data") or {})
    db_path = Path(data.get("db_path", DataConfig.db_path)).expanduser()
    data["db_path"] = db_path if db_path.is_absolute() else path.parent / db_path
    data["end_month"] = str(data.get("end_month", DataConfig.end_month))

    kpi = dict(raw.get("kpi") or {})
    for key, value in (kpi.pop("weights", None) or {}).items():
        kpi[f"weight_{key}"] = value

    return Config(
        model=ModelConfig(**model),
        data=DataConfig(**data),
        kpi=KPIConfig(**kpi),
        assistant=AssistantConfig(**(raw.get("assistant") or {})),
    )
