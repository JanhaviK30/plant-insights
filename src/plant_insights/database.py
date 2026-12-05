"""SQLite schema, synthetic data generation and loading."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config

SCHEMA = """
CREATE TABLE plants (
    plant_id INTEGER PRIMARY KEY,
    name     TEXT NOT NULL UNIQUE
);
CREATE TABLE daily_metrics (
    plant_id         INTEGER NOT NULL REFERENCES plants(plant_id),
    date             TEXT    NOT NULL,                       -- ISO YYYY-MM-DD
    production_units INTEGER NOT NULL CHECK (production_units >= 0),
    target_units     INTEGER NOT NULL CHECK (target_units > 0),
    raw_material_kg  REAL    NOT NULL CHECK (raw_material_kg >= 0),
    downtime_hours   REAL    NOT NULL CHECK (downtime_hours BETWEEN 0 AND 24),
    PRIMARY KEY (plant_id, date)
);
"""


@dataclass(frozen=True)
class PlantProfile:
    """The story each synthetic plant tells, so there is something real to find."""

    name: str
    daily_target: int
    performance_start: float  # output vs target when running, at the start
    performance_end: float
    material_yield: float  # useful material / material consumed
    downtime_hours: float  # average per day
    incident_month: int | None = None  # 1-based month index with a breakdown spike


PROFILES = (
    PlantProfile("Plant Alpha", 1200, 1.02, 1.03, 0.95, 0.8),  # steady, strong
    PlantProfile("Plant Bravo", 950, 0.88, 1.04, 0.91, 1.4),  # improving
    PlantProfile("Plant Charlie", 1100, 1.03, 0.86, 0.90, 1.6),  # declining
    PlantProfile("Plant Delta", 800, 0.99, 1.00, 0.82, 1.2),  # wastes material
    PlantProfile("Plant Echo", 1000, 0.99, 1.00, 0.92, 1.5, incident_month=7),  # breakdown
)


def generate_daily_data(config: Config) -> pd.DataFrame:
    """Build deterministic synthetic daily data (same seed, same rows)."""
    rng = np.random.default_rng(config.data.seed)
    end = pd.Period(config.data.end_month, freq="M")
    start = end - (config.data.months - 1)
    dates = pd.date_range(start.start_time, end.end_time.normalize(), freq="D")
    month_index = (dates.year - start.year) * 12 + dates.month - start.month + 1

    frames = []
    for profile in PROFILES:
        n = len(dates)
        progress = np.linspace(0.0, 1.0, n)
        performance = profile.performance_start + progress * (
            profile.performance_end - profile.performance_start
        )
        downtime = rng.gamma(shape=2.0, scale=profile.downtime_hours / 2.0, size=n)
        if profile.incident_month is not None:
            spike = month_index == profile.incident_month
            downtime = np.where(spike, downtime + rng.uniform(3.0, 7.0, n), downtime)
        downtime = np.clip(downtime, 0.0, 24.0).round(2)

        target = np.full(n, profile.daily_target)
        # Targets assume a typical hour of stoppage per day; extra downtime costs output.
        availability = (24.0 - downtime) / 23.0
        production = np.rint(target * performance * availability * rng.normal(1.0, 0.03, n)).clip(0)
        material_yield = np.clip(rng.normal(profile.material_yield, 0.012, n), 0.5, 0.995)
        raw_material = (
            production * config.kpi.standard_material_kg_per_unit / material_yield
        ).round(1)

        frames.append(
            pd.DataFrame(
                {
                    "plant": profile.name,
                    "date": dates,
                    "production_units": production.astype(int),
                    "target_units": target,
                    "raw_material_kg": raw_material,
                    "downtime_hours": downtime,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def write_database(daily: pd.DataFrame, db_path: Path, *, overwrite: bool = False) -> Path:
    """Write the data to SQLite. Refuses to replace an existing file unless asked."""
    db_path = Path(db_path)
    if db_path.exists() and not overwrite:
        raise FileExistsError(f"{db_path} already exists (use --force to replace it)")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_name(db_path.name + ".tmp")
    tmp.unlink(missing_ok=True)

    plant_ids = {name: i for i, name in enumerate(daily["plant"].unique(), start=1)}
    rows = daily.assign(
        plant_id=daily["plant"].map(plant_ids), date=daily["date"].dt.strftime("%Y-%m-%d")
    )[
        [
            "plant_id",
            "date",
            "production_units",
            "target_units",
            "raw_material_kg",
            "downtime_hours",
        ]
    ]
    with closing(sqlite3.connect(tmp)) as conn, conn:
        conn.executescript(SCHEMA)
        conn.executemany(
            "INSERT INTO plants (plant_id, name) VALUES (?, ?)",
            [(i, name) for name, i in plant_ids.items()],
        )
        conn.executemany(
            "INSERT INTO daily_metrics VALUES (?, ?, ?, ?, ?, ?)",
            rows.astype(object).itertuples(index=False, name=None),
        )
    tmp.replace(db_path)
    return db_path


def load_daily_data(db_path: Path) -> pd.DataFrame:
    """Load daily rows joined with plant names. Opens the database read-only."""
    db_path = Path(db_path).resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"Database not found: {db_path}")
    query = """
        SELECT p.name AS plant, d.date, d.production_units, d.target_units,
               d.raw_material_kg, d.downtime_hours
        FROM daily_metrics d JOIN plants p USING (plant_id)
        ORDER BY p.name, d.date
    """
    with closing(sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)) as conn:
        daily = pd.read_sql_query(query, conn, parse_dates=["date"])
    if daily.empty:
        raise ValueError(f"No rows in {db_path}")
    return daily


def load_or_create(config: Config) -> pd.DataFrame:
    """Load the configured database, generating synthetic data first if allowed."""
    if not config.data.db_path.exists() and config.data.auto_generate:
        write_database(generate_daily_data(config), config.data.db_path)
    return load_daily_data(config.data.db_path)
