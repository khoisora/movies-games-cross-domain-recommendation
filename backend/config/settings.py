"""Application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the recommender system."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ──────────────────────────────────────────────────────────────
    app_env: Literal["development", "staging", "production"] = "development"
    app_secret_key: str = "change-me-in-production"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    app_debug: bool = True

    # ── Database ─────────────────────────────────────────────────────────
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/recommender"
    database_url_sync: str = "postgresql://postgres:postgres@localhost:5432/recommender"

    # ── Redis ────────────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"

    # ── External API keys ────────────────────────────────────────────────
    tmdb_api_key: str = ""
    rawg_api_key: str = ""

    # ── ML General ───────────────────────────────────────────────────────
    ml_device: str = "cpu"
    ml_seed: int = 42
    ml_artifacts_dir: str = "artifacts"
    ml_data_dir: str = "data"

    # ── Embedding ────────────────────────────────────────────────────────
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384

    # ── Retraining ───────────────────────────────────────────────────────
    retrain_cron: str = "0 2 * * *"
    retrain_min_new_interactions: int = 100
    retrain_validation_threshold: float = 0.01

    # ── Derived paths ────────────────────────────────────────────────────
    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parent.parent.parent

    @property
    def artifacts_path(self) -> Path:
        p = self.project_root / self.ml_artifacts_dir
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def data_path(self) -> Path:
        p = self.project_root / self.ml_data_dir
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def raw_data_path(self) -> Path:
        p = self.data_path / "raw"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def processed_data_path(self) -> Path:
        p = self.data_path / "processed"
        p.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache()
def get_settings() -> Settings:
    """Return cached application settings singleton."""
    return Settings()
