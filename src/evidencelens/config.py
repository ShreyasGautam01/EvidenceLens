"""Application configuration.

Precedence (highest first): explicit arguments, environment variables
(``EVIDENCELENS_*``), ``.env``, ``evidencelens.toml``, field defaults.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import Field, SecretStr, ValidationError, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

from evidencelens.errors import ConfigError


class LogLevel(StrEnum):
    """Supported log levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


def default_data_dir() -> Path:
    """Default location of the local EvidenceLens data directory."""
    return Path.home() / ".evidencelens"


class Settings(BaseSettings):
    """Runtime settings for EvidenceLens."""

    model_config = SettingsConfigDict(
        env_prefix="EVIDENCELENS_",
        env_file=".env",
        env_file_encoding="utf-8",
        toml_file="evidencelens.toml",
        extra="ignore",
    )

    data_dir: Path = Field(default_factory=default_data_dir)
    log_level: LogLevel = LogLevel.INFO

    # Indexing and retrieval defaults: starting points to be tuned by
    # ablation, not assumed optima.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    chunk_target_tokens: int = Field(default=320, ge=64, le=2048)
    retrieval_candidates: int = Field(default=50, ge=5, le=500)
    ann_min_units: int = Field(default=10_000, ge=0)
    max_document_bytes: int = Field(default=50 * 1024 * 1024, ge=1024)

    # Generation provider. Secrets are wrapped so they never appear in
    # logs or reprs.
    llm_provider: str = "openai"
    llm_profile: str = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str | None = None
    llm_api_key: SecretStr | None = None

    @field_validator("data_dir", mode="before")
    @classmethod
    def _expand_data_dir(cls, value: object) -> object:
        if isinstance(value, str):
            return Path(value).expanduser()
        if isinstance(value, Path):
            return value.expanduser()
        return value

    @field_validator("llm_api_key", "llm_base_url", mode="before")
    @classmethod
    def _empty_to_none(cls, value: object) -> object:
        """Empty environment values (common in Compose) mean 'not configured'."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def database_path(self) -> Path:
        """Location of the SQLite database."""
        return self.data_dir / "evidencelens.db"

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            TomlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )


def load_settings(**overrides: Any) -> Settings:
    """Load settings, raising :class:`ConfigError` on invalid input."""
    try:
        return Settings(**overrides)
    except ValidationError as exc:
        raise ConfigError(f"invalid configuration: {exc}") from exc
