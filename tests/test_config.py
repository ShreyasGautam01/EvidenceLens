"""Tests for configuration precedence and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from evidencelens.config import LogLevel, Settings, load_settings
from evidencelens.errors import ConfigError


def test_defaults() -> None:
    settings = Settings()
    assert settings.data_dir == Path.home() / ".evidencelens"
    assert settings.log_level is LogLevel.INFO
    assert settings.chunk_target_tokens == 320
    assert settings.database_path == settings.data_dir / "evidencelens.db"


def test_env_overrides_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    target = tmp_path / "custom"
    monkeypatch.setenv("EVIDENCELENS_DATA_DIR", str(target))
    assert Settings().data_dir == target


def test_toml_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "evidencelens.toml").write_text(
        'chunk_target_tokens = 128\nlog_level = "DEBUG"\n', encoding="utf-8"
    )
    settings = Settings()
    assert settings.chunk_target_tokens == 128
    assert settings.log_level is LogLevel.DEBUG


def test_env_beats_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "evidencelens.toml").write_text("chunk_target_tokens = 128\n", encoding="utf-8")
    monkeypatch.setenv("EVIDENCELENS_CHUNK_TARGET_TOKENS", "256")
    assert Settings().chunk_target_tokens == 256


def test_tilde_expansion(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVIDENCELENS_DATA_DIR", "~/evidence")
    assert Settings().data_dir == Path.home() / "evidence"


def test_invalid_value_raises_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVIDENCELENS_CHUNK_TARGET_TOKENS", "1")
    with pytest.raises(ConfigError):
        load_settings()


def test_empty_llm_values_mean_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVIDENCELENS_LLM_API_KEY", "")
    monkeypatch.setenv("EVIDENCELENS_LLM_BASE_URL", "   ")
    settings = Settings()
    assert settings.llm_api_key is None
    assert settings.llm_base_url is None
