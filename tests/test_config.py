"""Tests for configuration module."""

import os

import pytest

from llm_chat_tui.config import Config


def test_config_defaults():
    """Test default configuration values."""
    assert Config.OLLAMA_URL == "http://localhost:11434/api"
    assert Config.OLLAMA_MODEL == "llama3.2:latest"


def test_config_from_env(monkeypatch):
    """Test loading configuration from environment variables."""
    monkeypatch.setenv("OLLAMA_URL", "http://custom:11434/api")
    monkeypatch.setenv("OLLAMA_MODEL", "custom-model")
    monkeypatch.setenv("OLLAMA_API_KEY", "test-key")

    # Re-import to pick up new env vars
    import importlib

    from llm_chat_tui import config

    importlib.reload(config)

    assert config.Config.OLLAMA_URL == "http://custom:11434/api"
    assert config.Config.OLLAMA_MODEL == "custom-model"
    assert config.Config.OLLAMA_API_KEY == "test-key"
