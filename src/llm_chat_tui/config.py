"""Configuration management for LLM Chat TUI."""

import os

from dotenv import load_dotenv

load_dotenv()


class Config:
    """Application configuration loaded from environment variables."""

    OLLAMA_URL: str = os.getenv("LLM_URL", "http://localhost:11434/api")
    OLLAMA_API_KEY: str | None = os.getenv("LLM_API_KEY")
    OLLAMA_MODEL: str = os.getenv("MODEL_NAME", "llama3.2:latest")
