"""Configuration settings for the vietslang-rag backend."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(env_path: Path) -> None:
    """Load key=value pairs from a .env file without overwriting existing env vars."""
    if not env_path.exists():
        return

    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
        return
    except ImportError:
        pass

    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(BACKEND_DIR / ".env")


def _resolve_backend_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (BACKEND_DIR / path).resolve()


PROVIDER_DEFAULTS: dict[str, tuple[str, str, str]] = {
    "groq": (
        "https://api.groq.com/openai/v1/chat/completions",
        "openai/gpt-oss-20b",
        "GROQ_API_KEY",
    ),
    "openai": (
        "https://api.openai.com/v1/chat/completions",
        "gpt-4o-mini",
        "OPENAI_API_KEY",
    ),
}


def _resolve_llm_settings() -> tuple[str, str, str, str]:
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower() or "groq"
    default_url, default_model, key_env = PROVIDER_DEFAULTS.get(
        provider, PROVIDER_DEFAULTS["openai"]
    )
    base_url = os.getenv("LLM_BASE_URL", "").strip() or default_url
    model = (
        os.getenv("LLM_MODEL", "").strip()
        or os.getenv("OPENAI_MODEL", "").strip()
        or default_model
    )
    api_key = os.getenv("LLM_API_KEY", "").strip() or os.getenv(key_env, "").strip()
    return provider, base_url, model, api_key


_LLM_PROVIDER, _LLM_BASE_URL, _LLM_MODEL, _LLM_API_KEY = _resolve_llm_settings()


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    backend_dir: Path = BACKEND_DIR
    raw_data_path: Path = _resolve_backend_path(
        os.getenv("RAW_DATA_PATH", "data/raw/slang_dictionary.csv")
    )
    processed_data_path: Path = _resolve_backend_path(
        os.getenv("PROCESSED_DATA_PATH", "data/processed/slang_cleaned.csv")
    )
    vectorstore_dir: Path = _resolve_backend_path(
        os.getenv("VECTORSTORE_DIR", "vectorstore")
    )
    embedding_backend: str = os.getenv("EMBEDDING_BACKEND", "tfidf")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "keepitreal/vietnamese-sbert")
    top_k: int = int(os.getenv("TOP_K", "3"))
    llm_timeout_seconds: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "45"))
    llm_max_completion_tokens: int = int(os.getenv("LLM_MAX_COMPLETION_TOKENS", "2048"))
    llm_provider: str = _LLM_PROVIDER
    llm_base_url: str = _LLM_BASE_URL
    llm_model: str = _LLM_MODEL
    llm_api_key: str = _LLM_API_KEY
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = _LLM_MODEL
    app_host: str = os.getenv("APP_HOST", "0.0.0.0")
    app_port: int = int(os.getenv("APP_PORT", "8000"))
    cors_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
        if origin.strip()
    )


settings = Settings()
