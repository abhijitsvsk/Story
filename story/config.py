"""Application configuration for Story."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "story.db"
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
STATIC_DIR = BASE_DIR / "static"


_ENV_KEY_ALIASES = {
    "z.ai": "ZAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


def load_dotenv_if_present(env_path: Path | None = None) -> None:
    """Load key=value pairs from local .env into os.environ."""
    target = env_path or (BASE_DIR / ".env")
    if not target.is_file():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        key = _ENV_KEY_ALIASES.get(key.lower(), key)
        val = val.lstrip("= \t").strip().strip('"').strip("'")
        if key and val:
            os.environ[key] = val


load_dotenv_if_present()


@dataclass(frozen=True)
class Settings:
    """Local and cloud runtime settings."""

    db_path: Path = Path(os.environ.get("STORY_DB_PATH", str(DEFAULT_DB_PATH)))
    database_url: str = os.environ.get("STORY_DATABASE_URL", "")
    host: str = os.environ.get("STORY_HOST", "127.0.0.1")
    port: int = int(os.environ.get("PORT", os.environ.get("STORY_PORT", "8000")))
    primary_provider: str = os.environ.get("STORY_PRIMARY_PROVIDER", "gemini")
    primary_model: str = os.environ.get("STORY_PRIMARY_MODEL", "gemini-2.5-flash")
    default_page_size: int = 50
    max_page_size: int = 200


def get_settings() -> Settings:
    """Return current settings, reading environment overrides dynamically."""
    return Settings(
        db_path=Path(os.environ.get("STORY_DB_PATH", str(DEFAULT_DB_PATH))),
        database_url=os.environ.get("STORY_DATABASE_URL", ""),
        host=os.environ.get("STORY_HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", os.environ.get("STORY_PORT", "8000"))),
        primary_provider=os.environ.get("STORY_PRIMARY_PROVIDER", "gemini"),
        primary_model=os.environ.get("STORY_PRIMARY_MODEL", "gemini-2.5-flash"),
    )


def get_api_key_status() -> dict[str, bool]:
    """Return boolean presence of configured provider API keys without exposing values."""
    return {
        "GEMINI_API_KEY": bool(os.environ.get("GEMINI_API_KEY")),
        "GOOGLE_API_KEY": bool(os.environ.get("GOOGLE_API_KEY")),
        "GROQ_API_KEY": bool(os.environ.get("GROQ_API_KEY")),
        "NVIDIA_API_KEY": bool(os.environ.get("NVIDIA_API_KEY")),
        "ZAI_API_KEY": bool(os.environ.get("ZAI_API_KEY")),
        "OPENROUTER_API_KEY": bool(os.environ.get("OPENROUTER_API_KEY")),
        "ANTHROPIC_API_KEY": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "OPENAI_API_KEY": bool(os.environ.get("OPENAI_API_KEY")),
        "TELEGRAM_BOT_TOKEN": bool(os.environ.get("TELEGRAM_BOT_TOKEN")),
    }


def get_cloud_readiness() -> dict[str, object]:
    """Summarize cloud deployment readiness without leaking secrets."""
    s = get_settings()
    keys = get_api_key_status()
    return {
        "backend_runtime": "fastapi_uvicorn",
        "bind_host": s.host,
        "port": s.port,
        "primary_provider": s.primary_provider,
        "primary_model": s.primary_model,
        "sqlite_db_configured": True,
        "cloud_database_url_configured": bool(s.database_url),
        "api_keys_configured": keys,
        "automatic_paid_fallback": False,
        "manual_publishing_only": True,
    }
