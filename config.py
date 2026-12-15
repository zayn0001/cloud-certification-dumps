"""Configuration helper reading from Streamlit secrets, environment variables, and .env."""

import os
from functools import lru_cache
from pathlib import Path

ROOT_DIR = Path(__file__).parent

DEFAULT_SUPABASE_URL = "https://ismyhkcsxrswqsfzfrxe.supabase.co"
DEFAULT_SUPABASE_BUCKET = "default"
DEFAULT_SUPABASE_PREFIX = "cloud-certification-dumps"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_FALLBACK_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-flash-lite-latest",
)


@lru_cache(maxsize=1)
def _load_dotenv() -> dict[str, str]:
    """Parse key=value pairs from a local .env file if present."""
    env_path = ROOT_DIR / ".env"
    if not env_path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def get_setting(name: str, default: str = "") -> str:
    """Resolve a setting from environment variables, st.secrets, .env, or default."""
    env_val = os.getenv(name)
    if env_val is not None and env_val.strip():
        return env_val.strip()

    try:
        import streamlit as st

        val = st.secrets.get(name)
        if val is not None and str(val).strip():
            return str(val).strip()
    except Exception:
        pass

    dotenv_val = _load_dotenv().get(name)
    if dotenv_val is not None and dotenv_val.strip():
        return dotenv_val.strip()

    return default
