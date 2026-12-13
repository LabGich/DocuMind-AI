"""Configuration for the DocuMind AI frontend."""

import os
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import urlsplit

from dotenv import load_dotenv


@dataclass(frozen=True)
class FrontendSettings:
    """Application settings for the Streamlit frontend."""

    backend_base_url: str
    api_timeout: float


@lru_cache
def get_frontend_settings() -> FrontendSettings:
    """Load and validate frontend settings."""

    load_dotenv()

    backend_base_url = (
        os.getenv(
            "DOCUMIND_API_URL",
            "http://127.0.0.1:8000",
        )
        .strip()
        .rstrip("/")
    )

    timeout_value = os.getenv("DOCUMIND_API_TIMEOUT", "30")

    try:
        api_timeout = float(timeout_value)
    except ValueError as exc:
        raise ValueError("DOCUMIND_API_TIMEOUT must be a valid number.") from exc

    parsed_url = urlsplit(backend_base_url)

    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError("DOCUMIND_API_URL must be a valid HTTP or HTTPS URL.")

    if api_timeout <= 0:
        raise ValueError("DOCUMIND_API_TIMEOUT must be greater than zero.")

    return FrontendSettings(
        backend_base_url=backend_base_url,
        api_timeout=api_timeout,
    )
