import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    gemini_model: str


@lru_cache  # caches the results of the func, no need to reload the service everytime its requested
def get_settings() -> Settings:
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip()

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Add it to the project root .env file."
        )

    if not model:
        raise ValueError("GEMINI_MODEL cannot be empty.")

    return Settings(
        gemini_api_key=api_key,
        gemini_model=model,
    )
