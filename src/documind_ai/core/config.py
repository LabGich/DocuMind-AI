import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    gemini_model: str
    gemini_embedding_model: str
    embedding_dimension: int
    chroma_persist_directory: str


# caches the results of the func, no need to reload the service everytime its requested
@lru_cache
def get_settings() -> Settings:
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip()
    gemini_embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    embedding_dimension = int(os.getenv("EMBEDDING_DIMENSION", "768"))
    chroma_persist_directory = os.getenv("CHROMA_PERSIST_DIRECTORY", "data/chroma")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Add it to the project root .env file."
        )

    if not model:
        raise ValueError("GEMINI_MODEL cannot be empty.")

    if not gemini_embedding_model:
        raise ValueError("GEMINI_EMBEDDING_MODEL cannot be empty.")

    if embedding_dimension not in {768, 1536, 3072}:
        raise ValueError(
            "Embedding dimension must be 768, 1536, or 3072."
        )

    if not chroma_persist_directory:
        raise ValueError("CHROMA_PERSIST_DIRECTORY cannot be empty.")

    return Settings(
        gemini_api_key=api_key,
        gemini_model=model,
        gemini_embedding_model=gemini_embedding_model,
        embedding_dimension=embedding_dimension,
        chroma_persist_directory=chroma_persist_directory
    )
