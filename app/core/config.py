"""Application settings, read from environment variables and .env."""
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Optional for now so the app and tests run without a key.
    # The LLM service will fail clearly if it is missing.
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    chroma_persist_dir: str = "./data/chroma"
    chroma_collection: str = "askmydocs"

    # Measured in characters, not tokens.
    chunk_size: int = Field(800, ge=100, le=4000)
    chunk_overlap: int = Field(150, ge=0)
    max_file_size_mb: int = Field(10, gt=0, le=50)

    top_k: int = Field(4, ge=1, le=20)
    similarity_threshold: float = Field(0.30, ge=0.0, le=1.0)

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @model_validator(mode="after")
    def check_overlap(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """Cached so .env is read once; also usable as a FastAPI dependency."""
    return Settings()
