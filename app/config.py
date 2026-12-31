from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # JSON object: {"<api key>": "<tenant id>"}. No default: the service refuses to start without it.
    api_keys: dict[str, str] = Field(min_length=1)

    database_url: str = "sqlite:///./data/app.db"
    storage_dir: str = "./data/uploads"
    chroma_mode: Literal["persistent", "http"] = "persistent"
    chroma_path: str = "./data/chroma"
    chroma_host: str = "chroma"
    chroma_port: int = 8000

    embedding_provider: Literal["openai", "hashing"] = "openai"
    embedding_model: str = "text-embedding-3-small"
    openai_api_key: str | None = None
    embedding_batch_size: int = Field(100, ge=1, le=2048)

    task_mode: Literal["inline", "celery"] = "inline"
    redis_url: str = "redis://redis:6379/0"

    chunk_size: int = Field(1000, ge=100, le=8000)
    chunk_overlap: int = Field(150, ge=0)
    max_upload_bytes: int = 20 * 1024 * 1024
    max_text_chars: int = 2_000_000
    stale_processing_seconds: int = 900

    @model_validator(mode="after")
    def check(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.embedding_provider == "openai" and not self.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is required (or set EMBEDDING_PROVIDER=hashing)"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
