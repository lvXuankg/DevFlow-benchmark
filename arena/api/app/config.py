"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for DevFlow Agent Benchmark Arena API."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    DATABASE_URL: str = "postgresql://arena:arena_dev_pass@arena-db:5432/arena"
    LLM_GATEWAY_URL: str = "http://9router:20128/v1"
    LLM_GATEWAY_API_KEY: str = "9router-local-key"
    LLM_DEFAULT_MODEL: str = "cx/gpt-6.1-terra"
    LLM_JUDGE_MODEL: str = "cx/gpt-6.1-terra"
    LLM_JUDGE_REASONING_EFFORT: str = "medium"
    EMBEDDING_GATEWAY_URL: str = "http://arena-embed:8001/v1"
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    SEALED_EVAL_DIR: str = "/app/sealed_eval"
    DEV_SPLIT_DIR: str = "/app/data_dev"
    RESULTS_DIR: str = "/app/results"
    CORS_ORIGINS: str = "http://localhost:5174,http://127.0.0.1:5174"
    OVERFIT_WARNING_THRESHOLD: float = 5.0
    OVERFIT_HIGH_THRESHOLD: float = 8.0

    DB_POOL_MIN_SIZE: int = 2
    DB_POOL_MAX_SIZE: int = 10
    LLM_TIMEOUT_SECONDS: float = 90.0

    @property
    def cors_origins_list(self) -> list[str]:
        raw = (self.CORS_ORIGINS or "").strip()
        if not raw:
            return ["http://localhost:5174", "http://127.0.0.1:5174"]
        if raw == "*":
            return ["*"]
        return [origin.strip() for origin in raw.split(",") if origin.strip()]

    @property
    def normalized_gateway_url(self) -> str:
        return self.LLM_GATEWAY_URL.rstrip("/")

    @property
    def normalized_embedding_url(self) -> str:
        return self.EMBEDDING_GATEWAY_URL.rstrip("/")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
