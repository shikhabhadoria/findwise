"""Typed application configuration backed by environment variables and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Centralized, strongly typed runtime settings for Findwise."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Runtime
    app_env: str = Field(default="production")
    log_level: str = Field(default="INFO")
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=6060, ge=1, le=65535)

    # Gemini API
    gemini_api_key: str = Field(default="")
    generator_model: str = Field(default="gemini-3.8-flash")
    judge_model: str = Field(default="gemini-3.5-flash")
    hyde_model: str = Field(default="gemini-2.5-flash")
    embedding_model: str = Field(default="gemini-embedding-001")
    embedding_dim: int = Field(default=768, ge=128, le=3072)
    llm_timeout_seconds: float = Field(default=22.0, ge=3.0, le=120.0)
    llm_max_retries: int = Field(default=2, ge=0, le=6)
    thinking_level: str = Field(default="low")

    # Storage paths
    data_dir: str = Field(default="data")
    cache_dir: str = Field(default="data/cache")
    db_path: str = Field(default="data/cache/telemetry.sqlite")

    # Retrieval & Agent defaults
    default_top_k: int = Field(default=8, ge=1, le=20)
    default_chunk_words: int = Field(default=120, ge=40, le=400)
    default_chunk_overlap: int = Field(default=24, ge=0, le=120)
    default_fusion_method: str = Field(default="rrf")
    default_mmr_lambda: float = Field(default=0.72, ge=0.0, le=1.0)
    max_cached_products: int = Field(default=240, ge=10, le=5000)
    semantic_cache_threshold: float = Field(default=0.96, ge=0.80, le=0.999)
    semantic_cache_ttl_seconds: int = Field(default=86400, ge=60)

    # Security & Rate Limiting
    trusted_proxies: str = Field(default="127.0.0.1,::1,172.16.0.0/12,10.0.0.0/8")
    allowed_origins: str = Field(
        default=(
            "https://ragsystem.shikhabhadoria.online,"
            "https://ragsystem.yashgoyal.site,"
            "http://localhost:6060,http://127.0.0.1:6060"
        )
    )
    max_request_body_bytes: int = Field(default=32768, ge=1024, le=1048576)
    max_question_chars: int = Field(default=500, ge=50, le=2000)

    rate_limit_per_minute: int = Field(default=12, ge=1)
    rate_limit_per_hour: int = Field(default=60, ge=1)
    rate_limit_per_day: int = Field(default=180, ge=1)
    rate_limit_burst: int = Field(default=6, ge=1)
    max_concurrent_llm_calls: int = Field(default=6, ge=1, le=32)

    # Global Daily Budget Guard & Account Auth
    global_daily_llm_calls: int = Field(default=2000, ge=10)
    global_daily_token_budget: int = Field(default=3_000_000, ge=10_000)
    admin_api_key: str = Field(default="")
    auth_secret: str = Field(default="findwise-dev-session-secret-change-in-prod")
    account_hourly_limit: int = Field(default=10, ge=1)
    account_daily_limit: int = Field(default=200, ge=1)

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def processed_data_dir(self) -> Path:
        return self.resolve_path(self.data_dir) / "processed"

    @property
    def raw_data_dir(self) -> Path:
        return self.resolve_path(self.data_dir) / "raw"

    @property
    def cache_root(self) -> Path:
        return self.resolve_path(self.cache_dir)

    @property
    def telemetry_db_path(self) -> Path:
        return self.resolve_path(self.db_path)

    @property
    def embedding_cache_path(self) -> Path:
        return self.cache_root / "embeddings.sqlite"

    @property
    def llm_cache_path(self) -> Path:
        return self.cache_root / "llm_cache.sqlite"

    @property
    def semantic_cache_path(self) -> Path:
        return self.cache_root / "semantic_cache.sqlite"

    @property
    def trusted_proxy_list(self) -> list[str]:
        return [item.strip() for item in self.trusted_proxies.split(",") if item.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.allowed_origins.split(",") if item.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
