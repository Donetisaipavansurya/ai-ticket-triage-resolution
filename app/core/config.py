"""Application configuration loaded from environment variables / .env."""
from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "AI Ticket Triage & Resolution System"
    environment: str = "local"
    log_level: str = "INFO"

    database_url: str = "postgresql+psycopg://triage:triage@localhost:5432/triage"

    # OpenAI-compatible LLM. Without an API key the app runs in fallback mode.
    llm_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("LLM_API_KEY", "OPENAI_API_KEY")
    )
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str | None = None
    llm_timeout_seconds: float = 30.0
    llm_temperature: float = 0.0

    # Embeddings. "hash" is a dependency-free deterministic embedder for tests/offline demos.
    embedding_provider: str = "sentence-transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384

    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_top_k: int = 5
    retrieval_min_similarity: float = 0.25

    max_upload_bytes: int = 10 * 1024 * 1024
    knowledge_base_dir: Path = BASE_DIR / "knowledge_base"
    seed_knowledge_base: bool = True

    @field_validator("llm_api_key", "llm_base_url", mode="before")
    @classmethod
    def _blank_to_none(cls, value):
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("embedding_provider")
    @classmethod
    def _known_provider(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in {"sentence-transformers", "hash"}:
            raise ValueError("EMBEDDING_PROVIDER must be 'sentence-transformers' or 'hash'")
        return value

    @property
    def llm_enabled(self) -> bool:
        return self.llm_api_key is not None and bool(self.llm_api_key.get_secret_value())


@lru_cache
def get_settings() -> Settings:
    return Settings()
