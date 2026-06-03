"""Configuration management for Archon agent."""

from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMProvider(str, Enum):
    """Supported LLM providers."""

    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    OLLAMA = "ollama"


class LogLevel(str, Enum):
    """Log levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="ARCHON_",
        case_sensitive=False,
    )

    # LLM Configuration
    llm_provider: LLMProvider = Field(
        default=LLMProvider.ANTHROPIC,
        description="Primary LLM provider",
    )
    llm_model: str = Field(
        default="claude-sonnet-4-20250514",
        description="Model identifier",
    )
    llm_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature",
    )
    llm_max_tokens: int = Field(
        default=4096,
        gt=0,
        description="Maximum tokens in response",
    )

    # API Keys (loaded from environment)
    anthropic_api_key: str | None = Field(default=None)
    openai_api_key: str | None = Field(default=None)
    serpapi_api_key: str | None = Field(default=None)
    brave_api_key: str | None = Field(default=None)

    # Storage Configuration
    data_dir: Path = Field(
        default=Path("./data"),
        description="Directory for persistent data",
    )
    sqlite_db_path: Path = Field(
        default=Path("./data/archon.db"),
        description="SQLite database path",
    )
    qdrant_host: str = Field(
        default="localhost",
        description="Qdrant server host",
    )
    qdrant_port: int = Field(
        default=6333,
        description="Qdrant server port",
    )
    qdrant_in_memory: bool = Field(
        default=True,
        description="Use in-memory Qdrant (no server needed)",
    )
    embedding_model: str = Field(
        default="text-embedding-3-small",
        description="Embedding model for vector search",
    )
    embedding_dimension: int = Field(
        default=1536,
        description="Embedding vector dimension",
    )

    # Agent Configuration
    max_iterations: int = Field(
        default=50,
        gt=0,
        description="Maximum agent iterations per task",
    )
    context_window_tokens: int = Field(
        default=100000,
        gt=0,
        description="Context window size in tokens",
    )
    checkpoint_interval: int = Field(
        default=5,
        gt=0,
        description="Create checkpoint every N tool calls",
    )

    # Rate Limiting
    default_rate_limit: float = Field(
        default=10.0,
        gt=0,
        description="Default requests per second",
    )
    default_burst_limit: int = Field(
        default=20,
        gt=0,
        description="Default burst capacity",
    )

    # Retry Configuration
    max_retries: int = Field(
        default=3,
        ge=0,
        description="Maximum retry attempts",
    )
    retry_min_wait: float = Field(
        default=1.0,
        gt=0,
        description="Minimum wait between retries (seconds)",
    )
    retry_max_wait: float = Field(
        default=60.0,
        gt=0,
        description="Maximum wait between retries (seconds)",
    )

    # Observability
    log_level: LogLevel = Field(
        default=LogLevel.INFO,
        description="Logging level",
    )
    log_json: bool = Field(
        default=False,
        description="Output logs as JSON",
    )
    enable_tracing: bool = Field(
        default=True,
        description="Enable OpenTelemetry tracing",
    )
    otlp_endpoint: str | None = Field(
        default=None,
        description="OTLP exporter endpoint",
    )
    enable_metrics: bool = Field(
        default=True,
        description="Enable Prometheus metrics",
    )
    metrics_port: int = Field(
        default=9090,
        description="Prometheus metrics port",
    )

    # Subagent Configuration
    subagent_timeout: float = Field(
        default=300.0,
        gt=0,
        description="Default subagent timeout (seconds)",
    )
    max_concurrent_subagents: int = Field(
        default=3,
        gt=0,
        description="Maximum concurrent subagents",
    )

    @field_validator("data_dir", "sqlite_db_path", mode="before")
    @classmethod
    def resolve_path(cls, v: Any) -> Path:
        """Resolve path to absolute."""
        if isinstance(v, str):
            v = Path(v)
        return v.resolve()

    def ensure_directories(self) -> None:
        """Create necessary directories."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
