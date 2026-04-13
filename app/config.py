from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    LLM_PROVIDER: Literal["anthropic", "groq"] = "anthropic"
    ANTHROPIC_API_KEY: str = ""
    GROQ_API_KEY: str | None = None
    LLM_MODEL: str = "claude-opus-4-6"

    CHROMA_DIR: Path = Path("./data/chroma")
    POLICIES_DIR: Path = Path("./data/policies")
    SIMILARITY_THRESHOLD: float = 0.35
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    STT_TIMEOUT_SECONDS: float = 5.0


settings = Settings()
