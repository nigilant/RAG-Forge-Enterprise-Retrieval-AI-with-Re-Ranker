"""Configuration settings for RAG Forge application."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    # Google Gemini API Key
    GOOGLE_API_KEY: str = ""

    # Embedding Model
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Re-Ranker Model
    RE_RANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Chunking Configuration
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200

    # Retrieval Configuration
    TOP_K_RETRIEVAL: int = 20
    TOP_K_RERANK: int = 5

    # LLM Configuration
    LLM_MODEL: str = "gemini-3.6-flash"
    LLM_TEMPERATURE: float = 0.3

    # ChromaDB
    CHROMA_PERSIST_DIR: str = "data/chroma_db"

    # Server
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    @property
    def api_host(self) -> str:
        return self.API_HOST

    @property
    def api_port(self) -> int:
        return self.API_PORT

    @property
    def embedding_model(self) -> str:
        return self.EMBEDDING_MODEL

    @property
    def re_ranker_model(self) -> str:
        return self.RE_RANKER_MODEL

    @property
    def reranker_model(self) -> str:
        return self.RE_RANKER_MODEL

    @property
    def llm_model(self) -> str:
        return self.LLM_MODEL



@lru_cache
def get_settings() -> Settings:
    """Get cached application settings instance.

    Returns:
        Settings: Configured application settings.
    """
    return Settings()
