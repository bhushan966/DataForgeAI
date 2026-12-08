from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    # App
    APP_NAME: str = "DataForge AI"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # Groq — only LLM provider
    GROQ_API_KEY: Optional[str] = None

    # LangSmith — optional but recommended
    LANGCHAIN_TRACING_V2: bool = False
    LANGCHAIN_API_KEY: Optional[str] = None
    LANGCHAIN_PROJECT: str = "dataforge-ai"

    # Storage
    UPLOAD_DIR: str = "uploads"
    OUTPUT_DIR: str = "outputs"

    # Pipeline defaults — passed as context to agents
    MISSING_DROP_THRESHOLD: float = 60.0
    VIF_THRESHOLD: float = 10.0
    FEATURE_SELECTION_CONSENSUS_MIN: int = 2
    MAX_OHE_CARDINALITY: int = 15
    HIGH_CARDINALITY_THRESHOLD: int = 50
    DEFAULT_RANDOM_STATE: int = 42
    DEFAULT_TEST_SIZE: float = 0.15
    DEFAULT_VAL_SIZE: float = 0.15

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()