from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal, Optional
from pydantic import Field
from pathlib import Path

class Settings(BaseSettings):
    """Environment-backed application settings, shared by API and CLI workers."""

    HF_TOKEN: Optional[str] = None
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_BASE_URL: Optional[str] = None
    DEEPSEEK_API_KEY: Optional[str] = None
    GROQ_API_KEY: Optional[str] = None
    OPENROUTER_API_KEY: Optional[str] = None
    JINA_API: Optional[str] = None
    GEMINI_API_KEY: Optional[str] = None

    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: Optional[str] = None
    QDRANT_COLLECTION: str = "research-papers-arxiv"

    EMBEDDING_PROVIDER: str = "nomic"
    EMBEDDING_MODEL: str = "nomic-ai/nomic-embed-text-v1.5"
    EMBEDDING_DIMENSION: int = 768
    EMBEDDING_DEVICE: str = "cpu"
    EMBEDDING_BATCH_SIZE: int = 4
    EMBEDDING_CACHE_FOLDER: str = "./hf_cache"
    CLOUDFLARE_ACCOUNT_ID: Optional[str] = None
    CLOUDFLARE_API_TOKEN: Optional[str] = None
    CLOUDFLARE_EMBEDDING_MODEL: str = "@cf/qwen/qwen3-embedding-0.6b"
    CLOUDFLARE_EMBEDDING_BATCH_SIZE: int = 32
    CLOUDFLARE_EMBEDDING_TIMEOUT: float = 45.0
    CLOUDFLARE_EMBEDDING_MAX_RETRIES: int = 3
    CLOUDFLARE_QUERY_INSTRUCTION: str = (
        "Given a research question, retrieve relevant passages from research papers."
    )

    GEMINI_VISION_MODEL: str = "gemini-flash-lite-latest"
    GEMINI_VISION_FALLBACK_MODEL: str = "gemini-3.8-flash"
    ENABLE_IMAGE_DESCRIPTIONS: bool = True
    ENABLE_PICTURE_CLASSIFICATION: bool = False
    ENABLE_FORMULA_ENRICHMENT: bool = True
    ENABLE_FORMULA_VALIDATION: bool = True
    FORMULA_VALIDATION_MAX: int = 30
    ENABLE_PAPER_SUMMARY: bool = True
    PAPER_SUMMARY_MAX_INPUT_CHARS: int = 24000
    OCR_MODE: str = "auto"
    DOCLING_DEVICE: str = "cpu"
    DOCLING_NUM_THREADS: int = 4
    DOCLING_DOCUMENT_TIMEOUT: float = 600.0
    CHUNK_MAX_TOKENS: int = 700

    # Parser selection changes ingestion only; retrieval uses the existing index.
    PDF_EXTRACTOR: Literal["docling", "grobid"] = "docling"
    GROBID_URL: str = "http://localhost:8070"
    GROBID_MODEL_VERSION: str = "0.9.1-crf"
    GROBID_CONNECT_TIMEOUT: float = Field(default=5.0, gt=0)
    GROBID_TIMEOUT: float = Field(default=180.0, gt=0)
    GROBID_MAX_TEI_MB: int = Field(default=25, ge=1, le=100)

    UPLOAD_DIR: Path = Path("data/uploads")
    PROCESSED_DIR: Path = Path("data/processed")
    MAX_UPLOAD_MB: int = 50
    CORS_ORIGINS: str = "http://localhost:3000,http://localhost:5173"

    # Clerk verifies identity; SQL ownership below controls data access.
    CLERK_ISSUER: str = ""
    CLERK_AUTHORIZED_PARTIES: str = "http://localhost:3000,http://localhost:5173"
    CLERK_JWT_KEY: str = ""  # Optional public PEM for networkless verification.
    CLERK_AUDIENCE: str | None = None
    DATABASE_URL: str = ""
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    INGESTION_MAX_RETRIES: int = Field(default=2, ge=0, le=5)
    INGESTION_MAX_PENDING_PER_USER: int = Field(default=20, ge=1)
    INGESTION_HEARTBEAT_SECONDS: int = Field(default=10, ge=1)
    INGESTION_STALE_SECONDS: int = Field(default=90, ge=30)
    INGESTION_LOCK_TIMEOUT: int = Field(default=30, ge=1)
    QUERY_RESERVATION_SECONDS: int = Field(default=300, ge=30)
    QUERY_LIMIT_PER_MINUTE: int = Field(default=20, ge=1)
    UPLOAD_LIMIT_PER_HOUR: int = Field(default=20, ge=1)

    # Direct answers remain available independently of the optional agent.
    ANSWER_PROVIDER: Literal["GEMINI", "GROQ", "OPENAI", "DEEPSEEK"] = "GEMINI"
    ANSWER_MODEL: str = "gemini-3.5-flash-lite"
    LLM_TIMEOUT_SECONDS: float = Field(default=20, ge=1, le=60)
    AGENT_ENABLED: bool = False
    AGENT_PROVIDER: Literal["GEMINI", "DEEPSEEK"] = "GEMINI"
    AGENT_MODEL: str = "gemini-3.5-flash-lite"
    # Decision + optional metadata hop + two evidence reviews; explicit overrides
    # remain hard limits and may finish with a disclosed review-budget gap.
    AGENT_MAX_MODEL_CALLS: int = Field(default=4, ge=1, le=5)
    AGENT_MAX_TOOL_CALLS: int = Field(default=4, ge=1, le=8)
    AGENT_TIMEOUT_SECONDS: int = Field(default=120, ge=15, le=240)
    ARXIV_DISCOVERY_ENABLED: bool = True
    ARXIV_IMPORT_ENABLED: bool = True
    EVIDENCE_REFINEMENT_ENABLED: bool = True
    SEMANTIC_SCHOLAR_API_KEY: Optional[str] = None
    SERPAPI_API_KEY: Optional[str] = None
    TAVILY_API_KEY: Optional[str] = None
    OPENALEX_API_KEY: Optional[str] = None
    CROSSREF_MAILTO: Optional[str] = None
    ARXIV_USER_AGENT: str = "OpenPaper/0.4 (research assistant; development)"
    ARXIV_SEARCH_LIMIT: int = Field(default=10, ge=1, le=20)
    ARXIV_IMPORT_LIMIT: int = Field(default=20, ge=1, le=20)
    ARXIV_REQUEST_TIMEOUT: float = Field(default=20, ge=5, le=30)

    model_config = SettingsConfigDict(env_file=Path(__file__).resolve().parents[2] / ".env", extra="ignore")

CONFIG = Settings()
