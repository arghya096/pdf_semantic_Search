"""Settings loaded from environment variables (and a .env file, if present)."""

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# provider -> (default model, default dimensions; 0 = detect from the model)
EMBEDDING_DEFAULTS = {
    "gemini": ("gemini-embedding-001", 768),
    "openai": ("text-embedding-3-small", 1536),
    "azure_openai": ("text-embedding-3-small", 1536),
    "ollama": ("nomic-embed-text", 0),
}
# pgvector HNSW indexes support up to 2000 dimensions for the vector type.
MAX_INDEXED_DIM = 2000

LLM_DEFAULTS = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "azure_openai": "gpt-4o-mini",
    "ollama": "llama3.1:8b",
}

# Open-source embedding models are trained with task prefixes: model name -> (query, document).
OLLAMA_EMBEDDING_PREFIXES = {
    "nomic-embed-text": ("search_query: ", "search_document: "),
    "embeddinggemma": ("task: search result | query: ", "title: none | text: "),
    "mxbai-embed-large": ("Represent this sentence for searching relevant passages: ", ""),
    "snowflake-arctic-embed": ("Represent this sentence for searching relevant passages: ", ""),
}


def _env(name, default=""):
    value = os.getenv(name, "").strip()
    return value if value else default


def _env_int(name, default, minimum, maximum):
    value = int(_env(name, str(default)))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {value}")
    return value


def _env_bool(name, default):
    return _env(name, str(default)).lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    pdf_dir: Path
    database_url: str
    table_prefix: str
    db_pool_size: int
    embedding_provider: str
    embedding_model: str
    embedding_dim: int
    embedding_batch_size: int
    embedding_max_rpm: int
    embedding_max_tpm: int
    azure_openai_endpoint: str
    azure_openai_api_version: str
    chunk_chars: int
    chunk_overlap_chars: int
    ingest_on_startup: bool
    max_upload_mb: int
    api_key: str
    llm_provider: str
    llm_model: str
    llm_temperature: float
    ask_top_k: int
    ask_max_context_chars: int
    ask_min_similarity: float
    ollama_base_url: str
    ollama_num_ctx: int
    embedding_query_prefix: str
    embedding_document_prefix: str
    mcp_server_url: str
    mcp_host: str
    mcp_port: int
    agent_max_steps: int
    enable_web_tools: bool
    web_allowed_domains: tuple
    trace_dir: Path


def _env_float(name, default, minimum, maximum):
    value = float(_env(name, str(default)))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {value}")
    return value


@lru_cache
def get_settings() -> Settings:
    provider = _env("EMBEDDING_PROVIDER", "gemini").lower()
    if provider not in EMBEDDING_DEFAULTS:
        raise ValueError(
            f"EMBEDDING_PROVIDER must be one of {', '.join(EMBEDDING_DEFAULTS)}, got '{provider}'"
        )
    default_model, default_dim = EMBEDDING_DEFAULTS[provider]

    pdf_dir = Path(_env("PDF_DIR", "data/pdfs"))
    if not pdf_dir.is_absolute():
        pdf_dir = PROJECT_ROOT / pdf_dir

    table_prefix = _env("KB_TABLE_PREFIX", "kb")
    if not re.fullmatch(r"[a-z_][a-z0-9_]{0,40}", table_prefix):
        raise ValueError(f"KB_TABLE_PREFIX must match [a-z_][a-z0-9_]*, got '{table_prefix}'")

    chunk_chars = _env_int("CHUNK_CHARS", 1200, 200, 8000)

    trace_dir = Path(_env("TRACE_DIR", "data/traces"))
    if not trace_dir.is_absolute():
        trace_dir = PROJECT_ROOT / trace_dir

    llm_provider = _env("LLM_PROVIDER", provider).lower()
    if llm_provider not in LLM_DEFAULTS:
        raise ValueError(f"LLM_PROVIDER must be one of {', '.join(LLM_DEFAULTS)}, got '{llm_provider}'")

    embedding_model = _env("EMBEDDING_MODEL", default_model)
    query_prefix, document_prefix = ("", "")
    if provider == "ollama":
        base_name = embedding_model.split(":")[0]
        query_prefix, document_prefix = OLLAMA_EMBEDDING_PREFIXES.get(base_name, ("", ""))

    return Settings(
        pdf_dir=pdf_dir,
        # Empty means: use libpq variables PGHOST, PGPORT, PGUSER, PGPASSWORD, PGDATABASE.
        database_url=_env("DATABASE_URL"),
        table_prefix=table_prefix,
        db_pool_size=_env_int("DB_POOL_SIZE", 5, 2, 50),
        embedding_provider=provider,
        embedding_model=embedding_model,
        embedding_dim=_env_int("EMBEDDING_DIM", default_dim, 0 if provider == "ollama" else 1, MAX_INDEXED_DIM),
        embedding_batch_size=_env_int("EMBEDDING_BATCH_SIZE", 64, 1, 100),
        embedding_max_rpm=_env_int("EMBEDDING_MAX_RPM", 0, 0, 100000),
        embedding_max_tpm=_env_int("EMBEDDING_MAX_TPM", 0, 0, 100000000),
        azure_openai_endpoint=_env("AZURE_OPENAI_ENDPOINT"),
        azure_openai_api_version=_env("AZURE_OPENAI_API_VERSION", "2024-06-01"),
        chunk_chars=chunk_chars,
        chunk_overlap_chars=_env_int("CHUNK_OVERLAP_CHARS", 200, 0, chunk_chars // 2),
        ingest_on_startup=_env_bool("INGEST_ON_STARTUP", True),
        max_upload_mb=_env_int("MAX_UPLOAD_MB", 50, 1, 1024),
        api_key=_env("APP_API_KEY"),
        llm_provider=llm_provider,
        llm_model=_env("LLM_MODEL", LLM_DEFAULTS[llm_provider]),
        llm_temperature=_env_float("LLM_TEMPERATURE", 0.2, 0.0, 2.0),
        ask_top_k=_env_int("ASK_TOP_K", 6, 1, 30),
        ask_max_context_chars=_env_int("ASK_MAX_CONTEXT_CHARS", 16000, 1000, 200000),
        ask_min_similarity=_env_float("ASK_MIN_SIMILARITY", 0.0, -1.0, 1.0),
        ollama_base_url=_env("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_num_ctx=_env_int("OLLAMA_NUM_CTX", 8192, 2048, 131072),
        # os.getenv (not _env) so an explicitly empty value disables the prefix.
        embedding_query_prefix=os.getenv("EMBEDDING_QUERY_PREFIX", query_prefix),
        embedding_document_prefix=os.getenv("EMBEDDING_DOCUMENT_PREFIX", document_prefix),
        mcp_server_url=_env("MCP_SERVER_URL", "http://localhost:8002/mcp"),
        mcp_host=_env("MCP_HOST", "127.0.0.1"),
        mcp_port=_env_int("MCP_PORT", 8002, 1, 65535),
        agent_max_steps=_env_int("AGENT_MAX_STEPS", 8, 1, 30),
        enable_web_tools=_env_bool("ENABLE_WEB_TOOLS", False),
        web_allowed_domains=tuple(
            d.strip().lower() for d in _env("WEB_ALLOWED_DOMAINS").split(",") if d.strip()
        ),
        trace_dir=trace_dir,
    )
