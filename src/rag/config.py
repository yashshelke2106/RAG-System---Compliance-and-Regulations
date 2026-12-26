"""Central configuration. All values overridable via environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no external dependency)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), _parse_value(val))


def _parse_value(val: str) -> str:
    """`KEY=value  # comment` -> value; quoted values keep '#' and spaces."""
    val = val.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
        return val[1:-1]
    for i, ch in enumerate(val):
        if ch == "#" and (i == 0 or val[i - 1].isspace()):
            return val[:i].strip()
    return val


# Project root = two levels up from this file (src/rag/config.py -> project root)
ROOT = Path(__file__).resolve().parents[2]
_load_dotenv(ROOT / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


@dataclass
class Settings:
    # Models (Hugging Face IDs; downloaded & cached on first use)
    embedding_model: str = os.environ.get(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    reranker_model: str = os.environ.get(
        "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    generator_model: str = os.environ.get("GENERATOR_MODEL", "google/flan-t5-base")

    # Chunking
    chunk_size: int = _int("CHUNK_SIZE", 900)      # characters
    chunk_overlap: int = _int("CHUNK_OVERLAP", 150)

    # Retrieval
    dense_top_k: int = _int("DENSE_TOP_K", 20)
    bm25_top_k: int = _int("BM25_TOP_K", 20)
    fusion_top_k: int = _int("FUSION_TOP_K", 20)
    rerank_top_k: int = _int("RERANK_TOP_K", 8)    # passages the model reads ...
    read_next_k: int = _int("READ_NEXT_K", 8)      # ... and for this many of them also the one that follows; 0 = none
    rrf_k: int = _int("RRF_K", 60)                 # Reciprocal Rank Fusion constant

    # Refusal: if the best reranker score is below this, we DO NOT answer.
    refusal_threshold: float = _float("REFUSAL_THRESHOLD", 0.15)

    # Runtime environment: "dev" allows demo keys and permissive defaults; "prod" fails
    # fast on missing secrets and rejects demo credentials.
    env: str = os.environ.get("APP_ENV", "dev")

    # Storage: "local" (FAISS + BM25 files) or "postgres" (pgvector + full-text, SQL ACL)
    store_backend: str = os.environ.get("STORE_BACKEND", "local")
    database_url: str = os.environ.get("DATABASE_URL", "")
    embedding_dim: int = _int("EMBEDDING_DIM", 384)
    hnsw_ef_search: int = _int("HNSW_EF_SEARCH", 100)

    # Cache / rate limiting (Redis). Empty REDIS_URL -> in-process fallbacks.
    redis_url: str = os.environ.get("REDIS_URL", "")
    cache_ttl_s: int = _int("CACHE_TTL_S", 3600)
    rate_limit_per_min: int = _int("RATE_LIMIT_PER_MIN", 30)

    # Auth: JWT bearer tokens (users) + API keys (service accounts)
    jwt_secret: str = os.environ.get("JWT_SECRET", "")
    jwt_algorithm: str = os.environ.get("JWT_ALGORITHM", "HS256")
    jwt_audience: str = os.environ.get("JWT_AUDIENCE", "compliance-rag")
    jwt_issuer: str = os.environ.get("JWT_ISSUER", "")
    cors_origins: str = os.environ.get("CORS_ORIGINS", "")   # comma-separated; empty = none

    # Generation backend: "auto" (anthropic if ANTHROPIC_API_KEY, else openai if
    # OPENAI_API_KEY, else no written answers), or force "local" / "anthropic" / "openai" / "none"
    llm_backend: str = os.environ.get("LLM_BACKEND", "auto")
    llm_timeout_s: float = _float("LLM_TIMEOUT_S", 30.0)
    llm_max_retries: int = _int("LLM_MAX_RETRIES", 3)
    llm_model: str = os.environ.get("LLM_MODEL", "")   # empty -> backend default
    max_new_tokens: int = _int("MAX_NEW_TOKENS", 256)
    pricing_file: Path = field(default_factory=lambda: ROOT / os.environ.get("PRICING_FILE", "config/pricing.json"))

    glossary_file: Path = field(default_factory=lambda: ROOT / os.environ.get("GLOSSARY_FILE", "config/glossary.json"))

    # Citations: if true, an answer with no valid [n] citation is refused (gate 3)
    strict_citations: bool = os.environ.get("STRICT_CITATIONS", "false").lower() == "true"
    # Min fraction of a sentence's content words that must appear in its cited passage
    citation_support_threshold: float = _float("CITATION_SUPPORT_THRESHOLD", 0.5)

    # Access control
    users_file: Path = field(default_factory=lambda: ROOT / os.environ.get("USERS_FILE", "config/users.json"))
    acl_file: Path = field(default_factory=lambda: ROOT / os.environ.get("ACL_FILE", "config/acl.json"))

    # Observability
    log_dir: Path = field(default_factory=lambda: ROOT / os.environ.get("LOG_DIR", "storage/logs"))
    log_answer_text: bool = os.environ.get("LOG_ANSWER_TEXT", "true").lower() == "true"
    # Refuse to release an answer whose audit record can't be written. Default: on in prod.
    audit_fail_closed: bool = os.environ.get(
        "AUDIT_FAIL_CLOSED", str(os.environ.get("APP_ENV", "dev").lower() == "prod")).lower() == "true"
    log_question_text: bool = os.environ.get("LOG_QUESTION_TEXT", "true").lower() == "true"

    # Paths
    data_dir: Path = field(default_factory=lambda: ROOT / os.environ.get("DATA_DIR", "data/raw"))
    index_dir: Path = field(default_factory=lambda: ROOT / os.environ.get("INDEX_DIR", "storage"))

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.index_dir = Path(self.index_dir)
        self.log_dir = Path(self.log_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    @property
    def is_prod(self) -> bool:
        return self.env.lower() == "prod"

    def validate(self) -> list[str]:
        """Config problems that must stop a prod start-up. Called by the API lifespan."""
        problems = []
        if self.store_backend not in ("local", "postgres"):
            problems.append(f"STORE_BACKEND must be local|postgres, got {self.store_backend!r}")
        if self.store_backend == "postgres" and not self.database_url:
            problems.append("STORE_BACKEND=postgres requires DATABASE_URL")
        if self.is_prod:
            if len(self.jwt_secret) < 32 and self.jwt_algorithm.startswith("HS"):
                problems.append("APP_ENV=prod requires JWT_SECRET of at least 32 characters")
            if self.store_backend != "postgres":
                problems.append("APP_ENV=prod requires STORE_BACKEND=postgres")
            if not self.redis_url:
                problems.append("APP_ENV=prod requires REDIS_URL (shared cache + rate limits)")
        return problems


settings = Settings()
