"""
Configuration. The single place environment variables are read.

Every setting has a working default, because of a hard requirement in the brief:
the app must start and run with an empty `.env`. A missing key downgrades a
capability, it never breaks startup. What you lose without a key is embeddings
and LLM phrasing — not the demo.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Load .env if python-dotenv is installed. Values already present in the real
# environment win, so `OPENAI_API_KEY=... uvicorn ...` overrides the file.
try:  # pragma: no cover - trivial import guard
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
KNOWLEDGE_DIR = ROOT / "knowledge"


def _env(name: str, default: str = "") -> str:
    """Read a variable, treating whitespace-only as unset."""
    return (os.environ.get(name) or "").strip() or default


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name).lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _normalise_db_url(url: str) -> str:
    """
    Point bare `postgresql://` URLs at psycopg3, which is what we ship.
    Without this, SQLAlchemy reaches for psycopg2 and raises ModuleNotFoundError
    on a URL that looks perfectly correct — a confusing first five minutes.
    """
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


@dataclass(frozen=True)
class Settings:
    # ── language model ───────────────────────────────────────────────────────
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    openai_base_url: str = field(
        default_factory=lambda: _env("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    )
    chat_model: str = field(default_factory=lambda: _env("OPENAI_CHAT_MODEL", "gpt-4o-mini"))
    embedding_model: str = field(
        default_factory=lambda: _env("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )
    llm_timeout: float = field(default_factory=lambda: _env_float("LLM_TIMEOUT", 20.0))

    # ── database ─────────────────────────────────────────────────────────────
    database_url: str = field(default_factory=lambda: _normalise_db_url(_env("DATABASE_URL")))
    # When a Postgres URL is set but the server is not reachable, fall back to
    # SQLite instead of refusing to boot. Set DB_FALLBACK=0 in production, where
    # a silent downgrade would be worse than a crash.
    db_fallback: bool = field(default_factory=lambda: _env_bool("DB_FALLBACK", True))

    # ── retrieval ────────────────────────────────────────────────────────────
    # Two thresholds, and the gap between them is the point. See
    # docs/architecture.md § "Bug 2".
    # Lexical (TF-IDF) thresholds. The gate ALWAYS uses these — see below.
    rag_min_similarity: float = field(
        default_factory=lambda: _env_float("RAG_MIN_SIMILARITY", 0.12)
    )
    rag_gate_similarity: float = field(
        default_factory=lambda: _env_float("RAG_GATE_SIMILARITY", 0.25)
    )
    # Embedding cosine scores live on a completely different scale: related
    # Persian text lands around 0.4-0.6 where TF-IDF gives 0.12-0.35. Reusing
    # the lexical number here would accept literally every chunk. Measured on
    # the shipped corpus: legitimate knowledge answers score 0.46-0.58, while
    # the best out-of-domain match reaches 0.39.
    rag_min_similarity_vector: float = field(
        default_factory=lambda: _env_float("RAG_MIN_SIMILARITY_VECTOR", 0.40)
    )
    rag_top_k: int = field(default_factory=lambda: _env_int("RAG_TOP_K", 3))

    # ── server ───────────────────────────────────────────────────────────────
    port: int = field(default_factory=lambda: _env_int("PORT", 8000))
    panel_password: str = field(default_factory=lambda: _env("PANEL_PASSWORD"))

    @property
    def has_key(self) -> bool:
        return bool(self.openai_api_key)

    def answer_threshold(self, retriever_name: str) -> float:
        """
        The 'is this chunk good enough to answer from' threshold for whichever
        retriever is live. A threshold is a property of a score distribution,
        not of the application, so it has to follow the retriever.
        """
        if retriever_name == "pgvector":
            return self.rag_min_similarity_vector
        return self.rag_min_similarity

    @property
    def sqlite_url(self) -> str:
        return f"sqlite+pysqlite:///{DATA_DIR / 'shop.db'}"

    @property
    def effective_database_url(self) -> str:
        return self.database_url or self.sqlite_url

    def redacted(self) -> dict[str, object]:
        """Safe to log, safe to render in the panel. Never exposes the key."""
        return {
            "llm": f"{self.chat_model} @ {self.openai_base_url}" if self.has_key else "off (keyless)",
            "embeddings": self.embedding_model if self.has_key else "off (TF-IDF fallback)",
            "database_url": _safe_url(self.effective_database_url),
            "rag_min_similarity": self.rag_min_similarity,
            "rag_min_similarity_vector": self.rag_min_similarity_vector,
            "rag_gate_similarity": self.rag_gate_similarity,
        }


def _safe_url(url: str) -> str:
    """Strip any password from a DSN before it is printed anywhere."""
    if "@" not in url or "://" not in url:
        return url
    scheme, rest = url.split("://", 1)
    creds, host = rest.rsplit("@", 1)
    user = creds.split(":", 1)[0]
    return f"{scheme}://{user}:***@{host}"


class _SettingsProxy:
    """
    A live view of the active settings.

    Modules import `settings` once, at import time. If that name were bound
    straight to a Settings instance, nothing could ever reconfigure the app
    afterwards — the first importer would freeze the configuration for the whole
    process, and every module that imported it earlier would keep reading stale
    values. That is precisely the bug that makes "just point it at Postgres
    instead" impossible to do in a test.

    Forwarding attribute access through a proxy keeps the ergonomic
    `settings.database_url` call sites while leaving one supported way to change
    configuration: `configure()`.
    """

    __slots__ = ()

    def __getattr__(self, name: str) -> object:
        return getattr(_active, name)

    def __repr__(self) -> str:  # pragma: no cover
        return f"<settings {_active.redacted()}>"


_active = Settings()
settings = _SettingsProxy()


def configure(**overrides: object) -> Settings:
    """
    Replace the active settings. Called by tests and by scripts that need to
    point the app somewhere other than the environment says.

    Anything not overridden is re-read from the environment, so this doubles as
    "reload after os.environ changed".
    """
    global _active
    _active = Settings(**overrides)  # type: ignore[arg-type]
    return _active


def active() -> Settings:
    """The real Settings object, for code that needs the concrete instance."""
    return _active


DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
