"""
Engine and session management, plus the PostgreSQL/SQLite decision.

The brief says a stranger must clone this and have it running in under five
minutes, and also that PostgreSQL + pgvector is the real target. Those pull in
opposite directions, so the resolution is explicit rather than clever:

  * DATABASE_URL set and reachable  → PostgreSQL. pgvector enabled if available.
  * DATABASE_URL set, NOT reachable → warn loudly, fall back to SQLite.
  * DATABASE_URL blank              → SQLite, no warning. This is a supported mode.

The fallback is announced on startup and shown in the panel header, because a
downgrade you cannot see is a downgrade that lies to you in a demo. Set
DB_FALLBACK=0 to turn the fallback into a hard failure instead.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.config import _safe_url, settings
from app.models import EMBEDDING_DIM, Base

log = logging.getLogger("app.db")


@dataclass(frozen=True)
class Backend:
    """What we actually ended up connected to, as opposed to what was asked for."""

    dialect: str  # "postgresql" | "sqlite"
    url: str
    pgvector: bool
    fell_back: bool
    reason: str = ""

    @property
    def label(self) -> str:
        if self.dialect == "postgresql":
            return "PostgreSQL + pgvector" if self.pgvector else "PostgreSQL (no pgvector)"
        return "SQLite"


_engine: Engine | None = None
_backend: Backend | None = None
_SessionFactory: sessionmaker[Session] | None = None


def _try_postgres(url: str) -> tuple[Engine, bool] | None:
    """Connect and probe for pgvector. Returns None if the server is unreachable."""
    engine = create_engine(url, pool_pre_ping=True, future=True)
    try:
        with engine.begin() as conn:
            conn.execute(text("SELECT 1"))
            has_vector = False
            try:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                has_vector = True
            except SQLAlchemyError:
                # Plain Postgres without the extension available. Usable for the
                # relational half; retrieval will use the TF-IDF fallback.
                log.warning("pgvector extension unavailable — retrieval falls back to TF-IDF")
        return engine, has_vector
    except SQLAlchemyError as exc:
        engine.dispose()
        log.warning("PostgreSQL unreachable at %s: %s", _safe_url(url), exc.__class__.__name__)
        return None


def _build() -> tuple[Engine, Backend]:
    requested = settings.database_url

    if requested and requested.startswith("postgresql"):
        result = _try_postgres(requested)
        if result is not None:
            engine, has_vector = result
            return engine, Backend("postgresql", requested, has_vector, fell_back=False)
        if not settings.db_fallback:
            raise RuntimeError(
                f"Cannot reach PostgreSQL at {_safe_url(requested)} and DB_FALLBACK=0. "
                "Start it with `docker compose up -d`, or blank DATABASE_URL to use SQLite."
            )
        reason = (
            f"PostgreSQL at {_safe_url(requested)} is not reachable — "
            "using SQLite instead. Run `docker compose up -d` for the real thing."
        )
        log.warning(reason)
        engine = create_engine(settings.sqlite_url, future=True)
        return engine, Backend("sqlite", settings.sqlite_url, False, fell_back=True, reason=reason)

    url = settings.effective_database_url
    engine = create_engine(url, future=True)
    return engine, Backend("sqlite", url, False, fell_back=False)


def get_engine() -> Engine:
    global _engine, _backend, _SessionFactory
    if _engine is None:
        _engine, _backend = _build()
        _SessionFactory = sessionmaker(bind=_engine, expire_on_commit=False, future=True)
    return _engine


def backend() -> Backend:
    get_engine()
    assert _backend is not None
    return _backend


def get_session() -> Session:
    get_engine()
    assert _SessionFactory is not None
    return _SessionFactory()


def session_scope() -> Session:
    """Alias kept for readability at call sites that use `with session_scope() as s`."""
    return get_session()


def init_db() -> Backend:
    """Create every table, and the vector table when pgvector is available."""
    engine = get_engine()
    Base.metadata.create_all(engine)
    bk = backend()
    if bk.pgvector:
        with engine.begin() as conn:
            conn.execute(
                text(
                    f"""
                    CREATE TABLE IF NOT EXISTS kb_embeddings (
                        chunk_id  INTEGER PRIMARY KEY
                                  REFERENCES kb_chunks(id) ON DELETE CASCADE,
                        model     TEXT NOT NULL,
                        embedding vector({EMBEDDING_DIM}) NOT NULL
                    )
                    """
                )
            )
            # Cosine-distance index. Cheap here (tens of chunks); the point is
            # that the query plan is the same one a real corpus would use.
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS kb_embeddings_cos "
                    "ON kb_embeddings USING hnsw (embedding vector_cosine_ops)"
                )
            )
    return bk


def reset_state() -> None:
    """Drop cached engine/session. Used by tests that switch databases."""
    global _engine, _backend, _SessionFactory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _backend = None
    _SessionFactory = None
