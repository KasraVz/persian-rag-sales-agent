"""
The pgvector query path, verified without an API key.

Retrieval-over-Postgres is the configuration this project actually advocates,
so shipping its SQL untested would be indefensible — but exercising it normally
needs paid embeddings. The way out: substitute a deterministic hashing embedder
for the OpenAI call. The vectors are not semantically meaningful in the way real
embeddings are, but every part of the machinery under test is real — the
`vector(1536)` column, the `CAST(... AS vector)` bind, the `<=>` cosine
operator, the distance-to-similarity conversion, and the ordering.

Skipped automatically when no PostgreSQL is reachable, so `pytest` stays green
for someone who has not started Docker.
"""

from __future__ import annotations

import hashlib
import os

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

from app.models import EMBEDDING_DIM

# The server to reach, and a database of our own on it.
#
# These tests MUST NOT run against the database a developer is using, because
# they write synthetic vectors and clear the table afterwards. Pointing them at
# `ragagent` means `pytest` silently destroys the real embeddings someone just
# paid an API provider to generate — which is exactly what happened once.
ADMIN_URL = os.environ.get(
    "TEST_DATABASE_URL",
    "postgresql+psycopg://ragagent:ragagent@localhost:5433/ragagent",
)
TEST_DB = os.environ.get("TEST_DATABASE_NAME", "ragagent_test")
PG_URL = ADMIN_URL.rsplit("/", 1)[0] + "/" + TEST_DB


def _postgres_available() -> bool:
    """Reachable, pgvector present, and our throwaway database exists."""
    try:
        # CREATE DATABASE cannot run inside a transaction, hence AUTOCOMMIT.
        admin = create_engine(ADMIN_URL, pool_pre_ping=True, isolation_level="AUTOCOMMIT")
        with admin.connect() as conn:
            conn.execute(text("SELECT 1"))
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": TEST_DB}
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{TEST_DB}"'))
        admin.dispose()

        engine = create_engine(PG_URL, pool_pre_ping=True)
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        engine.dispose()
        return True
    except SQLAlchemyError:
        return False


pytestmark = pytest.mark.skipif(
    not _postgres_available(),
    reason="no PostgreSQL+pgvector at TEST_DATABASE_URL — run `docker compose up -d`",
)


def _fake_embed(texts: list[str]) -> list[list[float]]:
    """
    A hashing vectoriser: each token lands in a fixed bucket. Shared vocabulary
    between two texts produces a higher cosine, which is all these tests need.
    """
    vectors = []
    for item in texts:
        vector = [0.0] * EMBEDDING_DIM
        for token in item.split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % EMBEDDING_DIM
            vector[bucket] += 1.0
        norm = sum(v * v for v in vector) ** 0.5 or 1.0
        vectors.append([v / norm for v in vector])
    return vectors


@pytest.fixture(scope="module")
def pg_retriever(monkeypatch_module):
    """Point the app at PostgreSQL, ingest with the fake embedder, yield the retriever."""
    import app.config as config
    import app.db as db
    import app.ingest as ingest
    import app.language as language
    import app.retrieval as retrieval

    config.configure(database_url=PG_URL, openai_api_key="test-key-not-real")
    db.reset_state()

    monkeypatch_module.setattr(language, "available", lambda: True)
    monkeypatch_module.setattr(language, "embed", _fake_embed)
    monkeypatch_module.setattr(ingest, "embed", _fake_embed)
    monkeypatch_module.setattr(ingest, "llm_available", lambda: True)
    monkeypatch_module.setattr(retrieval, "embed", _fake_embed)
    monkeypatch_module.setattr(retrieval, "llm_available", lambda: True)

    backend = db.init_db()
    assert backend.pgvector, "pgvector extension was not enabled"

    # Own our state completely. This database is ours, but it persists between
    # runs, so seed what we need and clear what a previous run left.
    _clear_embeddings()

    from app.seed import seed_plants

    seed_plants(reset=True)
    ingest.sync_chunks()
    result = ingest.embed_chunks()
    assert not result["skipped"], result["skipped"]
    assert result["embedded"] > 0

    yield retrieval.PgVectorRetriever()

    # Do not leave synthetic vectors behind: with a real key the app would
    # happily retrieve against them and quietly return nonsense.
    _clear_embeddings()
    config.configure()
    db.reset_state()


def _clear_embeddings() -> None:
    from sqlalchemy import text as sql_text

    from app.db import get_engine

    with get_engine().begin() as conn:
        conn.execute(sql_text("DELETE FROM kb_embeddings"))


def test_embeddings_land_in_postgres(pg_retriever) -> None:
    from sqlalchemy import text as sql_text

    from app.db import get_engine

    with get_engine().connect() as conn:
        count = conn.execute(sql_text("SELECT count(*) FROM kb_embeddings")).scalar_one()
        dim = conn.execute(
            sql_text("SELECT vector_dims(embedding) FROM kb_embeddings LIMIT 1")
        ).scalar_one()
    assert count == 23
    assert dim == EMBEDDING_DIM


def test_retriever_is_the_pgvector_one(pg_retriever) -> None:
    assert pg_retriever.name == "pgvector"


def test_exact_chunk_text_retrieves_itself_at_near_perfect_similarity(pg_retriever) -> None:
    """
    The distance-to-similarity conversion, pinned.

    Querying with a chunk's own text must come back as that chunk at a
    similarity near 1.0. If `1 - (embedding <=> q)` were ever flipped or dropped,
    this is the test that catches it.
    """
    from sqlalchemy import text as sql_text

    from app.db import get_engine

    with get_engine().connect() as conn:
        topic, body = conn.execute(
            sql_text("SELECT topic, body FROM kb_chunks ORDER BY id LIMIT 1")
        ).one()

    hits = pg_retriever.search(f"{topic}\n{body}", 3)
    assert hits, "no hits for a chunk's own text"
    assert hits[0].topic == topic
    assert hits[0].score > 0.99, f"similarity was {hits[0].score:.4f}, expected ~1.0"


def test_similarities_are_ordered_and_in_range(pg_retriever) -> None:
    hits = pg_retriever.search("آبیاری و نور و خاک گیاه", 5)
    assert hits
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True), f"not descending: {scores}"
    assert all(-1.0001 <= s <= 1.0001 for s in scores), scores


def test_every_hit_carries_its_provenance(pg_retriever) -> None:
    """A chunk with no source is a chunk nobody can audit."""
    for hit in pg_retriever.search("گربه و سمی", 3):
        assert hit.source and hit.chunk_id and hit.citation


def test_agent_routes_correctly_on_the_pgvector_backend(pg_retriever) -> None:
    """
    The routing table must not depend on which retriever is live.

    Only the cases that do not lean on a similarity threshold are asserted here:
    the fake embedder's scores are not calibrated to the real thresholds, and
    pretending otherwise would make this test a liar.
    """
    from app.agent import Agent

    agent = Agent(retriever=pg_retriever, use_llm=False)
    assert agent.answer("سانسوریا موجود دارید؟").route == "db"
    assert agent.answer("مونسترا موجود دارید؟").route == "db-empty"
    assert agent.answer("قیمت سانسوریا چند است؟").route == "db"
    assert (
        agent.answer("اتاقم نور کم دارد و گربه هم دارم، چه گیاهی پیشنهاد می‌کنید؟").route
        == "recommend"
    )
    assert agent.answer("چه گیاهی پیشنهاد می‌کنید؟").route == "ask"


def test_ingest_is_idempotent(pg_retriever) -> None:
    """Re-running ingestion must not re-embed unchanged chunks."""
    import app.ingest as ingest

    again = ingest.embed_chunks()
    assert again["embedded"] == 0
    assert "already embedded" in str(again["skipped"])
