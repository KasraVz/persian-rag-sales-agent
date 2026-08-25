"""
Retrieval over the static knowledge base — the RAG half.

Two implementations behind one interface:

  PgVectorRetriever  OpenAI-compatible embeddings + pgvector cosine search.
                     The real thing. Needs a key and a Postgres with pgvector.

  TfidfRetriever     Pure-stdlib TF-IDF, computed in process. No key, no
                     service, no dependency — not even scikit-learn. This is
                     what makes `git clone && python -m app.seed && uvicorn`
                     work for someone who has no API key, which the brief
                     requires. It is a real retriever, just a lexical one.

Both return the same `Hit` shape, and both return the score. The score is not a
debug detail: it is the number the domain gate makes its decision on, and it is
printed under every answer in the UI.

The formula in TfidfRetriever deliberately reproduces scikit-learn's
TfidfVectorizer defaults (smoothed idf, raw tf, L2 norm, word 1-2 grams,
`\\b\\w\\w+\\b` tokens) so the similarity thresholds tuned against the prototype
carry over unchanged.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol, Sequence

from sqlalchemy import select, text as sql_text

from app.config import settings
from app.db import backend, get_engine, get_session
from app.language import available as llm_available, embed
from app.models import KbChunk
from app.text import fa_norm

log = logging.getLogger("app.retrieval")

_TOKEN = re.compile(r"\b\w\w+\b", re.UNICODE)


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    source: str
    topic: str | None
    body: str
    score: float

    @property
    def citation(self) -> str:
        return f"{self.source} › {self.topic}" if self.topic else self.source


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 3) -> list[Hit]: ...


# ────────────────────────────────────────────────────────────────── TF-IDF ─────
def _analyze(document: str) -> list[str]:
    """Word 1-grams and 2-grams, matching scikit-learn's default analyzer."""
    tokens = _TOKEN.findall(fa_norm(document).lower())
    return tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]


class TfidfRetriever:
    """Lexical retrieval, built in memory from `kb_chunks`. ~40 lines, no deps."""

    name = "tfidf"

    def __init__(self, chunks: Sequence[KbChunk] | None = None) -> None:
        self.reload(chunks)

    def reload(self, chunks: Sequence[KbChunk] | None = None) -> None:
        if chunks is None:
            with get_session() as session:
                chunks = list(session.scalars(select(KbChunk).order_by(KbChunk.id)))

        self.rows = [
            Hit(c.id, c.source, c.topic, c.body, 0.0) for c in chunks
        ]
        # Topic is folded into the indexed text: «سانسوریا» as a heading is a
        # strong signal that the paragraph under it is about سانسوریا.
        documents = [_analyze(f"{c.topic or ''} {c.body}") for c in chunks]

        n = len(documents)
        document_frequency = Counter(term for doc in documents for term in set(doc))
        # Smoothed idf, exactly scikit-learn's: ln((1+n)/(1+df)) + 1
        self.idf = {
            term: math.log((1 + n) / (1 + df)) + 1.0
            for term, df in document_frequency.items()
        }
        self.vectors = [self._vectorise(doc) for doc in documents]

    def _vectorise(self, terms: Sequence[str]) -> dict[str, float]:
        """Raw tf * idf, L2-normalised. Unknown terms are dropped, as in transform()."""
        vector = {
            term: count * self.idf[term]
            for term, count in Counter(terms).items()
            if term in self.idf
        }
        norm = math.sqrt(sum(v * v for v in vector.values()))
        if norm == 0:
            return {}
        return {term: value / norm for term, value in vector.items()}

    def search(self, query: str, k: int = 3) -> list[Hit]:
        if not self.vectors:
            return []
        q = self._vectorise(_analyze(query))
        if not q:
            return []
        scored: list[Hit] = []
        for row, vector in zip(self.rows, self.vectors):
            # Cosine similarity: both sides are already L2-normalised, so the
            # dot product over the shared terms is the whole computation.
            smaller, larger = (q, vector) if len(q) < len(vector) else (vector, q)
            score = sum(weight * larger.get(term, 0.0) for term, weight in smaller.items())
            if score > 0:
                scored.append(
                    Hit(row.chunk_id, row.source, row.topic, row.body, float(score))
                )
        scored.sort(key=lambda h: -h.score)
        return scored[:k]


# ───────────────────────────────────────────────────────────────── pgvector ────
class PgVectorRetriever:
    """
    Semantic retrieval. Embeds the question, then lets Postgres do the search.

    `1 - (embedding <=> :q)` converts pgvector's cosine *distance* into the
    cosine *similarity* the rest of the system reasons about, so the same two
    thresholds mean the same thing whichever retriever is live.
    """

    name = "pgvector"

    def __init__(self) -> None:
        self.fallback = TfidfRetriever()

    def search(self, query: str, k: int = 3) -> list[Hit]:
        vectors = embed([query])
        if not vectors:
            log.warning("embedding unavailable at query time — using TF-IDF for this query")
            return self.fallback.search(query, k)

        literal = "[" + ",".join(f"{v:.7f}" for v in vectors[0]) + "]"
        with get_engine().connect() as conn:
            rows = conn.execute(
                sql_text(
                    """
                    SELECT c.id, c.source, c.topic, c.body,
                           1 - (e.embedding <=> CAST(:q AS vector)) AS similarity
                    FROM kb_embeddings e
                    JOIN kb_chunks c ON c.id = e.chunk_id
                    ORDER BY e.embedding <=> CAST(:q AS vector)
                    LIMIT :k
                    """
                ),
                {"q": literal, "k": k},
            ).all()

        if not rows:
            # Embeddings table empty: nobody has run the ingest yet.
            log.warning("kb_embeddings is empty — run `python -m app.ingest`")
            return self.fallback.search(query, k)

        return [Hit(r.id, r.source, r.topic, r.body, float(r.similarity)) for r in rows]


# ───────────────────────────────────────────────────────────────── selection ───
def embeddings_ready() -> bool:
    """True when there is a populated pgvector table to search."""
    bk = backend()
    if not bk.pgvector:
        return False
    try:
        with get_engine().connect() as conn:
            count = conn.execute(sql_text("SELECT count(*) FROM kb_embeddings")).scalar_one()
        return bool(count)
    except Exception:  # table not created yet
        return False


def build_retriever() -> Retriever:
    """
    Pick the best retriever the current configuration can actually support, and
    never raise. Downgrading loudly beats failing to start.
    """
    if llm_available() and embeddings_ready():
        log.info("retrieval: pgvector (%s)", settings.embedding_model)
        return PgVectorRetriever()

    reason = (
        "no API key" if not llm_available()
        else "no pgvector table — run `python -m app.ingest`"
    )
    log.info("retrieval: stdlib TF-IDF (%s)", reason)
    return TfidfRetriever()
