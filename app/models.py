"""
SQLAlchemy models — the relational half of the argument.

`plants` is live business data: it changes hourly, and an answer about it must
be exact. It is queried, never embedded. `kb_chunks` is stable prose: it changes
monthly, and an answer about it must be *relevant*. It is embedded.

Both live in the same database on purpose. One connection string, one backup,
one transaction boundary — that is the payoff for using pgvector rather than a
separate vector service.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.config import _env_int

# Dimension of the embedding vector. text-embedding-3-small is 1536; override
# EMBEDDING_DIM if you point OPENAI_BASE_URL at a provider that differs.
EMBEDDING_DIM = _env_int("EMBEDDING_DIM", 1536)

STATUS_VALUES = ("موجود", "رزرو", "تمام شده")


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Plant(Base):
    """
    Live inventory. Deliberately NOT in the vector store.

    Every column here can change between two questions from the same customer.
    Embedding it would mean re-indexing on every price edit, and — worse —
    nearest-neighbour search would happily return a row whose status is
    'تمام شده' because its description is semantically close.
    """

    __tablename__ = "plants"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    species: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    pot_size: Mapped[str | None] = mapped_column(String(60))
    height_cm: Mapped[int | None] = mapped_column(Integer)
    count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    price: Mapped[int | None] = mapped_column(Integer)
    photo: Mapped[str | None] = mapped_column(String(255))
    status: Mapped[str] = mapped_column(String(20), default="موجود", nullable=False, index=True)
    notes: Mapped[str | None] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now, server_default=func.now()
    )

    __table_args__ = (
        CheckConstraint(
            "status IN ('موجود', 'رزرو', 'تمام شده')", name="ck_plants_status"
        ),
    )

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Plant {self.id} {self.species} {self.status}>"


class KbChunk(Base):
    """
    Static knowledge, chunked. This is the half that IS embedded.

    `source` and `topic` are not decoration — they are what gets printed under
    every RAG answer. An answer a user cannot trace is an answer nobody can
    debug when it turns out to be wrong.
    """

    __tablename__ = "kb_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source: Mapped[str] = mapped_column(String(160), nullable=False, index=True)
    topic: Mapped[str | None] = mapped_column(String(160))
    body: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str | None] = mapped_column(String(64), index=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, onupdate=_now, server_default=func.now()
    )

    def citation(self) -> str:
        return f"{self.source} › {self.topic}" if self.topic else self.source


class Lead(Base):
    """
    Captured when the honest answer is "we don't have that".

    A bot that says 'تمام شده' and stops is worse for the business than one that
    hallucinates, which is exactly why route `db-empty` offers to take a note.
    """

    __tablename__ = "leads"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str | None] = mapped_column(String(120))
    contact: Mapped[str | None] = mapped_column(String(120))
    interest: Mapped[str | None] = mapped_column(String(160))
    budget: Mapped[int | None] = mapped_column(Integer)
    transcript: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(30), default="جدید", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, server_default=func.now()
    )


class AnswerLog(Base):
    """
    Every answer, with the route that produced it and what it stood on.

    This table is the difference between "the bot said something wrong" and
    "the bot took route `kb`, matched chunk 7 at 0.31, and chunk 7 is out of
    date". One of those is a bug report you can act on.
    """

    __tablename__ = "answer_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    route: Mapped[str] = mapped_column(String(30), nullable=False, index=True)
    grounding: Mapped[str | None] = mapped_column(Text)
    retriever: Mapped[str | None] = mapped_column(String(30))
    top_score: Mapped[str | None] = mapped_column(String(12))
    phrased_by: Mapped[str | None] = mapped_column(String(30))
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_now, server_default=func.now(), index=True
    )
