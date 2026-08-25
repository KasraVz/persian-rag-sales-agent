"""
Ingestion: knowledge/*.md → kb_chunks (+ kb_embeddings when a key is present).

Run it:  python -m app.ingest

Chunking is by Markdown `##` heading, not by character count. That is a
deliberate choice: a fixed-size window splits «هر سه تا چهار هفته یک بار
آبیاری» away from the species it belongs to, and then the retriever returns a
watering interval with no plant attached. Headings are where the author already
decided one idea ends, so they are the best chunk boundary available for free.

Every chunk keeps `source` (the document, from front-matter) and `topic` (the
heading). Those two strings are what gets printed under a RAG answer. A chunk
with no provenance is a chunk nobody can audit.

Re-running is safe: chunks are matched on a content hash, so unchanged text is
left alone and only new or edited chunks are re-embedded.
"""

from __future__ import annotations

import hashlib
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select, text as sql_text

from app.config import KNOWLEDGE_DIR, settings
from app.db import backend, get_engine, get_session, init_db
from app.language import available as llm_available, embed
from app.models import KbChunk

log = logging.getLogger("app.ingest")

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_HEADING = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)

# Chunks shorter than this are headings with no real content behind them.
MIN_CHUNK_CHARS = 40
BATCH = 64


@dataclass(frozen=True)
class Chunk:
    source: str
    topic: str
    body: str

    @property
    def content_hash(self) -> str:
        digest = hashlib.sha256()
        digest.update(f"{self.source}\x00{self.topic}\x00{self.body}".encode("utf-8"))
        return digest.hexdigest()


def _parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    match = _FRONT_MATTER.match(raw)
    if not match:
        return {}, raw
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip()
    return meta, raw[match.end() :]


def chunk_file(path: Path) -> list[Chunk]:
    """Split one Markdown document into heading-delimited chunks."""
    meta, body = _parse_front_matter(path.read_text(encoding="utf-8"))
    source = meta.get("source") or path.stem

    headings = list(_HEADING.finditer(body))
    if not headings:
        return []

    chunks: list[Chunk] = []
    for index, match in enumerate(headings):
        start = match.end()
        end = headings[index + 1].start() if index + 1 < len(headings) else len(body)
        section = re.sub(r"\s+", " ", body[start:end]).strip()
        if len(section) >= MIN_CHUNK_CHARS:
            chunks.append(Chunk(source=source, topic=match.group(1).strip(), body=section))
    return chunks


def collect_chunks(directory: Path = KNOWLEDGE_DIR) -> list[Chunk]:
    """Every chunk in the corpus. README.md is documentation, not knowledge."""
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        found = chunk_file(path)
        log.info("%s → %d chunks", path.name, len(found))
        chunks.extend(found)
    return chunks


def sync_chunks(chunks: list[Chunk] | None = None) -> dict[str, int]:
    """
    Make kb_chunks match the corpus on disk. Returns a summary of what changed.
    Chunks whose text is unchanged keep their id, so their embedding survives.
    """
    chunks = collect_chunks() if chunks is None else chunks
    wanted = {c.content_hash: c for c in chunks}

    with get_session() as session:
        existing = {
            row.content_hash: row
            for row in session.scalars(select(KbChunk))
            if row.content_hash
        }

        stale = [row for h, row in existing.items() if h not in wanted]
        for row in stale:
            session.delete(row)

        added = 0
        for content_hash, chunk in wanted.items():
            if content_hash in existing:
                continue
            session.add(
                KbChunk(
                    source=chunk.source,
                    topic=chunk.topic,
                    body=chunk.body,
                    content_hash=content_hash,
                )
            )
            added += 1

        session.commit()
        count = len(session.scalars(select(KbChunk.id)).all())

    return {"added": added, "removed": len(stale), "total": count}


def embed_chunks() -> dict[str, object]:
    """
    Fill kb_embeddings. No-ops with a clear reason when it cannot run, because
    'ingestion silently did nothing' is a bad way to spend an afternoon.
    """
    if not llm_available():
        return {"embedded": 0, "skipped": "no OPENAI_API_KEY — TF-IDF retriever will be used"}

    bk = backend()
    if not bk.pgvector:
        return {
            "embedded": 0,
            "skipped": f"vector store unavailable on {bk.label} — start Postgres with `docker compose up -d`",
        }

    with get_session() as session:
        rows = list(session.scalars(select(KbChunk).order_by(KbChunk.id)))

    engine = get_engine()
    with engine.connect() as conn:
        already = {
            r[0]
            for r in conn.execute(
                sql_text("SELECT chunk_id FROM kb_embeddings WHERE model = :m"),
                {"m": settings.embedding_model},
            )
        }

    pending = [r for r in rows if r.id not in already]
    if not pending:
        return {"embedded": 0, "skipped": f"all {len(rows)} chunks already embedded"}

    embedded = 0
    for start in range(0, len(pending), BATCH):
        batch = pending[start : start + BATCH]
        # Embed heading + body, matching what TfidfRetriever indexes, so the two
        # retrievers are answering from the same view of each chunk.
        vectors = embed([f"{c.topic or ''}\n{c.body}" for c in batch])
        if vectors is None:
            return {
                "embedded": embedded,
                "skipped": "embedding endpoint failed — see log; TF-IDF still works",
            }
        with engine.begin() as conn:
            for chunk, vector in zip(batch, vectors):
                literal = "[" + ",".join(f"{v:.7f}" for v in vector) + "]"
                conn.execute(
                    sql_text(
                        """
                        INSERT INTO kb_embeddings (chunk_id, model, embedding)
                        VALUES (:cid, :m, CAST(:v AS vector))
                        ON CONFLICT (chunk_id) DO UPDATE
                          SET model = EXCLUDED.model, embedding = EXCLUDED.embedding
                        """
                    ),
                    {"cid": chunk.id, "m": settings.embedding_model, "v": literal},
                )
        embedded += len(batch)
        log.info("embedded %d/%d", embedded, len(pending))

    # Drop vectors whose chunk is gone or was produced by a different model.
    with engine.begin() as conn:
        conn.execute(
            sql_text("DELETE FROM kb_embeddings WHERE model <> :m"),
            {"m": settings.embedding_model},
        )
    return {"embedded": embedded, "skipped": ""}


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    bk = init_db()
    print(f"database   : {bk.label}")
    if bk.fell_back:
        print(f"             ⚠ {bk.reason}")

    summary = sync_chunks()
    print(f"chunks     : {summary['total']} total (+{summary['added']} new, -{summary['removed']} stale)")

    vectors = embed_chunks()
    if vectors["skipped"]:
        print(f"embeddings : skipped — {vectors['skipped']}")
    else:
        print(f"embeddings : {vectors['embedded']} written with {settings.embedding_model}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
