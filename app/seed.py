"""
One command to a working demo:  python -m app.seed

Creates the schema, loads demo stock into `plants`, and ingests knowledge/*.md
into `kb_chunks`. Embeddings are attempted only if a key is configured — with no
key this still finishes successfully and the app runs on the TF-IDF retriever,
which is the behaviour the brief requires.

Idempotent: run it as often as you like. `--reset` wipes the demo rows first.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from sqlalchemy import delete, func, select

from app.config import ROOT, settings
from app.db import backend, get_session, init_db
from app.ingest import embed_chunks, sync_chunks
from app.models import AnswerLog, KbChunk, Lead, Plant

SEED_FILE = ROOT / "app" / "data" / "inventory_seed.json"


def seed_plants(reset: bool = False) -> dict[str, int]:
    payload = json.loads(SEED_FILE.read_text(encoding="utf-8"))["plants"]
    with get_session() as session:
        if reset:
            session.execute(delete(Plant))
            session.commit()

        existing = session.scalar(select(func.count()).select_from(Plant)) or 0
        if existing:
            return {"added": 0, "total": existing}

        session.add_all([Plant(**row) for row in payload])
        session.commit()
        total = session.scalar(select(func.count()).select_from(Plant)) or 0
    return {"added": len(payload), "total": total}


def wipe_logs() -> None:
    with get_session() as session:
        session.execute(delete(AnswerLog))
        session.execute(delete(Lead))
        session.commit()


def run(reset: bool = False, quiet: bool = False) -> int:
    logging.basicConfig(level=logging.WARNING if quiet else logging.INFO, format="%(message)s")

    bk = init_db()
    plants = seed_plants(reset=reset)
    if reset:
        wipe_logs()
    chunks = sync_chunks()
    vectors = embed_chunks()

    if quiet:
        return 0

    print()
    print("  گلخانه‌ی نمونه — seeded")
    print("  " + "─" * 58)
    print(f"  database    {bk.label}")
    if bk.fell_back:
        print(f"              ⚠ {bk.reason}")
    print(f"  plants      {plants['total']} rows (+{plants['added']} new)   ← live data, never embedded")
    print(f"  kb chunks   {chunks['total']} rows (+{chunks['added']} new)   ← static knowledge, embedded")
    if vectors["skipped"]:
        print(f"  embeddings  skipped — {vectors['skipped']}")
        print(f"  retrieval   stdlib TF-IDF")
    else:
        print(f"  embeddings  {vectors['embedded']} vectors ({settings.embedding_model})")
        print(f"  retrieval   pgvector")
    print("  " + "─" * 58)
    print(f"  next        uvicorn app.main:app --reload --port {settings.port}")
    print()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed the demo database.")
    parser.add_argument("--reset", action="store_true", help="delete existing demo rows first")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    return run(reset=args.reset, quiet=args.quiet)


if __name__ == "__main__":
    sys.exit(main())
