#!/usr/bin/env python3
"""
Probe whatever LLM endpoint is configured, and say plainly what it can do.

    python scripts/check_key.py

Written because "OpenAI-compatible" is a spectrum. A proxy may serve
/chat/completions perfectly and not serve /embeddings at all, or serve
embeddings at a different dimension than the schema expects — and you want to
find that out from a five-second script, not from a confusing failure halfway
through ingestion.

Never prints the key. Exits non-zero if the endpoint cannot do what the app
would ask of it.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.language import probe  # noqa: E402
from app.models import EMBEDDING_DIM  # noqa: E402

GREEN, RED, YELLOW, DIM, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[2m", "\033[0m"


def line(label: str, value: str, colour: str = "") -> None:
    print(f"  {label:<16}{colour}{value}{RESET}")


def main() -> int:
    print()
    print("  LLM endpoint check")
    print("  " + "─" * 62)

    if not settings.has_key:
        line("key", "not set", YELLOW)
        print()
        print(f"  {DIM}OPENAI_API_KEY is empty in .env, so the app runs keyless:")
        print(f"  stdlib TF-IDF retrieval and deterministic phrasing. That is a")
        print(f"  supported mode — every routing test passes in it.{RESET}")
        print()
        print("  To enable embeddings + LLM phrasing, put a key in .env. For GapGPT:")
        print(f"  {DIM}OPENAI_API_KEY=sk-...")
        print(f"  OPENAI_BASE_URL=https://api.gapgpt.app/v1{RESET}")
        print()
        return 0

    result = probe()
    line("base url", str(result["base_url"]))
    line("key", "present (not shown)", GREEN)
    line("chat model", str(result["chat_model"]))
    line("embed model", str(result["embedding_model"]))
    print("  " + "─" * 62)

    chat_ok = result["chat"] == "ok"
    embed_ok = result["embeddings"] == "ok"

    line("chat", str(result["chat"]), GREEN if chat_ok else RED)
    line("embeddings", str(result["embeddings"]), GREEN if embed_ok else RED)

    dim = result["embedding_dim"]
    if embed_ok and dim:
        matches = dim == EMBEDDING_DIM
        line(
            "dimension",
            f"{dim}" + ("" if matches else f"  ≠ schema's {EMBEDDING_DIM}"),
            GREEN if matches else RED,
        )
        if not matches:
            print()
            print(f"  {RED}The vector column is {EMBEDDING_DIM}-dimensional but this")
            print(f"  provider returns {dim}. Fix by setting EMBEDDING_DIM={dim}")
            print(f"  in .env, then recreating the table:{RESET}")
            print(f"  {DIM}docker compose down -v && docker compose up -d && python -m app.seed{RESET}")

    print()
    if chat_ok and embed_ok:
        print(f"  {GREEN}Both endpoints work.{RESET} Run `python -m app.ingest` to build vectors,")
        print("  then restart the app — it will switch to pgvector retrieval.")
        print()
        return 0

    if chat_ok and not embed_ok:
        print(f"  {YELLOW}Chat works, embeddings do not.{RESET} This is a common shape for")
        print("  proxy providers. The app handles it: the LLM will phrase answers and")
        print("  retrieval stays on stdlib TF-IDF. Nothing to fix unless you want")
        print("  pgvector, which needs an embeddings endpoint from some provider.")
        print()
        return 0

    print(f"  {RED}Chat is not working.{RESET} Check the key and the base URL above.")
    print(f"  {DIM}The app still runs — it falls back to deterministic phrasing.{RESET}")
    print()
    return 1


if __name__ == "__main__":
    sys.exit(main())
