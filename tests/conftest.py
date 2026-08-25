"""
Test fixtures. Every test runs against a throwaway SQLite database seeded from
the same files the demo uses, with no key and no network.

That is not a compromise for CI's benefit — it is the brief. The routing
behaviour this project claims is produced by the deterministic layers, so it
must be provable without an API key. If a test needed a key to pass, the claim
would be about OpenAI, not about this architecture.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session", autouse=True)
def _isolated_env(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Point the app at a temp SQLite file and guarantee no key is visible."""
    db_path = tmp_path_factory.mktemp("db") / "test.db"
    os.environ["DATABASE_URL"] = ""
    os.environ["OPENAI_API_KEY"] = ""
    os.environ["TEST_SQLITE_PATH"] = str(db_path)

    import app.config as config

    # Repoint the SQLite location so a test run never touches the developer's
    # demo database, then rebuild settings from the environment set above.
    config.Settings.sqlite_url = property(  # type: ignore[assignment]
        lambda self: f"sqlite+pysqlite:///{db_path}"
    )
    config.configure()

    import app.db as db

    db.reset_state()


@pytest.fixture(scope="session")
def seeded(_isolated_env: None) -> None:
    from app.seed import run

    run(reset=True, quiet=True)


@pytest.fixture(scope="session")
def agent(seeded: None):
    from app.agent import Agent
    from app.retrieval import TfidfRetriever

    return Agent(retriever=TfidfRetriever(), use_llm=False)


@pytest.fixture(scope="module")
def monkeypatch_module():
    """pytest's monkeypatch is function-scoped; module-scoped fixtures need this."""
    from _pytest.monkeypatch import MonkeyPatch

    patcher = MonkeyPatch()
    yield patcher
    patcher.undo()
