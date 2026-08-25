"""
The HTTP surface, through FastAPI's TestClient. No live server, no network.

These tests cover the contract n8n depends on: /api/chat returns the answer AND
its trace, and the panel's write actions actually change what the agent reads.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(seeded):
    from app.main import app

    with TestClient(app) as c:
        yield c


def test_health_reports_the_live_configuration(client) -> None:
    body = client.get("/api/health").json()
    assert body["ok"] is True
    assert body["retrieval"]["active"] in {"tfidf", "pgvector"}
    assert body["thresholds"]["gate"] > body["thresholds"]["answer"]


def test_chat_returns_answer_and_full_trace(client) -> None:
    body = client.post("/api/chat", json={"q": "سانسوریا موجود دارید؟"}).json()
    assert body["route"] == "db"
    assert "۴۸۰" in body["text"], "the price must come from the row"
    for field in ("route", "route_label", "grounding", "retriever", "phrased_by", "latency_ms"):
        assert field in body, f"n8n consumers rely on {field}"


def test_chat_refuses_out_of_scope_over_http(client) -> None:
    body = client.post("/api/chat", json={"q": "قیمت دلار فردا چقدر می‌شود؟"}).json()
    assert body["route"] == "out-of-scope"


def test_kb_answer_carries_a_citation(client) -> None:
    body = client.post("/api/chat", json={"q": "کدام گیاه برای گربه سمی است؟"}).json()
    assert body["route"] == "kb"
    assert "منبع" in body["text"]
    assert body["citation"]


def test_empty_question_is_rejected_by_validation(client) -> None:
    assert client.post("/api/chat", json={"q": ""}).status_code == 422


def test_every_answer_is_logged(client) -> None:
    before = len(client.get("/log").text)
    client.post("/api/chat", json={"q": "خاک مناسب کاکتوس چیست؟"})
    assert len(client.get("/log").text) > before


def test_lead_capture_endpoint(client) -> None:
    body = client.post("/api/lead", json={"interest": "مونسترا", "contact": "09120000000"}).json()
    assert body["ok"] and body["lead_id"] > 0
    assert "مونسترا" in client.get("/leads").text


@pytest.mark.parametrize("path", ["/", "/panel", "/kb", "/log", "/leads", "/why"])
def test_pages_render(client, path: str) -> None:
    response = client.get(path)
    assert response.status_code == 200
    assert 'dir="rtl"' in response.text, "Persian pages must be RTL"


def test_panel_status_change_is_visible_to_the_agent_immediately(client) -> None:
    """
    The payoff of keeping live data out of RAG: no re-index step exists.

    Mark the only سانسوریا row sold out, and the very next question must say so
    — with no ingestion, no embedding, and no cache to invalidate.
    """
    from sqlalchemy import select

    from app.db import get_session
    from app.models import Plant

    with get_session() as session:
        plant = session.scalars(select(Plant).where(Plant.species == "سانسوریا")).first()
        plant_id, original = plant.id, plant.status

    assert client.post("/api/chat", json={"q": "سانسوریا موجود دارید؟"}).json()["route"] == "db"

    client.post(f"/panel/{plant_id}/status", data={"status": "تمام شده"}, follow_redirects=False)
    after = client.post("/api/chat", json={"q": "سانسوریا موجود دارید؟"}).json()
    assert after["route"] == "db-empty", "status change did not reach the agent"

    client.post(f"/panel/{plant_id}/status", data={"status": original}, follow_redirects=False)
    assert client.post("/api/chat", json={"q": "سانسوریا موجود دارید؟"}).json()["route"] == "db"


def test_panel_rejects_a_non_image_upload(client) -> None:
    response = client.post(
        "/panel/add",
        data={"species": "سانسوریا", "status": "موجود"},
        files={"photo": ("evil.sh", b"#!/bin/sh\nrm -rf /", "application/x-sh")},
        follow_redirects=False,
    )
    assert response.status_code == 400


# ── panel auth ────────────────────────────────────────────────────────────────
@pytest.fixture
def locked_client(seeded, monkeypatch: pytest.MonkeyPatch):
    """A client for an app configured with PANEL_PASSWORD set."""
    import app.config as config

    config.configure(panel_password="s3cret")
    from app.main import app

    with TestClient(app) as c:
        yield c
    config.configure()


def test_panel_is_open_when_no_password_is_set(client) -> None:
    assert client.get("/panel").status_code == 200


def test_panel_requires_the_password_when_set(locked_client) -> None:
    assert locked_client.get("/panel").status_code == 401
    assert locked_client.get("/log").status_code == 401
    assert locked_client.get("/leads").status_code == 401


def test_correct_password_opens_the_panel(locked_client) -> None:
    response = locked_client.get("/panel", auth=("admin", "s3cret"))
    assert response.status_code == 200


def test_wrong_password_is_rejected(locked_client) -> None:
    assert locked_client.get("/panel", auth=("admin", "wrong")).status_code == 401


def test_writes_are_guarded_not_just_pages(locked_client) -> None:
    """
    The pages being behind auth is cosmetic if the POST routes are not.
    """
    unauthorised = locked_client.post(
        "/panel/1/status", data={"status": "تمام شده"}, follow_redirects=False
    )
    assert unauthorised.status_code == 401


def test_chat_stays_public_when_the_panel_is_locked(locked_client) -> None:
    """The customer-facing half must not need credentials."""
    assert locked_client.get("/").status_code == 200
    assert locked_client.post("/api/chat", json={"q": "سانسوریا موجود دارید؟"}).status_code == 200
