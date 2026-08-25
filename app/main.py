"""
HTTP layer: the chat API, the admin panel, and the health endpoint.

Thin by design. Every decision of substance lives in agent.py, tools.py,
retrieval.py and scoring.py; this file moves data between them and Jinja. The
panel is server-rendered on purpose — a shop owner should be able to change a
price from their phone with no build step involved.
"""

from __future__ import annotations

import logging
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, AsyncIterator

import secrets

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from sqlalchemy import select

from app import __version__
from app.agent import Agent, ROUTE_LABELS, ask
from app.config import ROOT, UPLOAD_DIR, settings
from app.db import backend, get_session, init_db
from app.language import available as llm_available, probe
from app.models import KbChunk, Plant
from app.retrieval import build_retriever, embeddings_ready
from app.scoring import explain_weights, species_names
from app.text import fa_norm, to_fa_digits, toman
from app.tools import (
    RegisterLeadParams,
    recent_answers,
    recent_leads,
    register_lead,
    stock_summary,
)

log = logging.getLogger("app.main")

TEMPLATES = ROOT / "panel" / "templates"
STATIC = ROOT / "panel" / "static"
ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
MAX_UPLOAD_BYTES = 4 * 1024 * 1024

state: dict[str, object] = {}

# ─────────────────────────────────────────────────────────── panel auth ────────
# Off by default so the demo needs no credentials. Set PANEL_PASSWORD in .env and
# every write route plus the admin pages require it. The chat itself stays open —
# it is the public-facing half.
_basic = HTTPBasic(auto_error=False)


def require_panel(credentials: HTTPBasicCredentials | None = Depends(_basic)) -> None:
    expected = settings.panel_password
    if not expected:
        return

    supplied = credentials.password if credentials else ""
    # Constant-time compare: a timing-distinguishable check on a shared password
    # is a small thing to get right and an embarrassing thing to get wrong.
    if not secrets.compare_digest(supplied, expected):
        raise HTTPException(
            status_code=401,
            detail="ورود لازم است",
            headers={"WWW-Authenticate": 'Basic realm="panel"'},
        )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    bk = init_db()
    retriever = build_retriever()
    state["agent"] = Agent(retriever=retriever)

    print()
    print(f"  گلخانه‌ی نمونه — Persian RAG sales agent v{__version__}")
    print("  " + "─" * 58)
    print(f"  database   {bk.label}")
    if bk.fell_back:
        print(f"             ⚠ {bk.reason}")
    print(f"  retrieval  {retriever.name}" + ("" if llm_available() else "  (no key — this is a supported mode)"))
    print(f"  language   {settings.chat_model} @ {settings.openai_base_url}" if llm_available()
          else "  language   deterministic (no key)")
    print(
        f"  thresholds answer ≥ {settings.answer_threshold(retriever.name)}"
        f" ({retriever.name}) · gate ≥ {settings.rag_gate_similarity} (lexical)"
    )
    print("  " + "─" * 58)
    print(f"  → http://localhost:{settings.port}")
    print()
    yield


app = FastAPI(
    title="Persian RAG Sales Agent",
    version=__version__,
    description="Reference implementation: RAG for knowledge, typed tools for live data.",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")

templates = Jinja2Templates(directory=str(TEMPLATES))
templates.env.filters["toman"] = toman
templates.env.filters["fa"] = to_fa_digits


def agent() -> Agent:
    if "agent" not in state:  # pragma: no cover - lifespan always runs first
        state["agent"] = Agent(retriever=build_retriever())
    return state["agent"]  # type: ignore[return-value]


def base_context(request: Request, active: str) -> dict[str, object]:
    bk = backend()
    return {
        "request": request,
        "active": active,
        "version": __version__,
        "backend_label": bk.label,
        "backend_warning": bk.reason if bk.fell_back else "",
        "retriever_name": agent().retriever.name,
        "has_key": llm_available(),
        "min_similarity": settings.answer_threshold(agent().retriever.name),
        "gate_similarity": settings.rag_gate_similarity,
        "gate_retriever_name": agent().gate_retriever.name,
    }


# ──────────────────────────────────────────────────────────────────── chat ─────
class ChatRequest(BaseModel):
    q: str = Field(min_length=1, max_length=1000)


@app.get("/", response_class=HTMLResponse)
def chat_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request, "chat.html", base_context(request, "chat") | {"title": "گفت‌وگو"}
    )


@app.post("/api/chat")
def api_chat(payload: ChatRequest) -> JSONResponse:
    """
    The endpoint n8n calls. Returns the answer plus its full trace, because a
    caller integrating this must be able to see the route and the grounding —
    not just the prose.
    """
    result = ask(payload.q, agent())
    return JSONResponse(result.as_dict())


class LeadRequest(BaseModel):
    interest: str = Field(min_length=1, max_length=160)
    contact: str | None = Field(default=None, max_length=120)
    name: str | None = Field(default=None, max_length=120)


@app.post("/api/lead")
def api_lead(payload: LeadRequest) -> JSONResponse:
    """What route `db-empty` offers instead of inventing availability."""
    lead_id = register_lead(
        RegisterLeadParams(
            interest=payload.interest, contact=payload.contact, name=payload.name
        )
    )
    return JSONResponse({"ok": True, "lead_id": lead_id, "message": "درخواست شما ثبت شد."})


@app.get("/api/health")
def api_health() -> JSONResponse:
    bk = backend()
    return JSONResponse(
        {
            "ok": True,
            "version": __version__,
            "database": {"backend": bk.label, "pgvector": bk.pgvector, "fell_back": bk.fell_back},
            "retrieval": {"active": agent().retriever.name, "embeddings_ready": embeddings_ready()},
            "language": {"key_present": llm_available(), "base_url": settings.openai_base_url},
            "thresholds": {
                # The answer threshold follows the live retriever; the gate does
                # not, because it always judges the lexical score.
                "answer": settings.answer_threshold(agent().retriever.name),
                "answer_scale": agent().retriever.name,
                "gate": settings.rag_gate_similarity,
                "gate_scale": agent().gate_retriever.name,
            },
            "routes": list(ROUTE_LABELS),
        }
    )


@app.get("/api/diagnose")
def api_diagnose() -> JSONResponse:
    """Live probe of the configured LLM endpoint. Never returns the key."""
    return JSONResponse(probe())


# ─────────────────────────────────────────────────────────────────── panel ─────
@app.get("/panel", response_class=HTMLResponse)
def panel_page(request: Request, _: None = Depends(require_panel)) -> HTMLResponse:
    with get_session() as session:
        plants = list(session.scalars(select(Plant).order_by(Plant.species, Plant.id)))
    return templates.TemplateResponse(
        request,
        "panel.html",
        base_context(request, "panel")
        | {
            "title": "پنل موجودی",
            "plants": plants,
            "species_list": species_names(),
            "summary": stock_summary(),
        },
    )


def _save_photo(photo: UploadFile | None) -> str | None:
    """Store an uploaded image and return its public path, or None."""
    if photo is None or not photo.filename:
        return None

    suffix = Path(photo.filename).suffix.lower()
    if suffix not in ALLOWED_IMAGE_SUFFIXES:
        raise HTTPException(400, f"فرمت تصویر پذیرفته نیست: {suffix}")

    # Never trust the client's filename — generate our own.
    name = f"{uuid.uuid4().hex}{suffix}"
    target = UPLOAD_DIR / name
    with target.open("wb") as handle:
        shutil.copyfileobj(photo.file, handle, length=1024 * 64)

    if target.stat().st_size > MAX_UPLOAD_BYTES:
        target.unlink(missing_ok=True)
        raise HTTPException(400, "حجم تصویر بیش از ۴ مگابایت است")

    return f"/uploads/{name}"


def _int_or_none(raw: str | None) -> int | None:
    raw = fa_norm(raw or "")
    digits = "".join(ch for ch in raw if ch.isdigit())
    return int(digits) if digits else None


@app.post("/panel/add")
async def panel_add(
    species: Annotated[str, Form()],
    status: Annotated[str, Form()],
    pot_size: Annotated[str, Form()] = "",
    height_cm: Annotated[str, Form()] = "",
    count: Annotated[str, Form()] = "1",
    price: Annotated[str, Form()] = "",
    notes: Annotated[str, Form()] = "",
    photo: Annotated[UploadFile | None, File()] = None,
    _: None = Depends(require_panel),
) -> RedirectResponse:
    with get_session() as session:
        session.add(
            Plant(
                species=species.strip(),
                pot_size=pot_size.strip() or None,
                height_cm=_int_or_none(height_cm),
                count=_int_or_none(count) or 1,
                price=_int_or_none(price),
                status=status,
                notes=notes.strip() or None,
                photo=_save_photo(photo),
            )
        )
        session.commit()
    return RedirectResponse("/panel", status_code=303)


@app.post("/panel/{plant_id}/edit")
async def panel_edit(
    plant_id: int,
    species: Annotated[str, Form()],
    status: Annotated[str, Form()],
    pot_size: Annotated[str, Form()] = "",
    height_cm: Annotated[str, Form()] = "",
    count: Annotated[str, Form()] = "1",
    price: Annotated[str, Form()] = "",
    notes: Annotated[str, Form()] = "",
    photo: Annotated[UploadFile | None, File()] = None,
    _: None = Depends(require_panel),
) -> RedirectResponse:
    with get_session() as session:
        plant = session.get(Plant, plant_id)
        if plant is None:
            raise HTTPException(404, "این ردیف پیدا نشد")
        plant.species = species.strip()
        plant.pot_size = pot_size.strip() or None
        plant.height_cm = _int_or_none(height_cm)
        plant.count = _int_or_none(count) or 1
        plant.price = _int_or_none(price)
        plant.status = status
        plant.notes = notes.strip() or None
        new_photo = _save_photo(photo)
        if new_photo:
            plant.photo = new_photo
        session.commit()
    return RedirectResponse("/panel", status_code=303)


@app.post("/panel/{plant_id}/status")
def panel_status(
    plant_id: int,
    status: Annotated[str, Form()],
    _: None = Depends(require_panel),
) -> RedirectResponse:
    """
    The one-tap action a shop owner actually uses all day.

    Worth noticing what does NOT happen here: no re-indexing, no re-embedding,
    no vector store to keep in sync. The next question about stock reads this
    row. That is the practical payoff of keeping live data out of RAG.
    """
    with get_session() as session:
        plant = session.get(Plant, plant_id)
        if plant is None:
            raise HTTPException(404, "این ردیف پیدا نشد")
        plant.status = status
        session.commit()
    return RedirectResponse("/panel", status_code=303)


@app.post("/panel/{plant_id}/delete")
def panel_delete(plant_id: int, _: None = Depends(require_panel)) -> RedirectResponse:
    with get_session() as session:
        plant = session.get(Plant, plant_id)
        if plant is not None:
            session.delete(plant)
            session.commit()
    return RedirectResponse("/panel", status_code=303)


@app.get("/kb", response_class=HTMLResponse)
def kb_page(request: Request) -> HTMLResponse:
    with get_session() as session:
        chunks = list(session.scalars(select(KbChunk).order_by(KbChunk.source, KbChunk.id)))
    grouped: dict[str, list[KbChunk]] = {}
    for chunk in chunks:
        grouped.setdefault(chunk.source, []).append(chunk)
    return templates.TemplateResponse(
        request,
        "kb.html",
        base_context(request, "kb")
        | {"title": "دانش ثابت", "grouped": grouped, "total": len(chunks)},
    )


@app.get("/log", response_class=HTMLResponse)
def log_page(request: Request, _: None = Depends(require_panel)) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "log.html",
        base_context(request, "log")
        | {"title": "گزارش پاسخ‌ها", "rows": recent_answers(80), "labels": ROUTE_LABELS},
    )


@app.get("/leads", response_class=HTMLResponse)
def leads_page(request: Request, _: None = Depends(require_panel)) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "leads.html",
        base_context(request, "leads") | {"title": "درخواست‌ها", "rows": recent_leads(80)},
    )


@app.get("/why", response_class=HTMLResponse)
def why_page(request: Request) -> HTMLResponse:
    """The architecture argument, in the product. This is the portfolio piece."""
    return templates.TemplateResponse(
        request,
        "why.html",
        base_context(request, "why") | {"title": "چرا این معماری", "weights": explain_weights()},
    )
