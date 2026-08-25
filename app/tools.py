"""
Typed database tools — the "what is available right now" half.

The rule this module exists to enforce: **the model never writes SQL.** It fills
in a small, validated parameter object, and this module turns that into a query.

That is not paranoia about injection (though it handles that too). It is about
what a free-form SQL agent can do by accident: join to a table you did not mean
to expose, drop the `status` filter, read a cost column, aggregate across
customers. A typed tool cannot express those, because there is no parameter for
them. The blast radius of a bad model decision is bounded by this file.

Each tool returns rows. Rendering happens elsewhere, and prices are always
formatted from the returned row — never generated.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select

from app.db import get_session
from app.models import STATUS_VALUES, AnswerLog, Lead, Plant
from app.scoring import species_names
from app.text import fa_norm

Status = Literal["موجود", "رزرو", "تمام شده"]


class SearchPlantsParams(BaseModel):
    """
    The complete set of things a caller may ask about inventory. Nothing else is
    reachable. Note there is no `sql`, no `columns`, no `table`, and no `limit`
    large enough to dump the catalogue.
    """

    model_config = {"extra": "forbid"}

    species: str | None = Field(default=None, max_length=120)
    status: Status | None = Field(default="موجود")
    min_price: int | None = Field(default=None, ge=0)
    max_price: int | None = Field(default=None, ge=0)
    limit: int = Field(default=20, ge=1, le=50)

    @field_validator("species")
    @classmethod
    def _known_species(cls, value: str | None) -> str | None:
        """
        Resolve to a species the shop actually carries, or to None.

        Silently dropping an unknown value is deliberate: a typo'd or invented
        species must degrade into "here is everything" rather than into an empty
        result the caller might report as "we don't have that".
        """
        if not value:
            return None
        needle = fa_norm(value)
        for known in species_names():
            if fa_norm(known) == needle or fa_norm(known) in needle:
                return known
        return None


@dataclass(frozen=True)
class PlantRow:
    """A flat, immutable copy so callers never hold a live ORM session open."""

    id: int
    species: str
    pot_size: str | None
    height_cm: int | None
    count: int
    price: int | None
    status: str
    notes: str | None
    photo: str | None


def search_plants(params: SearchPlantsParams | None = None, **kwargs) -> list[PlantRow]:
    """Query live inventory. The only path from a question to the plants table."""
    params = params or SearchPlantsParams(**kwargs)

    query = select(Plant)
    if params.species:
        query = query.where(Plant.species == params.species)
    if params.status:
        query = query.where(Plant.status == params.status)
    if params.min_price is not None:
        query = query.where(Plant.price >= params.min_price)
    if params.max_price is not None:
        query = query.where(Plant.price <= params.max_price)
    query = query.order_by(Plant.price.asc().nulls_last()).limit(params.limit)

    with get_session() as session:
        rows = session.scalars(query).all()

    return [
        PlantRow(
            id=r.id,
            species=r.species,
            pot_size=r.pot_size,
            height_cm=r.height_cm,
            count=r.count,
            price=r.price,
            status=r.status,
            notes=r.notes,
            photo=r.photo,
        )
        for r in rows
    ]


def stock_summary() -> dict[str, int]:
    """Counts per status, for the panel header."""
    with get_session() as session:
        rows = session.execute(
            select(Plant.status, func.count()).group_by(Plant.status)
        ).all()
    summary = {status: 0 for status in STATUS_VALUES}
    summary.update({status: count for status, count in rows})
    return summary


class RegisterLeadParams(BaseModel):
    """Params for the one write the agent is allowed to make."""

    model_config = {"extra": "forbid"}

    interest: str = Field(max_length=160)
    contact: str | None = Field(default=None, max_length=120)
    name: str | None = Field(default=None, max_length=120)
    budget: int | None = Field(default=None, ge=0)
    transcript: str | None = Field(default=None, max_length=4000)


def register_lead(params: RegisterLeadParams | None = None, **kwargs) -> int:
    """
    Record interest in something we could not sell.

    This is what route `db-empty` offers instead of inventing availability —
    the honest answer that still has commercial value.
    """
    params = params or RegisterLeadParams(**kwargs)
    with get_session() as session:
        lead = Lead(
            name=params.name,
            contact=params.contact,
            interest=params.interest,
            budget=params.budget,
            transcript=params.transcript,
        )
        session.add(lead)
        session.commit()
        return lead.id


def log_answer(
    question: str,
    route: str,
    grounding: str,
    retriever: str | None = None,
    top_score: float | None = None,
    phrased_by: str | None = None,
    latency_ms: int | None = None,
) -> int:
    """
    Write the audit row. Called for every answer, no exceptions.

    An unlogged answer is an answer that cannot be defended later, and the whole
    pitch of this system is that every answer can be traced to its source.
    """
    with get_session() as session:
        row = AnswerLog(
            question=question[:4000],
            route=route,
            grounding=grounding,
            retriever=retriever,
            top_score=f"{top_score:.3f}" if top_score is not None else None,
            phrased_by=phrased_by,
            latency_ms=latency_ms,
        )
        session.add(row)
        session.commit()
        return row.id


def recent_answers(limit: int = 60) -> list[AnswerLog]:
    with get_session() as session:
        return list(
            session.scalars(select(AnswerLog).order_by(AnswerLog.id.desc()).limit(limit))
        )


def recent_leads(limit: int = 60) -> list[Lead]:
    with get_session() as session:
        return list(session.scalars(select(Lead).order_by(Lead.id.desc()).limit(limit)))
