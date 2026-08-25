"""
The typed tool boundary. What the model can and cannot reach.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.tools import (
    RegisterLeadParams,
    SearchPlantsParams,
    register_lead,
    search_plants,
    stock_summary,
)


def test_no_free_form_sql_parameter_exists(seeded) -> None:
    """The tool has no escape hatch. This is the security property."""
    for smuggled in ("sql", "query", "where", "table", "columns", "order_by"):
        with pytest.raises(ValidationError):
            SearchPlantsParams(**{smuggled: "anything"})


def test_status_is_a_closed_set(seeded) -> None:
    with pytest.raises(ValidationError):
        SearchPlantsParams(status="هرچی")


def test_limit_is_bounded(seeded) -> None:
    with pytest.raises(ValidationError):
        SearchPlantsParams(limit=10_000)


def test_unknown_species_degrades_to_all_rather_than_empty(seeded) -> None:
    """
    An invented species must not look like "we don't stock it".

    If a hallucinated name returned zero rows, the agent would confidently tell
    a customer we do not carry a plant we have never heard of — a wrong answer
    dressed as an honest one.
    """
    assert SearchPlantsParams(species="اژدهای آتشین").species is None
    assert len(search_plants(species="اژدهای آتشین")) > 0


def test_species_matching_survives_arabic_keyboard(seeded) -> None:
    """«كالاتيا» typed with Arabic ك and ي must resolve to «کالاتیا»."""
    assert SearchPlantsParams(species="كالاتيا").species == "کالاتیا"


def test_reserved_and_sold_out_rows_are_excluded_from_stock(seeded) -> None:
    available = {r.species for r in search_plants(status="موجود")}
    assert "مونسترا" not in available, "sold-out row leaked into availability"
    assert "کالاتیا" not in available, "reserved row leaked into availability"


def test_prices_come_from_rows(seeded) -> None:
    rows = search_plants(species="سانسوریا")
    assert rows and rows[0].price == 480_000


def test_stock_summary_counts_every_status(seeded) -> None:
    summary = stock_summary()
    assert set(summary) == {"موجود", "رزرو", "تمام شده"}
    assert sum(summary.values()) == 10


def test_lead_capture_is_the_only_write(seeded) -> None:
    lead_id = register_lead(RegisterLeadParams(interest="مونسترا", contact="09120000000"))
    assert lead_id > 0
    with pytest.raises(ValidationError):
        RegisterLeadParams(interest="x", status="تایید شده")
