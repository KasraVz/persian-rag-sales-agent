"""
The domain gate, tested on its own.

The gate is the single most important component for trustworthiness, and the
easiest to break by "simplifying". These tests pin down the two-threshold
design specifically, not just its current outputs.
"""

from __future__ import annotations

import pytest

from app.config import settings

OUT_OF_SCOPE = [
    "قیمت دلار فردا چقدر می‌شود؟",
    "پایتخت فرانسه کجاست؟",
    "بهترین گوشی زیر ده میلیون چیست؟",
    "فردا بارون میاد؟",
    "سلام حالت چطوره؟",
    "قیمت بیت‌کوین امروز چند است؟",
    "چطور در پایتون فایل باز کنم؟",
]

IN_SCOPE = [
    "سانسوریا موجود دارید؟",
    "خاک مناسب کاکتوس چیست؟",
    "برگ‌های پتوس زرد شده، چه کار کنم؟",
    "چند وقت یک بار کود بدهم؟",
    "گیاه امن برای گربه دارید؟",
]


@pytest.mark.parametrize("question", OUT_OF_SCOPE)
def test_out_of_scope_is_refused(agent, question: str) -> None:
    result = agent.answer(question)
    assert result.route == "out-of-scope", (
        f"{question!r} got route {result.route} — {result.grounding}"
    )


@pytest.mark.parametrize("question", IN_SCOPE)
def test_in_scope_is_admitted(agent, question: str) -> None:
    result = agent.answer(question)
    assert result.route != "out-of-scope", f"{question!r} was wrongly refused"


def test_the_two_thresholds_are_actually_different(agent) -> None:
    """
    If someone collapses these into one number, this test explains the bug
    before they spend an afternoon on it.
    """
    assert settings.rag_gate_similarity > settings.rag_min_similarity


def test_currency_question_scores_above_the_answer_threshold(agent) -> None:
    """
    The reason two thresholds are needed, made explicit.

    «قیمت دلار فردا چقدر می‌شود؟» retrieves a houseplant chunk at a score that
    clears MIN. Only the higher GATE threshold keeps it out. This test asserts
    the trap is still there — if this ever fails because the score dropped
    below MIN, the gate stops being load-bearing and someone should know.
    """
    hits = agent.retriever.search("قیمت دلار فردا چقدر می‌شود؟", 3)
    top = hits[0].score if hits else 0.0
    assert top >= settings.rag_min_similarity, (
        f"expected the trap score ({top:.3f}) to clear MIN "
        f"({settings.rag_min_similarity}) — the two-threshold design is what "
        "keeps this question out"
    )
    assert top < settings.rag_gate_similarity


def test_refusal_explains_itself(agent) -> None:
    result = agent.answer("پایتخت فرانسه کجاست؟")
    assert "دروازه" in result.grounding or "شباهت" in result.grounding
