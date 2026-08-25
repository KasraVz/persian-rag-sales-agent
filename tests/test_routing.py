"""
The routing table, as assertions. This file is the project's central claim.

Every row here is a question a real customer would type, paired with the layer
that is allowed to answer it. Three of them (marked BUG N) are misroutes that
actually happened in the prototype: fluent, confident, and wrong. They are the
reason the domain gate and the strong/weak keyword split exist.

If you loosen the router, this file tells you what you broke.
"""

from __future__ import annotations

import pytest

# (question, expected route, why this row is in the table)
CASES = [
    (
        "سانسوریا موجود دارید؟",
        "db",
        "plain stock question about a species we carry",
    ),
    (
        "مونسترا موجود دارید؟",
        "db-empty",
        "we know the species but hold no sellable row — must say so, not invent",
    ),
    (
        "هر چند وقت باید آب بدهم؟",
        "kb",
        "BUG 1: «چند» is a weak stock word; «آب» is a care word and vetoes it",
    ),
    (
        "اتاقم نور کم دارد و گربه هم دارم، چه گیاهی پیشنهاد می‌کنید؟",
        "recommend",
        "criteria present → the scoring engine ranks, deterministically",
    ),
    (
        "چه گیاهی پیشنهاد می‌کنید؟",
        "ask",
        "no criteria → ask back rather than guess",
    ),
    (
        "قیمت دلار فردا چقدر می‌شود؟",
        "out-of-scope",
        "BUG 2: scores ~0.19 — above the answer threshold, below the gate",
    ),
    (
        "پایتخت فرانسه کجاست؟",
        "out-of-scope",
        "nothing in domain, nothing retrieved",
    ),
    (
        "کدام گیاه برای گربه سمی است؟",
        "kb",
        "BUG 3: a knowledge question, not a recommendation — must cite a source",
    ),
    (
        "قیمت سانسوریا چند است؟",
        "db",
        "«قیمت» is a strong stock word and the species is named",
    ),
    (
        "نور مناسب پتوس چقدر است؟",
        "kb",
        "BUG 3: «مناسب» is a reco word but a species is named → knowledge",
    ),
]


@pytest.mark.parametrize("question,expected,why", CASES, ids=[c[0] for c in CASES])
def test_route(agent, question: str, expected: str, why: str) -> None:
    result = agent.answer(question)
    assert result.route == expected, (
        f"\n  question : {question}\n"
        f"  expected : {expected}\n"
        f"  actual   : {result.route}\n"
        f"  why      : {why}\n"
        f"  grounding: {result.grounding}"
    )


def test_every_answer_states_its_grounding(agent) -> None:
    """No route is allowed to answer without saying what it stood on."""
    for question, _, _ in CASES:
        result = agent.answer(question)
        assert result.grounding.strip(), f"empty grounding for: {question}"


def test_every_route_in_the_table_is_reachable(agent) -> None:
    """Guards against a route that exists in code but can never be hit."""
    seen = {agent.answer(q).route for q, _, _ in CASES}
    assert seen == {"db", "db-empty", "kb", "recommend", "ask", "out-of-scope"}
