"""
Regression tests for what a real API key exposed.

Everything here was found by pointing the app at a live OpenAI-compatible
endpoint (GapGPT) and measuring. None of it needs a key to test, because each
finding reduces to a property that can be checked with a stub.

The headline finding: **an embedding similarity gate over-admits.** Switching
retrieval from TF-IDF to pgvector moves the score distribution so far that the
tuned gate stops refusing anything — and unlike TF-IDF, embeddings cannot be
re-tuned into safety on a small corpus, because they score by question *form*
as much as by topic. «بهترین رستوران تهران کجاست؟» lands closer to the corpus
than «برای شروع چه چیزی راحت‌تر است؟» does.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from app.config import settings
from app.retrieval import Hit


@dataclass
class StubRetriever:
    """A retriever that returns whatever score the test needs."""

    name: str
    score: float

    def search(self, query: str, k: int = 3) -> list[Hit]:
        if self.score <= 0:
            return []
        return [Hit(1, "منبع نمونه", "موضوع", "متن نمونه برای آزمون.", self.score)]


# ── per-retriever answer thresholds ───────────────────────────────────────────
def test_answer_threshold_follows_the_retriever() -> None:
    """
    A threshold is a property of a score distribution, not of the app.

    Measured on the shipped corpus: TF-IDF puts related text at 0.12-0.35, while
    embedding cosine puts it at 0.39-0.58. One number cannot serve both.
    """
    assert settings.answer_threshold("tfidf") == settings.rag_min_similarity
    assert settings.answer_threshold("pgvector") == settings.rag_min_similarity_vector
    assert settings.answer_threshold("pgvector") > settings.answer_threshold("tfidf")


def test_unknown_retriever_gets_the_conservative_lexical_threshold() -> None:
    assert settings.answer_threshold("something-new") == settings.rag_min_similarity


# ── the gate signal must stay lexical ─────────────────────────────────────────
def test_gate_uses_the_lexical_retriever_not_the_answering_one(seeded) -> None:
    """
    The core regression.

    An out-of-domain question that an embedding retriever scores *above* the gate
    must still be refused, because the gate reads the lexical score. Without
    this, «چطور در پایتون فایل باز کنم؟» (0.269 on real embeddings, gate 0.25)
    walks into a houseplant shop.
    """
    from app.agent import Agent

    agent = Agent(
        retriever=StubRetriever("pgvector", 0.95),   # semantic: "very relevant!"
        gate_retriever=StubRetriever("tfidf", 0.05),  # lexical: shares no words
        use_llm=False,
    )
    result = agent.answer("چطور در پایتون فایل باز کنم؟")
    assert result.route == "out-of-scope", (
        f"an embedding score of 0.95 opened the gate — got {result.route}"
    )
    assert "0.05" in result.grounding, "the refusal must quote the lexical score it judged on"


def test_a_tfidf_agent_reuses_one_index_for_gate_and_answers(seeded) -> None:
    """No double indexing when the answering retriever is already lexical."""
    from app.agent import Agent
    from app.retrieval import TfidfRetriever

    agent = Agent(retriever=TfidfRetriever(), use_llm=False)
    assert agent.gate_retriever is agent.retriever


def test_a_semantic_agent_builds_a_lexical_gate_of_its_own(seeded) -> None:
    from app.agent import Agent

    agent = Agent(retriever=StubRetriever("pgvector", 0.9), use_llm=False)
    assert agent.gate_retriever is not agent.retriever
    assert agent.gate_retriever.name == "tfidf"


# ── laziness: routes that do not need embeddings must not buy them ────────────
def test_inventory_and_refusal_routes_never_touch_the_semantic_retriever(seeded) -> None:
    """
    Every question used to pay for an embedding call before routing even started
    — about two seconds and a billable request to answer a question that came
    out of a SQL row. Only the knowledge route should spend one.
    """
    from app.agent import Agent
    from app.retrieval import TfidfRetriever

    class Counting:
        name = "pgvector"

        def __init__(self) -> None:
            self.calls = 0

        def search(self, query: str, k: int = 3) -> list[Hit]:
            self.calls += 1
            return [Hit(1, "s", "t", "b", 0.9)]

    semantic = Counting()
    agent = Agent(retriever=semantic, gate_retriever=TfidfRetriever(), use_llm=False)

    agent.answer("سانسوریا موجود دارید؟")          # db
    agent.answer("مونسترا موجود دارید؟")           # db-empty
    agent.answer("پایتخت فرانسه کجاست؟")           # out-of-scope
    agent.answer("چه گیاهی پیشنهاد می‌کنید؟")      # ask
    assert semantic.calls == 0, f"{semantic.calls} needless embedding call(s)"

    agent.answer("هر چند وقت باید آب بدهم؟")        # kb — this one earns it
    assert semantic.calls == 1


# ── fixed messages must not go to the model ──────────────────────────────────
@pytest.mark.parametrize("route", ["out-of-scope", "refuse", "ask"])
def test_fixed_messages_bypass_the_model_entirely(route: str) -> None:
    """
    These texts contain no data, so there is nothing for a model to improve —
    and a refusal is the one answer you least want a model rewriting.
    """
    from app.agent import UNPHRASED_ROUTES

    assert route in UNPHRASED_ROUTES


def test_a_refusal_is_served_without_calling_the_model(seeded, monkeypatch) -> None:
    from app.agent import Agent, ask
    from app.retrieval import TfidfRetriever
    import app.language as language

    def explode() -> None:  # pragma: no cover - must never run
        raise AssertionError("the model was called for a fixed message")

    monkeypatch.setattr(language, "available", lambda: True)
    monkeypatch.setattr(language, "_client", explode)

    agent = Agent(retriever=TfidfRetriever(), use_llm=True)
    result = ask("پایتخت فرانسه کجاست؟", agent, log=False)
    assert result.route == "out-of-scope"
    assert result.phrased_by == "deterministic (fixed message)"


# ── the model may not invent a citation ──────────────────────────────────────
def test_a_model_that_invents_a_citation_line_is_overruled() -> None:
    """
    Observed with gpt-4o-mini: told to preserve the «— منبع» line, it began
    appending a bare «— منبع» to inventory listings and score rankings, which
    have no source at all. Content the model added that nothing grounds.
    """
    from app.language import _facts_preserved

    grounded = "• سانسوریا — گلدان ۲۰ — ۴۸۰٬۰۰۰ تومان — موجود"
    ok, why = _facts_preserved(grounded, grounded + "  \n— منبع")
    assert not ok
    assert "invented a citation" in why


def test_a_genuine_citation_still_has_to_survive() -> None:
    from app.language import _facts_preserved

    cited = "پتوس در نور غیرمستقیم رشد می‌کند.\n\n— منبع: راهنمای نگهداری › پتوس  (شباهت 0.51)"
    ok, why = _facts_preserved(cited, "پتوس در نور غیرمستقیم رشد می‌کند. (شباهت 0.51)")
    assert not ok and "citation line dropped" in why
