"""
The router. Given a Persian question, decide which layer answers it.

Order is deliberate and each step earns its place:

    0. domain gate   Is this our business at all? Refuse before routing.
    1. db            Live data first — the costliest error is stale stock/price.
    2. recommend     Structured scoring, or ask back when criteria are missing.
    3. kb            Cited RAG, above the answer threshold.
    4. refuse        Admit ignorance rather than fill the gap.

Every branch returns the same `Answer` shape carrying `route` and `grounding`,
because a route with no stated grounding is exactly the thing this project
argues against.

The three misroutes found while prototyping are fixed here, and each fix has a
test in tests/test_routing.py. Do not "simplify" the two thresholds into one or
re-add «کدام گیاه» to the recommendation triggers — read docs/architecture.md
first; both were bugs, not oversights.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from app.config import settings
from app.retrieval import Hit, Retriever, TfidfRetriever, build_retriever
from app.scoring import Match, criteria, extract_prefs, recommend, species_names
from app.text import fa_norm, to_fa_digits, toman
from app.tools import SearchPlantsParams, PlantRow, log_answer, search_plants

ROUTING_FILE = Path(__file__).resolve().parent / "data" / "routing.json"

# Routes whose text is a fixed system message containing no data from anywhere.
# Sending these to the model buys nothing: there is no phrasing to improve, it
# costs a request and seconds of latency on the cheapest path in the system, and
# it hands the model an opportunity to soften a refusal it was told not to
# soften. A crisp refusal is the product; leave it alone.
UNPHRASED_ROUTES = frozenset({"out-of-scope", "refuse", "ask"})

ROUTE_LABELS = {
    "db": "داده‌ی زنده",
    "db-empty": "داده‌ی زنده — خالی",
    "kb": "دانش ثابت (RAG)",
    "recommend": "موتور امتیازدهی",
    "ask": "سؤال متقابل",
    "out-of-scope": "خارج از حوزه",
    "refuse": "اعتراف به ندانستن",
}


@dataclass
class Answer:
    route: str
    text: str
    grounding: str
    # Everything below is for the trace line in the UI and the answer log.
    retriever: str = ""
    top_score: float | None = None
    citation: str | None = None
    phrased_by: str = "deterministic"
    latency_ms: int | None = None
    rows: list[PlantRow] = field(default_factory=list)
    matches: list[Match] = field(default_factory=list)

    @property
    def route_label(self) -> str:
        return ROUTE_LABELS.get(self.route, self.route)

    def as_dict(self) -> dict[str, object]:
        return {
            "route": self.route,
            "route_label": self.route_label,
            "text": self.text,
            "grounding": self.grounding,
            "retriever": self.retriever,
            "top_score": round(self.top_score, 3) if self.top_score is not None else None,
            "citation": self.citation,
            "phrased_by": self.phrased_by,
            "latency_ms": self.latency_ms,
        }


@lru_cache(maxsize=1)
def _vocab() -> dict[str, list[str]]:
    raw = json.loads(ROUTING_FILE.read_text(encoding="utf-8"))
    return {k: [fa_norm(w) for w in v] for k, v in raw.items() if not k.startswith("_")}


def _has_any(text: str, words: list[str]) -> bool:
    return any(word in text for word in words)


def find_species(text: str) -> str | None:
    """
    The entity lookup the gate depends on. Longest name first, so «نخل آرکا»
    is not shadowed by a shorter name that happens to be a substring.
    """
    normalised = fa_norm(text)
    for known in sorted(species_names(), key=len, reverse=True):
        if fa_norm(known) in normalised:
            return known
    return None


# ─────────────────────────────────────────────────────────── deterministic text ─
def render_stock(rows: list[PlantRow], species: str | None) -> str:
    """
    Build the stock answer from the rows. Every number here is read out of the
    database, never produced by a model — that is the whole claim of route `db`.
    """
    head = f"از {species} این موارد الان موجود است:" if species else "این موارد الان موجود است:"
    lines = []
    for row in rows:
        size = f" — {row.pot_size}" if row.pot_size else ""
        height = f"، ارتفاع حدود {to_fa_digits(row.height_cm)} سانتی‌متر" if row.height_cm else ""
        note = f" ({row.notes})" if row.notes else ""
        lines.append(f"• {row.species}{size}{height} — {toman(row.price)} — {row.status}{note}")
    return head + "\n" + "\n".join(lines)


def render_kb(hit: Hit) -> str:
    """RAG answer plus its citation. The citation is not optional."""
    return f"{hit.body}\n\n— منبع: {hit.citation}  (شباهت {hit.score:.2f})"


def render_matches(matches: list[Match], prefs: dict[str, bool]) -> str:
    labels = {name: spec["label"] for name, spec in criteria().items()}
    asked = "، ".join(labels[name] for name, on in prefs.items() if on)
    lines = [f"بر اساس آنچه گفتید ({asked}) امتیازدهی این شد:"]
    for match in matches:
        why = f" — {'، '.join(match.reasons)}" if match.reasons else ""
        lines.append(f"• {match.species} — تطابق {to_fa_digits(match.percent)}٪{why}")
    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────── the router ─
class Agent:
    """
    Holds the retriever so it is built once, not per question.

    `phrase` is injected rather than imported at call time so tests can assert
    the deterministic text without reaching for the network.
    """

    def __init__(
        self,
        retriever: Retriever | None = None,
        use_llm: bool = True,
        gate_retriever: Retriever | None = None,
    ) -> None:
        self.retriever = retriever or build_retriever()
        self.use_llm = use_llm

        # The gate is always decided lexically, even when answers come from
        # embeddings. This is a measured decision, not a stylistic one. On a
        # 12-question out-of-domain probe set, a TF-IDF gate at 0.25 admitted
        # none of them; an embedding gate at any threshold that kept legitimate
        # questions admitted two — «چطور در پایتون فایل باز کنم؟» and
        # «بهترین رستوران تهران کجاست؟». Embeddings encode question *form*
        # ("what is the best X") as strongly as topic, so "best restaurant in
        # Tehran" sits closer to "best plant for a beginner" than any lexical
        # measure would put it.
        #
        # The two failure modes are not equally bad: TF-IDF over-refuses, which
        # this design explicitly prefers, while embeddings over-admit, which is
        # the exact failure the project exists to prevent.
        if gate_retriever is not None:
            self.gate_retriever = gate_retriever
        elif self.retriever.name == "tfidf":
            self.gate_retriever = self.retriever  # same thing; don't index twice
        else:
            self.gate_retriever = TfidfRetriever()

    # -- gate ---------------------------------------------------------------
    def gate(self, question: str, gate_hits: list[Hit]) -> Answer | None:
        """
        Bug 2's fix. A question with no species name and no domain word needs a
        clearly strong LEXICAL score to get in — not merely a non-zero one.

        TF-IDF hands every Persian sentence a small score off common words like
        «چقدر» and «می‌شود». «قیمت دلار فردا چقدر می‌شود؟» scores about 0.19
        against this corpus: above the 0.12 answer threshold, below the 0.25
        gate. With one threshold it gets a confident answer about a houseplant.

        `gate_hits` comes from `self.gate_retriever`, which is lexical whatever
        the answering retriever is. See __init__ for the measurements.
        """
        normalised = fa_norm(question)
        top = gate_hits[0].score if gate_hits else 0.0
        in_domain = bool(find_species(question)) or _has_any(normalised, _vocab()["domain_words"])

        if in_domain or top >= settings.rag_gate_similarity:
            return None

        return Answer(
            route="out-of-scope",
            text=(
                "این سؤال به حوزه‌ی کاری ما مربوط نمی‌شود و ترجیح می‌دهم درباره‌اش "
                "حدس نزنم. اگر درباره‌ی گیاهان، نگهداری یا موجودی سؤالی دارید، در خدمتم."
            ),
            grounding=(
                f"نه نام گونه‌ای در جمله بود، نه واژه‌ی حوزه؛ بالاترین شباهت واژگانی "
                f"{top:.2f} زیر آستانه‌ی دروازه ({settings.rag_gate_similarity}) بود"
            ),
            retriever=f"{self.gate_retriever.name} (gate)",
            top_score=top,
        )

    # -- intent -------------------------------------------------------------
    def intents(self, question: str) -> dict[str, bool]:
        """
        Bug 1 and Bug 3's fixes, both expressible in one line each.

        Bug 1: a weak stock word counts only when the sentence is about a
        product AND carries no care word. «نور مناسب پتوس چقدر است؟» has «چقدر»
        but also «نور», so it is not a price question.

        Bug 3: a recommendation is about the customer, not about a named
        species. If a species is named, the customer is asking about that plant,
        not asking us to choose one.
        """
        vocab = _vocab()
        t = fa_norm(question)
        species = find_species(question)

        about_product = bool(species) or _has_any(t, vocab["product_nouns"])
        about_care = _has_any(t, vocab["care_words"])

        wants_stock = _has_any(t, vocab["stock_strong"]) or (
            about_product and not about_care and _has_any(t, vocab["stock_weak"])
        )
        wants_reco = _has_any(t, vocab["reco_words"]) and not species

        return {
            "wants_stock": wants_stock,
            "wants_reco": wants_reco,
            "about_product": about_product,
            "about_care": about_care,
        }

    # -- answer -------------------------------------------------------------
    def answer(self, question: str) -> Answer:
        started = time.perf_counter()
        question = (question or "").strip()
        if not question:
            return Answer(
                route="ask",
                text="سؤالتان را بنویسید تا کمک کنم.",
                grounding="ورودی خالی بود",
            )

        # The gate is checked first and only needs the lexical score, so when a
        # question is out of scope this costs no embedding API call at all.
        gate_hits = self.gate_retriever.search(question, settings.rag_top_k)
        refusal = self.gate(question, gate_hits)
        if refusal is not None:
            refusal.latency_ms = int((time.perf_counter() - started) * 1000)
            return refusal

        # Semantic retrieval is deferred to the one branch that needs it. A
        # stock question, a recommendation and a refusal now cost zero embedding
        # API calls — previously every question paid for one before routing even
        # began, which on this provider was ~2s and a billable request for an
        # answer that came out of a SQL row.
        def semantic_hits() -> list[Hit]:
            if self.gate_retriever is self.retriever:
                return gate_hits
            return self.retriever.search(question, settings.rag_top_k)

        result = self._route(question, find_species(question), gate_hits, semantic_hits)

        result.latency_ms = int((time.perf_counter() - started) * 1000)
        return result

    def _route(
        self,
        question: str,
        species: str | None,
        gate_hits: list[Hit],
        semantic_hits: Callable[[], list[Hit]],
    ) -> Answer:
        intent = self.intents(question)
        # Routes that answer from the database or the scoring engine report the
        # lexical score, because that is genuinely all that was computed.
        lexical_top = gate_hits[0].score if gate_hits else 0.0

        # 1) Live data. Always before static knowledge: the most expensive
        #    mistake this system could make is quoting a stale price.
        if intent["wants_stock"] and not intent["wants_reco"]:
            rows = search_plants(SearchPlantsParams(species=species, status="موجود"))
            if rows:
                return Answer(
                    route="db",
                    text=render_stock(rows, species),
                    grounding=f"{len(rows)} ردیف از جدول plants با status=موجود — قیمت‌ها از ردیف خوانده شدند",
                    retriever=f"{self.gate_retriever.name} (gate only)",
                    top_score=lexical_top,
                    rows=rows,
                )
            return Answer(
                route="db-empty",
                text=(
                    (f"الان {species} موجود نداریم." if species else "الان موردی با این مشخصات موجود نیست.")
                    + " اگر بخواهید درخواستتان را ثبت می‌کنم تا به‌محض رسیدن موجودی خبر بدهیم."
                ),
                grounding="کوئری اجرا شد و صفر ردیف برگرداند — پاسخ ساختگی تولید نشد",
                retriever=f"{self.gate_retriever.name} (gate only)",
                top_score=lexical_top,
            )

        # 2) Structured recommendation, or an honest question back.
        if intent["wants_reco"]:
            prefs = extract_prefs(question)
            if not any(prefs.values()):
                return Answer(
                    route="ask",
                    text=(
                        "برای اینکه درست پیشنهاد بدهم سه چیز را بگویید: نور اتاق چطور است، "
                        "گربه یا سگ دارید، و چقدر یادتان می‌ماند آب بدهید؟"
                    ),
                    grounding="هیچ معیاری در جمله پیدا نشد — به‌جای حدس، سؤال پرسیده شد",
                    retriever=f"{self.gate_retriever.name} (gate only)",
                    top_score=lexical_top,
                )
            matches = recommend(prefs)
            active = "، ".join(name for name, on in prefs.items() if on)
            return Answer(
                route="recommend",
                text=render_matches(matches, prefs),
                grounding=f"موتور امتیازدهی روی معیارهای {active} — وزن‌ها از app/data/species.json، نه حدس مدل",
                retriever=f"{self.gate_retriever.name} (gate only)",
                top_score=lexical_top,
                matches=matches,
            )

        # 3) Cited static knowledge — the only branch that spends an embedding.
        hits = semantic_hits()
        top = hits[0].score if hits else 0.0
        threshold = settings.answer_threshold(self.retriever.name)
        if hits and top >= threshold:
            best = hits[0]
            return Answer(
                route="kb",
                text=render_kb(best),
                grounding=f"«{best.citation}» با شباهت {best.score:.2f} (آستانه {threshold})",
                retriever=self.retriever.name,
                top_score=top,
                citation=best.citation,
            )

        # 4) Admit it.
        return Answer(
            route="refuse",
            text=(
                "این را با اطمینان نمی‌دانم و ترجیح می‌دهم از خودم چیزی نسازم. "
                "شما را به همکارم وصل می‌کنم تا دقیق جواب بگیرید.\n"
                f"— دلیل فنی: بالاترین شباهت در Knowledge Base {top:.2f} بود، "
                f"زیر آستانه‌ی {settings.answer_threshold(self.retriever.name)}"
            ),
            grounding="هیچ منبع معتبری بالای آستانه پیدا نشد",
            retriever=self.retriever.name,
            top_score=top,
        )


# ───────────────────────────────────────────────────────────────── entry point ─
def ask(question: str, agent: Agent, phrase_it: bool = True, log: bool = True) -> Answer:
    """
    The one function the HTTP layer calls.

    Phrasing happens here, after routing, and only over text the deterministic
    layer already produced. The model cannot influence which route was taken.
    """
    started = time.perf_counter()
    result = agent.answer(question)

    if phrase_it and agent.use_llm and result.route not in UNPHRASED_ROUTES:
        from app.language import phrase  # imported here to keep the LLM optional

        phrasing = phrase(result.text, question, result.route)
        result.text = phrasing.text
        result.phrased_by = phrasing.by
    elif result.route in UNPHRASED_ROUTES:
        result.phrased_by = "deterministic (fixed message)"

    # Overwrite the routing-only figure. Reporting a latency that excludes the
    # phrasing call understates the real number by seconds, which makes the
    # answer log useless for exactly the question you would ask it.
    result.latency_ms = int((time.perf_counter() - started) * 1000)

    if log:
        log_answer(
            question=question,
            route=result.route,
            grounding=result.grounding,
            retriever=result.retriever or None,
            top_score=result.top_score,
            phrased_by=result.phrased_by,
            latency_ms=result.latency_ms,
        )
    return result
