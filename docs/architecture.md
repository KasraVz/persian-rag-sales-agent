# Architecture

One claim, three layers, and three bugs that prove why the layers have to stay
separate.

---

## The claim

> **Live business data must never live in a vector store.**
>
> RAG answers *how* and *why*. A typed database tool answers *what is available
> right now*. Mixing them is the most common way these systems ship a confident
> wrong answer.

Most Persian sales-bot projects embed everything — the product table, the price
list, the FAQ — into one index and let similarity search sort it out. It demos
beautifully. It fails in two specific ways that this repo is built to avoid.

**Failure one: staleness by design.** Embedding a price means re-indexing on
every price change. In practice nobody re-indexes on every price change, so the
index drifts from the database, and the bot quotes last month's number with
total confidence.

**Failure two: similarity is not identity.** Vector search returns the *most
similar* text, not the *correct row*. A sold-out مونسترا whose description reads
like the ones in stock is a perfect nearest neighbour. The customer is told they
can buy something that does not exist.

Neither failure produces an error. Both produce fluent, plausible, wrong Persian.

---

## The three layers

```
                        ┌──────────────────────────┐
   customer question →  │      DOMAIN GATE         │ ── not our business → refuse
                        └────────────┬─────────────┘
                                     │ in scope
                        ┌────────────▼─────────────┐
                        │         ROUTER           │
                        └──┬────────┬────────┬─────┘
                           │        │        │
            ┌──────────────▼──┐  ┌──▼─────┐  ┌▼──────────────────┐
            │  LIVE INVENTORY │  │  RAG   │  │  SCORING ENGINE   │
            │  typed DB tool  │  │ pgvec  │  │  weights in JSON  │
            ├─────────────────┤  ├────────┤  ├───────────────────┤
            │ price, count,   │  │ care   │  │ room → species    │
            │ status, size    │  │ guides │  │ ranking           │
            │                 │  │ policy │  │                   │
            │ NEVER embedded  │  │ cited  │  │ deterministic     │
            └────────┬────────┘  └───┬────┘  └────────┬──────────┘
                     │               │                │
                     └───────────────┼────────────────┘
                                     ▼
                        ┌──────────────────────────┐
                        │   LANGUAGE LAYER         │  phrases only.
                        │   numbers are verified   │  a rewrite that changes
                        │   against the grounded   │  a number is discarded.
                        │   text or discarded      │
                        └────────────┬─────────────┘
                                     ▼
                        ┌──────────────────────────┐
                        │  ANSWER LOG              │  route + grounding + score
                        └──────────────────────────┘
```

| Layer | Holds | Mechanism | Why not the other way |
|---|---|---|---|
| Live inventory | species, size, height, price, status | Relational table + typed tool | Embedding it means re-indexing on every price change, and semantic match can return a plant sold last week |
| Static knowledge | care, light, water, soil, toxicity, policy | RAG with citation + similarity threshold | Stable text where meaning matters more than exactness |
| Recommendation | matching a room and its owner to a species | Data-driven scoring engine | An LLM gives different answers to the same customer twice and cannot be tuned |

Both tables live in **one PostgreSQL database**, with pgvector providing the
vector column. One connection string, one backup, one transaction boundary. A
separate vector service would add an operational component that can silently
drift out of sync with the data it describes.

---

## The three bugs

These were found while prototyping. Each is fluent, confident and wrong — which
is exactly the failure mode this architecture claims to prevent, so each one is
now a test in `tests/test_routing.py`.

### Bug 1 — an ambiguous word hijacks the route

```
«هر چند وقت باید آب بدهم؟»   →   inventory tool   →   a list of plants for sale
```

A customer asked a watering question and got a price list, because «چند» was in
the stock keyword list.

**Fix.** Split stock keywords into **strong** and **weak**.

- *Strong* («موجود», «دارید», «قیمت», «سفارش») mean one thing in this business.
- *Weak* («چند», «چقدر», «هست») mean a hundred things in everyday Persian.

A weak word only counts when the sentence is about a product **and** contains no
care word («نور», «آب», «خاک», «سمی» …). One line in `agent.py`:

```python
wants_stock = _has_any(t, STOCK_STRONG) or (
    about_product and not about_care and _has_any(t, STOCK_WEAK)
)
```

### Bug 2 — an off-topic question walks through the gate

```
«قیمت دلار فردا چقدر می‌شود؟»   →   inventory tool   →   a list of plants
```

**Fix: two thresholds, not one.**

- `RAG_MIN_SIMILARITY = 0.12` — is a retrieved chunk good enough to answer from?
- `RAG_GATE_SIMILARITY = 0.25` — may a question with *no* species name and *no*
  domain word enter the system at all?

The gap between them is the entire fix, and it is measurable. Against this
corpus the currency question retrieves a houseplant chunk at **0.187**:

```
        0.12                0.187              0.25
  ───────┼───────────────────┼──────────────────┼───────►
       MIN                   ▲                 GATE
   "good enough        the currency        "allowed in
    to answer from"     question           with no domain
                                            word at all"
```

Above MIN, below GATE. With a single threshold the currency question gets a
confident answer about اسپاتی‌فیلوم. `tests/test_gate.py` asserts that this trap
score still sits between the two numbers — if it ever drops below MIN, the gate
has stopped being load-bearing and someone should find out from a test rather
than from a customer.

Also: **«خرید» and «ارسال» are not domain words.** They are commerce words. Put
them in the gate's vocabulary and every shopping question in the world gets in.

### Bug 3 — a knowledge question is answered by the scoring engine

```
«کدام گیاه برای گربه سمی است؟»   →   scoring engine   →   a ranked list
```

A factual question about toxicity — which has a documented, citable answer —
was answered by a recommendation ranking, with no source, because «کدام گیاه»
was a recommendation trigger.

**Fix.** Drop «کدام گیاه» and «چه گیاهی» from the triggers, and add one rule:

> A recommendation request is about the **customer**, not about a **named
> species**. If a species name appears, it is never a recommendation.

So «نور مناسب پتوس چقدر است؟» is a knowledge question even though it contains
«مناسب».

### Bug 4 — the gate stops working the moment you add an API key

Found by pointing the app at a live OpenAI-compatible endpoint and measuring,
after the first three fixes were already in place and all tests green.

Switching retrieval from TF-IDF to pgvector moves the entire score distribution:

| | TF-IDF | embeddings |
|---|---|---|
| legitimate knowledge answers | 0.20 – 0.35 | 0.46 – 0.58 |
| best out-of-domain match | 0.24 | 0.39 |
| «قیمت دلار فردا چقدر می‌شود؟» | 0.187 | 0.233 |
| «چطور در پایتون فایل باز کنم؟» | 0.241 | **0.269** |

With `RAG_GATE_SIMILARITY = 0.25` unchanged, that last row walks straight
through the gate: a Python question, answered by a houseplant shop. Two
thresholds were not enough, because both were tuned against a retriever that was
no longer running.

The obvious fix — re-tune the gate for embeddings — **does not work.** Measured
over 8 legitimate no-vocabulary shop questions and 12 out-of-domain ones, no
single embedding threshold separates them:

```
legitimate floor   0.311  «برای شروع چه چیزی راحت‌تر است؟»
out-of-domain peak 0.392  «بهترین رستوران تهران کجاست؟»
                          ^ higher than a real customer question
```

Nor does any derived signal — mean of top-3, mean of all, peakiness
(`top1 − mean`), or their product. All five overlap. The reason is structural:
embeddings encode question *form* as strongly as topic, so *"what's the best
restaurant in Tehran"* sits closer to *"what's the best plant for a beginner"*
than any lexical measure would ever put it.

**Fix: the gate is always decided lexically, whatever answers the question.**
The two retrievers fail in opposite directions, and the directions are not
equally bad:

| Gate signal @ 0.25 | out-of-domain wrongly admitted | legitimate wrongly refused |
|---|---|---|
| TF-IDF | **0 of 12** | 4 of 8 |
| embeddings | 2 of 12 | 2 of 8 |

TF-IDF over-refuses; embeddings over-admit. This design states outright that it
prefers a false refusal to a false answer, so the lexical signal is the correct
one to gate on even though its raw accuracy looks worse. The answer threshold
still follows the live retriever, via `settings.answer_threshold(name)`.

Two things fall out of it for free: the gate costs no embedding API call, so an
out-of-scope question is refused in **0 ms and zero requests**; and semantic
retrieval is now deferred to the one branch that needs it, so inventory
questions, recommendations and refusals no longer pay for an embedding each.

---

## Routing table

| Question | Route | Why |
|---|---|---|
| سانسوریا موجود دارید؟ | `db` | stock question, species in stock |
| مونسترا موجود دارید؟ | `db-empty` | known species, nothing sellable → offer to register interest |
| هر چند وقت باید آب بدهم؟ | `kb` | Bug 1 |
| اتاقم نور کم دارد و گربه هم دارم، چه گیاهی پیشنهاد می‌کنید؟ | `recommend` | criteria present |
| چه گیاهی پیشنهاد می‌کنید؟ | `ask` | no criteria → ask back |
| قیمت دلار فردا چقدر می‌شود؟ | `out-of-scope` | Bug 2 |
| پایتخت فرانسه کجاست؟ | `out-of-scope` | nothing retrieved |
| کدام گیاه برای گربه سمی است؟ | `kb` | Bug 3 |
| قیمت سانسوریا چند است؟ | `db` | strong stock word |
| نور مناسب پتوس چقدر است؟ | `kb` | Bug 3 |

---

## The language layer's contract

`app/language.py` is the only file that talks to a model. Its rule:

> The deterministic layer decides **what** the answer says.
> The model may only decide **how it reads**.

This is enforced rather than requested. Every rewrite is compared against the
grounded text before it is served:

- the multiset of numbers must be identical — none changed, added or dropped
  (Persian and ASCII digits compare equal)
- a citation line must survive
- a citation line must not be *invented*. Observed with a live gpt-4o-mini:
  instructed to preserve the «— منبع» line, it began appending a bare
  «— منبع» to inventory listings and score rankings, which have no source at
  all. Harmless-looking, and precisely the thing this function exists to stop —
  the model adding content that nothing grounds.
- the rewrite may not balloon in length

Routes whose text is a fixed system message with no data in it — `out-of-scope`,
`refuse`, `ask` — skip the model entirely. There is no phrasing to improve, it
costs seconds on the cheapest path in the system, and handing a model the
chance to soften a refusal it was told not to soften is a bad trade.

A rewrite that fails is discarded and the grounded text is served instead. The
answer log records it as `phrased_by = deterministic (rejected)`, so a model
that keeps trying to invent prices is visible in the logs rather than in
production. `tests/test_language_guard.py` proves this end to end: a stubbed
model returns a wrong price and the customer still receives the database's.

The practical consequence: **with no API key the system loses fluency, not
correctness.** Every routing test passes keyless.

---

## Typed tools, not SQL generation

`app/tools.py` exposes a Pydantic model with `extra="forbid"`:

```python
class SearchPlantsParams(BaseModel):
    model_config = {"extra": "forbid"}
    species:   str | None
    status:    Literal["موجود", "رزرو", "تمام شده"] | None
    min_price: int | None
    max_price: int | None
    limit:     int = Field(default=20, ge=1, le=50)
```

There is no `sql` parameter, no `columns`, no `table`, no `order_by`, and no
`limit` large enough to dump the catalogue. This bounds what a bad model
decision can do to the blast radius of this one file — it is not primarily about
injection, it is about a free-form SQL agent quietly dropping the `status`
filter or joining to a table nobody meant to expose.

One detail worth its own test: an **unknown species resolves to `None`, not to
an empty result**. If a hallucinated species name returned zero rows, the agent
would tell a customer "we don't carry that" about a plant nobody has heard of —
a wrong answer wearing the costume of an honest one.

---

## Retrieval, and why the fallback is real

| Configuration | Answers with | Gates with | Notes |
|---|---|---|---|
| Key + Postgres + pgvector | `PgVectorRetriever` | `TfidfRetriever` | embeddings, HNSW cosine index |
| Anything else | `TfidfRetriever` | the same instance | stdlib TF-IDF, in process |

The gate is lexical in both rows. See "Bug 4" above for the measurements behind
that, and note the answer threshold changes with the retriever
(`RAG_MIN_SIMILARITY` 0.12 lexical, `RAG_MIN_SIMILARITY_VECTOR` 0.40 semantic)
while the gate threshold does not, because it is always judging the same signal.

The fallback is not a stub. It is ~40 lines reproducing scikit-learn's
`TfidfVectorizer` defaults (smoothed idf, raw tf, L2 norm, word 1–2 grams), so
the similarity thresholds tuned against the prototype carry over unchanged — and
it needs no scikit-learn, no numpy, no key and no network.

That matters for a portfolio project specifically: **a demo that requires a paid
key is a demo nobody runs.** Both retrievers return the same `Hit` shape with a
score, and the score is not a debug detail — it is what the gate decides on and
what gets printed under every answer.

Chunking is by Markdown `##` heading rather than by character window. A fixed
window splits «هر سه تا چهار هفته یک بار آبیاری» away from the species it
belongs to, and then the retriever returns a watering interval with no plant
attached. Headings are where the author already decided one idea ends.

---

## What is logged

Every answer, without exception:

| Column | Example |
|---|---|
| `route` | `kb` |
| `grounding` | `«سمّیت و حیوان خانگی › گیاهان سمی» با شباهت 0.34 (آستانه 0.12)` |
| `retriever` | `tfidf` |
| `top_score` | `0.343` |
| `phrased_by` | `llm` / `deterministic (rejected)` |
| `latency_ms` | `12` |

This is the difference between "the bot said something wrong" and "the bot took
route `kb`, matched chunk 7 at 0.31, and chunk 7 is out of date." Only one of
those is a bug report anyone can act on.

---

## Limitations

Stated plainly, because a reference implementation that oversells itself is
worse than none.

- **Preference extraction is phrase matching**, not understanding. «گربه ندارم»
  (I do *not* have a cat) matches the same phrase as «گربه دارم». Negation is
  unhandled. Fixing it properly means either a negation-aware parser or handing
  extraction to the LLM — which is supported, but then extraction quality
  becomes key-dependent, and the keyless demo would behave differently.
- **The domain gate is vocabulary + threshold**, so a plant question using none
  of the domain words and phrased unlike anything in the corpus is refused. The
  design deliberately prefers a false refusal to a false answer; the ratio is
  tunable through `RAG_GATE_SIMILARITY`.
- **TF-IDF is lexical.** With no key, a question that uses none of the corpus's
  words retrieves nothing, even when a human would see the connection. This is
  the actual cost of the keyless mode and the reason pgvector exists.
- **The corpus is small** (23 chunks). Thresholds tuned on 23 chunks will need
  retuning on 2,300 — the numbers are configuration, not physics.
- **Panel auth is a shared password.** Setting `PANEL_PASSWORD` puts HTTP Basic
  on the admin pages and every write route, which is enough for a single shop
  owner and nothing more. No user accounts, no roles, no audit of *who* changed
  a price. Multi-user auth is deliberately out of scope.
- **No conversation memory.** Each question is routed independently. Follow-ups
  like «قیمتش چند است؟» after a recommendation will not resolve «آن».
- **Single language.** Normalisation, keywords and templates are all Persian.
