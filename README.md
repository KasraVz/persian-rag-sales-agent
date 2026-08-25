# Persian RAG Sales Agent

A reference implementation of a Persian-language AI sales assistant, built
around a single architectural argument:

> **Live business data must never live in a vector store.**
>
> RAG answers *how* and *why*. A typed database tool answers *what is available
> right now*. Mixing them is the most common way these systems ship a confident
> wrong answer.

The demo domain is an invented indoor-plant shop — live stock with prices and
availability, plus a body of care knowledge. It runs with **no API key**, on
one command.

![The demo playing: seven questions, six routes, ending on two refusals](docs/img/demo.gif)

Every answer prints the layer that produced it and what it stood on. The last
two exchanges are the point of the project: asked for tomorrow's dollar price
and the capital of France, it **refuses both** rather than confidently answering
with houseplant data — and says why, with the score and the threshold it failed.

*(Recorded from the running app by `scripts/make_gif.py`, which drives the same
`?demo=fast` autoplay you can click yourself.)*

---

## Quick start

```bash
git clone <this repo> && cd persian-rag-sales-agent
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
docker compose up -d --wait          # PostgreSQL + pgvector on :5433
.venv/bin/python -m app.seed         # schema + demo data + knowledge ingest
.venv/bin/python -m uvicorn app.main:app --port 8000
```

Open <http://localhost:8000> and press **▶ اجرای دموی کامل** to watch the whole
routing table play out.

No Docker? Skip the `docker compose` line. With `DATABASE_URL` blank the app
uses SQLite and tells you so in the startup banner — every routing test passes
either way.

No API key? That is the default, and it is a supported mode, not a degraded one.
See [Running without a key](#running-without-a-key).

```bash
.venv/bin/python -m pytest           # 76 passed
```

(`requirements-dev.txt` is `requirements.txt` plus pytest. For a runtime-only
install, use `requirements.txt`.)

No key and no network are needed for any of them. Seven of the 76 exercise the
pgvector query path and skip automatically if PostgreSQL is not running
(`69 passed, 7 skipped`), so the suite is green either way.

`make help` lists shortcuts for all of the above.

---

## What it does

Six routes, chosen deterministically before any language model is involved:

| Question | Route | What answers it |
|---|---|---|
| سانسوریا موجود دارید؟ | `db` | typed SQL tool — price read from the row |
| مونسترا موجود دارید؟ | `db-empty` | says so, offers to register interest |
| هر چند وقت باید آب بدهم؟ | `kb` | RAG, with source and score printed |
| کدام گیاه برای گربه سمی است؟ | `kb` | RAG — a factual question, so it must cite |
| اتاقم نور کم دارد و گربه دارم… | `recommend` | scoring engine, weights in a JSON file |
| چه گیاهی پیشنهاد می‌کنید؟ | `ask` | asks back rather than guessing |
| قیمت دلار فردا چقدر می‌شود؟ | `out-of-scope` | **refuses** |
| پایتخت فرانسه کجاست؟ | `out-of-scope` | **refuses** |

All ten rows of the routing table are assertions in
[`tests/test_routing.py`](tests/test_routing.py). Nothing in this README is a
claim the test suite does not check.

---

## The three layers

| Layer | Holds | Mechanism | Why not the other way |
|---|---|---|---|
| **Live inventory** | species, size, price, status | relational table + typed tool | embedding it means re-indexing on every price change, and semantic match can return a plant sold last week |
| **Static knowledge** | care, light, water, toxicity, policy | RAG with citation + threshold | stable text where meaning matters more than exactness |
| **Recommendation** | matching a room to a species | data-driven scoring engine | an LLM gives different answers to the same customer twice, and cannot be tuned |

Both tables live in **one PostgreSQL database**, with pgvector supplying the
vector column. One connection string, one backup, one transaction boundary — no
separate vector service to drift out of sync with the data it describes.

Full reasoning, with diagrams: [`docs/architecture.md`](docs/architecture.md).

---

## Three bugs this design exists to prevent

Each was a real misroute during prototyping. Each is now a test.

**1 — an ambiguous word hijacks the route.** «هر چند وقت باید آب بدهم؟» went to
the inventory tool and returned a price list, because «چند» was a stock keyword.
*Fixed* by splitting stock keywords into strong and weak, where a weak word only
counts if the sentence is about a product **and** contains no care word.

**2 — an off-topic question walks through the gate.** «قیمت دلار فردا چقدر
می‌شود؟» got a houseplant answer. *Fixed* with **two thresholds instead of one:**

```
        0.12                0.187              0.25
  ───────┼───────────────────┼──────────────────┼───────►
    RAG_MIN_SIMILARITY       ▲          RAG_GATE_SIMILARITY
   "good enough to      the currency     "allowed in with no
    answer from"         question         domain word at all"
```

Against this corpus the currency question really does retrieve a plant chunk at
**0.187** — above the answer threshold, below the gate. With one threshold it
gets answered. [`tests/test_gate.py`](tests/test_gate.py) asserts the trap score
still sits between the two numbers.

**3 — a knowledge question answered by the scoring engine.** «کدام گیاه برای
گربه سمی است؟» returned a ranking with no source. *Fixed* by dropping «کدام
گیاه» from the recommendation triggers and adding one rule: a recommendation is
about the **customer**, not a **named species**.

**4 — the gate stopped working the moment a real API key was added.** Found by
measuring against a live endpoint after the first three fixes were in and every
test was green. Embeddings move the whole score distribution, so the tuned gate
went blind:

| | TF-IDF | embeddings |
|---|---|---|
| «چطور در پایتون فایل باز کنم؟» | 0.241 → refused | **0.269 → admitted** |
| best out-of-domain match | 0.24 | 0.39 |
| legitimate answers | 0.20–0.35 | 0.46–0.58 |

Re-tuning cannot fix it: across 8 legitimate and 12 out-of-domain questions, **no
embedding threshold separates them** — «بهترین رستوران تهران کجاست؟» (0.392)
outscores the real customer question «برای شروع چه چیزی راحت‌تر است؟» (0.311).
Embeddings encode question *form* as much as topic. *Fixed* by gating
**lexically whatever answers the question**, because the two retrievers fail in
opposite directions and only one direction is acceptable:

| Gate signal @ 0.25 | out-of-domain wrongly admitted | legitimate wrongly refused |
|---|---|---|
| TF-IDF | **0 of 12** | 4 of 8 |
| embeddings | 2 of 12 | 2 of 8 |

Free side effects: a refusal now costs **0 ms and zero API requests**, and
semantic retrieval is deferred to the one route that needs it — so stock
questions, recommendations and refusals stop paying for an embedding each.

The `/why` page explains all three inside the running app:

![The architecture page](docs/img/why.png)

---

## The language model's job

`app/language.py` is the only file that talks to a model — two plain HTTP calls,
no vendor SDK. Its contract:

> The deterministic layer decides **what** the answer says.
> The model may only decide **how it reads**.

This is enforced, not requested in a prompt. Every rewrite is checked against
the grounded text before it is served: the numbers must be identical (Persian
and ASCII digits compare equal), any citation line must survive, and the text
may not balloon. A rewrite that fails is **discarded** and the grounded text is
served instead, recorded in the answer log as `phrased_by = deterministic
(rejected)`.

[`tests/test_language_guard.py`](tests/test_language_guard.py) proves it end to
end: a stubbed model returns a wrong price and the customer still receives the
database's price.

### Running without a key

| | With a key | Without |
|---|---|---|
| Routing | identical | identical |
| Inventory answers | identical | identical |
| Scoring | identical | identical |
| Refusals | identical | identical |
| Retrieval | pgvector embeddings | stdlib TF-IDF |
| Wording | phrased by the model | deterministic templates |

**You lose fluency, not correctness.** That matters for a demo specifically: a
portfolio project that needs a paid key to run is a portfolio project nobody
runs. The TF-IDF fallback is not a stub — it is ~40 lines reproducing
scikit-learn's `TfidfVectorizer` defaults, so the tuned thresholds carry over,
with no scikit-learn, no numpy and no network.

### Using a key

Any OpenAI-compatible endpoint works, because the base URL is configuration:

```bash
# .env
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.openai.com/v1     # or any compatible provider
```

Check what your endpoint can actually do before trusting it:

```bash
.venv/bin/python scripts/check_key.py
```

It probes `/chat/completions` and `/embeddings` separately and reports the
embedding dimension, because "OpenAI-compatible" is a spectrum — plenty of
proxies serve chat perfectly and no embeddings at all. The app handles that
case: the model phrases, retrieval stays on TF-IDF.

Then build the vectors and restart:

```bash
.venv/bin/python -m app.ingest      # embeds knowledge/ into pgvector
```

Verified working end to end against **GapGPT** (`https://api.gapgpt.app/v1`) with
`gpt-4o-mini` and `text-embedding-3-small` at 1536 dimensions: all 23 chunks
embedded, all ten routing cases correct, all 12 out-of-domain probes refused.

---

## Typed tools, not SQL generation

The model never writes SQL. It fills in a validated parameter object:

```python
class SearchPlantsParams(BaseModel):
    model_config = {"extra": "forbid"}
    species:   str | None
    status:    Literal["موجود", "رزرو", "تمام شده"] | None
    min_price: int | None
    max_price: int | None
    limit:     int = Field(default=20, ge=1, le=50)
```

No `sql`, no `columns`, no `table`, no unbounded `limit`. This is less about
injection than about what a free-form SQL agent does by accident — quietly
dropping the `status` filter, or joining to a table nobody meant to expose. The
blast radius of a bad model decision is bounded by one file.

One detail with its own test: an **unknown species resolves to "no filter", not
to an empty result.** If a hallucinated name returned zero rows, the agent would
tell a customer "we don't carry that" about a plant nobody has heard of — a
wrong answer wearing the costume of an honest one.

---

## The admin panel

Server-rendered Jinja2, Persian RTL, usable on a phone by someone
non-technical. List, add, edit, one-tap status change, photo upload.

![The inventory panel](docs/img/panel.png)

Worth noticing what does *not* happen when a status changes: no re-indexing, no
re-embedding, no cache to invalidate. The next question reads the row. That is
the practical payoff of keeping live data out of RAG, and
`test_panel_status_change_is_visible_to_the_agent_immediately` asserts it.

Set `PANEL_PASSWORD` in `.env` to put HTTP Basic on the admin pages and every
write route. The chat stays public.

---

## Every answer is traceable

![The answer log](docs/img/log.png)

| Column | Example |
|---|---|
| `route` | `kb` |
| `grounding` | `«سمّیت و حیوان خانگی › گیاهان سمی» با شباهت 0.34 (آستانه 0.12)` |
| `retriever` | `tfidf` / `pgvector` |
| `top_score` | `0.343` |
| `phrased_by` | `llm` / `deterministic (rejected)` |
| `latency_ms` | `12` |

This is the difference between "the bot said something wrong" and "the bot took
route `kb`, matched chunk 7 at 0.31, and chunk 7 is out of date." Only one of
those is a bug report anyone can act on.

---

## n8n

[`n8n/workflow.json`](n8n/workflow.json) is importable as-is, and verified
running on n8n 2.35.7 — not just structurally valid. It calls `/api/chat` and
branches on the route: `db-empty` captures a lead (a real row lands in the
database), `out-of-scope` sets `escalate_to_human`.

No prompt, no routing logic, no threshold lives in n8n. Logic in a visual
workflow cannot be unit tested, reviewed in a diff, or reasoned about later. n8n
connects a webhook to an HTTP service — that is all it does here, and that is
what it is good at. See [`n8n/README.md`](n8n/README.md).

```bash
docker compose --profile n8n up -d   # n8n on :5678
```

---

## Layout

```
app/
  agent.py       domain gate → router → tool / RAG / scoring / refuse
  tools.py       typed DB tools, Pydantic-validated, no free-form SQL
  retrieval.py   pgvector retriever + stdlib TF-IDF fallback
  scoring.py     recommendation engine, weights in app/data/species.json
  language.py    the ONLY place a model is called, with the fact guard
  models.py      SQLAlchemy models
  ingest.py      knowledge/*.md → chunks → embeddings
  seed.py        one command to a working demo
  data/          species.json, routing.json, inventory_seed.json
knowledge/       the RAG corpus, Markdown, chunked by heading
panel/           Jinja2 templates + CSS, Persian RTL
n8n/             importable workflow
tests/           88 tests: routing, gate, tools, language guard, API, pgvector,
                 thresholds + gate signal
docs/            architecture.md — the full argument
scripts/         check_key.py, make_gif.py, screenshots.sh
```

## Configuration

Every variable is optional. See [`.env.example`](.env.example).

| Variable | Default | Effect |
|---|---|---|
| `OPENAI_API_KEY` | *(blank)* | blank → TF-IDF + deterministic phrasing |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | any compatible endpoint |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | |
| `EMBEDDING_DIM` | `1536` | must match your provider |
| `DATABASE_URL` | *(blank)* | blank → SQLite; set → PostgreSQL |
| `DB_FALLBACK` | `1` | `0` → fail instead of falling back to SQLite |
| `RAG_MIN_SIMILARITY` | `0.12` | answer threshold, TF-IDF |
| `RAG_MIN_SIMILARITY_VECTOR` | `0.40` | answer threshold, pgvector — a different scale entirely |
| `RAG_GATE_SIMILARITY` | `0.25` | gate; always judged lexically, see bug 4 |
| `PANEL_PASSWORD` | *(blank)* | blank → panel open |

## Limitations

An honest list. A reference implementation that oversells itself is worse than
none — the long version is in [`docs/architecture.md`](docs/architecture.md).

- **Preference extraction is phrase matching.** «گربه ندارم» (I do *not* have a
  cat) matches the same phrase as «گربه دارم». Negation is unhandled.
- **The domain gate is vocabulary + threshold.** A plant question using none of
  the domain words and phrased unlike anything in the corpus gets refused. The
  design prefers a false refusal to a false answer; that ratio is tunable.
- **TF-IDF is lexical.** Without a key, a question sharing no words with the
  corpus retrieves nothing even when a human sees the connection. That is the
  real cost of the keyless mode, and why pgvector exists.
- **The lexical gate refuses roughly half of legitimate no-vocabulary
  questions** — measured, 4 of 8. They are refused politely rather than answered
  wrongly, which is the stated preference, but it is a real cost. The honest way
  to reduce it is widening `domain_words`, not lowering the gate.
- **The corpus is 23 chunks.** Thresholds tuned on 23 will need retuning on
  2,300. These numbers are configuration, not physics.
- **No conversation memory.** Each question routes independently; «قیمتش چند
  است؟» after a recommendation will not resolve «آن».
- **Panel auth is one shared password.** No accounts, no roles.
- **Persian only.** Normalisation, keywords and templates are all Persian.

## License

MIT — see [LICENSE](LICENSE).
