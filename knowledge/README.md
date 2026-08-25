# knowledge/

The RAG corpus. Plain Markdown, one file per source document, `##` headings
become chunk topics. `python -m app.ingest` reads this directory, chunks it,
stores the chunks with their `source` + `topic` metadata, and embeds them when a
key is present.

**What belongs here:** anything that answers *how* or *why* and changes rarely —
care instructions, toxicity, shipping policy, definitions.

**What must never come here:** prices, stock counts, availability, anything with
a status. That lives in the `plants` table and is reached through a typed tool.
Putting it here is the specific mistake this repo exists to argue against —
see [../docs/architecture.md](../docs/architecture.md).
