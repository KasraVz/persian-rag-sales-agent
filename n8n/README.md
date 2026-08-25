# n8n layer

`workflow.json` is importable as-is: **n8n → Workflows → Import from File**, or
from the CLI (below). Verified end to end on **n8n 2.35.7**: all three branches
execute, the lead-capture branch writes a real row, and the refusal branch sets
`escalate_to_human`.

Two things in this file exist because importing it the first time did not work,
and both are easy to trip over again:

- **It carries a top-level `id`.** The UI import generates one; `n8n
  import:workflow` writes it straight into `workflow_entity.id` and fails with
  `SQLITE_CONSTRAINT: NOT NULL constraint failed` without it.
- **The URLs are hardcoded, not built from `$env`.** n8n denies env access
  inside node expressions by default
  (`N8N_BLOCK_ENV_ACCESS_IN_NODE` defaults to true), and the failure is silent:
  the HTTP node returns nothing and the webhook answers **200 with an empty
  body**. `docker-compose.yml` sets the flag to `false` so `AGENT_BASE_URL`
  works if you want it, but the shipped file does not depend on that.

## What it does

```
POST /webhook/plant-advisor  {"q": "..."}
        │
        ▼
  HTTP → FastAPI  POST /api/chat
        │
        ▼
     Switch on the route the agent reported
        ├── db-empty      → POST /api/lead, then reply  (capture, don't invent)
        ├── out-of-scope  → reply with escalate_to_human = true
        └── everything else → reply
```

## What it deliberately does *not* do

No prompt lives here. No routing logic, no retrieval, no keyword list, no
similarity threshold. Every decision of substance happens inside the FastAPI
service and is covered by `tests/`.

That split is the point. Logic in a visual workflow is logic you cannot unit
test, cannot review in a diff, and cannot reason about six months later. n8n is
excellent at what it is for — connecting a webhook to an HTTP service to a
Telegram node to a Google Sheet — and that is all it does here.

This is also why `/api/chat` returns `route` and `grounding` alongside `text`:
an orchestrator has to be able to *branch* on what the agent decided, and a
human reviewing an escalation needs to see what the answer stood on.

## Running it

```bash
docker compose --profile n8n up -d           # n8n on http://localhost:5678
python -m uvicorn app.main:app --port 8000   # the agent, on the host
```

Import and activate without touching the UI:

```bash
docker cp n8n/workflow.json ragagent-n8n:/tmp/workflow.json
docker compose exec -T n8n n8n import:workflow --input=/tmp/workflow.json
docker compose exec -T n8n n8n update:workflow --id=ragagent-plant-advisor --active=true
docker compose restart n8n     # required: activation only takes effect on restart
```

n8n runs in a container and the agent runs on the host, so the workflow reaches
it at `http://host.docker.internal:8000`. Override with the `AGENT_BASE_URL`
environment variable (already set in `docker-compose.yml`).

On Linux, `host.docker.internal` needs an explicit mapping — add this to the
`n8n` service in `docker-compose.yml`:

```yaml
    extra_hosts:
      - "host.docker.internal:host-gateway"
```

## Testing the webhook

```bash
curl -s -X POST http://localhost:5678/webhook/plant-advisor \
  -H 'Content-Type: application/json' \
  -d '{"q":"مونسترا موجود دارید؟"}' | jq
```

Expected, and verified:

```json
{ "reply": "متأسفانه در حال حاضر مونسترا موجود نیست…",
  "route": "db-empty",
  "lead_registered": true,
  "grounding": "کوئری اجرا شد و صفر ردیف برگرداند — پاسخ ساختگی تولید نشد" }
```

…with a matching row at <http://localhost:8000/leads>.

The out-of-scope case — `{"q":"قیمت دلار فردا چقدر می‌شود؟"}` — comes back with
`escalate_to_human: true` and the gate's reasoning in `grounding`, rather than a
confident answer about houseplants.

**If the webhook returns 200 with an empty body,** the workflow ran but a node
produced nothing. Check `docker compose logs n8n` for `access to env vars
denied` — that is the `$env` problem described at the top.
