# Convenience targets. Everything here is a one-liner you could type yourself —
# see README.md for the raw commands.
.DEFAULT_GOAL := help
PY := .venv/bin/python

.PHONY: help venv install db seed run test lint clean check-key fresh

help:  ## show this help
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | sed 's/:.*## /\t/' | expand -t22

venv:  ## create the virtualenv
	python3 -m venv .venv && $(PY) -m pip install -q --upgrade pip

install: venv  ## install dependencies
	$(PY) -m pip install -r requirements-dev.txt

db:  ## start PostgreSQL + pgvector
	docker compose up -d --wait
	@printf 'postgres ready\n'

seed:  ## create schema, load demo data, ingest knowledge/
	$(PY) -m app.seed

run:  ## start the app on http://localhost:8000
	$(PY) -m uvicorn app.main:app --reload --port 8000

test:  ## run the test suite
	$(PY) -m pytest -q

check-key:  ## probe the configured LLM endpoint (works with OpenAI, GapGPT, ...)
	$(PY) scripts/check_key.py

fresh: db seed  ## start postgres, then reseed from scratch
	$(PY) -m app.seed --reset

clean:  ## remove local database, uploads and caches
	rm -f data/*.db
	find data/uploads -type f ! -name .gitkeep -delete
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache
