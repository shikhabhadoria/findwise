.PHONY: install ingest precompute run test lint docker-build docker-up docker-down benchmark

PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest

install:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -e ".[dev]"

ingest:
	$(PYTHON) scripts/ingest_dataset.py

precompute:
	$(PYTHON) scripts/precompute_embeddings.py --limit 60

run:
	.venv/bin/uvicorn findwise.api.main:app --host 0.0.0.0 --port 6060 --reload

test:
	$(PYTEST)

benchmark:
	$(PYTHON) scripts/benchmark_retrieval.py --samples 100

docker-build:
	docker compose build

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down
