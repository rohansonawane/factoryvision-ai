PYTHON ?= /opt/homebrew/bin/python3.11
UV ?= uv
ROOT := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
export PYTHONPATH := $(ROOT)src

.PHONY: setup data smoke train evaluate test lint typecheck serve ui docker-up docker-down benchmark docs

setup:
	$(UV) sync --python $(PYTHON) --extra dev --no-cache

data:
	$(UV) run python scripts/generate_toy_data.py --output data/toy --docs-samples docs/assets/data_samples

train:
	$(UV) run python scripts/train.py --config configs/local/smoke.yaml

evaluate:
	$(UV) run python scripts/evaluate.py --config configs/local/smoke.yaml

benchmark:
	$(UV) run python scripts/benchmark.py --config configs/local/smoke.yaml

docs:
	$(UV) run python scripts/sync_docs_from_artifacts.py

test:
	$(UV) run pytest tests -q

lint:
	$(UV) run ruff check src scripts tests
	$(UV) run ruff format --check src scripts tests

typecheck:
	$(UV) run mypy src/factoryvision

serve:
	$(UV) run uvicorn factoryvision.api.app:app --host 0.0.0.0 --port 8103

ui:
	cd dashboard && npm install && npm run dev -- --port 3103

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

smoke: setup data train evaluate benchmark test docs
	$(UV) run python scripts/collect_environment.py
	@echo "Smoke complete. See artifacts/metrics.json and artifacts/environment.json"
