PYTHON ?= python3.11
UV ?= uv
ROOT := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
TRAIN_CONFIG ?= configs/local/improved.yaml
GPU_CONFIG ?= configs/cuda/mvtec.yaml
CATEGORIES ?=
export PYTHONPATH := $(ROOT)src

.PHONY: setup data smoke train evaluate test lint typecheck serve ui docker-up docker-down benchmark docs
.PHONY: gpu-setup gpu-check gpu-data gpu-train gpu-eval gpu-serve

setup:
	$(UV) sync --python 3.11 --extra dev --no-cache

data:
	$(UV) run python scripts/generate_toy_data.py --output data/toy --docs-samples docs/assets/data_samples

train:
	$(UV) run python scripts/train.py --config $(TRAIN_CONFIG)

evaluate:
	$(UV) run python scripts/evaluate.py --config $(TRAIN_CONFIG)

benchmark:
	$(UV) run python scripts/benchmark.py --config $(TRAIN_CONFIG)

docs:
	$(UV) run python scripts/sync_docs_from_artifacts.py

test:
	$(UV) run pytest tests -q

lint:
	$(UV) run ruff check src scripts tests
	$(UV) run ruff format --check src scripts tests

typecheck:
	$(UV) run mypy src/factoryvision

ui-lint:
	cd dashboard && npm ci --ignore-scripts 2>/dev/null || npm install
	cd dashboard && npm run typecheck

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

gpu-setup:
	$(UV) sync --python 3.11 --extra dev --extra gpu
	@echo "If make gpu-check fails, install a CUDA torch wheel. See GPU_SETUP.md."

gpu-check:
	$(UV) run python scripts/check_gpu.py

gpu-data: gpu-check
	$(UV) run python scripts/download_data.py --dest data/mvtec --download --i-understand-license --extract $(if $(CATEGORIES),--categories $(CATEGORIES),)
	$(UV) run python scripts/prepare_mvtec.py --src data/mvtec --dst data/mvtec_prepared $(if $(CATEGORIES),--categories $(CATEGORIES),)

gpu-train: gpu-check
	$(UV) run python scripts/train.py --config $(GPU_CONFIG)

gpu-eval: gpu-check
	$(UV) run python scripts/evaluate.py --config $(GPU_CONFIG)
	$(UV) run python scripts/benchmark.py --config $(GPU_CONFIG)
	$(UV) run python scripts/sync_docs_from_artifacts.py --artifacts artifacts/gpu --no-readme-patch --output docs/GPU_MODEL_COMPARISON.md

gpu-serve: gpu-check
	ARTIFACTS_DIR=artifacts/gpu MODELS_DIR=artifacts/gpu/models FACTORYVISION_DEVICE=cuda \
		$(UV) run uvicorn factoryvision.api.app:app --host 0.0.0.0 --port 8103
