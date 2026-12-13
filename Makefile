PY ?= .venv/bin/python
export PYTHONPATH := src
export MLFLOW_DISABLE_AGENT_HINT := 1

setup:            ## create venv + install
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
train:            ## simulate months 1-2, train, register champion
	$(PY) -m fraud.pipeline train
monitor:          ## month 3 (fraud tactics change): drift + decay check, retrain, gate, promote
	$(PY) -m fraud.pipeline monitor
serve:            ## FastAPI scoring service on :8000
	$(PY) -m uvicorn fraud.serve:app --port 8000
bench:            ## latency benchmark of /score
	$(PY) scripts/benchmark_api.py
ui:               ## MLflow UI (runs, metrics, model registry)
	.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
test:
	$(PY) -m pytest -q
all: train monitor bench test
