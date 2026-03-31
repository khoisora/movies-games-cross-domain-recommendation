# Makefile for MoviesGamesRecommender

.PHONY: help run stop backend frontend benchmark bench-all bench-parallel bench-aggregate clean setup \
        bench-mf bench-cmf bench-ncf bench-lightgcn bench-two_tower bench-deepfm bench-deepapf plots

PYTHON ?= python
SCRIPTS := ml/scripts
VENV ?= .venv
ACTIVATE = source $(VENV)/bin/activate &&

# Default target
help:
	@echo "MoviesGamesRecommender - Available commands:"
	@echo ""
	@echo "  make run             - Start the server (backend + frontend)"
	@echo "  make stop            - Stop the server"
	@echo "  make benchmark       - Train all 7 models IN PARALLEL, then aggregate results & plots"
	@echo "  make bench-parallel  - Run all benchmarks in parallel with real-time status"
	@echo "  make bench-all       - Train all 7 models in parallel (no aggregation)"
	@echo "  make bench-aggregate - Aggregate results from finished model runs into plots"
	@echo "  make bench-mf        - Train & benchmark MF only"
	@echo "  make bench-cmf       - Train & benchmark CMF only"
	@echo "  make bench-ncf       - Train & benchmark NCF only"
	@echo "  make bench-lightgcn  - Train & benchmark LightGCN only"
	@echo "  make bench-two_tower - Train & benchmark Two-Tower only"
	@echo "  make bench-deepfm    - Train & benchmark DeepFM only"
	@echo "  make bench-deepapf   - Train & benchmark DeepAPF only"
	@echo "  make plots           - Generate visualization plots from benchmark results"
	@echo "  make clean           - Clean build artifacts"
	@echo "  make setup           - Install Python dependencies"
	@echo ""

# ── Server (backend + frontend) ───────────────────────────────────────────────

run: backend frontend

backend:
	@pkill -f "uvicorn backend.app_sqlite:app" 2>/dev/null || true
	@sleep 1
	@echo "Starting backend on http://localhost:8000 ..."
	@$(VENV)/bin/python -m uvicorn backend.app_sqlite:app --reload --port 8000

frontend:
	@echo "Starting frontend on http://localhost:3000 ..."
	@cd frontend && npm run dev

stop:
	@echo "Stopping backend and frontend..."
	@pkill -f "uvicorn backend.app_sqlite:app" 2>/dev/null || true
	@pkill -f "next dev" 2>/dev/null || true
	@echo "Server processes stopped."

# ── Benchmark: individual models ──────────────────────────────────────────────

bench-mf:
	$(ACTIVATE) $(PYTHON) $(SCRIPTS)/bench_mf.py

bench-cmf:
	$(ACTIVATE) $(PYTHON) $(SCRIPTS)/bench_cmf.py

bench-ncf:
	$(ACTIVATE) $(PYTHON) $(SCRIPTS)/bench_ncf.py


bench-lightgcn:
	$(ACTIVATE) $(PYTHON) $(SCRIPTS)/bench_lightgcn.py

bench-two_tower:
	$(ACTIVATE) $(PYTHON) $(SCRIPTS)/bench_two_tower.py

bench-deepfm:
	$(ACTIVATE) $(PYTHON) $(SCRIPTS)/bench_deepfm.py


bench-deepapf:
	$(ACTIVATE) $(PYTHON) $(SCRIPTS)/bench_deepapf.py

# ── Benchmark: parallel runner with real-time status ─────────────────────────────

bench-parallel:
	@echo "🚀 Starting parallel benchmarks with real-time status..."
	$(ACTIVATE) $(PYTHON) $(SCRIPTS)/run_parallel_benchmarks.py

# ── Benchmark: all models in parallel ─────────────────────────────────────────
# Use: make bench-all -j7   (to run all 7 models in parallel)

bench-all: bench-mf bench-cmf bench-ncf bench-lightgcn bench-two_tower bench-deepfm bench-deepapf

# ── Benchmark: aggregate results + plots ──────────────────────────────────────
# Depends on bench-all so Make knows to wait for all models to finish first

bench-aggregate: bench-all
	$(ACTIVATE) $(PYTHON) $(SCRIPTS)/aggregate_benchmark.py

# ── Full pipeline: parallel train → aggregate ─────────────────────────────────
# Use: make benchmark -j7   (to run all 7 models in parallel, then aggregate)

benchmark: bench-aggregate

# ── Utilities ─────────────────────────────────────────────────────────────────

clean:
	@echo "Cleaning build artifacts..."
	@find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@rm -rf artifacts/results/*.json
	@echo "Clean complete."

plots:
	@echo "🎨 Generating visualization plots..."
	$(ACTIVATE) $(PYTHON) $(SCRIPTS)/generate_plots.py

setup:
	@echo "Installing Python dependencies..."
	@pip install -r requirements.txt
	@echo "Setup complete. Run 'make run' to start the server."
