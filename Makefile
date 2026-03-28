# Makefile for MoviesGamesRecommender

.PHONY: help run stop benchmark bench-all bench-aggregate clean setup \
        bench-mf bench-cmf bench-ncf bench-emcdr bench-lightgcn bench-bi_tgcf

PYTHON ?= python
SCRIPTS := ml/scripts

# Default target
help:
	@echo "MoviesGamesRecommender - Available commands:"
	@echo ""
	@echo "  make run             - Start the server (backend + frontend)"
	@echo "  make stop            - Stop the server"
	@echo "  make benchmark       - Train all 6 models IN PARALLEL, then aggregate results & plots"
	@echo "  make bench-all       - Train all 6 models in parallel (no aggregation)"
	@echo "  make bench-aggregate - Aggregate results from finished model runs into plots"
	@echo "  make bench-mf        - Train & benchmark MF only"
	@echo "  make bench-cmf       - Train & benchmark CMF only"
	@echo "  make bench-ncf       - Train & benchmark NCF only"
	@echo "  make bench-emcdr     - Train & benchmark EMCDR only"
	@echo "  make bench-lightgcn  - Train & benchmark LightGCN only"
	@echo "  make bench-bi_tgcf   - Train & benchmark Bi-TGCF only"
	@echo "  make clean           - Clean build artifacts"
	@echo "  make setup           - Install Python dependencies"
	@echo ""

# ── Server ────────────────────────────────────────────────────────────────────

run:
	@pkill -f "uvicorn backend.demo.main" 2>/dev/null || true
	@sleep 1
	@echo "Starting server on http://localhost:8000 ..."
	@uvicorn backend.demo.main:app --reload --port 8000

stop:
	@pkill -f "uvicorn backend.demo.main" 2>/dev/null || true
	@echo "Server stopped."

# ── Benchmark: individual models ──────────────────────────────────────────────

bench-mf:
	$(PYTHON) $(SCRIPTS)/bench_mf.py

bench-cmf:
	$(PYTHON) $(SCRIPTS)/bench_cmf.py

bench-ncf:
	$(PYTHON) $(SCRIPTS)/bench_ncf.py

bench-emcdr:
	$(PYTHON) $(SCRIPTS)/bench_emcdr.py

bench-lightgcn:
	$(PYTHON) $(SCRIPTS)/bench_lightgcn.py

bench-bi_tgcf:
	$(PYTHON) $(SCRIPTS)/bench_bi_tgcf.py

# ── Benchmark: all models in parallel ─────────────────────────────────────────
# Use: make bench-all -j6   (to run all 6 models in parallel)

bench-all: bench-mf bench-cmf bench-ncf bench-emcdr bench-lightgcn bench-bi_tgcf

# ── Benchmark: aggregate results + plots ──────────────────────────────────────
# Depends on bench-all so Make knows to wait for all models to finish first

bench-aggregate: bench-all
	$(PYTHON) $(SCRIPTS)/aggregate_benchmark.py

# ── Full pipeline: parallel train → aggregate ─────────────────────────────────
# Use: make benchmark -j6   (to run all 6 models in parallel, then aggregate)

benchmark: bench-aggregate

# ── Utilities ─────────────────────────────────────────────────────────────────

clean:
	@echo "Cleaning build artifacts..."
	@find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@rm -rf artifacts/results/*.json
	@echo "Clean complete."

setup:
	@echo "Installing Python dependencies..."
	@pip install -r requirements.txt
	@echo "Setup complete. Run 'make run' to start the server."
