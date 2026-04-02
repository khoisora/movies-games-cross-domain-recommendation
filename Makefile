# Makefile for MoviesGamesRecommender

PYTHON     ?= python
BENCH_DIR  := ml/scripts/benchmarks
LOG_DIR    := logs/benchmark
VENV       ?= .venv

# ── helpers ───────────────────────────────────────────────────────────────────

# Create log directory on demand
$(LOG_DIR):
	@mkdir -p $(LOG_DIR)

.PHONY: help run stop backend frontend clean setup encode-sbert plots

# ── Default target ────────────────────────────────────────────────────────────
help:
	@echo "MoviesGamesRecommender - Available commands:"
	@echo ""
	@echo "Server"
	@echo "  make run                  Start backend + frontend"
	@echo "  make stop                 Stop all server processes"
	@echo ""
	@echo "Single-domain benchmarks  (add -jN for N parallel jobs)"
	@echo "  make bench-single-game    All single-domain models, target=game"
	@echo "  make bench-single-movie   All single-domain models, target=movie"
	@echo "  make bench-single         Both game and movie in parallel"
	@echo ""
	@echo "Cross-domain benchmarks   (add -jN for parallel)"
	@echo "  make bench-cross          All cross-domain models (game target)"
	@echo ""
	@echo "Combined"
	@echo "  make bench-all            Single (both domains) + cross, fully parallel"
	@echo ""
	@echo "Individual models"
	@echo "  make bench-mf-bpr         DOMAIN=game|movie"
	@echo "  make bench-mf-explicit    DOMAIN=game|movie"
	@echo "  make bench-ncf            DOMAIN=game|movie"
	@echo "  make bench-lightgcn       DOMAIN=game|movie"
	@echo "  make bench-deepfm         DOMAIN=game|movie"
	@echo "  make bench-sbert          DOMAIN=game|movie"
	@echo "  make bench-bi-tgcf        (cross-domain only)"
	@echo "  make bench-deepapf        (cross-domain only)"
	@echo "  make bench-cmf            (cross-domain only)"
	@echo ""
	@echo "Utilities"
	@echo "  make encode-sbert         Encode items only (no eval)"
	@echo "  make plots                Regenerate result plots"
	@echo "  make clean                Remove __pycache__ and result JSONs"
	@echo "  make setup                Install Python dependencies"
	@echo ""

# ── Server ────────────────────────────────────────────────────────────────────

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
	@echo "Done."

# ── Single-domain models ──────────────────────────────────────────────────────
# Each target accepts an optional DOMAIN=game|movie override (default: game).

DOMAIN ?= game

.PHONY: bench-mf-bpr bench-mf-explicit bench-ncf bench-lightgcn bench-deepfm bench-sbert

bench-mf-bpr: $(LOG_DIR)
	@echo "[mf-bpr] domain=$(DOMAIN) — logs: $(LOG_DIR)/mf_bpr_$(DOMAIN).log"
	@$(PYTHON) $(BENCH_DIR)/bench_mf_bpr.py --domain $(DOMAIN) \
		2>&1 | tee $(LOG_DIR)/mf_bpr_$(DOMAIN).log

bench-mf-explicit: $(LOG_DIR)
	@echo "[mf-explicit] domain=$(DOMAIN) — logs: $(LOG_DIR)/mf_explicit_$(DOMAIN).log"
	@$(PYTHON) $(BENCH_DIR)/bench_mf_explicit.py --domain $(DOMAIN) \
		2>&1 | tee $(LOG_DIR)/mf_explicit_$(DOMAIN).log

bench-ncf: $(LOG_DIR)
	@echo "[ncf] domain=$(DOMAIN) — logs: $(LOG_DIR)/ncf_$(DOMAIN).log"
	@$(PYTHON) $(BENCH_DIR)/bench_ncf.py --domain $(DOMAIN) \
		2>&1 | tee $(LOG_DIR)/ncf_$(DOMAIN).log

bench-lightgcn: $(LOG_DIR)
	@echo "[lightgcn] domain=$(DOMAIN) — logs: $(LOG_DIR)/lightgcn_$(DOMAIN).log"
	@$(PYTHON) $(BENCH_DIR)/bench_lightgcn.py --domain $(DOMAIN) \
		2>&1 | tee $(LOG_DIR)/lightgcn_$(DOMAIN).log

bench-deepfm: $(LOG_DIR)
	@echo "[deepfm] domain=$(DOMAIN) — logs: $(LOG_DIR)/deepfm_$(DOMAIN).log"
	@$(PYTHON) $(BENCH_DIR)/bench_deepfm.py --domain $(DOMAIN) \
		2>&1 | tee $(LOG_DIR)/deepfm_$(DOMAIN).log

bench-sbert: $(LOG_DIR)
	@echo "[sbert] domain=$(DOMAIN) — logs: $(LOG_DIR)/sbert_$(DOMAIN).log"
	@$(PYTHON) $(BENCH_DIR)/bench_sbert.py --domain $(DOMAIN) \
		2>&1 | tee $(LOG_DIR)/sbert_$(DOMAIN).log

# ── Single-domain: parallel group targets ────────────────────────────────────
# Run with: make bench-single-game -j6   (6 models in parallel)

.PHONY: bench-single-game bench-single-movie bench-single

# game variants — each sub-target forces DOMAIN=game for that invocation
bench-mf-bpr-game:      ; @$(MAKE) bench-mf-bpr      DOMAIN=game
bench-mf-explicit-game: ; @$(MAKE) bench-mf-explicit  DOMAIN=game
bench-ncf-game:         ; @$(MAKE) bench-ncf          DOMAIN=game
bench-lightgcn-game:    ; @$(MAKE) bench-lightgcn     DOMAIN=game
bench-deepfm-game:      ; @$(MAKE) bench-deepfm       DOMAIN=game
bench-sbert-game:       ; @$(MAKE) bench-sbert        DOMAIN=game

bench-single-game: bench-mf-bpr-game bench-mf-explicit-game bench-ncf-game \
                   bench-lightgcn-game bench-deepfm-game bench-sbert-game

# movie variants
bench-mf-bpr-movie:      ; @$(MAKE) bench-mf-bpr      DOMAIN=movie
bench-mf-explicit-movie: ; @$(MAKE) bench-mf-explicit  DOMAIN=movie
bench-ncf-movie:         ; @$(MAKE) bench-ncf          DOMAIN=movie
bench-lightgcn-movie:    ; @$(MAKE) bench-lightgcn     DOMAIN=movie
bench-deepfm-movie:      ; @$(MAKE) bench-deepfm       DOMAIN=movie
bench-sbert-movie:       ; @$(MAKE) bench-sbert        DOMAIN=movie

bench-single-movie: bench-mf-bpr-movie bench-mf-explicit-movie bench-ncf-movie \
                    bench-lightgcn-movie bench-deepfm-movie bench-sbert-movie

# Run both domains together (12 jobs)
bench-single: bench-single-game bench-single-movie

# ── Cross-domain models ───────────────────────────────────────────────────────
# These always train on both domains and evaluate on game (by design).

.PHONY: bench-bi-tgcf bench-deepapf bench-cmf bench-cross

bench-bi-tgcf: $(LOG_DIR)
	@echo "[bi-tgcf] — logs: $(LOG_DIR)/bi_tgcf.log"
	@$(PYTHON) $(BENCH_DIR)/bench_bi_tgcf.py \
		2>&1 | tee $(LOG_DIR)/bi_tgcf.log

bench-deepapf: $(LOG_DIR)
	@echo "[deepapf] — logs: $(LOG_DIR)/deepapf.log"
	@$(PYTHON) $(BENCH_DIR)/bench_deepapf.py \
		2>&1 | tee $(LOG_DIR)/deepapf.log

bench-cmf: $(LOG_DIR)
	@echo "[cmf] — logs: $(LOG_DIR)/cmf.log"
	@$(PYTHON) $(BENCH_DIR)/bench_cmf.py \
		2>&1 | tee $(LOG_DIR)/cmf.log

# Run with: make bench-cross -j3
bench-cross: bench-bi-tgcf bench-deepapf bench-cmf

# ── Combined: single (both domains) + cross — fully parallel ─────────────────
# Run with: make bench-all -j15   (15 independent jobs)

.PHONY: bench-all

bench-all: bench-single bench-cross

# ── Utilities ─────────────────────────────────────────────────────────────────

encode-sbert:
	@$(PYTHON) ml/scripts/generate_sbert_embeddings.py

plots:
	@$(PYTHON) ml/scripts/generate_plots.py

clean:
	@echo "Cleaning..."
	@find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@rm -rf artifacts/results/*.json
	@echo "Done."

setup:
	@pip install -r requirements.txt
