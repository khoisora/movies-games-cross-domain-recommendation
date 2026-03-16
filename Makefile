# Makefile for MoviesGamesRecommender

.PHONY: help run stop benchmark clean setup

# Default target
help:
	@echo "MoviesGamesRecommender - Available commands:"
	@echo ""
	@echo "  make run        - Start the server (backend + jQuery frontend)"
	@echo "  make stop       - Stop the server"
	@echo "  make benchmark  - Run model benchmark (MF, LightGCN, Multi-VAE, EASE, Feature-Enhanced MF, Conditional Multi-VAE)"
	@echo "  make clean      - Clean build artifacts"
	@echo "  make setup      - Install Python dependencies"
	@echo ""

# Run server (FastAPI serves both API + static jQuery/jQueryUI frontend)
run:
	@pkill -f "uvicorn app.demo.main" 2>/dev/null || true
	@sleep 1
	@echo "Starting server on http://localhost:8000 ..."
	@uvicorn app.demo.main:app --reload --port 8000

# Stop server
stop:
	@pkill -f "uvicorn app.demo.main" 2>/dev/null || true
	@echo "Server stopped."

# Run model benchmark
benchmark:
	@echo "Running model benchmark..."
	@python scripts/authoritative_benchmark.py --max-rows 200000 --epochs 30

# Clean
clean:
	@echo "Cleaning build artifacts..."
	@find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@echo "Clean complete."

# Install dependencies
setup:
	@echo "Installing Python dependencies..."
	@pip install -r requirements.txt
	@echo "Setup complete. Run 'make run' to start the server."
