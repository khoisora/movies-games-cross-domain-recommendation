# CrossRec — Cross-Domain Movies & Games Recommender

A production-grade, end-to-end cross-domain recommender system that provides personalized recommendations for both movies and games. Users can rate items in one domain and receive recommendations in the other, powered by graph neural networks and two-tower retrieval.

## Architecture

```
┌──────────────┐     ┌────────────────┐     ┌──────────────────┐
│   Frontend   │────▶│  FastAPI APIs   │────▶│   PostgreSQL DB  │
│  (Next.js)   │◀────│  (async)        │     └──────────────────┘
└──────────────┘     │                 │
                     │  ┌────────────┐ │     ┌──────────────────┐
                     │  │ Rec Engine │ │────▶│   Redis Cache    │
                     │  └────────────┘ │     └──────────────────┘
                     └────────┬────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
     ┌──────────────┐ ┌─────────────┐ ┌──────────────┐
     │  GraphSAGE   │ │  Two-Tower  │ │   Baselines  │
     │  (enrichment)│ │ (retrieval) │ │ (MF/CF/Pop)  │
     └──────────────┘ └──────┬──────┘ └──────────────┘
                             ▼
                     ┌──────────────┐
                     │  FAISS ANN   │
                     │   Index      │
                     └──────────────┘
```

### ML Pipeline

1. **Text Embeddings** — Sentence-BERT (`all-MiniLM-L6-v2`) encodes movie/game text into a shared semantic space
2. **GraphSAGE** — Enriches embeddings with collaborative signals from the user-item interaction graph
3. **Two-Tower Model** — Efficiently maps users and items into a retrieval space via separate neural towers
4. **FAISS ANN Index** — Precomputed item embeddings indexed for sub-millisecond nearest-neighbor retrieval
5. **Baselines** — Matrix Factorization, Item-based CF, User-based CF, Popularity for comparison

### Cross-Domain Transfer

Movies and games share the same embedding space. A user who loves sci-fi games gets sci-fi movie recommendations because the shared semantic encoder places similar concepts near each other regardless of domain.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend API | FastAPI, SQLAlchemy (async), Pydantic |
| Database | PostgreSQL + asyncpg |
| Cache | Redis |
| ML Models | PyTorch, PyG (GraphSAGE), Sentence-Transformers |
| ANN Index | FAISS |
| Frontend | Next.js 14, React 18, TypeScript, Tailwind CSS |
| Data | Amazon Reviews dataset (Movies & TV, Video Games) |
| External APIs | TMDb (movies), RAWG (games) |
| Scheduling | APScheduler |

## Project Structure

The repository is organized into 3 main directories:

```
MoviesGamesRecommender/
├── frontend/               # Next.js frontend
│   ├── app/                # Pages (home, browse, recommendations, profile)
│   ├── components/         # Reusable UI components
│   ├── hooks/              # Custom React hooks
│   ├── lib/                # API client and utilities
│   └── types/              # TypeScript interfaces
│
├── backend/                # FastAPI backend
│   ├── api/                # API routes (users, items, ratings, recommendations, admin)
│   ├── config/             # Settings and environment config
│   ├── db/                 # Database session and initialization
│   ├── demo/               # Demo app (lightweight FastAPI + in-memory store)
│   ├── jobs/               # Background jobs (retrain, metadata refresh, scheduler)
│   ├── models/             # SQLAlchemy ORM models
│   ├── repositories/       # Data access layer
│   ├── schemas/            # Pydantic request/response schemas
│   ├── services/           # Business logic layer
│   ├── static/             # Static HTML/CSS for legacy frontend
│   └── utils/              # Logging, seeds, helpers
│
├── ml/                     # Machine learning modules
│   ├── data/               # Dataset loading, splitting, PyTorch datasets
│   ├── evaluation/         # Metrics (NDCG, Recall, Precision, MAP) and evaluator
│   ├── explainability/     # Recommendation explanation engine
│   ├── features/           # Text embeddings, user features
│   ├── graphs/             # Graph construction (PyG HeteroData)
│   ├── ingestion/          # External data clients (TMDb, RAWG, scraper)
│   ├── models/             # MF, NCF, LightGCN, CMF, EMCDR, Bi-TGCF
│   ├── registry/           # File-based model version registry
│   ├── retrieval/          # FAISS ANN index and unified retriever
│   ├── scripts/            # Training & benchmark scripts
│   └── training/           # Training utilities
│
├── data/                   # Processed datasets (parquet files)
├── artifacts/              # Model artifacts, embeddings, plots
├── tests/                  # pytest test suite
├── docs/                   # Documentation
├── requirements.txt        # Python dependencies
└── pyproject.toml          # Project config (pytest, ruff, mypy)
```

## Quick Start

### Prerequisites

- Python 3.11+
- Node.js 18+
- PostgreSQL 15+
- Redis (optional, for caching)

### 1. Clone and configure

```bash
git clone <repo-url>
cd MoviesGamesRecommender
cp .env.example .env
# Edit .env with your database credentials and API keys
```

### 2. Install Python dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Set up the database

```bash
# Create the PostgreSQL database
createdb recommender

# Tables are created automatically on app startup
```

### 4. Seed demo data

```bash
python scripts/seed_demo.py
```

### 5. Start the backend

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

API docs available at: http://localhost:8000/docs

### 6. Start the frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend available at: http://localhost:3000

## Training Pipeline

### Download Amazon dataset

```bash
python scripts/download_data.py --domain all
```

### Run full training

```bash
python scripts/run_training.py --max-rows 100000 --epochs 20
```

### Selective training

```bash
# Skip heavy models for quick iteration
python scripts/run_training.py --skip-graphsage --skip-two-tower --max-rows 50000

# Baselines only
python scripts/run_training.py --skip-graphsage --skip-two-tower --epochs 10
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/users/` | Create user |
| POST | `/api/v1/users/demo` | Create demo user |
| GET | `/api/v1/users/{id}/profile` | Get user profile |
| GET | `/api/v1/items/` | List/search items |
| GET | `/api/v1/items/{id}` | Get item details |
| GET | `/api/v1/items/popular` | Get popular items |
| POST | `/api/v1/ratings/` | Submit rating |
| GET | `/api/v1/ratings/user/{id}` | Get user's ratings |
| GET | `/api/v1/recommendations/movies/{user_id}` | Movie recommendations |
| GET | `/api/v1/recommendations/games/{user_id}` | Game recommendations |
| GET | `/api/v1/recommendations/cross-domain/games-to-movies/{user_id}` | Cross-domain: games→movies |
| GET | `/api/v1/recommendations/cross-domain/movies-to-games/{user_id}` | Cross-domain: movies→games |
| GET | `/api/v1/admin/status` | System status |
| POST | `/api/v1/admin/retrain` | Trigger model retraining |

## Testing

```bash
# Run all tests
pytest

# Run specific test module
pytest tests/test_metrics.py -v

# Run with coverage
pytest --cov=ml --cov=app tests/
```

## Model Retraining

Automatic retraining runs on a configurable cron schedule (default: 2 AM daily). It can also be triggered manually via the admin API or the admin dashboard.

The pipeline:
1. Checks for sufficient new interactions
2. Exports fresh training data
3. Retrains GraphSAGE → Two-Tower → Baselines
4. Rebuilds the FAISS index
5. Validates the candidate model against the current active model
6. Promotes the new version if validation passes

## Configuration

All settings are loaded from environment variables (or `.env` file). See `.env.example` for the full list including:

- Database and Redis URLs
- TMDb and RAWG API keys
- ML hyperparameters (GraphSAGE, Two-Tower, MF, CF)
- ANN index parameters
- Retraining schedule and thresholds

## License

MIT
