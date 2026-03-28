# CrossRec — Hybrid Movie & Game Recommender Portal

A production-style prototype for a cross-domain hybrid recommender system that blends **four recommendation signals** into Netflix-style multi-row recommendations with interactive explanation graphs.

## Architecture

```
┌─────────────────────────────────────────────────┐
│  Frontend (Next.js 14 + Tailwind, dark theme)   │
│  • User selection portal                        │
│  • 5 recommendation rows (horizontal scroll)    │
│  • Search + inline rating                       │
│  • Item detail + SVG explanation graph           │
└──────────────────────┬──────────────────────────┘
                       │ REST API
┌──────────────────────▼──────────────────────────┐
│  Backend (FastAPI, in-memory artifacts)          │
│  • HybridRecommender (4-signal fusion)          │
│  • GraphService (item-to-item content graph)    │
│  • Online MF update (single SGD step on rate)   │
│  • DemoStore (numpy + JSON artifacts)           │
└──────────────────────┬──────────────────────────┘
                       │ Precomputed
┌──────────────────────▼──────────────────────────┐
│  ML Models (PyTorch)                            │
│  • LightGCN  → long-term collaborative signal   │
│  • MF        → fast-adapting rating prediction   │
│  • Content embeddings (sentence-transformers)    │
│  • Item-item similarity (cosine, precomputed)    │
└─────────────────────────────────────────────────┘
```

## The 4 Recommendation Signals

| Signal | Model | Row Title | What It Captures |
|--------|-------|-----------|------------------|
| **LightGCN** | Graph convolution on user-item bipartite graph | "Because They Match Your Long-Term Favorites" | Deep collaborative patterns via multi-hop propagation |
| **MF** | Matrix Factorization with online SGD | "Updated From Your Newest Ratings" | Fast adaptation to latest ratings without retraining |
| **Recent Collaborative** | Item-item similarity via LightGCN embeddings | "Behaviorally Related to What You Recently Liked" | Users who liked the same items also enjoyed these |
| **Recent Content** | Item-item similarity via text embeddings | "Similar in Theme to Your Recent Picks" | Shared genres, tags, and description themes |
| **Hybrid** | Weighted fusion of all 4 signals | "A Curated Mix For You" | Best of all worlds |

## Quick Start

### 1. Prepare Demo Data (one-time, ~60s)

```bash
python3 ml/scripts/prepare_demo_data.py
```

This trains all 6 recommendation models (MF, NCF, LightGCN, CMF, EMCDR, Bi-TGCF), computes content embeddings, selects sample users, and saves everything to `artifacts/demo/`.

### 2. Start Backend

```bash
PYTHONPATH=. uvicorn backend.demo.main:app --port 8000 --reload
```

API docs available at http://localhost:8000/docs

### 3. Start Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:3000

## Usage

1. **Landing page** — Choose one of 6 curated sample users (each with a unique taste profile)
2. **Recommendations** — Browse 5 rows of personalized recommendations
3. **Search & Rate** — Click the search icon, find items, rate them with star buttons
4. **After rating** — MF embeddings update instantly via online SGD; click Refresh to see updated rows
5. **Item Detail** — Click any card to see metadata, explanation reasons, and a content similarity graph
6. **Graph Exploration** — Click nodes in the graph to navigate to related items

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/users` | List sample users |
| GET | `/api/users/{id}` | User profile + rating history |
| GET | `/api/recommendations/{user_id}` | 5 recommendation rows |
| GET | `/api/items/search?q=...` | Search items by title |
| GET | `/api/items/{idx}` | Item detail |
| POST | `/api/ratings` | Submit rating + online MF update |
| GET | `/api/items/{idx}/graph?user_id=...` | Explanation graph |
| GET | `/api/items/{idx}/explanation?user_id=...` | Structured explanation |

## Tech Stack

- **Backend**: Python, FastAPI, PyTorch, NumPy, sentence-transformers
- **Frontend**: Next.js 14, React 18, TypeScript, Tailwind CSS, Lucide icons
- **ML Models**: LightGCN (custom PyTorch), Matrix Factorization (custom PyTorch)
- **Embeddings**: all-MiniLM-L6-v2 (384-dim sentence embeddings)
- **Data**: Amazon Reviews (Movies & Games), filtered for density

## Project Structure

```
├── app/demo/
│   ├── main.py          # FastAPI demo app (standalone, no DB needed)
│   ├── store.py          # In-memory artifact store
│   ├── recommender.py    # 4-signal hybrid recommender
│   └── graph.py          # Explanation graph service
├── ml/models/
│   ├── lightgcn.py       # LightGCN model
│   ├── matrix_factorization.py  # MF model
│   └── ...
├── ml/features/
│   └── text_embeddings.py  # Sentence-BERT pipeline
├── scripts/
│   └── prepare_demo_data.py  # Data prep + model training
├── frontend/
│   ├── app/              # Next.js pages
│   ├── lib/api.ts        # API client
│   └── types/index.ts    # TypeScript interfaces
└── artifacts/demo/       # Precomputed embeddings + metadata
```
