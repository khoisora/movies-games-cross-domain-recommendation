## Backend recommendation pipeline

This document explains how the backend trains models, stores artifacts, and serves recommendations from them.

### 1. Data flow

- **Raw data**: Amazon 2023 reviews are processed into normalized Parquet files under `ml/data/amazon_2023/processed/`:
  - `ratings.parquet` – user–item–rating interactions with `domain` (`movie` / `game`).
  - `movies.parquet`, `games.parquet` – item metadata per domain.
- **SQLite ingestion**: `ml/scripts/dump_to_sqlite.py` reads the processed Parquets and writes three tables into `movies_games.db`:
  - `items` – unified movie+game catalog with `external_id`, `domain`, text fields, image URL, rating stats, and a dense integer `idx`.
  - `users` – per-user stats (id, external_id, taste summary, avatar, etc.).
  - `ratings` – interactions used both by the backend and for offline training.

The frontend and backend always read item/user metadata from this SQLite DB.

### 2. Offline model training

Offline training is done via benchmark scripts in `ml/scripts/benchmarks/`. They all:

- Load `ratings.parquet` (and sometimes `movies.parquet`/`games.parquet`).
- Build user/item ID mappings.
- Train a specific model.
- Save **artifacts** under `artifacts/demo/`:
  - Embedding matrices: `<algo>_user.npy`, `<algo>_item.npy`.
  - ID mappings: `user_to_idx.json`, `item_to_idx.json`, `idx_to_item.json` (single-domain) and `cross_domain_*.json` (cross-domain).
  - Evaluation metrics: `*.json` in `artifacts/results/` (for analysis only).

#### 2.1 Single-domain models (games only)

These models see only game-domain interactions and are evaluated on games:

- `bench_mf_bpr.py` – MF with BPR loss.
- `bench_mf_explicit.py` – MF for explicit ratings.
- `bench_ncf.py` – neural collaborative filtering.
- `bench_deepfm.py` – DeepFM.
- `bench_lightgcn.py` – LightGCN (GNN on the game interaction graph).

All of them:

- Build a **game-only** user/item index space.
- Train on game interactions from `ratings.parquet`.
- Save:
  - `artifacts/demo/mf_user.npy`, `mf_item.npy`, etc.
  - `artifacts/demo/user_to_idx.json`, `idx_to_item.json`, `item_to_idx.json`.

The backend treats these as **single-domain** models and uses the single-domain mappings.

#### 2.2 Cross-domain models (movies + games)

These models use both movie and game interactions and transfer knowledge between domains:

- `bench_cmf.py` – CMF (Collective Matrix Factorization).
- `bench_bi_tgcf.py` – Bi-TGCF (graph-based cross-domain recommender).
- `bench_deepapf.py` – DeepAPF (attentive probabilistic factorization).

Shared behaviour:

- Call into `ml/models/_cdr_base.py::fit_cdr`, which:
  - Writes recbole `.inter` files for source=`movie` and target=`game`.
  - Uses `recbole_cdr` to build a **unified** user/item index space that covers both domains.
  - Trains the cross-domain model with pointwise BCE loss and uniform negative sampling.
- After training, each wrapper (`CMF`, `BiTGCFWrapper`, `DeepAPF`) exports:
  - Unified user/item embeddings in the **same index space** as `user_to_idx`/`item_to_idx`.
  - Mapping arrays from our integer indices to recbole’s internal IDs.
- The benchmark scripts then:
  - Save `cmf_user.npy`, `cmf_item.npy`, etc. under `artifacts/demo/`.
  - Save cross-domain mappings with a `cross_domain_` prefix via `save_mappings()`:
    - `cross_domain_user_to_idx.json`
    - `cross_domain_item_to_idx.json`
    - `cross_domain_idx_to_item.json`

These mappings are used only for cross-domain algorithms.

### 3. Backend model loading

The backend entry point is `backend/services/recommendation_service_sqlite.py`.

On startup, `RecommendationService.__init__`:

1. Sets `artifacts_dir = artifacts/demo/`.
2. Calls `_load_mappings()`:
   - Loads **single-domain** JSON files:
     - `user_to_idx.json` → `self.user_to_idx` (`str user_id → int idx`).
     - `idx_to_item.json` → `self.idx_to_item` (`int idx → str item_id`).
     - `item_to_idx.json` (if present) or auto-inverted from `idx_to_item`.
   - Loads **cross-domain** JSON files (if present):
     - `cross_domain_user_to_idx.json` → `self.cd_user_to_idx`.
     - `cross_domain_idx_to_item.json` → `self.cd_idx_to_item`.
     - `cross_domain_item_to_idx.json` (if present) or auto-inverted.
   - If neither mapping set exists (fresh install), it falls back to building mappings directly from the SQLite DB.
3. Calls `_load_embeddings()`:
   - For each known algorithm key:
     - Single-domain: `"mf"`, `"ncf"`, `"lightgcn"`, `"deepfm"`.
     - Cross-domain: `"cmf"`, `"deepapf"`, `"bi_tgcf"`.
   - It looks for `<prefix>_user.npy` / `<prefix>_item.npy` in `artifacts/demo/`.
   - If both exist, they are loaded into memory under `self.embeddings[algo] = {"user": U, "item": V}`.

At this point the service holds:

- `self.user_to_idx`, `self.idx_to_item` for **games-only** models.
- `self.cd_user_to_idx`, `self.cd_idx_to_item` for **cross-domain** models.
- `self.embeddings[algo]["user"]`, `self.embeddings[algo]["item"]` for each trained algorithm.

### 4. Online recommendation flow

The main public API is:

```python
RecommendationService.get_recommendations(user_id: str, algorithm: str = "mf", limit: int = 20)
```

Flow:

1. **Algorithm resolution**:
   - Normalizes aliases: `mf_bpr` → `mf`, `emcdr` → `deepapf`.
2. **Mapping selection**:
   - If `algorithm` in `{"cmf", "deepapf", "bi_tgcf"}` → use **cross-domain** mappings:
     - `user_to_idx = cd_user_to_idx`, `idx_to_item = cd_idx_to_item`.
   - Otherwise → use **single-domain** mappings:
     - `user_to_idx = user_to_idx`, `idx_to_item = idx_to_item`.
3. **User lookup**:
   - If `user_id` not in the chosen `user_to_idx`, the service falls back to `_get_popular_recommendations()` (trending items from DB).
4. **Scoring**:
   - If `algorithm == "hybrid"`:
     - Calls `_get_hybrid_recommendations()`:
       - Combines scores from `"mf"`, `"lightgcn"`, `"cmf"` with fixed weights (e.g. 0.4/0.4/0.2).
   - Else if `algorithm` has loaded embeddings:
     - Calls `_get_embedding_recommendations(user_idx, algorithm, limit)`:
       - Gets `user_emb = embeddings[algo]["user"][user_idx]`.
       - Gets `item_emb = embeddings[algo]["item"]`.
       - Computes scores = dot product `item_emb @ user_emb`.
       - Chooses the correct `idx_to_item` mapping based on whether the model is cross-domain.
       - Masks out items already rated by the user (queried from SQLite).
       - Sorts by score, fetches item metadata from DB, and returns the top `limit` items.
   - Else:
     - If no embeddings exist for the algorithm, falls back to popular recommendations.

### 5. How to retrain models on new data

After re-running the data pipeline (rebuilding Parquet files and re-injecting SQLite):

1. Ensure `ml/data/amazon_2023/processed/ratings.parquet`, `movies.parquet`, `games.parquet` reflect the new data.
2. Re-run **all benchmark scripts** from the project root (inside the virtual environment), for example:
   - Single-domain:
     - `python ml/scripts/benchmarks/bench_mf_bpr.py`
     - `python ml/scripts/benchmarks/bench_mf_explicit.py`
     - `python ml/scripts/benchmarks/bench_ncf.py`
     - `python ml/scripts/benchmarks/bench_deepfm.py`
     - `python ml/scripts/benchmarks/bench_lightgcn.py`
   - Cross-domain:
     - `python ml/scripts/benchmarks/bench_cmf.py`
     - `python ml/scripts/benchmarks/bench_bi_tgcf.py`
     - `python ml/scripts/benchmarks/bench_deepapf.py`
3. Confirm that:
   - New `*_user.npy` / `*_item.npy` files appear in `artifacts/demo/`.
   - New mapping JSONs are written (`user_to_idx.json`, `idx_to_item.json`, `cross_domain_*.json`).
4. Restart the backend service so that `RecommendationService` reloads the updated artifacts.

Once these steps complete, the backend will serve recommendations based on the latest cleaned data and re-trained models.

