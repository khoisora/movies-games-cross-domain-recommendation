"""Recommendation service using SQLite and trained model artifacts."""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional
from sklearn.metrics.pairwise import cosine_similarity

from backend.db.database import db_service

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_ARTIFACTS_DIR = _PROJECT_ROOT / "artifacts" / "demo"


class RecommendationService:
    """Service for generating recommendations using trained models and SQLite."""

    # Cross-domain models use movie+game unified index space
    _CROSS_DOMAIN_MODELS = {"cmf", "deepapf", "bi_tgcf", "sbert"}

    def __init__(self, artifacts_dir: str | Path = _DEFAULT_ARTIFACTS_DIR):
        self.artifacts_dir = Path(artifacts_dir)
        # Single-domain mappings (games only)
        self.user_to_idx: dict = {}
        self.idx_to_user: dict = {}
        self.idx_to_item: dict = {}
        self.item_to_idx: dict = {}
        # Cross-domain mappings (movies + games)
        self.cd_user_to_idx: dict = {}
        self.cd_idx_to_user: dict = {}
        self.cd_idx_to_item: dict = {}
        self.cd_item_to_idx: dict = {}
        self.embeddings: dict = {}
        self._load_mappings()
        self._load_embeddings()

    def _load_mappings(self):
        """Load user and item mappings from individual files or combined mappings.json."""
        import json
        try:
            # Load single-domain mappings
            u_file = self.artifacts_dir / "user_to_idx.json"
            i_file = self.artifacts_dir / "idx_to_item.json"
            it_file = self.artifacts_dir / "item_to_idx.json"

            if u_file.exists() and i_file.exists():
                with open(u_file) as f:
                    self.user_to_idx = json.load(f)
                with open(i_file) as f:
                    self.idx_to_item = {int(k): v for k, v in json.load(f).items()}
                self.idx_to_user = {v: k for k, v in self.user_to_idx.items()}
                if it_file.exists():
                    with open(it_file) as f:
                        self.item_to_idx = json.load(f)
                else:
                    self.item_to_idx = {v: k for k, v in self.idx_to_item.items()}
                logger.info("Loaded single-domain mappings: %d users, %d items", len(self.user_to_idx), len(self.idx_to_item))

            # Load cross-domain mappings (for CMF, Bi-TGCF, DeepAPF)
            cd_u_file = self.artifacts_dir / "cross_domain_user_to_idx.json"
            cd_i_file = self.artifacts_dir / "cross_domain_idx_to_item.json"
            cd_it_file = self.artifacts_dir / "cross_domain_item_to_idx.json"

            if cd_u_file.exists() and cd_i_file.exists():
                with open(cd_u_file) as f:
                    self.cd_user_to_idx = json.load(f)
                with open(cd_i_file) as f:
                    self.cd_idx_to_item = {int(k): v for k, v in json.load(f).items()}
                self.cd_idx_to_user = {v: k for k, v in self.cd_user_to_idx.items()}
                if cd_it_file.exists():
                    with open(cd_it_file) as f:
                        self.cd_item_to_idx = json.load(f)
                else:
                    self.cd_item_to_idx = {v: k for k, v in self.cd_idx_to_item.items()}
                logger.info("Loaded cross-domain mappings: %d users, %d items", len(self.cd_user_to_idx), len(self.cd_idx_to_item))

            if not self.user_to_idx and not self.cd_user_to_idx:
                logger.warning("No mapping files found in %s, falling back to DB", self.artifacts_dir)
                self._create_mappings_from_db()
        except Exception as e:
            logger.error("Failed to load mappings: %s", e)
            self._create_mappings_from_db()
    
    def _create_mappings_from_db(self):
        """Create mappings from database as fallback."""
        users = db_service.get_users(limit=10000)
        items = db_service.get_items(limit=10000)
        self.user_to_idx = {u["external_id"]: idx for idx, u in enumerate(users)}
        self.idx_to_user = {idx: u["external_id"] for idx, u in enumerate(users)}
        self.idx_to_item = {idx: it["external_id"] for idx, it in enumerate(items)}
        self.item_to_idx = {it["external_id"]: idx for idx, it in enumerate(items)}
        logger.info("Created DB mappings: %d users, %d items", len(self.user_to_idx), len(self.idx_to_item))
    
    def _load_embeddings(self):
        """Load trained model embeddings from artifact files."""
        # Map algorithm key → file prefix (some names differ from training output)
        model_files = {
            "mf":       "mf",
            "ncf":      "ncf",
            "lightgcn": "lightgcn",
            "cmf":      "cmf",
            "deepapf":  "deepapf",
            "bi_tgcf":  "bi_tgcf",
            "deepfm":   "deepfm",
            "sbert":    "sbert",
        }
        # Models that only need item embeddings at inference time (no user file required)
        _item_only_models = {"sbert"}

        for key, prefix in model_files.items():
            try:
                u_file = self.artifacts_dir / f"{prefix}_user.npy"
                i_file = self.artifacts_dir / f"{prefix}_item.npy"
                if key in _item_only_models:
                    # SBERT is content-based: only item embeddings are needed.
                    # User embeddings are computed on-the-fly from seed items at inference.
                    if i_file.exists():
                        it = np.load(i_file)
                        self.embeddings[key] = {"item": it}
                        logger.info("Loaded %s item embeddings: items=%d", key, it.shape[0])
                    else:
                        logger.warning("Item embeddings not found for %s (%s_item.npy)", key, prefix)
                elif u_file.exists() and i_file.exists():
                    u = np.load(u_file)
                    it = np.load(i_file)
                    self.embeddings[key] = {"user": u, "item": it}
                    logger.info("Loaded %s embeddings: users=%d, items=%d", key, u.shape[0], it.shape[0])
                else:
                    logger.warning("Embeddings not found for %s (%s_*.npy)", key, prefix)
            except Exception as e:
                logger.error("Failed to load %s embeddings: %s", key, e)
    
    # Aliases so the frontend can use legacy names
    _ALGO_ALIASES = {"emcdr": "deepapf", "mf_als": "mf", "mf_bpr": "mf"}

    def get_recommendations(self, user_id: str, algorithm: str = "mf", limit: int = 20) -> List[Dict[str, Any]]:
        """Get recommendations for a user using the specified algorithm."""
        try:
            algorithm = self._ALGO_ALIASES.get(algorithm, algorithm)
            
            # Select mappings based on model type
            is_cross_domain = algorithm in self._CROSS_DOMAIN_MODELS
            user_to_idx = self.cd_user_to_idx if is_cross_domain else self.user_to_idx
            
            if user_id not in user_to_idx:
                logger.warning("User %s not found in %s mappings", user_id, "cross-domain" if is_cross_domain else "single-domain")
                return self._get_popular_recommendations(algorithm, limit)

            user_idx = user_to_idx[user_id]

            if algorithm == "hybrid":
                return self._get_hybrid_recommendations(user_idx, limit)
            if algorithm in self.embeddings:
                return self._get_embedding_recommendations(user_idx, algorithm, limit)

            logger.warning("Algorithm %s not available, falling back to popular", algorithm)
            return self._get_popular_recommendations(algorithm, limit)

        except Exception as e:
            logger.error("Failed to get recommendations: %s", e)
            return self._get_popular_recommendations(algorithm, limit)
    
    def _get_embedding_recommendations(self, user_idx: int, algorithm: str, limit: int) -> List[Dict[str, Any]]:
        """Get recommendations for any algorithm using dot-product scoring on embeddings."""
        if "user" not in self.embeddings.get(algorithm, {}):
            # Item-only models (e.g. SBERT) cannot use this CF path.
            return self._get_popular_recommendations(algorithm, limit)
        user_emb = self.embeddings[algorithm]["user"][user_idx]
        item_emb = self.embeddings[algorithm]["item"]
        scores = np.dot(item_emb, user_emb)

        # Use correct mappings based on model type
        is_cross_domain = algorithm in self._CROSS_DOMAIN_MODELS
        idx_to_user = self.cd_idx_to_user if is_cross_domain else self.idx_to_user
        idx_to_item = self.cd_idx_to_item if is_cross_domain else self.idx_to_item

        user_id = idx_to_user.get(user_idx, "")
        rated_items = {r["item_id"] for r in db_service.get_user_ratings(user_id, limit=1000)} if user_id else set()

        top_indices = np.argsort(scores)[::-1][: limit + len(rated_items) + 50]
        recommendations = []
        for idx in top_indices:
            if len(recommendations) >= limit:
                break
            item_id = idx_to_item.get(int(idx))
            if not item_id or item_id in rated_items:
                continue
            item = db_service.get_item(item_id)
            if item:
                recommendations.append({
                    "item_id": item_id,
                    "title": item["title"],
                    "description": item["description"],
                    "domain": item["domain"],
                    "image_url": item["image_url"],
                    "score": float(scores[idx]),
                    "algorithm": algorithm,
                })
        return recommendations

    def _get_hybrid_recommendations(self, user_idx: int, limit: int) -> List[Dict[str, Any]]:
        """Get hybrid recommendations by combining MF, LightGCN, and CMF scores."""
        weights = {"mf": 0.4, "lightgcn": 0.4, "cmf": 0.2}
        user_id = self.idx_to_user.get(user_idx, "")
        merged: dict = {}

        for algo, w in weights.items():
            if algo not in self.embeddings:
                continue
            try:
                recs = self._get_embedding_recommendations(user_idx, algo, limit * 2)
                for rec in recs:
                    iid = rec["item_id"]
                    if iid not in merged:
                        merged[iid] = {**rec, "score": 0.0, "algorithm": "hybrid"}
                    merged[iid]["score"] += rec["score"] * w
            except Exception as e:
                logger.error("Hybrid sub-algo %s failed: %s", algo, e)

        result = sorted(merged.values(), key=lambda x: x["score"], reverse=True)
        return result[:limit]
    
    def get_sbert_recommendations_from_seeds(
        self,
        seed_external_ids: list[str],
        exclude_ids: set[str],
        limit: int = 12,
    ) -> list[dict]:
        """Return items most similar to the given seed items using SBERT embeddings.

        The query vector is the L2-normalised mean of the seed items' SBERT
        embeddings.  Items in exclude_ids are filtered out.

        Args:
            seed_external_ids: external_ids of the seed items (e.g. last 3 rated).
            exclude_ids:        external_ids to exclude (already rated, etc.).
            limit:              number of results to return.
        """
        if "sbert" not in self.embeddings:
            return []

        item_emb = self.embeddings["sbert"]["item"]   # (N, dim) L2-normalised

        # Build seed embedding = mean of seed item embeddings
        seed_vecs: list[np.ndarray] = []
        for ext_id in seed_external_ids:
            idx = self.cd_item_to_idx.get(str(ext_id))
            if idx is not None and idx < item_emb.shape[0]:
                seed_vecs.append(item_emb[idx])

        if not seed_vecs:
            return []

        query = np.mean(seed_vecs, axis=0).astype(np.float32)
        norm = np.linalg.norm(query)
        if norm > 0:
            query /= norm

        scores = item_emb @ query  # cosine similarities

        # Convert exclude_ids to cross-domain indices for fast filtering
        exclude_indices: set[int] = set()
        for ext_id in exclude_ids:
            idx = self.cd_item_to_idx.get(str(ext_id))
            if idx is not None:
                exclude_indices.add(idx)

        top_indices = np.argsort(scores)[::-1][: limit + len(exclude_indices) + 20]
        results: list[dict] = []
        for idx in top_indices:
            if len(results) >= limit:
                break
            if int(idx) in exclude_indices:
                continue
            ext_id = self.cd_idx_to_item.get(int(idx))
            if not ext_id:
                continue
            results.append({"item_id": ext_id, "score": float(scores[idx]), "algorithm": "sbert"})

        return results

    def get_similar_by_content(
        self,
        item_external_id: str,
        limit: int = 10,
    ) -> list[dict]:
        """Return items most similar to the given item using SBERT cosine similarity.

        Args:
            item_external_id: external_id of the anchor item.
            limit:            number of similar items to return.
        """
        if "sbert" not in self.embeddings:
            return []

        item_emb = self.embeddings["sbert"]["item"]   # (N, dim) L2-normalised

        anchor_idx = self.cd_item_to_idx.get(str(item_external_id))
        if anchor_idx is None or anchor_idx >= item_emb.shape[0]:
            return []

        query = item_emb[anchor_idx]
        scores = item_emb @ query  # cosine similarities

        # Exclude the anchor itself
        top_indices = np.argsort(scores)[::-1][: limit + 5]
        results: list[dict] = []
        for idx in top_indices:
            if len(results) >= limit:
                break
            if int(idx) == anchor_idx:
                continue
            ext_id = self.cd_idx_to_item.get(int(idx))
            if not ext_id:
                continue
            results.append({"item_id": ext_id, "score": float(scores[idx]), "algorithm": "sbert"})

        return results

    def get_similar_by_content_split(
        self,
        item_external_id: str,
        anchor_domain: str,
        limit: int = 10,
    ) -> tuple[list[dict], list[dict]]:
        """Return (same_domain, cross_domain) similar items via SBERT cosine similarity.

        Computes similarities once, bulk-fetches item domains from DB, then splits
        results into same-domain and opposite-domain buckets.
        """
        if "sbert" not in self.embeddings:
            return [], []

        item_emb = self.embeddings["sbert"]["item"]

        anchor_idx = self.cd_item_to_idx.get(str(item_external_id))
        if anchor_idx is None or anchor_idx >= item_emb.shape[0]:
            return [], []

        query = item_emb[anchor_idx]
        scores = item_emb @ query

        # Fetch enough candidates to fill both domain buckets
        fetch_n = limit * 8 + 20
        top_indices = np.argsort(scores)[::-1][:fetch_n]

        candidates = []
        for idx in top_indices:
            if int(idx) == anchor_idx:
                continue
            ext_id = self.cd_idx_to_item.get(int(idx))
            if ext_id:
                candidates.append({"item_id": ext_id, "score": float(scores[idx]), "algorithm": "sbert"})

        # Bulk fetch domains for all candidates
        ext_ids = [c["item_id"] for c in candidates]
        items_map = db_service.get_items_bulk(ext_ids)

        cross_domain = "game" if anchor_domain == "movie" else "movie"
        same: list[dict] = []
        cross: list[dict] = []
        for c in candidates:
            item_data = items_map.get(c["item_id"])
            if not item_data:
                continue
            domain = item_data.get("domain", "")
            if domain == anchor_domain and len(same) < limit:
                same.append(c)
            elif domain == cross_domain and len(cross) < limit:
                cross.append(c)
            if len(same) >= limit and len(cross) >= limit:
                break

        return same, cross

    def retrain_fast_models(self) -> dict:
        """Retrain MF (SGD) on all current DB ratings and reload in-memory embeddings.

        MF SGD trains in ~5s so it qualifies as a "fast" model (< 30s threshold).
        All other models (NCF, LightGCN, CMF, DeepAPF, Bi-TGCF, DeepFM) take 1–18 min
        and are intentionally excluded.
        """
        import time
        from ml.models.matrix_factorization import MatrixFactorization

        if not self.user_to_idx or not self.item_to_idx:
            raise RuntimeError("User/item mappings not loaded; cannot retrain")

        t0 = time.time()
        logger.info("Starting MF SGD retraining on all DB ratings...")

        ratings_df = self._get_all_ratings_df()
        logger.info("Loaded %d ratings from DB for retraining", len(ratings_df))

        num_users = len(self.user_to_idx)
        num_items = len(self.item_to_idx)

        mf = MatrixFactorization(num_users, num_items, embedding_dim=64, device="cpu")
        mf.fit(
            ratings_df,
            self.user_to_idx,
            self.item_to_idx,
            epochs=20,
            lr=0.005,
            reg_lambda=0.01,
            batch_size=4096,
        )

        user_emb = mf.get_user_embeddings()
        item_emb = mf.get_item_embeddings()

        np.save(self.artifacts_dir / "mf_user.npy", user_emb)
        np.save(self.artifacts_dir / "mf_item.npy", item_emb)

        # Hot-swap in-memory embeddings so next request uses the fresh model
        self.embeddings["mf"] = {"user": user_emb, "item": item_emb}

        elapsed = round(time.time() - t0, 2)
        logger.info("MF retraining done in %.2fs", elapsed)
        return {"models": ["mf"], "elapsed_s": elapsed}

    def _get_all_ratings_df(self) -> pd.DataFrame:
        """Return all ratings from DB as a DataFrame with user_id/item_id/rating columns."""
        rows = db_service.execute_query("SELECT user_id, item_id, rating FROM ratings")
        return pd.DataFrame(rows if rows else [], columns=["user_id", "item_id", "rating"])

    def _get_popular_recommendations(self, algorithm: str, limit: int) -> List[Dict[str, Any]]:
        """Get popular items as fallback recommendations."""
        try:
            trending_items = db_service.get_trending_items(limit=limit)
            
            recommendations = []
            for item in trending_items:
                recommendations.append({
                    'item_id': item['external_id'],
                    'title': item['title'],
                    'description': item['description'],
                    'domain': item['domain'],
                    'image_url': item['image_url'],
                    'score': float(item['rating_count'] or 0),
                    'algorithm': f'popular_{algorithm}'
                })
            
            return recommendations
            
        except Exception as e:
            logger.error(f"Failed to get popular recommendations: {e}")
            return []

# Global recommendation service instance
recommendation_service = RecommendationService()
