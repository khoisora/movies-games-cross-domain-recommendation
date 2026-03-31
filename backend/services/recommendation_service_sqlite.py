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
    _CROSS_DOMAIN_MODELS = {"cmf", "deepapf", "bi_tgcf"}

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
        }
        for key, prefix in model_files.items():
            try:
                u_file = self.artifacts_dir / f"{prefix}_user.npy"
                i_file = self.artifacts_dir / f"{prefix}_item.npy"
                if u_file.exists() and i_file.exists():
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
