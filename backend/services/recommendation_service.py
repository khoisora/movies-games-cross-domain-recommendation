"""Recommendation service using SQLite and trained model artifacts."""

import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional
from sklearn.metrics.pairwise import cosine_similarity

from backend.db.database import db_service

logger = logging.getLogger(__name__)

class RecommendationService:
    """Service for generating recommendations using trained models and SQLite."""
    
    def __init__(self, artifacts_dir: str = "artifacts/demo"):
        self.artifacts_dir = Path(artifacts_dir)
        self.user_to_idx = None
        self.idx_to_item = None
        self.item_to_idx = None
        self.embeddings = {}
        self._load_mappings()
        self._load_embeddings()
    
    def _load_mappings(self):
        """Load user and item mappings."""
        try:
            # Load mappings from demo artifacts
            mappings_file = self.artifacts_dir / "mappings.json"
            if mappings_file.exists():
                import json
                with open(mappings_file, 'r') as f:
                    mappings = json.load(f)
                    self.user_to_idx = mappings.get('user_to_idx', {})
                    self.idx_to_item = {int(k): v for k, v in mappings.get('idx_to_item', {}).items()}
                    self.item_to_idx = {v: k for k, v in self.idx_to_item.items()}
                    logger.info(f"Loaded mappings: {len(self.user_to_idx)} users, {len(self.idx_to_item)} items")
            else:
                logger.warning("Mappings file not found, using database fallback")
                self._create_mappings_from_db()
        except Exception as e:
            logger.error(f"Failed to load mappings: {e}")
            self._create_mappings_from_db()
    
    def _create_mappings_from_db(self):
        """Create mappings from database as fallback."""
        users = db_service.get_users(limit=10000)  # Limit for performance
        items = db_service.get_items(limit=10000)
        
        self.user_to_idx = {user['external_id']: idx for idx, user in enumerate(users)}
        self.idx_to_item = {idx: item['external_id'] for idx, item in enumerate(items)}
        self.item_to_idx = {item['external_id']: idx for idx, item in enumerate(items)}
        
        logger.info(f"Created DB mappings: {len(self.user_to_idx)} users, {len(self.idx_to_item)} items")
    
    def _load_embeddings(self):
        """Load trained model embeddings."""
        models = ['mf', 'ncf', 'lightgcn', 'cmf', 'deepapf', 'bi_tgcf']
        
        for model in models:
            try:
                user_emb_file = self.artifacts_dir / f"{model}_user.npy"
                item_emb_file = self.artifacts_dir / f"{model}_item.npy"
                
                if user_emb_file.exists() and item_emb_file.exists():
                    user_embeddings = np.load(user_emb_file)
                    item_embeddings = np.load(item_emb_file)
                    
                    self.embeddings[model] = {
                        'user': user_embeddings,
                        'item': item_embeddings
                    }
                    logger.info(f"Loaded {model} embeddings: users={user_embeddings.shape[0]}, items={item_embeddings.shape[0]}")
                else:
                    logger.warning(f"Embeddings not found for {model}")
            except Exception as e:
                logger.error(f"Failed to load {model} embeddings: {e}")

    async def get_recommendations(
        self,
        user_id: int,
        target_domain: Optional[str] = None,
        source_domain: Optional[str] = None,
        top_k: int = 20,
        model_type: str = "hybrid",
    ) -> RecommendationResponse:
        """Generate recommendations for a user.

        Attempts ML-based retrieval first. Falls back to popularity-based
        recommendations if no trained model artifacts are available.
        """
        # Get items the user already rated (to exclude)
        rated_ids = set(
            await self.rating_repo.get_user_item_ids(user_id, domain=target_domain)
        )

        # Try ML-based retrieval if requested
        if model_type in ("hybrid", "ml"):
            try:
                return await self._ml_recommendations(
                    user_id=user_id,
                    target_domain=target_domain,
                    source_domain=source_domain,
                    top_k=top_k,
                    exclude_ids=rated_ids,
                )
            except Exception as exc:
                logger.info("ML recommendations unavailable (%s), falling back to popularity", exc)

        # Fallback: popularity-based
        return await self._popularity_recommendations(
            user_id=user_id,
            target_domain=target_domain,
            source_domain=source_domain,
            top_k=top_k,
            exclude_ids=rated_ids,
        )

    async def _ml_recommendations(
        self,
        user_id: int,
        target_domain: Optional[str],
        source_domain: Optional[str],
        top_k: int,
        exclude_ids: set[int],
    ) -> RecommendationResponse:
        """ML-based recommendation via FAISS retriever."""
        settings = get_settings()
        active_dir = settings.artifacts_path / "active"

        # Load or get cached retriever
        retriever = self._load_retriever(active_dir)
        if retriever is None:
            raise RuntimeError("No active model artifacts found")

        # Load user embeddings
        user_emb_path = active_dir / "user_embeddings.npy"
        if not user_emb_path.exists():
            raise RuntimeError("User embeddings not found")

        user_embeddings = np.load(user_emb_path)
        if user_id >= len(user_embeddings):
            raise RuntimeError(f"User {user_id} out of embedding range")

        query_emb = user_embeddings[user_id]

        # Retrieve from FAISS index
        results = retriever.search(
            query_emb, top_k=top_k + len(exclude_ids),
            domain=target_domain, exclude_ids=exclude_ids,
        )

        # Filter and limit
        filtered = [(iid, score) for iid, score in results if iid not in exclude_ids][:top_k]

        # Build response with item metadata from DB
        rec_items: list[RecommendationItem] = []
        for rank, (item_idx, score) in enumerate(filtered, 1):
            item = await self.item_repo.get_by_id(item_idx)
            if item is None:
                continue
            rec_items.append(
                RecommendationItem(
                    item_id=item.id,
                    domain=item.domain,
                    title=item.title,
                    genres=item.genres,
                    image_url=item.image_url,
                    score=float(score),
                    rank=rank,
                    explanations=[
                        ExplanationDetail(
                            explanation_type="ml_retrieval",
                            text=f"Recommended by hybrid model (score: {score:.3f})",
                        )
                    ],
                )
            )

        # Read active version
        version_file = active_dir / "version.txt"
        version = version_file.read_text().strip() if version_file.exists() else None

        return RecommendationResponse(
            user_id=user_id,
            target_domain=target_domain,
            source_domain=source_domain,
            model_type="hybrid",
            model_version=version,
            items=rec_items,
            total=len(rec_items),
        )

    @staticmethod
    def _load_retriever(active_dir: Path):
        """Load or return cached FAISS retriever from active model artifacts."""
        global _retriever_cache

        version_file = active_dir / "version.txt"
        if not version_file.exists():
            return None

        current_version = version_file.read_text().strip()
        cached_version = _retriever_cache.get("version")

        if cached_version == current_version and "retriever" in _retriever_cache:
            return _retriever_cache["retriever"]

        # Load fresh
        index_dir = active_dir / "faiss_index"
        if not index_dir.exists():
            return None

        from ml.retrieval.ann_index import FAISSIndex
        retriever = FAISSIndex(dimension=0)
        retriever.load(index_dir)

        _retriever_cache["version"] = current_version
        _retriever_cache["retriever"] = retriever
        logger.info("Loaded FAISS retriever version %s", current_version)
        return retriever

    async def _popularity_recommendations(
        self,
        user_id: int,
        target_domain: Optional[str],
        source_domain: Optional[str],
        top_k: int,
        exclude_ids: set[int],
    ) -> RecommendationResponse:
        """Simple popularity-based fallback recommendations."""
        popular = await self.item_repo.get_popular(domain=target_domain, limit=top_k + len(exclude_ids))
        filtered = [item for item in popular if item.id not in exclude_ids][:top_k]

        rec_items = []
        for rank, item in enumerate(filtered, 1):
            rec_items.append(
                RecommendationItem(
                    item_id=item.id,
                    domain=item.domain,
                    title=item.title,
                    genres=item.genres,
                    image_url=item.image_url,
                    score=item.avg_rating or 0.0,
                    rank=rank,
                    explanations=[
                        ExplanationDetail(
                            explanation_type="popularity",
                            text=f"Popular {item.domain} with {item.rating_count} ratings",
                        )
                    ],
                )
            )

        return RecommendationResponse(
            user_id=user_id,
            target_domain=target_domain,
            source_domain=source_domain,
            model_type="popularity",
            items=rec_items,
            total=len(rec_items),
        )
