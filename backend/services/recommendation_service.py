"""Recommendation service — orchestrates retrieval and explanation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config.settings import get_settings
from backend.repositories.item_repo import ItemRepository
from backend.repositories.rating_repo import RatingRepository
from backend.schemas.recommendation import (
    ExplanationDetail,
    RecommendationItem,
    RecommendationResponse,
)

logger = logging.getLogger(__name__)

# Module-level cache for loaded retriever (singleton across requests)
_retriever_cache: dict = {}


class RecommendationService:
    """Generates recommendations using the active model pipeline.

    This service is the main entry point for recommendation requests.
    It coordinates:
    1. User embedding lookup / computation
    2. ANN retrieval via FAISS
    3. Filtering (already rated items, domain)
    4. Explanation generation
    5. Graceful fallback to popularity when ML artifacts are unavailable
    """

    def __init__(self, db: AsyncSession) -> None:
        self.db = db
        self.item_repo = ItemRepository(db)
        self.rating_repo = RatingRepository(db)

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
