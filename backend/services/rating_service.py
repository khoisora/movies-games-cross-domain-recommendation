"""Rating business logic service."""

from __future__ import annotations

import logging
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.rating import Rating
from backend.repositories.item_repo import ItemRepository
from backend.repositories.rating_repo import RatingRepository
from backend.schemas.rating import RatingCreate

logger = logging.getLogger(__name__)


class RatingService:
    """Handles rating submission and retrieval logic."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db
        self.rating_repo = RatingRepository(db)
        self.item_repo = ItemRepository(db)

    async def submit_rating(self, data: RatingCreate) -> Rating:
        """Submit a rating, updating item statistics and user embedding afterward."""
        item = await self.item_repo.get_by_id(data.item_id)
        if not item:
            raise ValueError(f"Item {data.item_id} not found")

        rating = Rating(
            user_id=data.user_id,
            item_id=data.item_id,
            rating=data.rating,
            review_text=data.review_text,
            interaction_type=data.interaction_type,
            domain=item.domain,
        )
        rating = await self.rating_repo.upsert(rating)

        # Update item statistics
        avg, count = await self.rating_repo.get_item_avg_rating(data.item_id)
        await self.item_repo.update_rating_stats(data.item_id, avg, count)

        # Attempt online user embedding update (non-blocking, best-effort)
        try:
            self._update_user_embedding(data.user_id, data.item_id, data.rating)
        except Exception as exc:
            logger.debug("Online embedding update skipped: %s", exc)

        logger.info(
            "Rating submitted: user=%d item=%d rating=%.1f domain=%s",
            data.user_id, data.item_id, data.rating, item.domain,
        )
        return rating

    @staticmethod
    def _update_user_embedding(user_id: int, item_id: int, rating_value: float) -> None:
        """Best-effort online update of the user's cached embedding."""
        from pathlib import Path
        from backend.config.settings import get_settings

        settings = get_settings()
        active_dir = settings.artifacts_path / "active"
        user_emb_path = active_dir / "user_embeddings.npy"
        item_emb_path = active_dir / "final_item_embeddings.npy"

        if not user_emb_path.exists() or not item_emb_path.exists():
            return

        import numpy as np
        from backend.services.online_update_service import OnlineUserUpdateService

        user_embs = np.load(user_emb_path)
        item_embs = np.load(item_emb_path)

        if user_id >= len(user_embs) or item_id >= len(item_embs):
            return

        service = OnlineUserUpdateService(
            user_embeddings=user_embs,
            item_embeddings=item_embs,
        )
        service.update_user_embedding(user_id, item_id, rating_value)
        service.save_embeddings(user_emb_path)

    async def get_user_ratings(
        self, user_id: int, domain: Optional[str] = None, limit: int = 100
    ) -> list[Rating]:
        """Get user's ratings."""
        return await self.rating_repo.get_user_ratings(user_id, domain=domain, limit=limit)

    async def get_user_rated_item_ids(
        self, user_id: int, domain: Optional[str] = None
    ) -> list[int]:
        """Get IDs of items a user has rated."""
        return await self.rating_repo.get_user_item_ids(user_id, domain=domain)
