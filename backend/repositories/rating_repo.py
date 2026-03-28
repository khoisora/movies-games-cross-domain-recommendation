"""Rating data access repository."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.rating import Rating


class RatingRepository:
    """Data access layer for Rating entities."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create(self, rating: Rating) -> Rating:
        """Insert a new rating."""
        self.db.add(rating)
        await self.db.flush()
        await self.db.refresh(rating)
        return rating

    async def get_by_user_and_item(
        self, user_id: int, item_id: int
    ) -> Optional[Rating]:
        """Get a rating for a specific user-item pair."""
        result = await self.db.execute(
            select(Rating).where(
                Rating.user_id == user_id, Rating.item_id == item_id
            )
        )
        return result.scalar_one_or_none()

    async def upsert(self, rating: Rating) -> Rating:
        """Insert or update a rating."""
        existing = await self.get_by_user_and_item(rating.user_id, rating.item_id)
        if existing:
            existing.rating = rating.rating
            existing.review_text = rating.review_text
            existing.interaction_type = rating.interaction_type
            await self.db.flush()
            await self.db.refresh(existing)
            return existing
        return await self.create(rating)

    async def get_user_ratings(
        self,
        user_id: int,
        domain: Optional[str] = None,
        limit: int = 100,
    ) -> list[Rating]:
        """Get all ratings for a user, optionally filtered by domain."""
        stmt = select(Rating).where(Rating.user_id == user_id)
        if domain:
            stmt = stmt.where(Rating.domain == domain)
        result = await self.db.execute(
            stmt.order_by(Rating.created_at.desc()).limit(limit)
        )
        return list(result.scalars().all())

    async def get_item_ratings(self, item_id: int, limit: int = 100) -> list[Rating]:
        """Get all ratings for an item."""
        result = await self.db.execute(
            select(Rating)
            .where(Rating.item_id == item_id)
            .order_by(Rating.created_at.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def count(
        self,
        domain: Optional[str] = None,
        since: Optional[datetime] = None,
    ) -> int:
        """Count ratings with optional filters."""
        stmt = select(func.count(Rating.id))
        if domain:
            stmt = stmt.where(Rating.domain == domain)
        if since:
            stmt = stmt.where(Rating.created_at >= since)
        result = await self.db.execute(stmt)
        return result.scalar_one()

    async def get_item_avg_rating(self, item_id: int) -> tuple[float, int]:
        """Get average rating and count for an item."""
        result = await self.db.execute(
            select(func.avg(Rating.rating), func.count(Rating.id)).where(
                Rating.item_id == item_id
            )
        )
        row = result.one()
        avg = float(row[0]) if row[0] is not None else 0.0
        count = int(row[1])
        return avg, count

    async def get_all_interactions(
        self,
        domain: Optional[str] = None,
        since: Optional[datetime] = None,
        limit: Optional[int] = None,
    ) -> list[Rating]:
        """Bulk fetch interactions for training data export."""
        stmt = select(Rating)
        if domain:
            stmt = stmt.where(Rating.domain == domain)
        if since:
            stmt = stmt.where(Rating.created_at >= since)
        stmt = stmt.order_by(Rating.timestamp, Rating.created_at)
        if limit:
            stmt = stmt.limit(limit)
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def get_user_item_ids(
        self, user_id: int, domain: Optional[str] = None
    ) -> list[int]:
        """Get item IDs a user has interacted with."""
        stmt = select(Rating.item_id).where(Rating.user_id == user_id)
        if domain:
            stmt = stmt.where(Rating.domain == domain)
        result = await self.db.execute(stmt)
        return [row[0] for row in result.all()]
