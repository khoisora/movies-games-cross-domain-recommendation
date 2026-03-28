"""Item data access repository."""

from __future__ import annotations

from typing import Optional

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.item import Item


class ItemRepository:
    """Data access layer for Item entities."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def get_by_id(self, item_id: int) -> Optional[Item]:
        """Get an item by primary key."""
        result = await self.db.execute(select(Item).where(Item.id == item_id))
        return result.scalar_one_or_none()

    async def get_by_external_id(self, external_id: str) -> Optional[Item]:
        """Get an item by external ID (ASIN, TMDb ID, etc.)."""
        result = await self.db.execute(
            select(Item).where(Item.external_id == external_id)
        )
        return result.scalar_one_or_none()

    async def create(self, item: Item) -> Item:
        """Insert a new item."""
        self.db.add(item)
        await self.db.flush()
        await self.db.refresh(item)
        return item

    async def get_or_create_by_external_id(
        self, external_id: str, defaults: dict
    ) -> tuple[Item, bool]:
        """Get existing item or create new one. Returns (item, created)."""
        existing = await self.get_by_external_id(external_id)
        if existing:
            return existing, False
        item = Item(external_id=external_id, **defaults)
        self.db.add(item)
        await self.db.flush()
        await self.db.refresh(item)
        return item, True

    async def search(
        self,
        query: Optional[str] = None,
        domain: Optional[str] = None,
        genres: Optional[str] = None,
        offset: int = 0,
        limit: int = 20,
    ) -> tuple[list[Item], int]:
        """Search items with filters. Returns (items, total_count)."""
        stmt = select(Item)
        count_stmt = select(func.count(Item.id))

        if domain:
            stmt = stmt.where(Item.domain == domain)
            count_stmt = count_stmt.where(Item.domain == domain)
        if query:
            pattern = f"%{query}%"
            filter_cond = or_(
                Item.title.ilike(pattern),
                Item.description.ilike(pattern),
                Item.genres.ilike(pattern),
                Item.tags.ilike(pattern),
            )
            stmt = stmt.where(filter_cond)
            count_stmt = count_stmt.where(filter_cond)
        if genres:
            stmt = stmt.where(Item.genres.ilike(f"%{genres}%"))
            count_stmt = count_stmt.where(Item.genres.ilike(f"%{genres}%"))

        total = (await self.db.execute(count_stmt)).scalar_one()
        result = await self.db.execute(
            stmt.order_by(Item.rating_count.desc(), Item.id)
            .offset(offset)
            .limit(limit)
        )
        return list(result.scalars().all()), total

    async def get_by_ids(self, item_ids: list[int]) -> list[Item]:
        """Get multiple items by their IDs."""
        if not item_ids:
            return []
        result = await self.db.execute(select(Item).where(Item.id.in_(item_ids)))
        items = list(result.scalars().all())
        # Preserve original order
        id_to_item = {i.id: i for i in items}
        return [id_to_item[iid] for iid in item_ids if iid in id_to_item]

    async def count(self, domain: Optional[str] = None) -> int:
        """Count items, optionally filtered by domain."""
        stmt = select(func.count(Item.id))
        if domain:
            stmt = stmt.where(Item.domain == domain)
        result = await self.db.execute(stmt)
        return result.scalar_one()

    async def get_popular(
        self, domain: Optional[str] = None, limit: int = 20
    ) -> list[Item]:
        """Get most popular items by rating count."""
        stmt = select(Item)
        if domain:
            stmt = stmt.where(Item.domain == domain)
        result = await self.db.execute(
            stmt.order_by(Item.rating_count.desc()).limit(limit)
        )
        return list(result.scalars().all())

    async def update_rating_stats(self, item_id: int, avg: float, count: int) -> None:
        """Update computed rating statistics for an item."""
        item = await self.get_by_id(item_id)
        if item:
            item.avg_rating = avg
            item.rating_count = count
            await self.db.flush()
