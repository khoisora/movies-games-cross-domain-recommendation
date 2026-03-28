"""Item business logic service."""

from __future__ import annotations

import logging
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.item import Item
from backend.repositories.item_repo import ItemRepository
from backend.schemas.item import ItemCreate

logger = logging.getLogger(__name__)


class ItemService:
    """Handles item-related business logic."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db
        self.item_repo = ItemRepository(db)

    async def create_item(self, data: ItemCreate) -> Item:
        """Create a new item."""
        item = Item(
            external_id=data.external_id,
            domain=data.domain,
            title=data.title,
            description=data.description,
            genres=data.genres,
            tags=data.tags,
            release_date=data.release_date,
            developer=data.developer,
            publisher=data.publisher,
            image_url=data.image_url,
            metadata_source=data.metadata_source,
        )
        item.raw_text = item.build_text_representation()
        return await self.item_repo.create(item)

    async def get_item(self, item_id: int) -> Optional[Item]:
        """Get item by ID."""
        return await self.item_repo.get_by_id(item_id)

    async def search_items(
        self,
        query: Optional[str] = None,
        domain: Optional[str] = None,
        genres: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[Item], int]:
        """Search items with filters and pagination."""
        offset = (page - 1) * page_size
        return await self.item_repo.search(
            query=query, domain=domain, genres=genres,
            offset=offset, limit=page_size,
        )

    async def get_popular(
        self, domain: Optional[str] = None, limit: int = 20
    ) -> list[Item]:
        """Get popular items."""
        return await self.item_repo.get_popular(domain=domain, limit=limit)

    async def get_items_by_ids(self, item_ids: list[int]) -> list[Item]:
        """Get multiple items preserving order."""
        return await self.item_repo.get_by_ids(item_ids)
