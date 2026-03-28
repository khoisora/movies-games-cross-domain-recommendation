"""Metadata service — fetches item metadata from external APIs."""

from __future__ import annotations

import logging
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.item import Item
from backend.repositories.item_repo import ItemRepository
from backend.schemas.item import ItemCreate

logger = logging.getLogger(__name__)


class MetadataService:
    """Orchestrates metadata enrichment from external APIs."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db
        self.item_repo = ItemRepository(db)

    async def ingest_movie_from_tmdb(self, tmdb_id: str) -> Item:
        """Fetch a movie from TMDb and store it.

        The actual TMDb client is in ingestion/tmdb_client.py.
        This service method orchestrates the fetch + store flow.
        """
        from ingestion.tmdb_client import TMDbClient
        from backend.config.settings import get_settings

        settings = get_settings()
        client = TMDbClient(api_key=settings.tmdb_api_key)

        try:
            movie_data = await client.get_movie(tmdb_id)
        finally:
            await client.close()

        item_data = ItemCreate(
            external_id=f"tmdb_{tmdb_id}",
            domain="movie",
            title=movie_data["title"],
            description=movie_data.get("description"),
            genres=movie_data.get("genres"),
            tags=movie_data.get("tags"),
            release_date=movie_data.get("release_date"),
            developer=movie_data.get("studio"),
            image_url=movie_data.get("image_url"),
            metadata_source="tmdb",
        )
        item, created = await self.item_repo.get_or_create_by_external_id(
            external_id=item_data.external_id,
            defaults=item_data.model_dump(exclude={"external_id"}),
        )
        if created:
            item.raw_text = item.build_text_representation()
            await self.db.flush()
        return item

    async def ingest_game_from_rawg(self, rawg_slug: str) -> Item:
        """Fetch a game from RAWG and store it."""
        from ingestion.rawg_client import RAWGClient
        from backend.config.settings import get_settings

        settings = get_settings()
        client = RAWGClient(api_key=settings.rawg_api_key)

        try:
            game_data = await client.get_game(rawg_slug)
        finally:
            await client.close()

        item_data = ItemCreate(
            external_id=f"rawg_{rawg_slug}",
            domain="game",
            title=game_data["title"],
            description=game_data.get("description"),
            genres=game_data.get("genres"),
            tags=game_data.get("tags"),
            release_date=game_data.get("release_date"),
            developer=game_data.get("developer"),
            publisher=game_data.get("publisher"),
            image_url=game_data.get("image_url"),
            metadata_source="rawg",
        )
        item, created = await self.item_repo.get_or_create_by_external_id(
            external_id=item_data.external_id,
            defaults=item_data.model_dump(exclude={"external_id"}),
        )
        if created:
            item.raw_text = item.build_text_representation()
            await self.db.flush()
        return item

    async def refresh_item_metadata(self, item_id: int) -> Optional[Item]:
        """Re-fetch metadata for an existing item from its original source."""
        item = await self.item_repo.get_by_id(item_id)
        if not item or not item.external_id:
            return None

        if item.metadata_source == "tmdb" and item.external_id.startswith("tmdb_"):
            tmdb_id = item.external_id.replace("tmdb_", "")
            return await self.ingest_movie_from_tmdb(tmdb_id)
        elif item.metadata_source == "rawg" and item.external_id.startswith("rawg_"):
            rawg_slug = item.external_id.replace("rawg_", "")
            return await self.ingest_game_from_rawg(rawg_slug)

        logger.warning("Cannot refresh item %d — unknown source %s", item_id, item.metadata_source)
        return item
