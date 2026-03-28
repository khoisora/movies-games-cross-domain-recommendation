"""Metadata refresh job — fetches fresh metadata from external APIs.

Iterates over items that may have incomplete metadata and attempts
to enrich them from TMDb (movies) or RAWG (games).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from backend.config.settings import get_settings

logger = logging.getLogger(__name__)


async def refresh_missing_metadata(
    max_items: int = 100,
    domain: Optional[str] = None,
) -> dict:
    """Refresh metadata for items with missing descriptions or genres.

    Args:
        max_items: Maximum number of items to process per run.
        domain: Optional domain filter.

    Returns:
        Dict with job results.
    """
    settings = get_settings()

    from backend.db.session import AsyncSessionLocal
    from backend.repositories.item_repo import ItemRepository
    from sqlalchemy import select, or_
    from backend.models.item import Item

    refreshed = 0
    errors = 0

    async with AsyncSessionLocal() as session:
        item_repo = ItemRepository(session)

        # Find items with missing metadata
        stmt = select(Item).where(
            or_(
                Item.description.is_(None),
                Item.genres.is_(None),
            )
        )
        if domain:
            stmt = stmt.where(Item.domain == domain)
        stmt = stmt.limit(max_items)

        result = await session.execute(stmt)
        items = list(result.scalars().all())

        logger.info("Found %d items needing metadata refresh", len(items))

        for item in items:
            try:
                if item.domain == "movie" and settings.tmdb_api_key:
                    await _refresh_movie(item, settings.tmdb_api_key)
                    refreshed += 1
                elif item.domain == "game" and settings.rawg_api_key:
                    await _refresh_game(item, settings.rawg_api_key)
                    refreshed += 1
            except Exception as e:
                logger.warning(
                    "Failed to refresh item %d (%s): %s",
                    item.id, item.title, e,
                )
                errors += 1

            # Rate limit: small delay between API calls
            await asyncio.sleep(0.5)

        await session.commit()

    result = {
        "total_candidates": len(items),
        "refreshed": refreshed,
        "errors": errors,
    }
    logger.info("Metadata refresh complete: %s", result)
    return result


async def _refresh_movie(item: "Item", api_key: str) -> None:
    """Try to refresh a movie item from TMDb search."""
    from ingestion.tmdb_client import TMDbClient

    client = TMDbClient(api_key=api_key)
    try:
        results = await client.search_movies(item.title)
        if results:
            best = results[0]
            movie_data = await client.get_movie(best["tmdb_id"])
            if movie_data.get("description") and not item.description:
                item.description = movie_data["description"]
            if movie_data.get("genres") and not item.genres:
                item.genres = movie_data["genres"]
            if movie_data.get("image_url") and not item.image_url:
                item.image_url = movie_data["image_url"]
            if movie_data.get("release_date") and not item.release_date:
                item.release_date = movie_data["release_date"]
            item.raw_text = item.build_text_representation()
            item.metadata_source = item.metadata_source or "tmdb"
    finally:
        await client.close()


async def _refresh_game(item: "Item", api_key: str) -> None:
    """Try to refresh a game item from RAWG search."""
    from ingestion.rawg_client import RAWGClient

    client = RAWGClient(api_key=api_key)
    try:
        results = await client.search_games(item.title, page_size=5)
        if results:
            best = results[0]
            game_data = await client.get_game(best["slug"])
            if game_data.get("description") and not item.description:
                item.description = game_data["description"]
            if game_data.get("genres") and not item.genres:
                item.genres = game_data["genres"]
            if game_data.get("tags") and not item.tags:
                item.tags = game_data["tags"]
            if game_data.get("image_url") and not item.image_url:
                item.image_url = game_data["image_url"]
            if game_data.get("developer") and not item.developer:
                item.developer = game_data["developer"]
            item.raw_text = item.build_text_representation()
            item.metadata_source = item.metadata_source or "rawg"
    finally:
        await client.close()
