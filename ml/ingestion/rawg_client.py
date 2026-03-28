"""RAWG Video Games Database API client for game metadata."""

from __future__ import annotations

import logging
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)

RAWG_BASE_URL = "https://api.rawg.io/api"


class RAWGClient:
    """Async client for the RAWG Video Games Database API.

    Fetches game metadata including title, description, genres, tags,
    release date, developers, publishers, and screenshots.
    """

    def __init__(self, api_key: str, timeout: float = 15.0) -> None:
        self.api_key = api_key
        self._client = httpx.AsyncClient(
            base_url=RAWG_BASE_URL,
            timeout=timeout,
            headers={"Accept": "application/json"},
        )

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()

    async def _get(self, path: str, params: Optional[dict] = None) -> dict[str, Any]:
        """Make a GET request to the RAWG API."""
        params = params or {}
        params["key"] = self.api_key
        response = await self._client.get(path, params=params)
        response.raise_for_status()
        return response.json()

    async def get_game(self, slug_or_id: str) -> dict[str, Any]:
        """Fetch game details and normalize to internal schema.

        Args:
            slug_or_id: RAWG game slug or numeric ID.

        Returns:
            Normalized game metadata dict.
        """
        data = await self._get(f"/games/{slug_or_id}")

        genres = ", ".join(g["name"] for g in data.get("genres", []))
        tags = ", ".join(t["name"] for t in data.get("tags", [])[:20])
        developers = ", ".join(d["name"] for d in data.get("developers", []))
        publishers = ", ".join(p["name"] for p in data.get("publishers", []))

        # Clean HTML from description
        description = data.get("description_raw") or data.get("description", "")

        return {
            "title": data["name"],
            "description": description[:2000] if description else None,
            "genres": genres or None,
            "tags": tags or None,
            "release_date": data.get("released"),
            "developer": developers or None,
            "publisher": publishers or None,
            "image_url": data.get("background_image"),
        }

    async def search_games(
        self, query: str, page: int = 1, page_size: int = 20
    ) -> list[dict[str, Any]]:
        """Search for games by name.

        Args:
            query: Search query string.
            page: Results page number.
            page_size: Number of results per page.

        Returns:
            List of simplified search result dicts.
        """
        data = await self._get(
            "/games",
            params={"search": query, "page": page, "page_size": page_size},
        )
        results = []
        for item in data.get("results", []):
            genres = ", ".join(g["name"] for g in item.get("genres", []))
            results.append({
                "rawg_id": str(item["id"]),
                "slug": item.get("slug", ""),
                "title": item["name"],
                "release_date": item.get("released"),
                "genres": genres,
                "image_url": item.get("background_image"),
            })
        return results

    async def get_popular_games(
        self, page: int = 1, page_size: int = 20
    ) -> list[dict[str, Any]]:
        """Get popular games ordered by rating."""
        data = await self._get(
            "/games",
            params={
                "ordering": "-rating",
                "page": page,
                "page_size": page_size,
            },
        )
        results = []
        for item in data.get("results", []):
            genres = ", ".join(g["name"] for g in item.get("genres", []))
            results.append({
                "rawg_id": str(item["id"]),
                "slug": item.get("slug", ""),
                "title": item["name"],
                "release_date": item.get("released"),
                "genres": genres,
                "image_url": item.get("background_image"),
            })
        return results
