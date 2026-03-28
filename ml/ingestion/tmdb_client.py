"""TMDb (The Movie Database) API client for movie metadata."""

from __future__ import annotations

import logging
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)

TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"


class TMDbClient:
    """Async client for The Movie Database API.

    Fetches movie metadata including title, overview, genres, release date,
    production companies, and poster images.
    """

    def __init__(self, api_key: str, timeout: float = 15.0) -> None:
        self.api_key = api_key
        self._client = httpx.AsyncClient(
            base_url=TMDB_BASE_URL,
            timeout=timeout,
            headers={"Accept": "application/json"},
        )

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()

    async def _get(self, path: str, params: Optional[dict] = None) -> dict[str, Any]:
        """Make a GET request to the TMDb API."""
        params = params or {}
        params["api_key"] = self.api_key
        response = await self._client.get(path, params=params)
        response.raise_for_status()
        return response.json()

    async def get_movie(self, movie_id: str) -> dict[str, Any]:
        """Fetch movie details and normalize to internal schema.

        Args:
            movie_id: TMDb movie ID (numeric string).

        Returns:
            Normalized movie metadata dict.
        """
        data = await self._get(f"/movie/{movie_id}")

        genres = ", ".join(g["name"] for g in data.get("genres", []))
        studios = ", ".join(c["name"] for c in data.get("production_companies", []))
        poster = (
            f"{TMDB_IMAGE_BASE}{data['poster_path']}"
            if data.get("poster_path")
            else None
        )

        return {
            "title": data["title"],
            "description": data.get("overview"),
            "genres": genres or None,
            "tags": None,  # TMDb doesn't have tags directly
            "release_date": data.get("release_date"),
            "studio": studios or None,
            "image_url": poster,
        }

    async def search_movies(
        self, query: str, page: int = 1
    ) -> list[dict[str, Any]]:
        """Search for movies by title.

        Args:
            query: Search query string.
            page: Results page number.

        Returns:
            List of simplified search result dicts.
        """
        data = await self._get("/search/movie", params={"query": query, "page": page})
        results = []
        for item in data.get("results", []):
            poster = (
                f"{TMDB_IMAGE_BASE}{item['poster_path']}"
                if item.get("poster_path")
                else None
            )
            results.append({
                "tmdb_id": str(item["id"]),
                "title": item["title"],
                "release_date": item.get("release_date"),
                "overview": item.get("overview", "")[:200],
                "image_url": poster,
            })
        return results

    async def get_popular_movies(self, page: int = 1) -> list[dict[str, Any]]:
        """Get currently popular movies."""
        data = await self._get("/movie/popular", params={"page": page})
        results = []
        for item in data.get("results", []):
            poster = (
                f"{TMDB_IMAGE_BASE}{item['poster_path']}"
                if item.get("poster_path")
                else None
            )
            results.append({
                "tmdb_id": str(item["id"]),
                "title": item["title"],
                "release_date": item.get("release_date"),
                "overview": item.get("overview", "")[:200],
                "image_url": poster,
            })
        return results
