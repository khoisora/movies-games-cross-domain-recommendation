"""Fallback web scraping utilities for item metadata.

Used only when API data is insufficient. Scraping logic is intentionally
separated from API client logic per project requirements.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import httpx
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


class MetadataScraper:
    """Generic metadata scraper with rate-limit-friendly defaults."""

    def __init__(self, timeout: float = 15.0) -> None:
        self._client = httpx.AsyncClient(
            timeout=timeout,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                ),
            },
            follow_redirects=True,
        )

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()

    async def scrape_imdb_movie(self, imdb_id: str) -> Optional[dict[str, Any]]:
        """Scrape basic movie metadata from IMDb page.

        This is a best-effort fallback. IMDb pages may change structure.

        Args:
            imdb_id: IMDb title ID (e.g., "tt0111161").

        Returns:
            Dict with scraped fields or None if scraping fails.
        """
        url = f"https://www.imdb.com/title/{imdb_id}/"
        try:
            response = await self._client.get(url)
            response.raise_for_status()
        except httpx.HTTPError as e:
            logger.warning("Failed to scrape IMDb %s: %s", imdb_id, e)
            return None

        soup = BeautifulSoup(response.text, "html.parser")

        title_tag = soup.find("h1")
        title = title_tag.get_text(strip=True) if title_tag else None

        # Try to find plot summary
        plot_tag = soup.find("span", {"data-testid": "plot-l"})
        if not plot_tag:
            plot_tag = soup.find("span", {"data-testid": "plot-xs_to_m"})
        plot = plot_tag.get_text(strip=True) if plot_tag else None

        # Genre chips
        genre_tags = soup.find_all("a", href=lambda x: x and "/search/title/?genres=" in x)
        genres = ", ".join(g.get_text(strip=True) for g in genre_tags) or None

        if not title:
            logger.warning("Could not parse title from IMDb page %s", imdb_id)
            return None

        return {
            "title": title,
            "description": plot,
            "genres": genres,
            "metadata_source": "imdb_scraper",
        }

    async def scrape_steam_game(self, steam_app_id: str) -> Optional[dict[str, Any]]:
        """Scrape basic game metadata from Steam store page.

        Args:
            steam_app_id: Steam application ID.

        Returns:
            Dict with scraped fields or None if scraping fails.
        """
        url = f"https://store.steampowered.com/app/{steam_app_id}/"
        try:
            # Need age-check cookie for some games
            response = await self._client.get(
                url, cookies={"birthtime": "0", "mature_content": "1"}
            )
            response.raise_for_status()
        except httpx.HTTPError as e:
            logger.warning("Failed to scrape Steam %s: %s", steam_app_id, e)
            return None

        soup = BeautifulSoup(response.text, "html.parser")

        title_tag = soup.find("div", {"id": "appHubAppName"})
        title = title_tag.get_text(strip=True) if title_tag else None

        desc_tag = soup.find("div", class_="game_description_snippet")
        description = desc_tag.get_text(strip=True) if desc_tag else None

        # Genre and tag links
        genre_links = soup.select("div.details_block a[href*='/genre/']")
        genres = ", ".join(g.get_text(strip=True) for g in genre_links) or None

        tag_links = soup.select("a.app_tag")
        tags = ", ".join(t.get_text(strip=True) for t in tag_links[:15]) or None

        dev_links = soup.select("div#developers_list a")
        developers = ", ".join(d.get_text(strip=True) for d in dev_links) or None

        if not title:
            logger.warning("Could not parse title from Steam page %s", steam_app_id)
            return None

        return {
            "title": title,
            "description": description,
            "genres": genres,
            "tags": tags,
            "developer": developers,
            "metadata_source": "steam_scraper",
        }
