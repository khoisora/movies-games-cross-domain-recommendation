"""Popularity-based baseline model.

Recommends items based on:
- Global popularity (rating count)
- Domain-specific popularity
- Recent trending items
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class PopularityModel:
    """Popularity-based recommendation baseline.

    Ranks items by weighted combination of rating count and average rating.
    Supports domain-specific and global popularity.
    """

    def __init__(self, count_weight: float = 0.7, rating_weight: float = 0.3) -> None:
        """
        Args:
            count_weight: Weight for normalized rating count in popularity score.
            rating_weight: Weight for normalized average rating.
        """
        self.count_weight = count_weight
        self.rating_weight = rating_weight
        self.item_scores: Optional[np.ndarray] = None
        self.item_domains: Optional[np.ndarray] = None
        self.num_items: int = 0

    def fit(
        self,
        interactions: pd.DataFrame,
        item_to_idx: dict[str, int],
        item_domains: Optional[dict[str, str]] = None,
    ) -> None:
        """Compute popularity scores from interaction data.

        Args:
            interactions: DataFrame with item_external_id, rating, domain.
            item_to_idx: Item ID mapping.
            item_domains: Optional mapping from item ID to domain.
        """
        self.num_items = len(item_to_idx)

        counts = np.zeros(self.num_items, dtype=np.float32)
        rating_sums = np.zeros(self.num_items, dtype=np.float32)
        domains = ["unknown"] * self.num_items

        for _, row in interactions.iterrows():
            iid = item_to_idx.get(row["item_external_id"])
            if iid is not None:
                counts[iid] += 1
                rating_sums[iid] += float(row["rating"])
                if "domain" in row:
                    domains[iid] = row["domain"]

        avg_ratings = np.where(counts > 0, rating_sums / counts, 0.0)

        # Normalize to [0, 1]
        max_count = max(counts.max(), 1)
        norm_counts = counts / max_count
        norm_ratings = avg_ratings / 5.0

        self.item_scores = (
            self.count_weight * norm_counts + self.rating_weight * norm_ratings
        )
        self.item_domains = np.array(domains)

        if item_domains:
            for iid_str, domain in item_domains.items():
                iid = item_to_idx.get(iid_str)
                if iid is not None:
                    self.item_domains[iid] = domain

        logger.info("Popularity model fitted: %d items", self.num_items)

    def recommend(
        self,
        top_k: int = 20,
        domain: Optional[str] = None,
        exclude_items: Optional[set[int]] = None,
    ) -> list[tuple[int, float]]:
        """Get top-K popular items.

        Args:
            top_k: Number of items to return.
            domain: Filter by domain ('movie' or 'game').
            exclude_items: Item indices to exclude.

        Returns:
            List of (item_idx, score) tuples sorted by popularity.
        """
        if self.item_scores is None:
            raise RuntimeError("Model not fitted")

        scores = self.item_scores.copy()

        if domain and self.item_domains is not None:
            mask = self.item_domains != domain
            scores[mask] = -float("inf")

        if exclude_items:
            for iid in exclude_items:
                if 0 <= iid < len(scores):
                    scores[iid] = -float("inf")

        top_k_int = int(top_k)
        top_indices = np.argsort(scores)[::-1][:top_k_int]
        return [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > -float("inf")]

    def save(self, path: Path) -> None:
        """Save model."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "popularity_scores.npy", self.item_scores)
        np.save(path / "item_domains.npy", self.item_domains)
        with open(path / "popularity_meta.json", "w") as f:
            json.dump({
                "num_items": self.num_items,
                "count_weight": self.count_weight,
                "rating_weight": self.rating_weight,
            }, f, indent=2)
        logger.info("Saved PopularityModel to %s", path)

    def load(self, path: Path) -> None:
        """Load model."""
        path = Path(path)
        self.item_scores = np.load(path / "popularity_scores.npy")
        self.item_domains = np.load(path / "item_domains.npy", allow_pickle=True)
        with open(path / "popularity_meta.json") as f:
            meta = json.load(f)
        self.num_items = meta["num_items"]
        logger.info("Loaded PopularityModel from %s", path)
