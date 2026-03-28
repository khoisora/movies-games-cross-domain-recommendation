"""Online user embedding update service.

When a user provides a new rating, this service updates their
live representation without retraining the full model. This enables
immediate recommendation refresh.

Update strategies:
A. Weighted running average: blend current user embedding with the
   newly rated item's embedding, weighted by rating strength.
B. Recent-history encoder: recompute user embedding from recent
   N interactions.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class OnlineUserUpdateService:
    """Manages real-time user embedding updates after new ratings.

    Maintains a cache of user embeddings that can be updated
    incrementally without model retraining.
    """

    def __init__(
        self,
        user_embeddings: Optional[np.ndarray] = None,
        item_embeddings: Optional[np.ndarray] = None,
        item_domains: Optional[dict[int, str]] = None,
        learning_rate: float = 0.3,
        recency_decay: float = 0.95,
    ) -> None:
        """
        Args:
            user_embeddings: Current user embedding matrix (num_users, dim).
            item_embeddings: Item embedding matrix (num_items, dim).
            item_domains: Mapping from item index to domain.
            learning_rate: Base step size for embedding update.
            recency_decay: Exponential decay for recency weighting.
        """
        self.user_embeddings = user_embeddings
        self.item_embeddings = item_embeddings
        self.item_domains = item_domains or {}
        self.learning_rate = learning_rate
        self.recency_decay = recency_decay

        # Track per-user update count for adaptive learning rate
        self._update_counts: dict[int, int] = {}

    def update_user_embedding(
        self,
        user_idx: int,
        item_idx: int,
        rating: float,
        max_rating: float = 5.0,
    ) -> np.ndarray:
        """Update a user's embedding after a new rating.

        Uses a weighted running average:
        new_user_emb = (1 - alpha) * current_emb + alpha * item_emb

        where alpha = learning_rate * normalized_rating * recency_factor

        Positive ratings (>= 3.5) push the user toward the item.
        Negative ratings (< 3.5) push the user away from the item.

        Args:
            user_idx: User index in the embedding matrix.
            item_idx: Rated item index.
            rating: User's rating value.
            max_rating: Maximum possible rating (for normalization).

        Returns:
            Updated user embedding vector.
        """
        if self.user_embeddings is None or self.item_embeddings is None:
            raise RuntimeError("Embeddings not loaded")

        if user_idx >= len(self.user_embeddings):
            raise ValueError(f"User index {user_idx} out of range")
        if item_idx >= len(self.item_embeddings):
            raise ValueError(f"Item index {item_idx} out of range")

        current_emb = self.user_embeddings[user_idx].copy()
        item_emb = self.item_embeddings[item_idx]

        # Normalize rating to [-1, 1] range centered at neutral
        neutral = max_rating / 2.0
        rating_signal = (rating - neutral) / neutral  # positive for liked, negative for disliked

        # Adaptive learning rate: decreases with more updates
        n_updates = self._update_counts.get(user_idx, 0)
        adaptive_lr = self.learning_rate / (1.0 + 0.1 * n_updates)

        # Compute update magnitude
        alpha = adaptive_lr * abs(rating_signal)
        alpha = min(alpha, 0.5)  # Cap to prevent overwriting

        if rating_signal >= 0:
            # Positive: move toward item
            updated = (1 - alpha) * current_emb + alpha * item_emb
        else:
            # Negative: move away from item
            updated = (1 + alpha) * current_emb - alpha * item_emb

        # L2 normalize
        norm = np.linalg.norm(updated)
        if norm > 0:
            updated = updated / norm

        # Store updated embedding
        self.user_embeddings[user_idx] = updated
        self._update_counts[user_idx] = n_updates + 1

        logger.debug(
            "Updated user %d embedding: rating=%.1f, signal=%.2f, alpha=%.4f",
            user_idx, rating, rating_signal, alpha,
        )
        return updated

    def recompute_from_history(
        self,
        user_idx: int,
        item_ids: list[int],
        ratings: list[float],
        max_history: int = 50,
        max_rating: float = 5.0,
    ) -> np.ndarray:
        """Recompute user embedding from recent interaction history.

        Strategy B: instead of incremental update, recompute from scratch
        using a recency-weighted average of rated item embeddings.

        Args:
            user_idx: User index.
            item_ids: List of recently rated item indices (most recent last).
            ratings: Corresponding ratings.
            max_history: Maximum number of recent items to consider.
            max_rating: Maximum possible rating.

        Returns:
            Recomputed user embedding vector.
        """
        if self.item_embeddings is None:
            raise RuntimeError("Item embeddings not loaded")

        # Take most recent items
        item_ids = item_ids[-max_history:]
        ratings = ratings[-max_history:]

        embedding_dim = self.item_embeddings.shape[1]
        weighted_sum = np.zeros(embedding_dim, dtype=np.float32)
        total_weight = 0.0

        for i, (item_idx, rating) in enumerate(zip(item_ids, ratings)):
            if item_idx >= len(self.item_embeddings):
                continue

            # Recency weight: more recent items get higher weight
            recency = self.recency_decay ** (len(item_ids) - 1 - i)

            # Rating weight: normalized to [0, 1]
            rating_weight = rating / max_rating

            # Domain-aware weight: slight bonus for cross-domain items
            domain_weight = 1.0
            if self.item_domains.get(item_idx):
                # Could add domain-specific weighting here
                domain_weight = 1.0

            weight = recency * rating_weight * domain_weight
            weighted_sum += weight * self.item_embeddings[item_idx]
            total_weight += weight

        if total_weight > 0:
            embedding = weighted_sum / total_weight
        else:
            embedding = np.zeros(embedding_dim, dtype=np.float32)

        # L2 normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        if self.user_embeddings is not None and user_idx < len(self.user_embeddings):
            self.user_embeddings[user_idx] = embedding

        return embedding

    def initialize_cold_user(
        self,
        user_idx: int,
        preferred_item_ids: list[int],
        preferred_ratings: Optional[list[float]] = None,
    ) -> np.ndarray:
        """Initialize embedding for a cold-start user from seed preferences.

        Used during onboarding when a user selects favorite items.

        Args:
            user_idx: New user index.
            preferred_item_ids: Item IDs the user selected as favorites.
            preferred_ratings: Optional ratings (default: all 5.0).

        Returns:
            Initialized user embedding.
        """
        if preferred_ratings is None:
            preferred_ratings = [5.0] * len(preferred_item_ids)

        return self.recompute_from_history(
            user_idx=user_idx,
            item_ids=preferred_item_ids,
            ratings=preferred_ratings,
        )

    def save_embeddings(self, path: Path) -> None:
        """Save current user embeddings to disk."""
        if self.user_embeddings is not None:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, self.user_embeddings)
            logger.info("Saved user embeddings to %s", path)

    def load_embeddings(self, path: Path) -> None:
        """Load user embeddings from disk."""
        path = Path(path)
        if path.exists():
            self.user_embeddings = np.load(path)
            logger.info("Loaded user embeddings (%s) from %s", self.user_embeddings.shape, path)
