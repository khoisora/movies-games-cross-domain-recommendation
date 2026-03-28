"""Unified retriever that orchestrates the full recommendation pipeline.

Flow:
1. Look up or compute user embedding
2. Optionally transform via a projection model
3. Query FAISS ANN index
4. Apply domain filtering
5. Return ranked item list
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from ml.retrieval.ann_index import FAISSIndex

logger = logging.getLogger(__name__)


class Retriever:
    """Main retriever that coordinates embedding lookup and ANN search.

    Supports multiple retrieval modes:
    - movie-only: retrieve only movies
    - game-only: retrieve only games
    - cross-domain: retrieve target domain items
    - blended: retrieve from all domains
    """

    def __init__(
        self,
        ann_index: FAISSIndex,
        user_embeddings: Optional[np.ndarray] = None,
        item_embeddings: Optional[np.ndarray] = None,
        projection_model: Optional[object] = None,
    ) -> None:
        """
        Args:
            ann_index: Built FAISS index.
            user_embeddings: Precomputed user embeddings (num_users, dim).
            item_embeddings: Item embeddings (for online user update).
            projection_model: Optional model with .compute_user_embedding() for query transformation.
        """
        self.ann_index = ann_index
        self.user_embeddings = user_embeddings
        self.item_embeddings = item_embeddings
        self.projection_model = projection_model

    def retrieve(
        self,
        user_idx: Optional[int] = None,
        user_embedding: Optional[np.ndarray] = None,
        top_k: int = 50,
        target_domain: Optional[str] = None,
        exclude_items: Optional[set[int]] = None,
    ) -> list[tuple[int, float]]:
        """Retrieve top-K items for a user.

        Args:
            user_idx: User index (for lookup in precomputed embeddings).
            user_embedding: Direct user embedding vector (overrides user_idx).
            top_k: Number of items to retrieve.
            target_domain: Domain filter ('movie', 'game', or None for all).
            exclude_items: Item IDs to exclude (e.g., already rated).

        Returns:
            List of (item_id, score) tuples sorted by relevance.
        """
        # Get user embedding
        if user_embedding is not None:
            query = user_embedding
        elif user_idx is not None and self.user_embeddings is not None:
            query = self.user_embeddings[user_idx]
        else:
            raise ValueError("Must provide either user_idx or user_embedding")

        # Transform through projection model if available
        if self.projection_model is not None:
            query = self.projection_model.compute_user_embedding(query)

        # Search ANN index
        results = self.ann_index.search(
            query=query,
            top_k=top_k,
            domain=target_domain,
            exclude_ids=exclude_items,
        )

        return results

    def retrieve_cross_domain(
        self,
        user_idx: int,
        source_domain: str,
        target_domain: str,
        top_k: int = 20,
        exclude_items: Optional[set[int]] = None,
        source_item_ids: Optional[list[int]] = None,
        source_ratings: Optional[list[float]] = None,
    ) -> list[tuple[int, float]]:
        """Retrieve items in target domain based on source domain history.

        For cross-domain recommendations, we can optionally re-weight
        the user embedding toward the source domain items.

        Args:
            user_idx: User index.
            source_domain: Domain the user interacted with.
            target_domain: Domain to recommend from.
            top_k: Number of items to retrieve.
            exclude_items: Items to exclude.
            source_item_ids: Item indices the user rated in source domain.
            source_ratings: Corresponding ratings.

        Returns:
            List of (item_id, score) tuples.
        """
        if self.user_embeddings is None:
            raise ValueError("User embeddings required for cross-domain retrieval")

        query = self.user_embeddings[user_idx].copy()

        # Optionally weight toward source domain items
        if (
            source_item_ids
            and source_ratings
            and self.item_embeddings is not None
        ):
            source_emb = np.zeros_like(query)
            total_weight = 0.0
            for iid, rating in zip(source_item_ids, source_ratings):
                if 0 <= iid < len(self.item_embeddings):
                    w = rating / 5.0
                    source_emb += w * self.item_embeddings[iid]
                    total_weight += w
            if total_weight > 0:
                source_emb /= total_weight
                # Blend: 60% general user embedding + 40% source-domain-focused
                query = 0.6 * query + 0.4 * source_emb
                # Re-normalize
                norm = np.linalg.norm(query)
                if norm > 0:
                    query /= norm

        return self.retrieve(
            user_embedding=query,
            top_k=top_k,
            target_domain=target_domain,
            exclude_items=exclude_items,
        )

    @classmethod
    def load(
        cls,
        index_path: Path,
        user_embeddings_path: Optional[Path] = None,
        item_embeddings_path: Optional[Path] = None,
    ) -> Retriever:
        """Load a retriever from saved artifacts.

        Args:
            index_path: Path to saved FAISS index directory.
            user_embeddings_path: Path to saved user embeddings (.npy).
            item_embeddings_path: Path to saved item embeddings (.npy).

        Returns:
            Configured Retriever instance.
        """
        ann_index = FAISSIndex(dimension=0)
        ann_index.load(index_path)

        user_emb = None
        if user_embeddings_path and user_embeddings_path.exists():
            user_emb = np.load(user_embeddings_path)

        item_emb = None
        if item_embeddings_path and item_embeddings_path.exists():
            item_emb = np.load(item_embeddings_path)

        return cls(
            ann_index=ann_index,
            user_embeddings=user_emb,
            item_embeddings=item_emb,
        )
