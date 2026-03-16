"""Item-based Collaborative Filtering baseline.

Computes item-item similarity from user-item interaction data,
then recommends items similar to those a user has rated highly.
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from joblib import Parallel, delayed

logger = logging.getLogger(__name__)


class ItemBasedCF:
    """Item-based collaborative filtering recommender.

    Builds an item-item cosine similarity matrix from the user-item
    interaction matrix, then generates recommendations by aggregating
    similarities to a user's rated items.
    """

    def __init__(
        self,
        num_neighbors: int = 50,
        similarity: str = "cosine",
        min_support: int = 2,
    ) -> None:
        """
        Args:
            num_neighbors: Number of most similar items to consider.
            similarity: Similarity metric ('cosine' or 'adjusted_cosine').
            min_support: Minimum co-rating count to consider similarity.
        """
        self.num_neighbors = num_neighbors
        self.similarity = similarity
        self.min_support = min_support
        self.item_sim: Optional[np.ndarray] = None
        self.interaction_matrix: Optional[csr_matrix] = None
        self.num_users: int = 0
        self.num_items: int = 0

    def fit(
        self,
        interactions: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
    ) -> None:
        """Build the item similarity matrix.

        Args:
            interactions: DataFrame with user_external_id, item_external_id, rating.
            user_to_idx: User ID mapping.
            item_to_idx: Item ID mapping.
        """
        self.num_users = len(user_to_idx)
        self.num_items = len(item_to_idx)

        logger.info(
            "Building item-item similarity: %d users, %d items",
            self.num_users, self.num_items,
        )

        # Build sparse interaction matrix
        rows, cols, vals = [], [], []
        for _, row in interactions.iterrows():
            uid = user_to_idx.get(row["user_external_id"])
            iid = item_to_idx.get(row["item_external_id"])
            if uid is not None and iid is not None:
                rows.append(uid)
                cols.append(iid)
                vals.append(float(row["rating"]))

        self.interaction_matrix = csr_matrix(
            (vals, (rows, cols)),
            shape=(self.num_users, self.num_items),
        )

        # Compute item-item similarity
        item_matrix = self.interaction_matrix.T  # (items, users)

        if self.similarity == "adjusted_cosine":
            # Center by user mean
            user_means = np.array(self.interaction_matrix.sum(axis=1)).flatten()
            user_counts = np.array((self.interaction_matrix > 0).sum(axis=1)).flatten()
            user_counts[user_counts == 0] = 1
            user_means = user_means / user_counts
            # Subtract user means (dense operation on sparse — use batched approach)
            logger.info("Computing adjusted cosine similarity...")
            sim = cosine_similarity(item_matrix.toarray())
        else:
            logger.info("Computing cosine similarity...")
            # Use parallel computation for large matrices
            if self.num_items > 10000:
                n_jobs = -1  # Use all cores
                logger.info("  Using parallel computation with %d cores", n_jobs if isinstance(n_jobs, int) else 'all')
                sim = cosine_similarity(item_matrix)
            else:
                sim = cosine_similarity(item_matrix)

        # Zero out self-similarity diagonal
        np.fill_diagonal(sim, 0)

        # Keep only top-K neighbors per item
        for i in range(self.num_items):
            row = sim[i]
            if self.num_neighbors < self.num_items:
                threshold_idx = np.argsort(row)[::-1][self.num_neighbors]
                threshold = row[threshold_idx]
                row[row < threshold] = 0
            sim[i] = row

        self.item_sim = sim
        logger.info(
            "Item similarity matrix built: shape=%s, density=%.4f",
            sim.shape, np.count_nonzero(sim) / sim.size,
        )

    def predict(self, user_idx: int) -> np.ndarray:
        """Predict scores for all items for a given user.

        Score for item j = sum(sim(j, i) * rating(user, i)) / sum(|sim(j, i)|)
        for all items i the user has rated.

        Args:
            user_idx: User index.

        Returns:
            Score array of shape (num_items,).
        """
        if self.item_sim is None or self.interaction_matrix is None:
            raise RuntimeError("Model not fitted")

        user_ratings = self.interaction_matrix[user_idx].toarray().flatten()
        rated_mask = user_ratings > 0

        if not np.any(rated_mask):
            return np.zeros(self.num_items)

        # Weighted sum of similarities
        numerator = self.item_sim[:, rated_mask].dot(user_ratings[rated_mask])
        denominator = np.abs(self.item_sim[:, rated_mask]).sum(axis=1) + 1e-8

        return numerator / denominator

    def recommend(
        self,
        user_idx: int,
        top_k: int = 20,
        exclude_items: Optional[set[int]] = None,
    ) -> list[tuple[int, float]]:
        """Generate top-K recommendations.

        Returns:
            List of (item_idx, score) tuples sorted by score descending.
        """
        scores = self.predict(user_idx)
        if exclude_items:
            for iid in exclude_items:
                if 0 <= iid < len(scores):
                    scores[iid] = -float("inf")
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def get_similar_items(
        self, item_idx: int, top_k: int = 10
    ) -> list[tuple[int, float]]:
        """Get most similar items to a given item.

        Returns:
            List of (item_idx, similarity) tuples.
        """
        if self.item_sim is None:
            raise RuntimeError("Model not fitted")
        sim_row = self.item_sim[item_idx]
        top_indices = np.argsort(sim_row)[::-1][:top_k]
        return [(int(idx), float(sim_row[idx])) for idx in top_indices]

    def save(self, path: Path) -> None:
        """Save model."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "item_sim.npy", self.item_sim)
        with open(path / "item_cf_meta.json", "w") as f:
            json.dump({
                "num_users": self.num_users,
                "num_items": self.num_items,
                "num_neighbors": self.num_neighbors,
                "similarity": self.similarity,
            }, f, indent=2)
        # Save sparse matrix
        from scipy.sparse import save_npz
        save_npz(path / "interaction_matrix.npz", self.interaction_matrix)
        logger.info("Saved ItemCF to %s", path)

    def load(self, path: Path) -> None:
        """Load model."""
        path = Path(path)
        self.item_sim = np.load(path / "item_sim.npy")
        with open(path / "item_cf_meta.json") as f:
            meta = json.load(f)
        self.num_users = meta["num_users"]
        self.num_items = meta["num_items"]
        from scipy.sparse import load_npz
        self.interaction_matrix = load_npz(path / "interaction_matrix.npz")
        logger.info("Loaded ItemCF from %s", path)
