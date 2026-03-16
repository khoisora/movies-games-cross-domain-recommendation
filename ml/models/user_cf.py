"""User-based Collaborative Filtering baseline.

Computes user-user similarity from interaction data, then predicts
ratings from similar users' preferences (neighborhood-based approach).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz, load_npz
from sklearn.metrics.pairwise import cosine_similarity
from joblib import Parallel, delayed

logger = logging.getLogger(__name__)


class UserBasedCF:
    """User-based collaborative filtering recommender.

    Builds a user-user cosine similarity matrix, then generates
    recommendations by aggregating the ratings of similar users.
    """

    def __init__(
        self,
        num_neighbors: int = 50,
        similarity: str = "cosine",
    ) -> None:
        """
        Args:
            num_neighbors: Number of most similar users to consider.
            similarity: Similarity metric ('cosine' or 'pearson').
        """
        self.num_neighbors = num_neighbors
        self.similarity = similarity
        self.user_sim: Optional[np.ndarray] = None
        self.interaction_matrix: Optional[csr_matrix] = None
        self.num_users: int = 0
        self.num_items: int = 0

    def fit(
        self,
        interactions: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
    ) -> None:
        """Build the user similarity matrix.

        Args:
            interactions: DataFrame with user_external_id, item_external_id, rating.
            user_to_idx: User ID mapping.
            item_to_idx: Item ID mapping.
        """
        self.num_users = len(user_to_idx)
        self.num_items = len(item_to_idx)

        logger.info(
            "Building user-user similarity: %d users, %d items",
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

        # Compute user-user similarity
        if self.similarity == "pearson":
            # Center ratings per user
            user_matrix = self.interaction_matrix.toarray()
            user_means = np.true_divide(
                user_matrix.sum(axis=1),
                (user_matrix > 0).sum(axis=1),
                where=(user_matrix > 0).sum(axis=1) > 0,
            )
            user_means = np.nan_to_num(user_means)
            centered = user_matrix - user_means[:, np.newaxis]
            centered[user_matrix == 0] = 0
            sim = cosine_similarity(centered)
        else:
            # Use parallel computation for large matrices
            if self.num_users > 10000:
                n_jobs = -1  # Use all cores
                sim = cosine_similarity(self.interaction_matrix)
            else:
                sim = cosine_similarity(self.interaction_matrix)

        np.fill_diagonal(sim, 0)

        # Keep only top-K neighbors per user
        for i in range(self.num_users):
            row = sim[i]
            if self.num_neighbors < self.num_users:
                sorted_indices = np.argsort(row)[::-1]
                cutoff = min(self.num_neighbors, len(sorted_indices))
                threshold = row[sorted_indices[cutoff - 1]] if cutoff > 0 else 0
                row[row < threshold] = 0
            sim[i] = row

        self.user_sim = sim
        logger.info(
            "User similarity matrix built: shape=%s, density=%.4f",
            sim.shape, np.count_nonzero(sim) / sim.size,
        )

    def predict(self, user_idx: int) -> np.ndarray:
        """Predict scores for all items for a given user.

        Score for item j = sum(sim(u, v) * rating(v, j)) / sum(|sim(u, v)|)
        for all similar users v who rated item j.

        Args:
            user_idx: User index.

        Returns:
            Score array of shape (num_items,).
        """
        if self.user_sim is None or self.interaction_matrix is None:
            raise RuntimeError("Model not fitted")

        sim_users = self.user_sim[user_idx]
        neighbor_mask = sim_users > 0

        if not np.any(neighbor_mask):
            return np.zeros(self.num_items)

        neighbor_ratings = self.interaction_matrix[neighbor_mask].toarray()
        neighbor_sims = sim_users[neighbor_mask]

        numerator = neighbor_sims.dot(neighbor_ratings)
        # Denominator: sum of similarities of neighbors who rated each item
        rated_mask = (neighbor_ratings > 0).astype(float)
        denominator = np.abs(neighbor_sims).dot(rated_mask) + 1e-8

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

        # Exclude already rated items
        if exclude_items:
            for iid in exclude_items:
                if 0 <= iid < len(scores):
                    scores[iid] = -float("inf")

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def save(self, path: Path) -> None:
        """Save model."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "user_sim.npy", self.user_sim)
        save_npz(path / "interaction_matrix.npz", self.interaction_matrix)
        with open(path / "user_cf_meta.json", "w") as f:
            json.dump({
                "num_users": self.num_users,
                "num_items": self.num_items,
                "num_neighbors": self.num_neighbors,
                "similarity": self.similarity,
            }, f, indent=2)
        logger.info("Saved UserCF to %s", path)

    def load(self, path: Path) -> None:
        """Load model."""
        path = Path(path)
        self.user_sim = np.load(path / "user_sim.npy")
        self.interaction_matrix = load_npz(path / "interaction_matrix.npz")
        with open(path / "user_cf_meta.json") as f:
            meta = json.load(f)
        self.num_users = meta["num_users"]
        self.num_items = meta["num_items"]
        logger.info("Loaded UserCF from %s", path)
