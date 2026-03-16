"""User feature engineering utilities.

Computes aggregated user feature vectors from interaction history,
including domain preference statistics and recency weighting.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_user_interaction_features(
    interactions: pd.DataFrame,
    user_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
    item_embeddings: np.ndarray,
    num_users: Optional[int] = None,
) -> np.ndarray:
    """Compute user feature vectors by aggregating item embeddings.

    For each user, computes a weighted average of the embeddings of
    items they've interacted with, weighted by normalized rating.

    Args:
        interactions: DataFrame with user_external_id, item_external_id,
                      rating, domain columns.
        user_to_idx: Mapping from external user ID to index.
        item_to_idx: Mapping from external item ID to index.
        item_embeddings: Precomputed item embeddings (num_items, dim).
        num_users: Total number of users (defaults to len(user_to_idx)).

    Returns:
        User feature matrix of shape (num_users, embedding_dim).
    """
    if num_users is None:
        num_users = len(user_to_idx)
    embedding_dim = item_embeddings.shape[1]

    user_features = np.zeros((num_users, embedding_dim), dtype=np.float32)
    user_weights = np.zeros(num_users, dtype=np.float32)

    for _, row in interactions.iterrows():
        uid_str = row["user_external_id"]
        iid_str = row["item_external_id"]
        rating = float(row["rating"])

        uid = user_to_idx.get(uid_str)
        iid = item_to_idx.get(iid_str)
        if uid is None or iid is None or iid >= len(item_embeddings):
            continue

        # Normalize rating to [0, 1] (from [1, 5])
        weight = (rating - 1.0) / 4.0
        user_features[uid] += weight * item_embeddings[iid]
        user_weights[uid] += weight

    # Normalize by total weight
    nonzero = user_weights > 0
    user_features[nonzero] /= user_weights[nonzero, np.newaxis]

    n_active = np.sum(nonzero)
    logger.info(
        "Computed user features: %d/%d users have interactions",
        n_active, num_users,
    )
    return user_features


def compute_user_domain_stats(
    interactions: pd.DataFrame,
    user_to_idx: dict[str, int],
) -> np.ndarray:
    """Compute per-user domain preference statistics.

    Returns a matrix of shape (num_users, 6) with columns:
    [movie_count, game_count, movie_avg_rating, game_avg_rating,
     movie_fraction, game_fraction]
    """
    num_users = len(user_to_idx)
    stats = np.zeros((num_users, 6), dtype=np.float32)

    grouped = interactions.groupby("user_external_id")
    for uid_str, group in grouped:
        uid = user_to_idx.get(uid_str)
        if uid is None:
            continue

        movies = group[group["domain"] == "movie"]
        games = group[group["domain"] == "game"]
        total = len(group)

        stats[uid, 0] = len(movies)
        stats[uid, 1] = len(games)
        stats[uid, 2] = movies["rating"].mean() if len(movies) > 0 else 0.0
        stats[uid, 3] = games["rating"].mean() if len(games) > 0 else 0.0
        stats[uid, 4] = len(movies) / total if total > 0 else 0.0
        stats[uid, 5] = len(games) / total if total > 0 else 0.0

    logger.info("Computed domain stats for %d users", num_users)
    return stats
