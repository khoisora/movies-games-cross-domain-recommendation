"""Heterogeneous graph construction for the recommender system.

Builds a graph with:
- User nodes (learnable embeddings)
- Item nodes (Sentence-BERT embeddings)
- Optional genre nodes (learnable embeddings)
- Edges: user->item interactions, item->genre memberships
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from ml.config import MLConfig

logger = logging.getLogger(__name__)


def build_interaction_graph(
    interactions: pd.DataFrame,
    user_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
    item_embeddings: np.ndarray,
    config: MLConfig,
    item_domains: Optional[dict[str, str]] = None,
    item_genres: Optional[dict[str, str]] = None,
) -> HeteroData:
    """Build a heterogeneous PyG graph from interaction data.

    Args:
        interactions: DataFrame with user_external_id, item_external_id,
                      rating, domain columns.
        user_to_idx: Mapping from external user ID to index.
        item_to_idx: Mapping from external item ID to index.
        item_embeddings: Precomputed item text embeddings (num_items, dim).
        config: ML configuration.
        item_domains: Optional mapping from item external ID to domain.
        item_genres: Optional mapping from item external ID to genre string.

    Returns:
        PyG HeteroData object with node features and edge indices.
    """
    num_users = len(user_to_idx)
    num_items = len(item_to_idx)
    embedding_dim = item_embeddings.shape[1]

    logger.info(
        "Building heterogeneous graph: %d users, %d items, %d interactions",
        num_users, num_items, len(interactions),
    )

    data = HeteroData()

    # ── Node features ────────────────────────────────────────────────────

    # User nodes: learnable embeddings initialized from aggregated item embeddings
    user_features = _compute_initial_user_features(
        interactions, user_to_idx, item_to_idx, item_embeddings, num_users, embedding_dim
    )
    data["user"].x = torch.tensor(user_features, dtype=torch.float)
    data["user"].num_nodes = num_users

    # Item nodes: Sentence-BERT embeddings
    data["item"].x = torch.tensor(item_embeddings, dtype=torch.float)
    data["item"].num_nodes = num_items

    # ── User-Item interaction edges ──────────────────────────────────────

    user_indices = []
    item_indices = []
    edge_ratings = []

    for _, row in interactions.iterrows():
        uid = user_to_idx.get(row["user_external_id"])
        iid = item_to_idx.get(row["item_external_id"])
        if uid is not None and iid is not None:
            user_indices.append(uid)
            item_indices.append(iid)
            edge_ratings.append(float(row["rating"]))

    if user_indices:
        user_idx_t = torch.tensor(user_indices, dtype=torch.long)
        item_idx_t = torch.tensor(item_indices, dtype=torch.long)

        # User -> rates -> Item
        data["user", "rates", "item"].edge_index = torch.stack(
            [user_idx_t, item_idx_t], dim=0
        )
        data["user", "rates", "item"].edge_attr = torch.tensor(
            edge_ratings, dtype=torch.float
        ).unsqueeze(-1)

        # Reverse: Item -> rated_by -> User
        data["item", "rated_by", "user"].edge_index = torch.stack(
            [item_idx_t, user_idx_t], dim=0
        )
        data["item", "rated_by", "user"].edge_attr = torch.tensor(
            edge_ratings, dtype=torch.float
        ).unsqueeze(-1)

    logger.info(
        "Interaction edges: %d (user->item) + %d (item->user)",
        len(user_indices), len(user_indices),
    )

    # ── Genre nodes and edges (optional) ─────────────────────────────────

    if item_genres:
        genre_set: set[str] = set()
        for genres_str in item_genres.values():
            if genres_str:
                for g in genres_str.split(","):
                    g = g.strip()
                    if g:
                        genre_set.add(g)

        genre_to_idx = {g: i for i, g in enumerate(sorted(genre_set))}
        num_genres = len(genre_to_idx)

        if num_genres > 0:
            # Genre features: learnable, initialized randomly
            data["genre"].x = torch.randn(num_genres, min(64, embedding_dim))
            data["genre"].num_nodes = num_genres

            item_genre_src = []
            item_genre_dst = []

            for iid_str, genres_str in item_genres.items():
                iid = item_to_idx.get(iid_str)
                if iid is None or not genres_str:
                    continue
                for g in genres_str.split(","):
                    g = g.strip()
                    gid = genre_to_idx.get(g)
                    if gid is not None:
                        item_genre_src.append(iid)
                        item_genre_dst.append(gid)

            if item_genre_src:
                data["item", "has_genre", "genre"].edge_index = torch.stack(
                    [
                        torch.tensor(item_genre_src, dtype=torch.long),
                        torch.tensor(item_genre_dst, dtype=torch.long),
                    ],
                    dim=0,
                )
                data["genre", "genre_of", "item"].edge_index = torch.stack(
                    [
                        torch.tensor(item_genre_dst, dtype=torch.long),
                        torch.tensor(item_genre_src, dtype=torch.long),
                    ],
                    dim=0,
                )
                logger.info(
                    "Genre edges: %d genres, %d item-genre edges",
                    num_genres, len(item_genre_src),
                )

    logger.info("Graph construction complete.")
    return data


def _compute_initial_user_features(
    interactions: pd.DataFrame,
    user_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
    item_embeddings: np.ndarray,
    num_users: int,
    embedding_dim: int,
) -> np.ndarray:
    """Compute initial user node features as weighted mean of rated item embeddings."""
    user_features = np.random.randn(num_users, embedding_dim).astype(np.float32) * 0.01
    user_weights = np.zeros(num_users, dtype=np.float32)

    for _, row in interactions.iterrows():
        uid = user_to_idx.get(row["user_external_id"])
        iid = item_to_idx.get(row["item_external_id"])
        if uid is None or iid is None or iid >= len(item_embeddings):
            continue
        weight = float(row["rating"]) / 5.0
        user_features[uid] += weight * item_embeddings[iid]
        user_weights[uid] += weight

    nonzero = user_weights > 0
    user_features[nonzero] /= user_weights[nonzero, np.newaxis]

    # Normalize
    norms = np.linalg.norm(user_features, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    user_features /= norms

    return user_features


def save_graph(data: HeteroData, path: Path) -> None:
    """Save a PyG HeteroData graph to disk."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    torch.save(data, path / "graph.pt")
    logger.info("Saved graph to %s", path)


def load_graph(path: Path) -> HeteroData:
    """Load a PyG HeteroData graph from disk."""
    path = Path(path)
    data = torch.load(path / "graph.pt", weights_only=False)
    logger.info("Loaded graph from %s", path)
    return data
