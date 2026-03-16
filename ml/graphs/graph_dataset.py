"""Graph-level dataset utilities for mini-batch training."""

from __future__ import annotations

import logging
from typing import Optional

import torch
from torch_geometric.data import HeteroData
from torch_geometric.loader import NeighborLoader

logger = logging.getLogger(__name__)


def create_neighbor_loader(
    data: HeteroData,
    node_type: str = "user",
    num_neighbors: Optional[list[int]] = None,
    batch_size: int = 256,
    shuffle: bool = True,
) -> NeighborLoader:
    """Create a NeighborLoader for mini-batch GraphSAGE training.

    Args:
        data: PyG HeteroData graph.
        node_type: Target node type to sample from.
        num_neighbors: Number of neighbors to sample per layer.
                       Default: [15, 10] for 2-layer GraphSAGE.
        batch_size: Number of seed nodes per batch.
        shuffle: Whether to shuffle seed nodes.

    Returns:
        PyG NeighborLoader instance.
    """
    if num_neighbors is None:
        num_neighbors = [15, 10]

    loader = NeighborLoader(
        data,
        num_neighbors={key: num_neighbors for key in data.edge_types},
        input_nodes=(node_type, None),
        batch_size=batch_size,
        shuffle=shuffle,
    )
    logger.info(
        "Created NeighborLoader: node_type=%s, neighbors=%s, batch_size=%d",
        node_type, num_neighbors, batch_size,
    )
    return loader


def create_link_prediction_data(
    data: HeteroData,
    edge_type: tuple[str, str, str] = ("user", "rates", "item"),
    neg_ratio: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create positive and negative edge samples for link prediction training.

    Args:
        data: PyG HeteroData graph.
        edge_type: The edge type to use for positive samples.
        neg_ratio: Number of negative samples per positive edge.

    Returns:
        (edge_label_index, edge_label, neg_edge_index)
    """
    pos_edge_index = data[edge_type].edge_index
    num_pos = pos_edge_index.size(1)

    src_type, _, dst_type = edge_type
    num_src = data[src_type].num_nodes
    num_dst = data[dst_type].num_nodes

    # Generate random negative edges
    num_neg = num_pos * neg_ratio
    neg_src = torch.randint(0, num_src, (num_neg,))
    neg_dst = torch.randint(0, num_dst, (num_neg,))
    neg_edge_index = torch.stack([neg_src, neg_dst], dim=0)

    # Combine positive and negative edges
    edge_label_index = torch.cat([pos_edge_index, neg_edge_index], dim=1)
    edge_label = torch.cat([
        torch.ones(num_pos),
        torch.zeros(num_neg),
    ])

    logger.info(
        "Link prediction data: %d positive, %d negative edges",
        num_pos, num_neg,
    )
    return edge_label_index, edge_label, neg_edge_index
