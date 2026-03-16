"""GraphSAGE model for heterogeneous graph embedding enrichment.

GraphSAGE learns node representations by sampling and aggregating
features from local graph neighborhoods. In this system it enriches
raw Sentence-BERT item embeddings and initial user embeddings with
collaborative signals from the user-item interaction graph.

The enriched embeddings are then consumed by the two-tower retrieval
model for efficient serving.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv

logger = logging.getLogger(__name__)


class HeteroGraphSAGE(nn.Module):
    """Heterogeneous GraphSAGE encoder for the recommender graph.

    Supports multiple node types (user, item, optionally genre) and
    multiple edge types (rates, rated_by, has_genre, genre_of).

    Architecture:
        Input → Linear projection per node type → N GraphSAGE layers → Output

    Each layer applies SAGEConv per edge type and aggregates via mean.
    """

    def __init__(
        self,
        in_channels_dict: dict[str, int],
        hidden_channels: int = 256,
        out_channels: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        metadata: Optional[tuple] = None,
    ) -> None:
        """
        Args:
            in_channels_dict: Input feature dimensions per node type.
                e.g., {"user": 384, "item": 384, "genre": 64}
            hidden_channels: Hidden layer dimension.
            out_channels: Output embedding dimension.
            num_layers: Number of GraphSAGE layers.
            dropout: Dropout rate between layers.
            metadata: Graph metadata (node_types, edge_types) for HeteroConv.
                If None, will be inferred from in_channels_dict with
                default edge types.
        """
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        # Input projection to common hidden dimension
        self.input_projections = nn.ModuleDict()
        for node_type, in_dim in in_channels_dict.items():
            self.input_projections[node_type] = nn.Linear(in_dim, hidden_channels)

        # GraphSAGE convolution layers
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_dim = hidden_channels
            out_dim = out_channels if i == num_layers - 1 else hidden_channels
            conv = self._build_hetero_conv(in_dim, out_dim, metadata)
            self.convs.append(conv)

        # Layer normalization per node type per layer
        self.norms = nn.ModuleList()
        for i in range(num_layers):
            dim = out_channels if i == num_layers - 1 else hidden_channels
            norm_dict = nn.ModuleDict()
            for node_type in in_channels_dict.keys():
                norm_dict[node_type] = nn.LayerNorm(dim)
            self.norms.append(norm_dict)

    def _build_hetero_conv(
        self, in_channels: int, out_channels: int, metadata: Optional[tuple]
    ) -> HeteroConv:
        """Build a HeteroConv layer with SAGEConv per edge type."""
        convs = {}

        # Default edge types if metadata not provided
        default_edge_types = [
            ("user", "rates", "item"),
            ("item", "rated_by", "user"),
        ]

        edge_types = metadata[1] if metadata else default_edge_types

        for edge_type in edge_types:
            convs[edge_type] = SAGEConv(
                (in_channels, in_channels),
                out_channels,
            )

        return HeteroConv(convs, aggr="mean")

    def forward(self, data: HeteroData) -> dict[str, torch.Tensor]:
        """Forward pass: produce enriched embeddings for all node types.

        Args:
            data: PyG HeteroData with node features and edge indices.

        Returns:
            Dictionary mapping node type to enriched embeddings.
        """
        # Project input features to common dimension
        x_dict = {}
        for node_type, proj in self.input_projections.items():
            if node_type in data.node_types and hasattr(data[node_type], "x"):
                x_dict[node_type] = proj(data[node_type].x)

        # Apply GraphSAGE layers
        for i, conv in enumerate(self.convs):
            x_dict_new = conv(x_dict, data.edge_index_dict)

            # Apply normalization, activation, dropout
            for node_type in x_dict_new:
                x_new = x_dict_new[node_type]
                if node_type in self.norms[i]:
                    x_new = self.norms[i][node_type](x_new)
                if i < self.num_layers - 1:
                    x_new = F.relu(x_new)
                    x_new = F.dropout(x_new, p=self.dropout, training=self.training)
                # Residual connection if dimensions match
                if node_type in x_dict and x_dict[node_type].shape == x_new.shape:
                    x_new = x_new + x_dict[node_type]
                x_dict_new[node_type] = x_new

            x_dict = x_dict_new

        return x_dict

    def get_embeddings(self, data: HeteroData) -> dict[str, torch.Tensor]:
        """Get L2-normalized embeddings for all node types.

        This is the primary interface for downstream consumption by
        the two-tower model and ANN index.
        """
        self.eval()
        with torch.no_grad():
            x_dict = self.forward(data)
            for node_type in x_dict:
                x_dict[node_type] = F.normalize(x_dict[node_type], p=2, dim=-1)
        return x_dict


class GraphSAGELinkPredictor(nn.Module):
    """Link prediction head for GraphSAGE training.

    Used during training to compute edge scores via dot product
    between source and destination node embeddings.
    """

    def __init__(self, in_channels: int, hidden_channels: int = 128) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_channels, 1),
        )

    def forward(
        self, x_src: torch.Tensor, x_dst: torch.Tensor
    ) -> torch.Tensor:
        """Predict link probability between source and destination nodes.

        Args:
            x_src: Source node embeddings (batch_size, dim).
            x_dst: Destination node embeddings (batch_size, dim).

        Returns:
            Predicted scores (batch_size,).
        """
        combined = torch.cat([x_src, x_dst], dim=-1)
        return self.mlp(combined).squeeze(-1)

    def forward_dot(
        self, x_src: torch.Tensor, x_dst: torch.Tensor
    ) -> torch.Tensor:
        """Simple dot product scoring."""
        return (x_src * x_dst).sum(dim=-1)


def save_graphsage(
    model: HeteroGraphSAGE,
    predictor: Optional[GraphSAGELinkPredictor],
    path: Path,
    metadata: Optional[dict] = None,
) -> None:
    """Save GraphSAGE model checkpoint."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / "graphsage_model.pt")
    if predictor:
        torch.save(predictor.state_dict(), path / "graphsage_predictor.pt")
    if metadata:
        import json
        with open(path / "graphsage_meta.json", "w") as f:
            json.dump(metadata, f, indent=2)
    logger.info("Saved GraphSAGE to %s", path)


def load_graphsage(
    path: Path,
    in_channels_dict: dict[str, int],
    hidden_channels: int = 256,
    out_channels: int = 128,
    num_layers: int = 2,
    metadata: Optional[tuple] = None,
) -> HeteroGraphSAGE:
    """Load a GraphSAGE model from checkpoint."""
    path = Path(path)
    model = HeteroGraphSAGE(
        in_channels_dict=in_channels_dict,
        hidden_channels=hidden_channels,
        out_channels=out_channels,
        num_layers=num_layers,
        metadata=metadata,
    )
    model.load_state_dict(torch.load(path / "graphsage_model.pt", weights_only=True))
    logger.info("Loaded GraphSAGE from %s", path)
    return model
