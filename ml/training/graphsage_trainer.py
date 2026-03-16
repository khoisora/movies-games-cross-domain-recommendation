"""GraphSAGE training loop.

Trains the HeteroGraphSAGE model using link prediction as the
self-supervised objective: predict which user-item edges exist.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData

from ml.config import MLConfig
from ml.models.graphsage import (
    GraphSAGELinkPredictor,
    HeteroGraphSAGE,
    save_graphsage,
)

logger = logging.getLogger(__name__)


class GraphSAGETrainer:
    """Trainer for the heterogeneous GraphSAGE model.

    Uses link prediction loss: for each positive user-item edge,
    sample negative edges and train a binary classifier.
    """

    def __init__(self, config: MLConfig) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self.model: Optional[HeteroGraphSAGE] = None
        self.predictor: Optional[GraphSAGELinkPredictor] = None
        self.training_losses: list[float] = []

    def train(self, data: HeteroData) -> dict[str, float]:
        """Train GraphSAGE on the provided graph data.

        Args:
            data: PyG HeteroData with node features and edge indices.

        Returns:
            Training metrics dict.
        """
        data = data.to(self.device)

        # Determine input dimensions from data
        in_channels_dict = {}
        for node_type in data.node_types:
            if hasattr(data[node_type], "x"):
                in_channels_dict[node_type] = data[node_type].x.shape[1]

        # Gather metadata
        metadata = (data.node_types, data.edge_types)

        # Initialize model
        self.model = HeteroGraphSAGE(
            in_channels_dict=in_channels_dict,
            hidden_channels=self.config.graphsage_hidden_dim,
            out_channels=self.config.graphsage_out_dim,
            num_layers=self.config.graphsage_num_layers,
            dropout=self.config.graphsage_dropout,
            metadata=metadata,
        ).to(self.device)

        self.predictor = GraphSAGELinkPredictor(
            in_channels=self.config.graphsage_out_dim,
        ).to(self.device)

        # Optimizer
        params = list(self.model.parameters()) + list(self.predictor.parameters())
        optimizer = torch.optim.Adam(params, lr=self.config.graphsage_lr)

        # Get positive edge indices
        edge_type = ("user", "rates", "item")
        if edge_type not in data.edge_types:
            logger.error("No user-item edges found in graph!")
            return {"error": "no edges"}

        pos_edge_index = data[edge_type].edge_index
        num_pos = pos_edge_index.size(1)
        num_users = data["user"].num_nodes
        num_items = data["item"].num_nodes

        logger.info(
            "Training GraphSAGE: %d params, %d positive edges, %d epochs",
            sum(p.numel() for p in params),
            num_pos,
            self.config.graphsage_epochs,
        )

        best_loss = float("inf")
        self.training_losses = []

        for epoch in range(1, self.config.graphsage_epochs + 1):
            t0 = time.time()
            self.model.train()
            self.predictor.train()

            # Forward pass
            x_dict = self.model(data)

            # Positive scores
            user_emb = x_dict["user"][pos_edge_index[0]]
            item_emb = x_dict["item"][pos_edge_index[1]]
            pos_scores = self.predictor.forward_dot(user_emb, item_emb)

            # Negative sampling
            neg_dst = torch.randint(0, num_items, (num_pos,), device=self.device)
            neg_item_emb = x_dict["item"][neg_dst]
            neg_user_emb = x_dict["user"][pos_edge_index[0]]
            neg_scores = self.predictor.forward_dot(neg_user_emb, neg_item_emb)

            # BPR loss
            loss = -F.logsigmoid(pos_scores - neg_scores).mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()

            loss_val = loss.item()
            self.training_losses.append(loss_val)
            elapsed = time.time() - t0

            if loss_val < best_loss:
                best_loss = loss_val

            if epoch % max(1, self.config.graphsage_epochs // 10) == 0 or epoch == 1:
                logger.info(
                    "Epoch %d/%d | Loss: %.4f | Best: %.4f | Time: %.1fs",
                    epoch, self.config.graphsage_epochs, loss_val, best_loss, elapsed,
                )

        logger.info("GraphSAGE training complete. Best loss: %.4f", best_loss)
        return {"best_loss": best_loss, "final_loss": self.training_losses[-1]}

    def get_embeddings(self, data: HeteroData) -> dict[str, np.ndarray]:
        """Extract enriched embeddings from the trained model.

        Returns:
            Dict mapping node type to NumPy embedding arrays.
        """
        if self.model is None:
            raise RuntimeError("Model not trained yet")

        data = data.to(self.device)
        x_dict = self.model.get_embeddings(data)

        result = {}
        for node_type, emb in x_dict.items():
            result[node_type] = emb.cpu().numpy()
        return result

    def save(self, path: Path) -> None:
        """Save trained model."""
        if self.model is None:
            raise RuntimeError("No model to save")
        save_graphsage(
            self.model,
            self.predictor,
            path,
            metadata={
                "hidden_dim": self.config.graphsage_hidden_dim,
                "out_dim": self.config.graphsage_out_dim,
                "num_layers": self.config.graphsage_num_layers,
                "training_losses": self.training_losses[-5:],
            },
        )

    def load(self, path: Path, data: HeteroData) -> None:
        """Load a previously saved model."""
        from ml.models.graphsage import load_graphsage

        in_channels_dict = {}
        for node_type in data.node_types:
            if hasattr(data[node_type], "x"):
                in_channels_dict[node_type] = data[node_type].x.shape[1]

        self.model = load_graphsage(
            path,
            in_channels_dict=in_channels_dict,
            hidden_channels=self.config.graphsage_hidden_dim,
            out_channels=self.config.graphsage_out_dim,
            num_layers=self.config.graphsage_num_layers,
            metadata=(data.node_types, data.edge_types),
        ).to(self.device)
