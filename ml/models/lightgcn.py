"""LightGCN using torch_geometric.nn.models.LightGCN."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.nn import LightGCN as TorchGeometricLightGCN
from torch_geometric.data import Data
from torch_geometric.utils import degree
from typing import Optional, Dict, Any, Tuple
import logging
import time

logger = logging.getLogger(__name__)

import torch_geometric

class LightGCN:
    """LightGCN using torch_geometric.nn.models.LightGCN."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        device: str = "cpu",
    ) -> None:
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.device = device
        self.model = None
        self.user_embeddings: Optional[torch.Tensor] = None
        self.item_embeddings: Optional[torch.Tensor] = None
        self.edge_index: Optional[torch.Tensor] = None
        self.num_nodes = num_users + num_items

    def _prepare_data(
        self,
        interactions: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        positive_threshold: float = 3.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Prepare data for torch_geometric LightGCN."""
        
        # Filter positive interactions
        positive_interactions = interactions[interactions["rating"] >= positive_threshold].copy()
        
        # Create edge index for bipartite graph
        # User nodes: 0 to num_users-1
        # Item nodes: num_users to num_users+num_items-1
        
        user_ids = []
        item_ids = []
        
        for _, row in positive_interactions.iterrows():
            uid = user_to_idx.get(row["user_external_id"])
            iid = item_to_idx.get(row["item_external_id"])
            if uid is not None and iid is not None:
                user_ids.append(uid)
                item_ids.append(iid + self.num_users)  # Offset for item nodes
        
        # Create bidirectional edges for undirected graph
        edge_index = torch.tensor([
            user_ids + item_ids,  # Source nodes
            item_ids + user_ids   # Target nodes
        ], dtype=torch.long)
        
        # Create labels for edge prediction (1 for existing edges)
        edge_label = torch.ones(len(user_ids) * 2, dtype=torch.float)
        
        return edge_index, edge_label

    def _create_negative_samples(
        self,
        edge_index: torch.Tensor,
        num_negative_samples: int = 1
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create negative samples for training."""
        
        num_edges = edge_index.size(1) // 2  # Divide by 2 because we have bidirectional edges
        
        # Get all possible user-item pairs
        all_users = torch.arange(0, self.num_users, device=self.device)
        all_items = torch.arange(self.num_users, self.num_nodes, device=self.device)
        
        neg_user_ids = []
        neg_item_ids = []
        
        # Create negative samples
        for _ in range(num_negative_samples * num_edges):
            # Random user and item
            user = all_users[torch.randint(0, len(all_users), (1,))].item()
            item = all_items[torch.randint(0, len(all_items), (1,))].item()
            
            # Check if this edge doesn't exist
            existing_edges = set(zip(edge_index[0].tolist(), edge_index[1].tolist()))
            if (user, item) not in existing_edges and (item, user) not in existing_edges:
                neg_user_ids.append(user)
                neg_item_ids.append(item)
        
        if neg_user_ids:
            neg_edge_index = torch.tensor([
                neg_user_ids + neg_item_ids,
                neg_item_ids + neg_user_ids
            ], dtype=torch.long, device=self.device)
            neg_edge_label = torch.zeros(len(neg_user_ids) * 2, dtype=torch.float, device=self.device)
        else:
            neg_edge_index = torch.empty((2, 0), dtype=torch.long, device=self.device)
            neg_edge_label = torch.empty(0, dtype=torch.float, device=self.device)
        
        return neg_edge_index, neg_edge_label

    def fit(
        self,
        interactions,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        epochs: int = 150,
        lr: float = 0.001,
        reg_lambda: float = 0.01,
        batch_size: int = 4096,
        positive_threshold: float = 3.5,
    ) -> dict[str, float]:
        """Train LightGCN model using torch_geometric."""
                
        try:
            start_time = time.time()
            
            # Move to device
            device = torch.device(self.device)
            
            # Prepare data
            edge_index, edge_label = self._prepare_data(interactions, user_to_idx, item_to_idx, positive_threshold)
            edge_index = edge_index.to(device)
            edge_label = edge_label.to(device)
            
            # Create negative samples
            neg_edge_index, neg_edge_label = self._create_negative_samples(edge_index)
            
            # Combine positive and negative edges
            train_edge_index = torch.cat([edge_index, neg_edge_index], dim=1)
            train_edge_label = torch.cat([edge_label, neg_edge_label], dim=0)
            
            # Create LightGCN model
            self.model = TorchGeometricLightGCN(
                num_nodes=self.num_nodes,
                embedding_dim=self.embedding_dim,
                num_layers=3  # Default 3 layers
            ).to(device)
            
            # Optimizer
            optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=lr,
                weight_decay=reg_lambda
            )
            
            # Training loop
            self.model.train()
            
            for epoch in range(epochs):
                optimizer.zero_grad()
                
                # Forward pass
                out = self.model(train_edge_index)
                
                # Get embeddings for source and target nodes
                src_emb = out[train_edge_index[0]]
                dst_emb = out[train_edge_index[1]]
                
                # Compute scores (dot product)
                scores = (src_emb * dst_emb).sum(dim=1)
                
                # Binary cross entropy loss
                loss = F.binary_cross_entropy_with_logits(scores, train_edge_label)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                if epoch % 10 == 0:
                    logger.info(f"Epoch {epoch}, Loss: {loss.item():.4f}")
            
            # Get final embeddings
            self.model.eval()
            with torch.no_grad():
                final_embeddings = self.model(edge_index)
                
                # Split into user and item embeddings
                self.user_embeddings = final_embeddings[:self.num_users].cpu().numpy()
                self.item_embeddings = final_embeddings[self.num_users:].cpu().numpy()
            
            train_time = time.time() - start_time
            
            logger.info(f"LightGCN training completed in {train_time:.2f}s")
            logger.info(f"User embeddings shape: {self.user_embeddings.shape}")
            logger.info(f"Item embeddings shape: {self.item_embeddings.shape}")
            
            return {"final_loss": loss.item(), "train_time": train_time}

        except Exception as e:
            logger.warning(f"LightGCN training failed: {e}")
            return {"final_loss": 0.0, "train_time": 0.0}

    def predict(self, user_idx: int, item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        """Predict scores for a user."""
        if self.user_embeddings is None or self.item_embeddings is None:
            return np.zeros(self.num_items if item_indices is None else len(item_indices))
        
        try:
            user_emb = self.user_embeddings[user_idx]
            
            if item_indices is None:
                scores = self.item_embeddings @ user_emb
            else:
                scores = self.item_embeddings[item_indices] @ user_emb
            
            return scores
        except Exception as e:
            logger.warning(f"Prediction failed for user {user_idx}: {e}")
            return np.zeros(self.num_items if item_indices is None else len(item_indices))

    def get_user_embeddings(self) -> np.ndarray:
        """Get user embeddings."""
        return self.user_embeddings if self.user_embeddings is not None else np.zeros((self.num_users, self.embedding_dim))

    def get_item_embeddings(self) -> np.ndarray:
        """Get item embeddings."""
        return self.item_embeddings if self.item_embeddings is not None else np.zeros((self.num_items, self.embedding_dim))

