"""Feature-Enhanced Matrix Factorization with Item Content Support.

Extends standard MF to incorporate item features like descriptions,
tags, genres, etc. by concatenating collaborative and content embeddings.

Key design:
  - Item embedding = concat(collaborative_embedding, content_embedding)
  - Content embedding from precomputed text features (e.g., Sentence-BERT)
  - Maintains fast inference while adding feature support
  - Supports real-time updates via online SGD
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


class FeatureMFModel(nn.Module):
    """Matrix Factorization with item feature support."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        collaborative_dim: int = 64,
        content_dim: int = 384,  # Sentence-BERT dimension
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.collaborative_dim = collaborative_dim
        self.content_dim = content_dim
        self.hidden_dim = hidden_dim

        # Collaborative embeddings
        self.user_embedding = nn.Embedding(num_users, collaborative_dim)
        self.item_collab_embedding = nn.Embedding(num_items, collaborative_dim)

        # Feature processing network
        self.feature_processor = nn.Sequential(
            nn.Linear(content_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, collaborative_dim),
        )

        # Final interaction layers
        self.interaction_net = nn.Sequential(
            nn.Linear(collaborative_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1),
        )

        # Bias terms
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        self.global_bias = nn.Parameter(torch.zeros(1))

        # Initialize
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_collab_embedding.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(
        self, 
        user_ids: torch.Tensor, 
        item_ids: torch.Tensor, 
        item_features: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass with item features."""
        # Collaborative embeddings
        user_emb = self.user_embedding(user_ids)  # (B, D_collab)
        item_collab_emb = self.item_collab_embedding(item_ids)  # (B, D_collab)

        # Process item features
        item_feat_emb = self.feature_processor(item_features)  # (B, D_collab)

        # Combine collaborative signals
        item_emb = item_collab_emb + item_feat_emb  # Residual connection

        # Interaction
        combined = torch.cat([user_emb, item_emb], dim=-1)
        score = self.interaction_net(combined).squeeze(-1)

        # Add biases
        ub = self.user_bias(user_ids).squeeze(-1)
        ib = self.item_bias(item_ids).squeeze(-1)
        return score + ub + ib + self.global_bias


class FeatureMatrixFactorization:
    """Feature-enhanced MF for recommendation."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        collaborative_dim: int = 64,
        content_dim: int = 384,
        hidden_dim: int = 256,
        device: str = "cpu",
    ) -> None:
        self.num_users = num_users
        self.num_items = num_items
        self.device = torch.device(device)
        self.model = FeatureMFModel(
            num_users, num_items, collaborative_dim, content_dim, hidden_dim
        ).to(self.device)
        self.item_features: Optional[np.ndarray] = None
        self.training_losses: list[float] = []

    def set_item_features(self, item_features: np.ndarray) -> None:
        """Set precomputed item features (e.g., Sentence-BERT embeddings)."""
        self.item_features = torch.tensor(item_features, dtype=torch.float32, device=self.device)

    def fit(
        self,
        interactions: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        epochs: int = 30,
        lr: float = 0.01,
        reg_lambda: float = 0.01,
        batch_size: int = 1024,
    ) -> dict[str, float]:
        """Train feature-enhanced MF."""
        if self.item_features is None:
            raise ValueError("Call set_item_features() before training")

        # Prepare data
        users, items, ratings = [], [], []
        for _, row in interactions.iterrows():
            uid = user_to_idx.get(row["user_external_id"])
            iid = item_to_idx.get(row["item_external_id"])
            if uid is not None and iid is not None:
                users.append(uid)
                items.append(iid)
                ratings.append(float(row["rating"]))

        user_t = torch.tensor(users, dtype=torch.long)
        item_t = torch.tensor(items, dtype=torch.long)
        rating_t = torch.tensor(ratings, dtype=torch.float)

        # Get item features for training items
        item_feat_t = self.item_features[item_t]

        dataset = TensorDataset(user_t, item_t, item_feat_t, rating_t)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=lr, weight_decay=reg_lambda
        )

        logger.info(
            "Training Feature-MF: %d interactions, %d epochs",
            len(users), epochs,
        )

        self.training_losses = []
        for epoch in range(1, epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0

            for batch_u, batch_i, batch_feat, batch_r in loader:
                batch_u = batch_u.to(self.device)
                batch_i = batch_i.to(self.device)
                batch_feat = batch_feat.to(self.device)
                batch_r = batch_r.to(self.device)

                preds = self.model(batch_u, batch_i, batch_feat)
                loss = F.mse_loss(preds, batch_r)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            self.training_losses.append(avg_loss)

            if epoch % max(1, epochs // 5) == 0 or epoch == 1:
                logger.info("Feature-MF Epoch %d/%d | Loss: %.4f", epoch, epochs, avg_loss)

        logger.info("Feature-MF training complete. Final loss: %.4f", self.training_losses[-1])
        return {"final_loss": self.training_losses[-1]}

    def predict(self, user_idx: int, item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        """Predict scores for a user across items."""
        self.model.eval()
        with torch.no_grad():
            user_t = torch.tensor([user_idx], dtype=torch.long, device=self.device)
            
            if item_indices is None:
                item_t = torch.arange(self.num_items, device=self.device)
            else:
                item_t = torch.tensor(item_indices, dtype=torch.long, device=self.device)
            
            user_t = user_t.expand_as(item_t)
            item_feat_t = self.item_features[item_t]
            
            scores = self.model(user_t, item_t, item_feat_t)
            return scores.cpu().numpy()

    def recommend(
        self,
        user_idx: int,
        top_k: int = 20,
        exclude_items: Optional[set[int]] = None,
    ) -> list[tuple[int, float]]:
        """Generate top-K recommendations."""
        scores = self.predict(user_idx)
        if exclude_items:
            for iid in exclude_items:
                if 0 <= iid < len(scores):
                    scores[iid] = -np.inf
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def online_update(
        self,
        user_idx: int,
        item_idx: int,
        rating: float,
        lr: float = 0.01,
    ) -> None:
        """Online update for real-time recommendations."""
        self.model.eval()
        
        user_t = torch.tensor([user_idx], dtype=torch.long, device=self.device)
        item_t = torch.tensor([item_idx], dtype=torch.long, device=self.device)
        item_feat_t = self.item_features[item_idx:item_idx+1]
        rating_t = torch.tensor([rating], dtype=torch.float, device=self.device)
        
        optimizer = torch.optim.SGD(self.model.parameters(), lr=lr)
        
        self.model.train()
        pred = self.model(user_t, item_t, item_feat_t)
        loss = F.mse_loss(pred, rating_t)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        self.model.eval()
