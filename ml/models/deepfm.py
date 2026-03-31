"""DeepFM – Factorization-Machine based Neural Network (PyTorch).

Paper: Guo et al., "DeepFM: A Factorization-Machine based Neural Network
       for CTR Prediction", IJCAI 2017.

Architecture:
  output = sigmoid(FM_component + Deep_component)
  FM   = <w, x> + sum of pairwise <v_i, v_j>
  Deep = MLP over concatenated embeddings

Uses torch.nn only (no TensorFlow dependency).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from typing import Optional
import logging
import time

from .base_recommender import BasePyTorchRecommender
from .id_utils import map_user_item_columns, normalize_maps

logger = logging.getLogger(__name__)


# ── PyTorch nn.Module ────────────────────────────────────────────────────────

class DeepFMNet(nn.Module):
    """DeepFM network (FM + DNN)."""

    def __init__(self, num_users: int, num_items: int, embedding_dim: int = 64,
                 hidden_units: list[int] | None = None, dropout: float = 0.1):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)

        # First-order bias terms
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        self.global_bias = nn.Parameter(torch.zeros(1))

        # Deep component
        hidden_units = hidden_units or [128, 64]
        layers: list[nn.Module] = []
        in_dim = embedding_dim * 2  # concat of user + item embeddings
        for h in hidden_units:
            layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.deep = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self):
        for emb in (self.user_embedding, self.item_embedding,
                    self.user_bias, self.item_bias):
            nn.init.xavier_uniform_(emb.weight)

    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        u_emb = self.user_embedding(user_ids)   # (B, D)
        i_emb = self.item_embedding(item_ids)    # (B, D)

        # FM second-order: <u_emb, i_emb>
        fm_inter = (u_emb * i_emb).sum(dim=1, keepdim=True)  # (B, 1)

        # FM first-order + bias
        fm = (self.user_bias(user_ids) + self.item_bias(item_ids)
              + self.global_bias + fm_inter)  # (B, 1)

        # Deep
        deep_in = torch.cat([u_emb, i_emb], dim=1)  # (B, 2D)
        deep_out = self.deep(deep_in)                # (B, 1)

        return (fm + deep_out).squeeze(1)            # (B,)


# ── Dataset ──────────────────────────────────────────────────────────────────

class _ratingDataset(Dataset):
    def __init__(self, uids, iids, labels):
        self.uids = torch.LongTensor(uids)
        self.iids = torch.LongTensor(iids)
        self.labels = torch.FloatTensor(labels)

    def __len__(self):
        return len(self.uids)

    def __getitem__(self, idx):
        return self.uids[idx], self.iids[idx], self.labels[idx]


# ── Wrapper (same API as other models) ───────────────────────────────────────

class DeepFM(BasePyTorchRecommender):
    """DeepFM wrapper with fit / predict / get_*_embeddings interface."""

    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64, device: str = "cpu") -> None:
        super().__init__(num_users, num_items, embedding_dim, device)
        self.model: DeepFMNet | None = None

    # ── training ─────────────────────────────────────────────────────────

    def fit(self, ratings: pd.DataFrame,
            user_to_idx: dict[str, int], item_to_idx: dict[str, int],
            epochs: int = 50, lr: float = 0.001, reg_lambda: float = 1e-4,
            batch_size: int = 4096, positive_threshold: float = 3.5,
            neg_item_indices: Optional[np.ndarray] = None,
            ) -> dict[str, float]:
        start_time = time.time()
        device = torch.device(self.device)

        user_to_idx, item_to_idx = normalize_maps(user_to_idx, item_to_idx)

        # Build positive + negative samples (vectorised)
        pos = ratings[ratings["rating"] >= positive_threshold].copy()
        pos = map_user_item_columns(pos, user_to_idx, item_to_idx)
        pos["uid"] = pos["_uidx"].astype(int)
        pos["iid"] = pos["_iidx"].astype(int)

        if len(pos) == 0:
            raise ValueError("No valid positive ratings for DeepFM training")

        uids = pos["uid"].tolist()
        iids = pos["iid"].tolist()
        labels = [1.0] * len(uids)
        pos_set = set(zip(uids, iids))

        # Negative sampling (1:1 with ALL positive samples for balanced training)
        # If neg_item_indices is provided, sample negatives ONLY from that pool
        # (e.g., game items only for cross-domain evaluation fairness).
        num_pos = len(uids)
        neg_uids = uids.copy()  # Same users
        if neg_item_indices is not None:
            pool = np.asarray(neg_item_indices, dtype=np.int64)
            if pool.size == 0:
                raise ValueError("neg_item_indices was provided but is empty")
            neg_iids = np.random.choice(pool, size=num_pos, replace=True).astype(int).tolist()
        else:
            neg_iids = np.random.randint(0, self.num_items, size=num_pos).tolist()
        for idx in range(num_pos):
            while (neg_uids[idx], neg_iids[idx]) in pos_set:
                if neg_item_indices is not None:
                    neg_iids[idx] = int(np.random.choice(pool, size=1)[0])
                else:
                    neg_iids[idx] = np.random.randint(0, self.num_items)
        uids.extend(neg_uids)
        iids.extend(neg_iids)
        labels.extend([0.0] * num_pos)

        ds = _ratingDataset(uids, iids, labels)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

        self.model = DeepFMNet(self.num_users, self.num_items,
                               self.embedding_dim).to(device)
        optimiser = torch.optim.Adam(self.model.parameters(), lr=lr,
                                     weight_decay=reg_lambda)
        criterion = nn.BCEWithLogitsLoss()

        self.model.train()
        final_loss = 0.0
        for epoch in range(epochs):
            epoch_loss = 0.0
            for u, i, y in dl:
                u, i, y = u.to(device), i.to(device), y.to(device)
                optimiser.zero_grad()
                loss = criterion(self.model(u, i), y)
                loss.backward()
                optimiser.step()
                epoch_loss += loss.item()
            final_loss = epoch_loss / len(dl)
            if epoch % 10 == 0:
                logger.info(f"DeepFM epoch {epoch}, loss={final_loss:.4f}")

        # Extract embeddings
        self._extract_embeddings_from_model(self.model, "user_embedding", "item_embedding")

        train_time = time.time() - start_time
        logger.info(f"DeepFM done in {train_time:.1f}s  "
                     f"user_emb={self.user_embeddings.shape}  "
                     f"item_emb={self.item_embeddings.shape}")
        return {"final_loss": final_loss, "train_time": train_time}

    def predict(self, user_idx: int, item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        """Predict scores using full trained DeepFM model."""
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        device = torch.device(self.device)
        self.model.eval()
        
        # Determine items to predict
        if item_indices is None:
            item_indices = np.arange(self.num_items)
        
        # Create user-item pairs
        n_items = len(item_indices)
        user_ids = torch.full((n_items,), user_idx, dtype=torch.long, device=device)
        item_ids = torch.from_numpy(item_indices).long().to(device)
        
        # Predict using full model (FM + Deep)
        with torch.no_grad():
            scores = self.model(user_ids, item_ids).cpu().numpy()
        
        return scores
    

DeepFMModel = DeepFM
