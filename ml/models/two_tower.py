"""Two-Tower retrieval model (PyTorch).

Architecture: two independent MLP towers (user tower + item tower) that map
IDs → dense embeddings. The affinity score is the dot product of the two
tower outputs.  This is the standard DSSM / Two-Tower architecture used by
YouTube, Facebook, etc.

Uses torch.nn only.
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

logger = logging.getLogger(__name__)


# ── PyTorch nn.Module ────────────────────────────────────────────────────────

class TwoTowerNet(nn.Module):
    """Two-Tower network: user MLP + item MLP → dot-product score."""

    def __init__(self, num_users: int, num_items: int, embedding_dim: int = 64,
                 hidden_units: list[int] | None = None, dropout: float = 0.1):
        super().__init__()
        hidden_units = hidden_units or [256, 128]

        self.user_id_emb = nn.Embedding(num_users, embedding_dim)
        self.item_id_emb = nn.Embedding(num_items, embedding_dim)

        # User tower
        u_layers: list[nn.Module] = []
        in_dim = embedding_dim
        for h in hidden_units:
            u_layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        u_layers.append(nn.Linear(in_dim, embedding_dim))
        self.user_tower = nn.Sequential(*u_layers)

        # Item tower
        i_layers: list[nn.Module] = []
        in_dim = embedding_dim
        for h in hidden_units:
            i_layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        i_layers.append(nn.Linear(in_dim, embedding_dim))
        self.item_tower = nn.Sequential(*i_layers)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_id_emb.weight)
        nn.init.xavier_uniform_(self.item_id_emb.weight)

    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        u = self.user_tower(self.user_id_emb(user_ids))   # (B, D)
        i = self.item_tower(self.item_id_emb(item_ids))   # (B, D)
        return (u * i).sum(dim=1)                          # (B,)

    def user_repr(self, user_ids: torch.Tensor) -> torch.Tensor:
        return self.user_tower(self.user_id_emb(user_ids))

    def item_repr(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.item_tower(self.item_id_emb(item_ids))


# ── Dataset ──────────────────────────────────────────────────────────────────

class _InteractionDataset(Dataset):
    def __init__(self, uids, iids, labels):
        self.uids = torch.LongTensor(uids)
        self.iids = torch.LongTensor(iids)
        self.labels = torch.FloatTensor(labels)

    def __len__(self):
        return len(self.uids)

    def __getitem__(self, idx):
        return self.uids[idx], self.iids[idx], self.labels[idx]


# ── Wrapper ──────────────────────────────────────────────────────────────────

class TwoTower(BasePyTorchRecommender):
    """Two-Tower wrapper with fit / predict / get_*_embeddings interface."""

    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64, device: str = "cpu") -> None:
        super().__init__(num_users, num_items, embedding_dim, device)
        self.model: TwoTowerNet | None = None

    def fit(self, interactions: pd.DataFrame,
            user_to_idx: dict[str, int], item_to_idx: dict[str, int],
            epochs: int = 50, lr: float = 0.001, reg_lambda: float = 1e-4,
            batch_size: int = 4096, positive_threshold: float = 3.5,
            ) -> dict[str, float]:
        start_time = time.time()
        device = torch.device(self.device)

        pos = interactions[interactions["rating"] >= positive_threshold].copy()
        pos["uid"] = pos["user_external_id"].map(user_to_idx)
        pos["iid"] = pos["item_external_id"].map(item_to_idx)
        pos = pos.dropna(subset=["uid", "iid"])
        pos["uid"] = pos["uid"].astype(int)
        pos["iid"] = pos["iid"].astype(int)

        if len(pos) == 0:
            raise ValueError("No valid positive interactions for Two-Tower training")

        uids = pos["uid"].tolist()
        iids = pos["iid"].tolist()
        labels = [1.0] * len(uids)
        pos_set = set(zip(uids, iids))

        # Negative sampling (1:1)
        neg_iids = np.random.randint(0, self.num_items, size=len(pos_set))
        for idx, (uid, _) in enumerate(pos_set):
            neg = int(neg_iids[idx])
            while (uid, neg) in pos_set:
                neg = np.random.randint(0, self.num_items)
            uids.append(uid); iids.append(neg); labels.append(0.0)

        ds = _InteractionDataset(uids, iids, labels)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

        self.model = TwoTowerNet(self.num_users, self.num_items,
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
                logger.info(f"TwoTower epoch {epoch}, loss={final_loss:.4f}")

        # Extract tower embeddings for all users / items
        all_u = torch.arange(self.num_users)
        all_i = torch.arange(self.num_items)
        self._extract_embeddings_from_forward(self.model, all_u, all_i, 
                                            "user_repr", "item_repr")

        train_time = time.time() - start_time
        logger.info(f"TwoTower done in {train_time:.1f}s  "
                     f"user_emb={self.user_embeddings.shape}  "
                     f"item_emb={self.item_embeddings.shape}")
        return {"final_loss": final_loss, "train_time": train_time}

    

TwoTowerModel = TwoTower
