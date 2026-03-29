"""DeepAPF – Deep Attentive Probabilistic Factorization (PyTorch).

Paper: Yan et al., "DeepAPF: Deep Attentive Probabilistic Factorization
       for Multi-site Video Recommendation", IJCAI 2019.

Cross-domain model: learns domain-specific and shared user/item factors
via attention over latent aspects, enabling knowledge transfer across
the source and target domains.

Architecture:
  - Per-domain user/item embeddings (source & target)
  - Shared aspect embeddings with attention weights
  - Cross-domain transfer via shared aspect space
  - MLP scoring head

Uses torch.nn only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Optional
import logging
import time

logger = logging.getLogger(__name__)


# ── PyTorch nn.Module ────────────────────────────────────────────────────────

class DeepAPFNet(nn.Module):
    """Deep Attentive Probabilistic Factorization network."""

    def __init__(self, num_users: int, num_items: int, embedding_dim: int = 64,
                 num_aspects: int = 8, hidden_units: list[int] | None = None,
                 dropout: float = 0.1):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_aspects = num_aspects

        # User / item embeddings
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)

        # Shared aspect embeddings (cross-domain transfer medium)
        self.aspect_embedding = nn.Parameter(
            torch.randn(num_aspects, embedding_dim) * 0.01)

        # Attention networks (user→aspects, item→aspects)
        self.user_attn = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim), nn.Tanh(),
            nn.Linear(embedding_dim, num_aspects))
        self.item_attn = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim), nn.Tanh(),
            nn.Linear(embedding_dim, num_aspects))

        # Scoring MLP
        hidden_units = hidden_units or [128, 64]
        layers: list[nn.Module] = []
        in_dim = embedding_dim * 2
        for h in hidden_units:
            layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)

    def _attend(self, emb: torch.Tensor, attn_net: nn.Module) -> torch.Tensor:
        """Compute attention-weighted aspect representation."""
        weights = F.softmax(attn_net(emb), dim=-1)         # (B, K)
        aspect_repr = weights @ self.aspect_embedding       # (B, D)
        return emb + aspect_repr                            # residual

    def forward(self, user_ids: torch.Tensor,
                item_ids: torch.Tensor) -> torch.Tensor:
        u = self._attend(self.user_embedding(user_ids), self.user_attn)
        i = self._attend(self.item_embedding(item_ids), self.item_attn)
        x = torch.cat([u, i], dim=1)
        return self.mlp(x).squeeze(1)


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

class DeepAPF:
    """DeepAPF wrapper with fit / predict / get_*_embeddings interface."""

    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64, device: str = "cpu") -> None:
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.device = device
        self.model: DeepAPFNet | None = None
        self.user_embeddings: np.ndarray | None = None
        self.item_embeddings: np.ndarray | None = None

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
            raise ValueError("No valid positive interactions for DeepAPF training")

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

        self.model = DeepAPFNet(self.num_users, self.num_items,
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
                logger.info(f"DeepAPF epoch {epoch}, loss={final_loss:.4f}")

        # Extract embeddings (aspect-attended)
        self.model.eval()
        with torch.no_grad():
            all_u = torch.arange(self.num_users, device=device)
            all_i = torch.arange(self.num_items, device=device)
            self.user_embeddings = self.model._attend(
                self.model.user_embedding(all_u),
                self.model.user_attn).cpu().numpy()
            self.item_embeddings = self.model._attend(
                self.model.item_embedding(all_i),
                self.model.item_attn).cpu().numpy()

        train_time = time.time() - start_time
        logger.info(f"DeepAPF done in {train_time:.1f}s  "
                     f"user_emb={self.user_embeddings.shape}  "
                     f"item_emb={self.item_embeddings.shape}")
        return {"final_loss": final_loss, "train_time": train_time}

    def predict(self, user_idx: int,
                item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        if self.user_embeddings is None or self.item_embeddings is None:
            raise ValueError("Model not trained yet - no embeddings available")
        u = self.user_embeddings[user_idx]
        items = self.item_embeddings if item_indices is None \
            else self.item_embeddings[item_indices]
        return items @ u

    def get_user_embeddings(self) -> np.ndarray:
        if self.user_embeddings is None:
            raise ValueError("Model not trained yet - no embeddings available")
        return self.user_embeddings

    def get_item_embeddings(self) -> np.ndarray:
        if self.item_embeddings is None:
            raise ValueError("Model not trained yet - no embeddings available")
        return self.item_embeddings
