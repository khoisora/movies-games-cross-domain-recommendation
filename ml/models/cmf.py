"""Collective Matrix Factorization (CMF) for cross-domain recommendation.

Singh & Gordon (2008) - "Relational Learning via Collective Matrix Factorization"

Key idea:
  - Users share a SINGLE embedding across all domains (knowledge transfer).
  - Each domain has its OWN item embedding matrix.
  - Joint optimisation couples the domains through the shared user factors.
  - This is the simplest cross-domain extension of MF.

Scoring: score(u, i) = user_emb[u] · item_emb_domain[i] + biases
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


class CMFModel(nn.Module):
    """PyTorch CMF model: shared users, domain-specific items."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        domains: tuple[str, ...] = ("movie", "game"),
    ) -> None:
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.domains = domains

        # Shared user embeddings
        self.user_embeddings = nn.Embedding(num_users, embedding_dim)
        self.user_bias = nn.Embedding(num_users, 1)

        # Domain-specific item embeddings
        self.item_embeddings = nn.ModuleDict({
            d: nn.Embedding(num_items, embedding_dim) for d in domains
        })
        self.item_bias = nn.ModuleDict({
            d: nn.Embedding(num_items, 1) for d in domains
        })
        self.global_bias = nn.ParameterDict({
            d: nn.Parameter(torch.zeros(1)) for d in domains
        })

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.user_embeddings.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        for d in self.domains:
            nn.init.normal_(self.item_embeddings[d].weight, std=0.01)
            nn.init.zeros_(self.item_bias[d].weight)

    def forward(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
        domain: str,
    ) -> torch.Tensor:
        user_emb = self.user_embeddings(user_ids)
        item_emb = self.item_embeddings[domain](item_ids)
        dot = (user_emb * item_emb).sum(dim=-1)
        ub = self.user_bias(user_ids).squeeze(-1)
        ib = self.item_bias[domain](item_ids).squeeze(-1)
        return dot + ub + ib + self.global_bias[domain]

    def get_unified_item_embeddings(self) -> torch.Tensor:
        """Average domain-specific item embeddings for unified scoring."""
        embs = [self.item_embeddings[d].weight for d in self.domains]
        return torch.stack(embs).mean(dim=0)


class CMF:
    """Collective Matrix Factorization for cross-domain recommendation."""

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
        self.device = torch.device(device)
        self.model: Optional[CMFModel] = None
        self.training_losses: list[float] = []
        self._user_emb_cache: Optional[np.ndarray] = None
        self._item_emb_cache: Optional[np.ndarray] = None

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
        domains = tuple(sorted(interactions["domain"].unique()))
        self.model = CMFModel(
            self.num_users, self.num_items, self.embedding_dim, domains
        ).to(self.device)

        # Prepare per-domain datasets
        domain_data: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for domain in domains:
            df_d = interactions[interactions["domain"] == domain]
            users, items, ratings = [], [], []
            for _, row in df_d.iterrows():
                uid = user_to_idx.get(row["user_external_id"])
                iid = item_to_idx.get(row["item_external_id"])
                if uid is not None and iid is not None:
                    users.append(uid)
                    items.append(iid)
                    ratings.append(float(row["rating"]))
            domain_data[domain] = (
                torch.tensor(users, dtype=torch.long),
                torch.tensor(items, dtype=torch.long),
                torch.tensor(ratings, dtype=torch.float),
            )

        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=lr, weight_decay=reg_lambda
        )

        total = sum(len(d[0]) for d in domain_data.values())
        logger.info(
            "Training CMF: %d interactions across %d domains, %d epochs",
            total, len(domains), epochs,
        )

        t0 = time.time()
        self.training_losses = []

        for epoch in range(1, epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0

            for domain in domains:
                u_t, i_t, r_t = domain_data[domain]
                if len(u_t) == 0:
                    continue
                dataset = TensorDataset(u_t, i_t, r_t)
                loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

                for batch_u, batch_i, batch_r in loader:
                    batch_u = batch_u.to(self.device)
                    batch_i = batch_i.to(self.device)
                    batch_r = batch_r.to(self.device)

                    preds = self.model(batch_u, batch_i, domain)
                    loss = F.mse_loss(preds, batch_r)

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    epoch_loss += loss.item()
                    n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            self.training_losses.append(avg_loss)

            if epoch % max(1, epochs // 5) == 0 or epoch == 1:
                logger.info(
                    "CMF Epoch %d/%d | Loss: %.4f | Time: %.1fs",
                    epoch, epochs, avg_loss, time.time() - t0,
                )

        self._refresh_embeddings()
        logger.info("CMF training complete. Final loss: %.4f", self.training_losses[-1])
        return {"final_loss": self.training_losses[-1]}

    def _refresh_embeddings(self) -> None:
        self.model.eval()
        with torch.no_grad():
            self._user_emb_cache = self.model.user_embeddings.weight.cpu().numpy()
            self._item_emb_cache = self.model.get_unified_item_embeddings().cpu().numpy()

    def get_user_embeddings(self) -> np.ndarray:
        assert self._user_emb_cache is not None
        return self._user_emb_cache

    def get_item_embeddings(self) -> np.ndarray:
        assert self._item_emb_cache is not None
        return self._item_emb_cache

    def predict(self, user_idx: int, item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        """Use full CMF model for better predictions."""
        assert self.model is not None, "Model not trained"
        self.model.eval()
        with torch.no_grad():
            user_tensor = torch.tensor([user_idx], dtype=torch.long, device=self.device)
            
            if item_indices is None:
                # Predict for all items using unified scoring
                item_tensor = torch.arange(self.num_items, dtype=torch.long, device=self.device)
                user_tensor = user_tensor.expand(self.num_items)
                
                # Get scores from both domains and average
                scores = torch.zeros(self.num_items, device=self.device)
                for domain in self.model.domains:
                    domain_scores = self.model(user_tensor, item_tensor, domain)
                    scores += domain_scores
                scores = scores / len(self.model.domains)
                
            else:
                # Predict for specific items
                item_tensor = torch.tensor(item_indices, dtype=torch.long, device=self.device)
                user_tensor = user_tensor.expand(len(item_indices))
                
                # Get scores from both domains and average
                scores = torch.zeros(len(item_indices), device=self.device)
                for domain in self.model.domains:
                    domain_scores = self.model(user_tensor, item_tensor, domain)
                    scores += domain_scores
                scores = scores / len(self.model.domains)
                
        return scores.cpu().numpy()

    def recommend(
        self,
        user_idx: int,
        top_k: int = 20,
        exclude_items: Optional[set[int]] = None,
    ) -> list[tuple[int, float]]:
        scores = self.predict(user_idx)
        if exclude_items:
            for iid in exclude_items:
                if 0 <= iid < len(scores):
                    scores[iid] = -float("inf")
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path / "cmf_model.pt")
        with open(path / "cmf_meta.json", "w") as f:
            json.dump({
                "num_users": self.num_users,
                "num_items": self.num_items,
                "embedding_dim": self.embedding_dim,
                "domains": list(self.model.domains),
            }, f, indent=2)

    def load(self, path: Path) -> None:
        path = Path(path)
        with open(path / "cmf_meta.json") as f:
            meta = json.load(f)
        self.model = CMFModel(
            meta["num_users"], meta["num_items"], meta["embedding_dim"],
            tuple(meta["domains"]),
        ).to(self.device)
        self.model.load_state_dict(
            torch.load(path / "cmf_model.pt", weights_only=True, map_location=self.device)
        )
        self._refresh_embeddings()
