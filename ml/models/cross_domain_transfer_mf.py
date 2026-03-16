"""Cross-Domain Transfer Matrix Factorization.

Learns domain-specific user/item embeddings and a transfer matrix that
maps preferences between domains (movies ↔ games).  The final score for
a user-item pair combines:
  1. Intra-domain dot product  (user_d · item_d)
  2. Cross-domain transfer     (user_other · T · item_d)
  3. Bias terms

This enables knowledge transfer: a user's movie preferences inform
game recommendations and vice-versa.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)

DOMAIN_TO_IDX = {"movie": 0, "game": 1}


class CrossDomainTransferModel(nn.Module):
    """Lightweight cross-domain model: shared embeddings + diagonal domain
    adapters + a single low-rank transfer matrix."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        n_domains: int = 2,
        transfer_weight: float = 0.3,
        transfer_rank: int = 16,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.n_domains = n_domains
        self.transfer_weight = transfer_weight

        # Shared embeddings (same as standard MF)
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)

        # Lightweight domain adapters: diagonal scaling per domain
        self.user_domain_scale = nn.ParameterList([
            nn.Parameter(torch.ones(embedding_dim)) for _ in range(n_domains)
        ])
        self.item_domain_scale = nn.ParameterList([
            nn.Parameter(torch.ones(embedding_dim)) for _ in range(n_domains)
        ])

        # Low-rank transfer: maps from one domain's user space to another's item space
        # T = A @ B^T  where A, B are (D, rank)
        self.transfer_A = nn.Parameter(torch.randn(embedding_dim, transfer_rank) * 0.01)
        self.transfer_B = nn.Parameter(torch.randn(embedding_dim, transfer_rank) * 0.01)

        # Bias terms
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        self.global_bias = nn.Parameter(torch.zeros(1))

        # Init
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def _transfer(self, x: torch.Tensor) -> torch.Tensor:
        """Apply low-rank transfer: x @ (A @ B^T)."""
        return x @ self.transfer_A @ self.transfer_B.T

    def forward(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
        item_domain_ids: torch.Tensor,
        user_domain_ids: torch.Tensor,
    ) -> torch.Tensor:
        u_base = self.user_embedding(user_ids)      # (B, D)
        i_base = self.item_embedding(item_ids)       # (B, D)

        batch_size = user_ids.shape[0]
        intra_scores = torch.zeros(batch_size, device=user_ids.device)
        cross_scores = torch.zeros(batch_size, device=user_ids.device)

        for d in range(self.n_domains):
            mask = item_domain_ids == d
            if not mask.any():
                continue

            # Domain-adapted embeddings (lightweight diagonal scaling)
            u_d = u_base[mask] * self.user_domain_scale[d]
            i_d = i_base[mask] * self.item_domain_scale[d]
            intra_scores[mask] = (u_d * i_d).sum(dim=-1)

            # Cross-domain: transfer user embedding from other domain
            other_d = 1 - d  # Works for 2 domains
            u_other = u_base[mask] * self.user_domain_scale[other_d]
            u_transferred = self._transfer(u_other)
            cross_scores[mask] = (u_transferred * i_d).sum(dim=-1)

        scores = intra_scores + self.transfer_weight * cross_scores

        ub = self.user_bias(user_ids).squeeze(-1)
        ib = self.item_bias(item_ids).squeeze(-1)
        return scores + ub + ib + self.global_bias

    def get_all_scores(self, user_idx: int, item_domains: torch.Tensor) -> torch.Tensor:
        """Compute scores for one user against all items."""
        num_items = self.item_embedding.weight.shape[0]
        u_base = self.user_embedding.weight[user_idx]  # (D,)
        i_base = self.item_embedding.weight             # (N, D)

        scores = torch.zeros(num_items, device=u_base.device)

        for d in range(self.n_domains):
            mask = item_domains == d
            if not mask.any():
                continue

            u_d = u_base * self.user_domain_scale[d]
            i_d = i_base[mask] * self.item_domain_scale[d]
            intra = i_d @ u_d

            other_d = 1 - d
            u_other = u_base * self.user_domain_scale[other_d]
            u_t = self._transfer(u_other.unsqueeze(0)).squeeze(0)
            cross = i_d @ u_t

            scores[mask] = intra + self.transfer_weight * cross

        ub = self.user_bias.weight[user_idx].squeeze()
        ib = self.item_bias.weight.squeeze()
        return scores + ub + ib + self.global_bias


class CrossDomainTransferMF:
    """Cross-Domain Transfer MF trainer and recommender."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        transfer_weight: float = 0.3,
        device: str = "cpu",
    ) -> None:
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.device = torch.device(device)
        self.model = CrossDomainTransferModel(
            num_users, num_items, embedding_dim,
            transfer_weight=transfer_weight,
        ).to(self.device)
        self._item_domains_t: Optional[torch.Tensor] = None

    def fit(
        self,
        interactions: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        item_domains: dict[str, str],
        epochs: int = 30,
        lr: float = 0.005,
        reg_lambda: float = 0.01,
        batch_size: int = 1024,
    ) -> dict[str, float]:
        """Train the cross-domain transfer MF.

        Args:
            interactions: DataFrame with user_external_id, item_external_id, rating, domain.
            user_to_idx: User ID mapping.
            item_to_idx: Item ID mapping.
            item_domains: {item_external_id: domain_str} mapping.
            epochs: Training epochs.
            lr: Learning rate.
            reg_lambda: L2 regularisation.
            batch_size: Batch size.
        """
        # Build item domain index tensor
        item_domain_arr = np.zeros(self.num_items, dtype=np.int64)
        for ext_id, idx in item_to_idx.items():
            dom = item_domains.get(ext_id, "movie")
            item_domain_arr[idx] = DOMAIN_TO_IDX.get(dom, 0)
        self._item_domains_t = torch.tensor(item_domain_arr, device=self.device)

        # Build user primary domain (domain with most interactions)
        user_domain_counts: dict[int, dict[int, int]] = {}
        for _, row in interactions.iterrows():
            uid = user_to_idx.get(row["user_external_id"])
            if uid is None:
                continue
            dom = DOMAIN_TO_IDX.get(row.get("domain", "movie"), 0)
            user_domain_counts.setdefault(uid, {})
            user_domain_counts[uid][dom] = user_domain_counts[uid].get(dom, 0) + 1

        user_primary_domain = np.zeros(self.num_users, dtype=np.int64)
        for uid, counts in user_domain_counts.items():
            user_primary_domain[uid] = max(counts, key=counts.get)

        # Prepare training data
        users, items, ratings, i_doms, u_doms = [], [], [], [], []
        for _, row in interactions.iterrows():
            uid = user_to_idx.get(row["user_external_id"])
            iid = item_to_idx.get(row["item_external_id"])
            if uid is not None and iid is not None:
                users.append(uid)
                items.append(iid)
                ratings.append(float(row["rating"]))
                i_doms.append(item_domain_arr[iid])
                u_doms.append(user_primary_domain[uid])

        user_t = torch.tensor(users, dtype=torch.long)
        item_t = torch.tensor(items, dtype=torch.long)
        rating_t = torch.tensor(ratings, dtype=torch.float)
        idom_t = torch.tensor(i_doms, dtype=torch.long)
        udom_t = torch.tensor(u_doms, dtype=torch.long)

        dataset = TensorDataset(user_t, item_t, rating_t, idom_t, udom_t)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=reg_lambda)

        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(
            "Training Cross-Domain Transfer MF: %d interactions, %d params, %d epochs",
            len(users), n_params, epochs,
        )

        for epoch in range(1, epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0

            for b_u, b_i, b_r, b_id, b_ud in loader:
                b_u, b_i, b_r = b_u.to(self.device), b_i.to(self.device), b_r.to(self.device)
                b_id, b_ud = b_id.to(self.device), b_ud.to(self.device)

                preds = self.model(b_u, b_i, b_id, b_ud)
                loss = F.mse_loss(preds, b_r)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            if epoch % max(1, epochs // 5) == 0 or epoch == 1:
                logger.info("CrossDomain-MF Epoch %d/%d | Loss: %.4f", epoch, epochs, avg_loss)

        logger.info("Cross-Domain Transfer MF training complete. Final loss: %.4f", avg_loss)
        return {"final_loss": avg_loss}

    def predict(self, user_idx: int) -> np.ndarray:
        """Predict scores for a user across all items."""
        self.model.eval()
        with torch.no_grad():
            scores = self.model.get_all_scores(user_idx, self._item_domains_t)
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
                    scores[iid] = -float("inf")
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def get_user_embeddings(self) -> np.ndarray:
        """Extract user embeddings for demo store."""
        return self.model.user_embedding.weight.detach().cpu().numpy()

    def get_item_embeddings(self) -> np.ndarray:
        """Extract item embeddings (domain-scaled)."""
        self.model.eval()
        with torch.no_grad():
            i_base = self.model.item_embedding.weight  # (N, D)
            enriched = torch.zeros_like(i_base)
            for d in range(self.model.n_domains):
                mask = self._item_domains_t == d
                if mask.any():
                    enriched[mask] = i_base[mask] * self.model.item_domain_scale[d]
            return enriched.cpu().numpy()
