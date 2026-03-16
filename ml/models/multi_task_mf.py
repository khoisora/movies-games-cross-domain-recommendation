"""Multi-Task Matrix Factorization for cross-domain recommendation.

Architecture:
  - Shared user/item embeddings capture domain-agnostic patterns
  - Domain-specific user/item embeddings capture domain-specific tastes
  - Domain gate learns how much to blend shared vs specific per interaction
  - Joint training on both domains with domain-balanced sampling

This enables a user's movie and game interactions to inform each other
while still respecting that preferences may differ across domains.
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


class MultiTaskModel(nn.Module):
    """Multi-task model with shared + domain-specific embeddings."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        shared_dim: int = 48,
        domain_dim: int = 16,
        n_domains: int = 2,
    ) -> None:
        super().__init__()
        self.shared_dim = shared_dim
        self.domain_dim = domain_dim
        self.n_domains = n_domains

        # Shared embeddings (capture cross-domain patterns)
        self.shared_user_emb = nn.Embedding(num_users, shared_dim)
        self.shared_item_emb = nn.Embedding(num_items, shared_dim)

        # Domain-specific embeddings (capture domain-unique patterns)
        self.domain_user_emb = nn.ModuleList([
            nn.Embedding(num_users, domain_dim) for _ in range(n_domains)
        ])
        self.domain_item_emb = nn.ModuleList([
            nn.Embedding(num_items, domain_dim) for _ in range(n_domains)
        ])

        # Domain gate: learns how much to weight shared vs domain-specific
        self.domain_gate = nn.ModuleList([
            nn.Sequential(
                nn.Linear(shared_dim + domain_dim, 1),
                nn.Sigmoid(),
            ) for _ in range(n_domains)
        ])

        # Bias terms
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        self.domain_bias = nn.Parameter(torch.zeros(n_domains))
        self.global_bias = nn.Parameter(torch.zeros(1))

        # Init
        nn.init.normal_(self.shared_user_emb.weight, std=0.01)
        nn.init.normal_(self.shared_item_emb.weight, std=0.01)
        for emb in self.domain_user_emb:
            nn.init.normal_(emb.weight, std=0.01)
        for emb in self.domain_item_emb:
            nn.init.normal_(emb.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
        domain_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Predict scores with shared + domain-specific components.

        Args:
            user_ids: (B,) user indices
            item_ids: (B,) item indices
            domain_ids: (B,) domain index per item (0=movie, 1=game)
        """
        # Shared component
        u_shared = self.shared_user_emb(user_ids)   # (B, shared_dim)
        i_shared = self.shared_item_emb(item_ids)    # (B, shared_dim)
        shared_score = (u_shared * i_shared).sum(dim=-1)  # (B,)

        batch_size = user_ids.shape[0]
        domain_score = torch.zeros(batch_size, device=user_ids.device)
        gate_weight = torch.zeros(batch_size, device=user_ids.device)

        for d in range(self.n_domains):
            mask = domain_ids == d
            if not mask.any():
                continue

            # Domain-specific component
            u_dom = self.domain_user_emb[d](user_ids[mask])   # (Bd, domain_dim)
            i_dom = self.domain_item_emb[d](item_ids[mask])    # (Bd, domain_dim)
            dom_score = (u_dom * i_dom).sum(dim=-1)            # (Bd,)
            domain_score[mask] = dom_score

            # Gate: blend shared and domain-specific
            combined = torch.cat([u_shared[mask], u_dom], dim=-1)  # (Bd, shared+domain)
            g = self.domain_gate[d](combined).squeeze(-1)          # (Bd,)
            gate_weight[mask] = g

            # Domain bias
            domain_score[mask] += self.domain_bias[d]

        # Final: gate * shared + (1-gate) * domain_specific
        final = gate_weight * shared_score + (1 - gate_weight) * domain_score

        # Bias terms
        ub = self.user_bias(user_ids).squeeze(-1)
        ib = self.item_bias(item_ids).squeeze(-1)

        return final + ub + ib + self.global_bias

    def get_all_scores(self, user_idx: int, item_domains: torch.Tensor) -> torch.Tensor:
        """Compute scores for one user against all items."""
        num_items = self.shared_item_emb.weight.shape[0]
        device = self.shared_user_emb.weight.device

        u_shared = self.shared_user_emb.weight[user_idx]   # (shared_dim,)
        i_shared = self.shared_item_emb.weight              # (N, shared_dim)
        shared_scores = i_shared @ u_shared                 # (N,)

        final = torch.zeros(num_items, device=device)

        for d in range(self.n_domains):
            mask = item_domains == d
            if not mask.any():
                continue

            u_dom = self.domain_user_emb[d].weight[user_idx]   # (domain_dim,)
            i_dom = self.domain_item_emb[d].weight[mask]        # (Nd, domain_dim)
            dom_scores = i_dom @ u_dom                          # (Nd,)

            # Gate
            combined = torch.cat([u_shared.unsqueeze(0).expand(mask.sum(), -1),
                                  u_dom.unsqueeze(0).expand(mask.sum(), -1)], dim=-1)
            g = self.domain_gate[d](combined).squeeze(-1)

            final[mask] = g * shared_scores[mask] + (1 - g) * (dom_scores + self.domain_bias[d])

        ub = self.user_bias.weight[user_idx].squeeze()
        ib = self.item_bias.weight.squeeze()

        return final + ub + ib + self.global_bias


class MultiTaskMF:
    """Multi-Task MF trainer and recommender."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        shared_dim: int = 48,
        domain_dim: int = 16,
        device: str = "cpu",
    ) -> None:
        self.num_users = num_users
        self.num_items = num_items
        self.device = torch.device(device)
        self.model = MultiTaskModel(
            num_users, num_items, shared_dim, domain_dim,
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
        """Train the multi-task MF.

        Args:
            interactions: DataFrame with user_external_id, item_external_id, rating, domain.
            user_to_idx: User ID mapping.
            item_to_idx: Item ID mapping.
            item_domains: {item_external_id: domain_str} mapping.
        """
        # Build item domain index tensor
        item_domain_arr = np.zeros(self.num_items, dtype=np.int64)
        for ext_id, idx in item_to_idx.items():
            dom = item_domains.get(ext_id, "movie")
            item_domain_arr[idx] = DOMAIN_TO_IDX.get(dom, 0)
        self._item_domains_t = torch.tensor(item_domain_arr, device=self.device)

        # Prepare training data
        users, items, ratings, doms = [], [], [], []
        for _, row in interactions.iterrows():
            uid = user_to_idx.get(row["user_external_id"])
            iid = item_to_idx.get(row["item_external_id"])
            if uid is not None and iid is not None:
                users.append(uid)
                items.append(iid)
                ratings.append(float(row["rating"]))
                doms.append(item_domain_arr[iid])

        user_t = torch.tensor(users, dtype=torch.long)
        item_t = torch.tensor(items, dtype=torch.long)
        rating_t = torch.tensor(ratings, dtype=torch.float)
        dom_t = torch.tensor(doms, dtype=torch.long)

        dataset = TensorDataset(user_t, item_t, rating_t, dom_t)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=reg_lambda)

        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        domain_counts = {d: doms.count(d) for d in set(doms)}
        logger.info(
            "Training Multi-Task MF: %d interactions, %d params, %d epochs, domains=%s",
            len(users), n_params, epochs, domain_counts,
        )

        for epoch in range(1, epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0

            for b_u, b_i, b_r, b_d in loader:
                b_u = b_u.to(self.device)
                b_i = b_i.to(self.device)
                b_r = b_r.to(self.device)
                b_d = b_d.to(self.device)

                preds = self.model(b_u, b_i, b_d)
                loss = F.mse_loss(preds, b_r)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            if epoch % max(1, epochs // 5) == 0 or epoch == 1:
                logger.info("MultiTask-MF Epoch %d/%d | Loss: %.4f", epoch, epochs, avg_loss)

        logger.info("Multi-Task MF training complete. Final loss: %.4f", avg_loss)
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
        """Extract combined user embeddings for demo store."""
        self.model.eval()
        with torch.no_grad():
            shared = self.model.shared_user_emb.weight.cpu().numpy()
            # Concatenate shared + average of domain-specific
            dom_avg = np.zeros_like(shared[:, :self.model.domain_dim])
            for d in range(self.model.n_domains):
                dom_avg += self.model.domain_user_emb[d].weight.cpu().numpy() / self.model.n_domains
            return np.concatenate([shared, dom_avg], axis=1).astype(np.float32)

    def get_item_embeddings(self) -> np.ndarray:
        """Extract combined item embeddings for demo store."""
        self.model.eval()
        with torch.no_grad():
            shared = self.model.shared_item_emb.weight.cpu().numpy()
            item_domains = self._item_domains_t.cpu().numpy()
            dom_emb = np.zeros((self.num_items, self.model.domain_dim), dtype=np.float32)
            for d in range(self.model.n_domains):
                mask = item_domains == d
                if mask.any():
                    dom_emb[mask] = self.model.domain_item_emb[d].weight[mask].cpu().numpy()
            return np.concatenate([shared, dom_emb], axis=1).astype(np.float32)
