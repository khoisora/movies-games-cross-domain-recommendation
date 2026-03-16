"""LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation.

He et al. (2020) - https://arxiv.org/abs/2002.02126

Key design:
  - Only learns user/item ID embeddings (no feature transformation, no activation)
  - Propagates embeddings through the bipartite user-item graph via linear convolution
  - Final embedding = mean across all propagation layers (including layer 0)
  - Trained with BPR loss + L2 regularization
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)


def _sample_negatives(
    user_ids: np.ndarray,
    num_items: int,
    user_positives: dict[int, set[int]],
) -> np.ndarray:
    """Fast vectorised negative sampling. Resample collisions only."""
    neg = np.random.randint(0, num_items, size=len(user_ids), dtype=np.int64)
    # Resample only the small fraction that are positives (collision rate ≈ density)
    for i, (uid, niid) in enumerate(zip(user_ids, neg)):
        pos = user_positives.get(int(uid), set())
        if int(niid) in pos:
            for _ in range(50):
                cand = int(np.random.randint(0, num_items))
                if cand not in pos:
                    neg[i] = cand
                    break
    return neg


class BPRDataset(Dataset):
    """Dataset that yields (user, pos_item, neg_item) triples for BPR training."""

    def __init__(
        self,
        user_ids: np.ndarray,
        item_ids: np.ndarray,
        num_items: int,
        num_negatives: int = 1,
    ) -> None:
        self.user_ids = user_ids
        self.item_ids = item_ids
        self.num_items = num_items
        self.num_negatives = num_negatives

        # Build per-user positive item sets for negative sampling
        self._user_positives: dict[int, set[int]] = {}
        for uid, iid in zip(user_ids, item_ids):
            self._user_positives.setdefault(int(uid), set()).add(int(iid))

    def __len__(self) -> int:
        return len(self.user_ids) * self.num_negatives

    def __getitem__(self, idx: int) -> tuple[int, int, int]:
        pos_idx = idx // self.num_negatives
        uid = int(self.user_ids[pos_idx])
        pos_iid = int(self.item_ids[pos_idx])

        # Uniform negative sampling
        user_pos = self._user_positives.get(uid, set())
        for _ in range(50):
            neg_iid = int(np.random.randint(0, self.num_items))
            if neg_iid not in user_pos:
                break
        return uid, pos_iid, neg_iid


class LightGCNModel(nn.Module):
    """Core LightGCN propagation model."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers

        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)

        # Kaiming uniform init (same as LightGCN paper)
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)

        self.norm_adj: Optional[torch.Tensor] = None  # set via build_graph()

    def build_graph(
        self,
        user_ids: np.ndarray,
        item_ids: np.ndarray,
        device: torch.device,
    ) -> None:
        """Build normalized adjacency matrix for the bipartite user-item graph.

        Constructs the symmetrically-normalized adjacency:
            A_hat = D^(-1/2) * A * D^(-1/2)
        where A is the (num_users + num_items) x (num_users + num_items) bipartite
        adjacency matrix.
        """
        n = self.num_users + self.num_items

        # Build sparse COO adjacency (both directions of bipartite edges)
        rows = np.concatenate([user_ids, item_ids + self.num_users])
        cols = np.concatenate([item_ids + self.num_users, user_ids])
        data = np.ones(len(rows), dtype=np.float32)
        adj = sp.coo_matrix((data, (rows, cols)), shape=(n, n))

        # Symmetrize and sum duplicates (but don't double count)
        adj = adj.tocsr()
        adj = adj + adj.T
        adj = adj.tocoo()

        # Compute degree vector and D^{-1/2}
        degree = np.array(adj.sum(axis=1)).flatten()
        degree[degree == 0] = 1.0
        d_inv_sqrt = np.power(degree, -0.5)
        d_mat = sp.diags(d_inv_sqrt)

        # D^{-1/2} * A * D^{-1/2}
        norm_adj = d_mat @ adj @ d_mat
        norm_adj = norm_adj.tocoo().astype(np.float32)

        # Convert to PyTorch sparse tensor
        indices = torch.from_numpy(
            np.vstack([norm_adj.row, norm_adj.col]).astype(np.int64)
        )
        values = torch.from_numpy(norm_adj.data)
        self.norm_adj = torch.sparse_coo_tensor(
            indices, values, torch.Size([n, n])
        ).to(device)

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Run LightGCN propagation and return final user/item embeddings.

        Returns:
            user_emb: (num_users, D) final user embeddings
            item_emb: (num_items, D) final item embeddings
        """
        assert self.norm_adj is not None, "Call build_graph() before forward()"

        # Concatenate all embeddings: [user_embs | item_embs]
        all_emb = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)

        layer_embeddings = [all_emb]
        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(self.norm_adj, all_emb)
            layer_embeddings.append(all_emb)

        # Final embedding = mean of all layers (including initial layer 0)
        final_emb = torch.stack(layer_embeddings, dim=1).mean(dim=1)

        user_emb = final_emb[: self.num_users]
        item_emb = final_emb[self.num_users :]
        return user_emb, item_emb

    def bpr_loss(
        self,
        user_ids: torch.Tensor,
        pos_item_ids: torch.Tensor,
        neg_item_ids: torch.Tensor,
        reg_lambda: float,
    ) -> torch.Tensor:
        """BPR pairwise ranking loss + L2 regularization on initial embeddings.

        Args:
            user_ids: (B,) user indices
            pos_item_ids: (B,) positive item indices
            neg_item_ids: (B,) negative item indices
            reg_lambda: L2 regularization strength

        Returns:
            Scalar BPR loss.
        """
        user_emb, item_emb = self.forward()

        u = user_emb[user_ids]              # (B, D)
        pos = item_emb[pos_item_ids]        # (B, D)
        neg = item_emb[neg_item_ids]        # (B, D)

        pos_scores = (u * pos).sum(dim=-1)  # (B,)
        neg_scores = (u * neg).sum(dim=-1)  # (B,)

        bpr = -F.logsigmoid(pos_scores - neg_scores).mean()

        # Regularize only the initial (layer-0) embeddings
        reg = (
            self.user_embedding.weight[user_ids].norm(2).pow(2)
            + self.item_embedding.weight[pos_item_ids].norm(2).pow(2)
            + self.item_embedding.weight[neg_item_ids].norm(2).pow(2)
        ) / len(user_ids)

        return bpr + reg_lambda * reg


class LightGCN:
    """LightGCN collaborative filtering recommender.

    Trains user/item ID embeddings via graph convolution on the user-item
    interaction graph with BPR pairwise loss.
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        n_layers: int = 3,
        device: str = "cpu",
    ) -> None:
        """
        Args:
            num_users: Total number of users.
            num_items: Total number of items.
            embedding_dim: Latent embedding dimension.
            n_layers: Number of LightGCN propagation layers.
            device: PyTorch device string.
        """
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        self.device = torch.device(device)
        self.model = LightGCNModel(num_users, num_items, embedding_dim, n_layers).to(self.device)
        self._user_emb_cache: Optional[np.ndarray] = None
        self._item_emb_cache: Optional[np.ndarray] = None

    def fit(
        self,
        interactions: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        epochs: int = 20,
        lr: float = 0.001,
        reg_lambda: float = 1e-4,
        batch_size: int = 2048,
        num_negatives: int = 1,
        positive_threshold: float = 3.5,
    ) -> dict[str, float]:
        """Train LightGCN with BPR loss.

        Args:
            interactions: DataFrame with user_external_id, item_external_id, rating.
            user_to_idx: User ID -> integer index mapping.
            item_to_idx: Item ID -> integer index mapping.
            epochs: Training epochs.
            lr: Adam learning rate.
            reg_lambda: L2 regularization weight.
            batch_size: Training batch size.
            num_negatives: Negative samples per positive.

        Returns:
            Training metrics dict.
        """
        # Filter positive interactions only (LightGCN is for implicit feedback)
        positive_interactions = interactions[interactions["rating"] >= positive_threshold].copy()
        
        # Map interactions to integer indices
        user_ids, item_ids = [], []
        for _, row in positive_interactions.iterrows():
            uid = user_to_idx.get(row["user_external_id"])
            iid = item_to_idx.get(row["item_external_id"])
            if uid is not None and iid is not None:
                user_ids.append(uid)
                item_ids.append(iid)

        user_arr = np.array(user_ids, dtype=np.int64)
        item_arr = np.array(item_ids, dtype=np.int64)

        # Build normalized graph
        self.model.build_graph(user_arr, item_arr, self.device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(
            "Training LightGCN: %d positive interactions, %d layers, %d params, %d epochs",
            len(user_arr), self.n_layers, n_params, epochs,
        )

        # Build per-user positive sets for negative sampling
        user_positives: dict[int, set[int]] = {}
        for uid, iid in zip(user_arr, item_arr):
            user_positives.setdefault(int(uid), set()).add(int(iid))

        user_t = torch.tensor(user_arr, dtype=torch.long, device=self.device)
        item_t = torch.tensor(item_arr, dtype=torch.long, device=self.device)

        t0 = time.time()
        losses: list[float] = []
        for epoch in range(1, epochs + 1):
            self.model.train()

            # ── Graph propagation: ONCE per epoch ────────────────────────────
            # This is the key optimisation: sparse mm runs L times total
            # instead of L * N_batches times in the naive per-batch approach.
            user_emb, item_emb = self.model()  # (num_users, D), (num_items, D)

            # ── Sample negatives for all positives (fast numpy) ──────────────
            neg_arr = _sample_negatives(user_arr, self.num_items, user_positives)
            neg_t = torch.tensor(neg_arr, dtype=torch.long, device=self.device)

            # ── Full-batch BPR loss + L2 on initial embeddings ───────────────
            u   = user_emb[user_t]   # (N, D)
            pos = item_emb[item_t]   # (N, D)
            neg = item_emb[neg_t]    # (N, D)

            pos_scores = (u * pos).sum(dim=-1)  # (N,)
            neg_scores = (u * neg).sum(dim=-1)  # (N,)
            bpr = -F.logsigmoid(pos_scores - neg_scores).mean()

            reg = (
                self.model.user_embedding.weight[user_t].norm(2).pow(2)
                + self.model.item_embedding.weight[item_t].norm(2).pow(2)
                + self.model.item_embedding.weight[neg_t].norm(2).pow(2)
            ) / len(user_t)

            loss = bpr + reg_lambda * reg

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

            if epoch % max(1, epochs // 5) == 0 or epoch == 1:
                logger.info(
                    "LightGCN Epoch %d/%d | Loss: %.4f | Time: %.1fs",
                    epoch, epochs, loss.item(), time.time() - t0,
                )

        # Cache final embeddings for fast inference
        self._refresh_embeddings()
        logger.info("LightGCN training complete. Final loss: %.4f", losses[-1])
        return {"final_loss": losses[-1]}

    def _refresh_embeddings(self) -> None:
        """Recompute and cache final user/item embeddings."""
        self.model.eval()
        with torch.no_grad():
            user_emb, item_emb = self.model()
        self._user_emb_cache = user_emb.cpu().numpy()
        self._item_emb_cache = item_emb.cpu().numpy()

    def predict(self, user_idx: int) -> np.ndarray:
        """Compute scores for a user against all items.

        Returns:
            Score array of shape (num_items,).
        """
        assert self._user_emb_cache is not None, "Call fit() before predict()"
        u = self._user_emb_cache[user_idx]      # (D,)
        scores = self._item_emb_cache @ u        # (num_items,)
        return scores

    def recommend(
        self,
        user_idx: int,
        top_k: int = 20,
        exclude_items: Optional[set[int]] = None,
    ) -> list[tuple[int, float]]:
        """Generate top-K recommendations for a user.

        Returns:
            List of (item_idx, score) tuples sorted by score descending.
        """
        scores = self.predict(user_idx).copy()
        if exclude_items:
            for iid in exclude_items:
                if 0 <= iid < len(scores):
                    scores[iid] = -np.inf
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]
