"""LNAHGN: Content-Guided Neighbor Aggregation on Heterogeneous Graph.

Simplified implementation inspired by LLM-guided heterogeneous graph neural
networks for recommendation. Instead of a full LLM, we use pre-computed content
embeddings (from sentence-transformers) to guide neighbor aggregation weights.

Key design:
  - Heterogeneous graph with domain-typed edges (same as HeroGRAPH)
  - Content embeddings guide edge weights (semantic similarity)
  - Cross-domain edges weighted by content similarity (movie↔game)
  - Combines structural graph propagation with content-aware attention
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

logger = logging.getLogger(__name__)


def _sample_negatives(user_ids, num_items, user_positives):
    neg = np.random.randint(0, num_items, size=len(user_ids), dtype=np.int64)
    for i, (uid, niid) in enumerate(zip(user_ids, neg)):
        pos = user_positives.get(int(uid), set())
        if int(niid) in pos:
            for _ in range(50):
                cand = int(np.random.randint(0, num_items))
                if cand not in pos:
                    neg[i] = cand
                    break
    return neg


class LNAHGNModel(nn.Module):
    """Content-guided heterogeneous graph neural network."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        content_dim: int,
        embedding_dim: int = 128,
        n_layers: int = 3,
        num_domains: int = 2,
    ):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.content_dim = content_dim
        self.n_layers = n_layers
        self.num_domains = num_domains

        # Collaborative embeddings
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)

        # Content projection: map content embeddings to collaborative space
        self.content_proj = nn.Sequential(
            nn.Linear(content_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

        # Content-guided attention per layer
        self.content_attention = nn.ModuleList([
            nn.Linear(embedding_dim * 3, 1)  # [node, neighbor, content_diff]
            for _ in range(n_layers)
        ])

        # Domain-specific scaling
        self.domain_scale = nn.ParameterList([
            nn.Parameter(torch.ones(embedding_dim))
            for _ in range(num_domains)
        ])

        # Cross-domain gate: learns how much cross-domain info to use
        self.cross_domain_gate = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.Sigmoid(),
        )

        self.norm_adj: Optional[torch.Tensor] = None
        self.item_domains: Optional[torch.Tensor] = None
        self.content_emb: Optional[torch.Tensor] = None

    def set_content_embeddings(self, content_embeddings: np.ndarray, device: torch.device):
        """Set pre-computed content embeddings for items."""
        self.content_emb = torch.tensor(content_embeddings, dtype=torch.float32, device=device)

    def set_item_domains(self, item_domain_indices: np.ndarray, device: torch.device):
        self.item_domains = torch.tensor(item_domain_indices, dtype=torch.long, device=device)

    def build_graph(self, user_ids: np.ndarray, item_ids: np.ndarray, device: torch.device):
        """Build normalized bipartite adjacency."""
        n = self.num_users + self.num_items
        rows = np.concatenate([user_ids, item_ids + self.num_users])
        cols = np.concatenate([item_ids + self.num_users, user_ids])
        data = np.ones(len(rows), dtype=np.float32)
        adj = sp.coo_matrix((data, (rows, cols)), shape=(n, n))
        adj = adj.tocsr()
        adj = adj + adj.T
        adj = adj.tocoo()
        degree = np.array(adj.sum(axis=1)).flatten()
        degree[degree == 0] = 1.0
        d_inv_sqrt = np.power(degree, -0.5)
        d_mat = sp.diags(d_inv_sqrt)
        norm_adj = d_mat @ adj @ d_mat
        norm_adj = norm_adj.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack([norm_adj.row, norm_adj.col]).astype(np.int64))
        values = torch.from_numpy(norm_adj.data)
        self.norm_adj = torch.sparse_coo_tensor(indices, values, torch.Size([n, n])).to(device)

    def _build_content_weighted_adj(self, user_ids, item_ids, device):
        """Build content-similarity-weighted adjacency for cross-domain edges."""
        if self.content_emb is None:
            return None

        # Project content embeddings
        with torch.no_grad():
            content_proj = self.content_proj(self.content_emb)  # (I, D)
            content_norm = F.normalize(content_proj, dim=-1)

        # For each edge, compute content similarity weight
        n = self.num_users + self.num_items
        item_content = content_norm[item_ids]  # (E, D)

        # User "content" = mean of their items' content
        user_content = torch.zeros(self.num_users, self.embedding_dim, device=device)
        user_counts = torch.zeros(self.num_users, 1, device=device)
        for u, i_content in zip(user_ids, item_content):
            user_content[u] += i_content
            user_counts[u] += 1
        user_counts = user_counts.clamp(min=1)
        user_content = user_content / user_counts

        # Edge weights = cosine similarity between user content profile and item content
        u_vecs = user_content[user_ids]
        i_vecs = item_content
        sim = (u_vecs * i_vecs).sum(-1).clamp(0, 1)  # (E,)
        weights = (0.5 + 0.5 * sim).cpu().numpy()  # Scale to [0.5, 1.0]

        rows = np.concatenate([user_ids, item_ids + self.num_users])
        cols = np.concatenate([item_ids + self.num_users, user_ids])
        data = np.concatenate([weights, weights]).astype(np.float32)
        adj = sp.coo_matrix((data, (rows, cols)), shape=(n, n))
        adj = adj.tocsr().tocoo()
        degree = np.array(adj.sum(axis=1)).flatten()
        degree[degree == 0] = 1.0
        d_inv_sqrt = np.power(degree, -0.5)
        d_mat = sp.diags(d_inv_sqrt)
        norm = d_mat @ adj @ d_mat
        norm = norm.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack([norm.row, norm.col]).astype(np.int64))
        values = torch.from_numpy(norm.data)
        return torch.sparse_coo_tensor(indices, values, torch.Size([n, n])).to(device)

    def forward(self):
        """Content-guided heterogeneous graph propagation."""
        assert self.norm_adj is not None
        assert self.item_domains is not None

        # Project content embeddings
        content_proj = None
        if self.content_emb is not None:
            content_proj = self.content_proj(self.content_emb)  # (I, D)

        # Initial embeddings
        all_emb = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)

        layer_embeddings = [all_emb]
        for layer_idx in range(self.n_layers):
            # Standard graph propagation (structural)
            structural_prop = torch.sparse.mm(self.norm_adj, all_emb)

            # Content-guided modulation for item nodes
            if content_proj is not None:
                item_emb = all_emb[self.num_users:]
                # Content attention: how much should content guide this layer
                content_diff = item_emb - content_proj
                cat_input = torch.cat([item_emb, content_proj, content_diff], dim=-1)
                content_weight = torch.sigmoid(self.content_attention[layer_idx](cat_input))
                # Blend structural propagation with content signal
                item_structural = structural_prop[self.num_users:]
                item_blended = item_structural + 0.2 * content_weight * content_proj
                structural_prop = torch.cat([
                    structural_prop[:self.num_users],
                    item_blended,
                ], dim=0)

            all_emb = structural_prop
            layer_embeddings.append(all_emb)

        # Mean pooling across layers
        final_emb = torch.stack(layer_embeddings, dim=1).mean(dim=1)
        user_emb = final_emb[:self.num_users]
        item_emb = final_emb[self.num_users:]

        # Apply domain-specific scaling
        item_scaled = torch.zeros_like(item_emb)
        for d in range(self.num_domains):
            mask = (self.item_domains == d)
            if mask.any():
                item_scaled[mask] = item_emb[mask] * self.domain_scale[d]

        # Cross-domain gating: blend intra-domain and cross-domain signals
        if content_proj is not None:
            gate_input = torch.cat([item_scaled, content_proj], dim=-1)
            gate = self.cross_domain_gate(gate_input)
            item_final = gate * item_scaled + (1 - gate) * item_emb
        else:
            item_final = item_scaled

        return user_emb, item_final


class LNAHGN:
    """Content-guided heterogeneous graph recommender."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        content_dim: int = 384,
        embedding_dim: int = 128,
        n_layers: int = 3,
        device: str = "cpu",
    ):
        self.num_users = num_users
        self.num_items = num_items
        self.device = torch.device(device)
        self.model = LNAHGNModel(
            num_users, num_items, content_dim, embedding_dim, n_layers
        ).to(self.device)
        self._user_emb: Optional[np.ndarray] = None
        self._item_emb: Optional[np.ndarray] = None

    def set_content_embeddings(self, content_embeddings: np.ndarray):
        """Set pre-computed item content embeddings."""
        self.model.set_content_embeddings(content_embeddings, self.device)

    def fit(
        self,
        interactions: pd.DataFrame,
        user_to_idx: dict,
        item_to_idx: dict,
        item_domain_map: dict,
        epochs: int = 40,
        lr: float = 0.005,
        reg_lambda: float = 1e-4,
        positive_threshold: float = 3.5,
    ) -> dict:
        pos = interactions[interactions["rating"] >= positive_threshold].copy()
        user_ids, item_ids = [], []
        for _, row in pos.iterrows():
            uid = user_to_idx.get(row["user_external_id"])
            iid = item_to_idx.get(row["item_external_id"])
            if uid is not None and iid is not None:
                user_ids.append(uid)
                item_ids.append(iid)
        user_arr = np.array(user_ids, dtype=np.int64)
        item_arr = np.array(item_ids, dtype=np.int64)

        idx_to_item = {v: k for k, v in item_to_idx.items()}
        domain_indices = np.zeros(self.num_items, dtype=np.int64)
        for idx in range(self.num_items):
            ext_id = idx_to_item.get(idx, "")
            domain = item_domain_map.get(ext_id, "game")
            domain_indices[idx] = 0 if domain == "movie" else 1

        self.model.set_item_domains(domain_indices, self.device)
        self.model.build_graph(user_arr, item_arr, self.device)

        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info("Training LNAHGN: %d interactions, %d params, %d epochs",
                     len(user_arr), n_params, epochs)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        user_positives: dict[int, set[int]] = {}
        for u, i in zip(user_arr, item_arr):
            user_positives.setdefault(int(u), set()).add(int(i))

        user_t = torch.tensor(user_arr, dtype=torch.long, device=self.device)
        item_t = torch.tensor(item_arr, dtype=torch.long, device=self.device)

        t0 = time.time()
        for epoch in range(1, epochs + 1):
            self.model.train()
            user_emb, item_emb = self.model()

            neg_arr = _sample_negatives(user_arr, self.num_items, user_positives)
            neg_t = torch.tensor(neg_arr, dtype=torch.long, device=self.device)

            u = user_emb[user_t]
            p = item_emb[item_t]
            n = item_emb[neg_t]
            pos_scores = (u * p).sum(-1)
            neg_scores = (u * n).sum(-1)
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

            if epoch % max(1, epochs // 5) == 0 or epoch == 1:
                logger.info("LNAHGN Epoch %d/%d | Loss: %.4f | Time: %.1fs",
                           epoch, epochs, loss.item(), time.time() - t0)

        self._refresh_embeddings()
        logger.info("LNAHGN training complete. Final loss: %.4f", loss.item())
        return {"final_loss": loss.item()}

    def _refresh_embeddings(self):
        self.model.eval()
        with torch.no_grad():
            u, i = self.model()
        self._user_emb = u.cpu().numpy()
        self._item_emb = i.cpu().numpy()

    def predict(self, user_idx: int) -> np.ndarray:
        return self._item_emb @ self._user_emb[user_idx]

    def recommend(self, user_idx: int, top_k: int = 10, exclude_items=None):
        scores = self.predict(user_idx).copy()
        if exclude_items:
            for iid in exclude_items:
                if 0 <= iid < len(scores):
                    scores[iid] = -np.inf
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in top_idx]
