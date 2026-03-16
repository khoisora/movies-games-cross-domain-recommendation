"""HAGO: Heterogeneous Adaptive Graph Coordinators for Cross-Domain Recommendation.

Inspired by: Zhang et al. (2024) - Adaptive Graph Integration for Cross-Domain
Recommendation via Heterogeneous Graph Coordinators.

Key design:
  - Extends LightGCN with virtual coordinator nodes per domain
  - Coordinators adaptively connect to nodes via learned cosine-similarity weights
  - Cross-domain transfer happens through shared coordinators
  - Prevents negative transfer via hard/soft gating on coordinator edges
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


class HAGOModel(nn.Module):
    """HAGO: LightGCN backbone + heterogeneous adaptive graph coordinators."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 128,
        n_layers: int = 3,
        num_coordinators: int = 8,
        num_domains: int = 2,
    ):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        self.num_coordinators = num_coordinators
        self.num_domains = num_domains

        # Entity embeddings (same as LightGCN)
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)

        # Coordinator embeddings per domain (user-type + item-type)
        # Total coordinators = num_domains * num_coordinators * 2 (user/item)
        total_coords = num_domains * num_coordinators * 2
        self.coordinator_embedding = nn.Embedding(total_coords, embedding_dim)
        nn.init.normal_(self.coordinator_embedding.weight, std=0.1)

        # Adaptive gate: learns threshold for hard/soft connections
        self.gate_threshold = nn.Parameter(torch.tensor(0.1))

        # Domain-specific projection for final blending
        self.domain_proj = nn.ModuleList([
            nn.Linear(embedding_dim, embedding_dim, bias=False)
            for _ in range(num_domains)
        ])

        self.norm_adj: Optional[torch.Tensor] = None
        self.item_domains: Optional[torch.Tensor] = None

    def set_item_domains(self, item_domain_indices: np.ndarray, device: torch.device):
        """Set domain assignment for each item (0=movie, 1=game)."""
        self.item_domains = torch.tensor(item_domain_indices, dtype=torch.long, device=device)

    def build_graph(self, user_ids: np.ndarray, item_ids: np.ndarray, device: torch.device):
        """Build normalized adjacency for the user-item bipartite graph (LightGCN backbone)."""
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

    def _compute_coordinator_attention(self, entity_emb, coord_emb):
        """Compute adaptive edge weights between coordinators and entities.

        Returns soft attention weights with hard gating (cosine sim > threshold).
        """
        # entity_emb: (N, D), coord_emb: (C, D)
        entity_norm = F.normalize(entity_emb, dim=-1)
        coord_norm = F.normalize(coord_emb, dim=-1)
        # (N, C) cosine similarity
        sim = entity_norm @ coord_norm.T
        # Soft gating: sigmoid of similarity
        weights = torch.sigmoid(sim * 5.0)  # sharpen with temperature
        # Hard gating: zero out weak connections
        mask = (sim > self.gate_threshold).float()
        return weights * mask  # (N, C)

    def forward(self):
        """Run HAGO propagation: LightGCN backbone + coordinator aggregation."""
        assert self.norm_adj is not None
        assert self.item_domains is not None

        # === Step 1: LightGCN backbone propagation ===
        all_emb = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        layer_embeddings = [all_emb]
        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(self.norm_adj, all_emb)
            layer_embeddings.append(all_emb)
        backbone_emb = torch.stack(layer_embeddings, dim=1).mean(dim=1)
        user_backbone = backbone_emb[:self.num_users]
        item_backbone = backbone_emb[self.num_users:]

        # === Step 2: Coordinator-based cross-domain aggregation ===
        coord_embs = self.coordinator_embedding.weight  # (total_coords, D)

        # Split coordinators by domain and type
        # Layout: [domain0_user_coords, domain0_item_coords, domain1_user_coords, domain1_item_coords]
        nc = self.num_coordinators
        user_coord_updates = torch.zeros_like(user_backbone)
        item_coord_updates = torch.zeros_like(item_backbone)

        for d in range(self.num_domains):
            base = d * nc * 2
            user_coords = coord_embs[base:base + nc]           # (nc, D)
            item_coords = coord_embs[base + nc:base + 2 * nc]  # (nc, D)

            # Items in this domain
            domain_mask = (self.item_domains == d)

            # User→Coordinator attention (all users can attend to domain coordinators)
            user_attn = self._compute_coordinator_attention(user_backbone, user_coords)  # (U, nc)
            user_from_coords = user_attn @ user_coords  # (U, D)
            # Normalize by attention sum
            attn_sum = user_attn.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            user_from_coords = user_from_coords / attn_sum

            # Item→Coordinator attention (domain items attend to their coordinators)
            if domain_mask.any():
                domain_items = item_backbone[domain_mask]
                item_attn = self._compute_coordinator_attention(domain_items, item_coords)  # (Nd, nc)
                items_from_coords = item_attn @ item_coords  # (Nd, D)
                item_attn_sum = item_attn.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                items_from_coords = items_from_coords / item_attn_sum

                # Also: cross-domain coordinator aggregation
                # Items in domain d also receive info from OTHER domain coordinators
                for d2 in range(self.num_domains):
                    if d2 == d:
                        continue
                    cross_base = d2 * nc * 2
                    cross_item_coords = coord_embs[cross_base + nc:cross_base + 2 * nc]
                    cross_attn = self._compute_coordinator_attention(domain_items, cross_item_coords)
                    cross_from = cross_attn @ cross_item_coords
                    cross_sum = cross_attn.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                    items_from_coords = items_from_coords + 0.3 * (cross_from / cross_sum)

                item_coord_updates[domain_mask] = items_from_coords

            # Apply domain projection to user coordinator updates
            user_coord_updates = user_coord_updates + self.domain_proj[d](user_from_coords)

        # === Step 3: Combine backbone + coordinator signals ===
        user_final = user_backbone + 0.3 * user_coord_updates
        item_final = item_backbone + 0.3 * item_coord_updates

        return user_final, item_final


class HAGO:
    """HAGO cross-domain graph recommender."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 128,
        n_layers: int = 3,
        num_coordinators: int = 8,
        device: str = "cpu",
    ):
        self.num_users = num_users
        self.num_items = num_items
        self.device = torch.device(device)
        self.model = HAGOModel(
            num_users, num_items, embedding_dim, n_layers, num_coordinators
        ).to(self.device)
        self._user_emb: Optional[np.ndarray] = None
        self._item_emb: Optional[np.ndarray] = None

    def fit(
        self,
        interactions: pd.DataFrame,
        user_to_idx: dict,
        item_to_idx: dict,
        item_domain_map: dict,
        epochs: int = 40,
        lr: float = 0.01,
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

        # Build domain assignments
        idx_to_item = {v: k for k, v in item_to_idx.items()}
        domain_indices = np.zeros(self.num_items, dtype=np.int64)
        for idx in range(self.num_items):
            ext_id = idx_to_item.get(idx, "")
            domain = item_domain_map.get(ext_id, "game")
            domain_indices[idx] = 0 if domain == "movie" else 1

        self.model.build_graph(user_arr, item_arr, self.device)
        self.model.set_item_domains(domain_indices, self.device)

        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info("Training HAGO: %d interactions, %d params, %d epochs",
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
                + self.model.coordinator_embedding.weight.norm(2).pow(2) * 0.01
            ) / len(user_t)

            loss = bpr + reg_lambda * reg
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if epoch % max(1, epochs // 5) == 0 or epoch == 1:
                logger.info("HAGO Epoch %d/%d | Loss: %.4f | Time: %.1fs",
                           epoch, epochs, loss.item(), time.time() - t0)

        self._refresh_embeddings()
        logger.info("HAGO training complete. Final loss: %.4f", loss.item())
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
