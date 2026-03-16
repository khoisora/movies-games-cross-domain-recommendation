"""HeroGRAPH: Heterogeneous Graph Framework for Multi-Target Cross-Domain Recommendation.

Inspired by: Cui et al. (2020) - RecSys Workshop (ORSUM).

Key design:
  - Heterogeneous bipartite graph with domain-typed edges
  - Attention-weighted neighbor aggregation (domain-aware)
  - Recurrent attention refinement across layers
  - Cross-domain edges through shared users
  - Domain-specific + shared embedding spaces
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


class HeroGRAPHModel(nn.Module):
    """HeroGRAPH with domain-aware attention and recurrent refinement."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 128,
        n_layers: int = 3,
        num_domains: int = 2,
        attention_heads: int = 4,
    ):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        self.num_domains = num_domains

        # Shared embeddings
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)

        # Domain-specific embeddings (smaller)
        domain_dim = embedding_dim // 4
        self.domain_user_emb = nn.ModuleList([
            nn.Embedding(num_users, domain_dim) for _ in range(num_domains)
        ])
        self.domain_item_emb = nn.ModuleList([
            nn.Embedding(num_items, domain_dim) for _ in range(num_domains)
        ])
        for emb_list in [self.domain_user_emb, self.domain_item_emb]:
            for emb in emb_list:
                nn.init.normal_(emb.weight, std=0.1)

        # Domain-aware attention weights (per layer)
        self.domain_attention = nn.ModuleList([
            nn.ModuleList([
                nn.Linear(embedding_dim * 2, 1, bias=True)
                for _ in range(num_domains)
            ])
            for _ in range(n_layers)
        ])

        # Recurrent gate for attention refinement
        self.recurrent_gate = nn.ModuleList([
            nn.GRUCell(embedding_dim, embedding_dim)
            for _ in range(n_layers)
        ])

        # Domain fusion layer
        self.domain_fusion = nn.Linear(embedding_dim + domain_dim * num_domains, embedding_dim)

        self.norm_adj: Optional[torch.Tensor] = None
        self.domain_adjs: list[Optional[torch.Tensor]] = [None] * num_domains
        self.item_domains: Optional[torch.Tensor] = None

    def set_item_domains(self, item_domain_indices: np.ndarray, device: torch.device):
        self.item_domains = torch.tensor(item_domain_indices, dtype=torch.long, device=device)

    def _build_sparse_adj(self, rows, cols, n, device):
        """Build symmetric normalized adjacency from edge lists."""
        data = np.ones(len(rows), dtype=np.float32)
        adj = sp.coo_matrix((data, (rows, cols)), shape=(n, n))
        adj = adj.tocsr()
        adj = adj + adj.T
        adj = adj.tocoo()
        degree = np.array(adj.sum(axis=1)).flatten()
        degree[degree == 0] = 1.0
        d_inv_sqrt = np.power(degree, -0.5)
        d_mat = sp.diags(d_inv_sqrt)
        norm = d_mat @ adj @ d_mat
        norm = norm.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack([norm.row, norm.col]).astype(np.int64))
        values = torch.from_numpy(norm.data)
        return torch.sparse_coo_tensor(indices, values, torch.Size([n, n])).to(device)

    def build_graph(
        self,
        user_ids: np.ndarray,
        item_ids: np.ndarray,
        item_domain_indices: np.ndarray,
        device: torch.device,
    ):
        """Build full graph + per-domain subgraphs."""
        n = self.num_users + self.num_items

        # Full bipartite graph (LightGCN-style backbone)
        rows = np.concatenate([user_ids, item_ids + self.num_users])
        cols = np.concatenate([item_ids + self.num_users, user_ids])
        self.norm_adj = self._build_sparse_adj(rows, cols, n, device)

        # Per-domain subgraphs
        for d in range(self.num_domains):
            mask = (item_domain_indices[item_ids] == d)
            if mask.sum() == 0:
                self.domain_adjs[d] = self._build_sparse_adj(
                    np.array([0]), np.array([0]), n, device
                )
                continue
            d_users = user_ids[mask]
            d_items = item_ids[mask]
            d_rows = np.concatenate([d_users, d_items + self.num_users])
            d_cols = np.concatenate([d_items + self.num_users, d_users])
            self.domain_adjs[d] = self._build_sparse_adj(d_rows, d_cols, n, device)

    def forward(self):
        """HeroGRAPH propagation with domain-aware attention and recurrent refinement."""
        assert self.norm_adj is not None
        assert self.item_domains is not None

        # Initial embeddings
        all_emb = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)

        # === Multi-layer propagation with domain-aware attention ===
        layer_embeddings = [all_emb]
        hidden_state = all_emb  # For recurrent gate

        for layer_idx in range(self.n_layers):
            # Propagate through full graph (shared)
            shared_prop = torch.sparse.mm(self.norm_adj, all_emb)

            # Propagate through each domain subgraph
            domain_props = []
            for d in range(self.num_domains):
                if self.domain_adjs[d] is not None:
                    d_prop = torch.sparse.mm(self.domain_adjs[d], all_emb)
                else:
                    d_prop = torch.zeros_like(all_emb)
                domain_props.append(d_prop)

            # Domain-aware attention: weight shared vs domain-specific propagation
            # For each node, compute attention over [shared, domain0, domain1, ...]
            combined = shared_prop.clone()
            for d in range(self.num_domains):
                # Attention score for this domain's contribution
                cat_input = torch.cat([all_emb, domain_props[d]], dim=-1)
                attn_score = torch.sigmoid(self.domain_attention[layer_idx][d](cat_input))
                combined = combined + attn_score * domain_props[d]

            # Normalize
            combined = combined / (1.0 + self.num_domains)

            # Recurrent refinement: GRU updates the hidden state
            combined_flat = combined.view(-1, self.embedding_dim)
            hidden_flat = hidden_state.view(-1, self.embedding_dim)
            refined = self.recurrent_gate[layer_idx](combined_flat, hidden_flat)
            all_emb = refined.view_as(combined)
            hidden_state = all_emb

            layer_embeddings.append(all_emb)

        # Mean pooling across layers
        backbone_emb = torch.stack(layer_embeddings, dim=1).mean(dim=1)
        user_shared = backbone_emb[:self.num_users]
        item_shared = backbone_emb[self.num_users:]

        # === Domain-specific embedding fusion ===
        user_domain_parts = []
        item_domain_parts = []
        for d in range(self.num_domains):
            user_domain_parts.append(self.domain_user_emb[d].weight)
            item_domain_parts.append(self.domain_item_emb[d].weight)

        # Concatenate shared + all domain embeddings → fuse
        user_cat = torch.cat([user_shared] + user_domain_parts, dim=-1)
        item_cat = torch.cat([item_shared] + item_domain_parts, dim=-1)

        user_final = self.domain_fusion(user_cat)
        item_final = self.domain_fusion(item_cat)

        return user_final, item_final


class HeroGRAPH:
    """HeroGRAPH cross-domain graph recommender."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 128,
        n_layers: int = 3,
        device: str = "cpu",
    ):
        self.num_users = num_users
        self.num_items = num_items
        self.device = torch.device(device)
        self.model = HeroGRAPHModel(
            num_users, num_items, embedding_dim, n_layers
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
        self.model.build_graph(user_arr, item_arr, domain_indices, self.device)

        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info("Training HeroGRAPH: %d interactions, %d params, %d epochs",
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
                logger.info("HeroGRAPH Epoch %d/%d | Loss: %.4f | Time: %.1fs",
                           epoch, epochs, loss.item(), time.time() - t0)

        self._refresh_embeddings()
        logger.info("HeroGRAPH training complete. Final loss: %.4f", loss.item())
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
