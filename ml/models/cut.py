"""CUT: Cross-domain User Transfer for Graph-based Recommendation.

Key design:
  - LightGCN backbone for graph propagation
  - Shared user embeddings across domains
  - Domain-specific item embeddings
  - Learnable transfer matrix maps user preferences between domains
  - Domain-aware BPR loss trains both domains jointly
  - Simple and scalable — fewer parameters than attention-based models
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


class CUTModel(nn.Module):
    """CUT: Cross-domain User Transfer with graph propagation.

    Architecture:
      1. Shared user embeddings (all domains)
      2. Domain-specific item embeddings
      3. LightGCN propagation per domain subgraph
      4. Low-rank transfer matrix: user_pref_domain_A → user_pref_domain_B
      5. Blending gate: α * native_score + (1-α) * transferred_score
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 128,
        n_layers: int = 3,
        transfer_rank: int = 32,
        num_domains: int = 2,
    ):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        self.num_domains = num_domains

        # Shared user embedding
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        nn.init.normal_(self.user_embedding.weight, std=0.1)

        # Domain-specific item embeddings
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        nn.init.normal_(self.item_embedding.weight, std=0.1)

        # Low-rank cross-domain transfer matrices: domain_i → domain_j
        # For 2 domains we need 2 transfer directions
        self.transfer_down = nn.ParameterList([
            nn.Parameter(torch.randn(embedding_dim, transfer_rank) * 0.01)
            for _ in range(num_domains)
        ])
        self.transfer_up = nn.ParameterList([
            nn.Parameter(torch.randn(transfer_rank, embedding_dim) * 0.01)
            for _ in range(num_domains)
        ])

        # Per-domain user projection (lightweight)
        self.domain_user_proj = nn.ModuleList([
            nn.Linear(embedding_dim, embedding_dim, bias=False)
            for _ in range(num_domains)
        ])
        for proj in self.domain_user_proj:
            nn.init.eye_(proj.weight)  # Start as identity

        # Blending gate: per-user, per-domain learned blending
        self.blend_gate = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, 1),
            nn.Sigmoid(),
        )

        # Graph adjacency
        self.norm_adj: Optional[torch.Tensor] = None
        self.domain_adjs: list[Optional[torch.Tensor]] = [None] * num_domains
        self.item_domains: Optional[torch.Tensor] = None

    def set_item_domains(self, item_domain_indices: np.ndarray, device: torch.device):
        self.item_domains = torch.tensor(item_domain_indices, dtype=torch.long, device=device)

    def _build_sparse_adj(self, rows, cols, n, device):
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
        """Build full graph + per-domain subgraphs for domain-specific propagation."""
        n = self.num_users + self.num_items

        # Full bipartite graph
        rows = np.concatenate([user_ids, item_ids + self.num_users])
        cols = np.concatenate([item_ids + self.num_users, user_ids])
        self.norm_adj = self._build_sparse_adj(rows, cols, n, device)

        # Per-domain subgraphs
        for d in range(self.num_domains):
            mask = (item_domain_indices[item_ids] == d)
            if mask.sum() == 0:
                self.domain_adjs[d] = None
                continue
            d_users = user_ids[mask]
            d_items = item_ids[mask]
            d_rows = np.concatenate([d_users, d_items + self.num_users])
            d_cols = np.concatenate([d_items + self.num_users, d_users])
            self.domain_adjs[d] = self._build_sparse_adj(d_rows, d_cols, n, device)

    def _propagate(self, adj, all_emb):
        """LightGCN-style propagation on a given adjacency."""
        layers = [all_emb]
        x = all_emb
        for _ in range(self.n_layers):
            x = torch.sparse.mm(adj, x)
            layers.append(x)
        return torch.stack(layers, dim=1).mean(dim=1)

    def _transfer(self, user_emb, src_domain, tgt_domain):
        """Transfer user preferences from src_domain to tgt_domain via low-rank matrix."""
        # Down-project from src domain space
        h = user_emb @ self.transfer_down[src_domain]  # (U, rank)
        # Up-project to tgt domain space
        transferred = h @ self.transfer_up[tgt_domain]  # (U, D)
        return transferred

    def forward(self):
        """CUT forward: propagate, transfer, blend."""
        assert self.norm_adj is not None
        assert self.item_domains is not None

        # === Step 1: Full-graph LightGCN propagation (backbone) ===
        all_emb = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        full_emb = self._propagate(self.norm_adj, all_emb)
        user_full = full_emb[:self.num_users]
        item_full = full_emb[self.num_users:]

        # === Step 2: Per-domain propagation ===
        domain_user_embs = []
        for d in range(self.num_domains):
            if self.domain_adjs[d] is not None:
                d_emb = self._propagate(self.domain_adjs[d], all_emb)
                d_user = d_emb[:self.num_users]
            else:
                d_user = user_full
            # Apply domain-specific projection
            d_user = self.domain_user_proj[d](d_user)
            domain_user_embs.append(d_user)

        # === Step 3: Cross-domain transfer ===
        # For each domain, compute transferred user embeddings from other domains
        transferred_embs = []
        for tgt_d in range(self.num_domains):
            transfer_sum = torch.zeros_like(user_full)
            count = 0
            for src_d in range(self.num_domains):
                if src_d == tgt_d:
                    continue
                t = self._transfer(domain_user_embs[src_d], src_d, tgt_d)
                transfer_sum = transfer_sum + t
                count += 1
            if count > 0:
                transfer_sum = transfer_sum / count
            transferred_embs.append(transfer_sum)

        # === Step 4: Blend native + transferred user embeddings ===
        user_final = user_full.clone()
        for d in range(self.num_domains):
            native = domain_user_embs[d]
            transferred = transferred_embs[d]

            # Compute blending gate
            gate_input = torch.cat([native, transferred], dim=-1)
            alpha = self.blend_gate(gate_input)  # (U, 1)

            # Blend: more weight on native when transfer is unhelpful
            blended = alpha * native + (1 - alpha) * transferred

            # Add blended domain signal to final user embedding
            user_final = user_final + 0.3 * blended

        # Normalize
        user_final = F.normalize(user_final, dim=-1) * (self.embedding_dim ** 0.5)

        return user_final, item_full


class CUT:
    """CUT cross-domain user transfer recommender."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 128,
        n_layers: int = 3,
        transfer_rank: int = 32,
        device: str = "cpu",
    ):
        self.num_users = num_users
        self.num_items = num_items
        self.device = torch.device(device)
        self.model = CUTModel(
            num_users, num_items, embedding_dim, n_layers, transfer_rank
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

        # Build domain assignments
        idx_to_item = {v: k for k, v in item_to_idx.items()}
        domain_indices = np.zeros(self.num_items, dtype=np.int64)
        for idx in range(self.num_items):
            ext_id = idx_to_item.get(idx, "")
            domain = item_domain_map.get(ext_id, "game")
            domain_indices[idx] = 0 if domain == "movie" else 1

        self.model.set_item_domains(domain_indices, self.device)
        self.model.build_graph(user_arr, item_arr, domain_indices, self.device)

        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info("Training CUT: %d interactions, %d params, %d epochs",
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

            # L2 regularization on base embeddings + transfer matrices
            reg = (
                self.model.user_embedding.weight[user_t].norm(2).pow(2)
                + self.model.item_embedding.weight[item_t].norm(2).pow(2)
                + self.model.item_embedding.weight[neg_t].norm(2).pow(2)
            ) / len(user_t)

            # Small reg on transfer matrices
            transfer_reg = sum(
                td.norm(2).pow(2) + tu.norm(2).pow(2)
                for td, tu in zip(self.model.transfer_down, self.model.transfer_up)
            ) / (self.num_users + self.num_items)

            loss = bpr + reg_lambda * reg + reg_lambda * 0.1 * transfer_reg

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if epoch % max(1, epochs // 5) == 0 or epoch == 1:
                logger.info("CUT Epoch %d/%d | Loss: %.4f | Time: %.1fs",
                           epoch, epochs, loss.item(), time.time() - t0)

        self._refresh_embeddings()
        logger.info("CUT training complete. Final loss: %.4f", loss.item())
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
