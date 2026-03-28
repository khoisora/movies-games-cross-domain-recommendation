"""Bi-TGCF: Bi-directional Transfer Graph Collaborative Filtering.

Liu et al. (2020) - "Cross-Domain Recommendation via Bi-directional Transfer
Graph Collaborative Filtering Networks"

Key idea:
  - Builds separate user-item bipartite graphs per domain.
  - Uses LightGCN-style propagation within each domain graph.
  - Adds TRANSFER LAYERS that propagate user knowledge between domains
    via overlapping users (users who interact in both domains).
  - Bi-directional: movie knowledge helps game recs AND vice versa.
  - Final user embedding = combination of domain-specific + transferred.

Architecture:
  1. Per-domain LightGCN propagation (domain-specific graph conv)
  2. Cross-domain user transfer via learned gates
  3. BPR loss per domain + alignment loss on overlapping users
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def _build_norm_adj(
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    num_users: int,
    num_items: int,
    device: torch.device,
) -> torch.Tensor:
    """Build symmetric normalised adjacency for a bipartite graph."""
    n = num_users + num_items
    rows = np.concatenate([user_ids, item_ids + num_users])
    cols = np.concatenate([item_ids + num_users, user_ids])
    data = np.ones(len(rows), dtype=np.float32)
    adj = sp.coo_matrix((data, (rows, cols)), shape=(n, n))
    adj = adj.tocsr()
    adj = adj + adj.T
    adj = adj.tocoo()
    degree = np.array(adj.sum(axis=1)).flatten()
    degree[degree == 0] = 1.0
    d_inv_sqrt = np.power(degree, -0.5)
    d_mat = sp.diags(d_inv_sqrt)
    norm_adj = (d_mat @ adj @ d_mat).tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack([norm_adj.row, norm_adj.col]).astype(np.int64))
    values = torch.from_numpy(norm_adj.data)
    return torch.sparse_coo_tensor(indices, values, torch.Size([n, n])).to(device)


class TransferGate(nn.Module):
    """Gated transfer: controls how much cross-domain knowledge to inject."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid(),
        )
        nn.init.xavier_uniform_(self.gate[0].weight)
        nn.init.zeros_(self.gate[0].bias)

    def forward(self, local_emb: torch.Tensor, foreign_emb: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([local_emb, foreign_emb], dim=-1)
        g = self.gate(combined)
        return local_emb + g * foreign_emb


class BiTGCFModel(nn.Module):
    """Bi-directional Transfer Graph CF model."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        n_layers: int = 2,
        domains: tuple[str, ...] = ("movie", "game"),
    ) -> None:
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        self.domains = domains

        # Shared initial user embeddings (enables cross-domain transfer)
        self.user_embedding = nn.Embedding(num_users, embedding_dim)

        # Domain-specific item embeddings
        self.item_embeddings = nn.ModuleDict({
            d: nn.Embedding(num_items, embedding_dim) for d in domains
        })

        # Domain-specific user projection (refines shared user emb per domain)
        self.user_projections = nn.ModuleDict({
            d: nn.Linear(embedding_dim, embedding_dim, bias=False) for d in domains
        })

        # Cross-domain transfer gates (one per domain pair direction)
        self.transfer_gates = nn.ModuleDict()
        for i, src in enumerate(domains):
            for tgt in domains[i + 1:]:
                self.transfer_gates[f"{src}_to_{tgt}"] = TransferGate(embedding_dim)
                self.transfer_gates[f"{tgt}_to_{src}"] = TransferGate(embedding_dim)

        # Graph adjacency per domain (set via build_graphs)
        self.norm_adjs: dict[str, torch.Tensor] = {}

        nn.init.normal_(self.user_embedding.weight, std=0.1)
        for d in domains:
            nn.init.normal_(self.item_embeddings[d].weight, std=0.1)

    def build_graphs(
        self,
        domain_edges: dict[str, tuple[np.ndarray, np.ndarray]],
        device: torch.device,
    ) -> None:
        """Build per-domain normalised adjacency matrices."""
        for domain, (user_ids, item_ids) in domain_edges.items():
            self.norm_adjs[domain] = _build_norm_adj(
                user_ids, item_ids, self.num_users, self.num_items, device
            )

    def _domain_propagate(self, domain: str) -> tuple[torch.Tensor, torch.Tensor]:
        """LightGCN propagation within a single domain graph."""
        user_emb = self.user_projections[domain](self.user_embedding.weight)
        item_emb = self.item_embeddings[domain].weight
        all_emb = torch.cat([user_emb, item_emb], dim=0)

        layer_embs = [all_emb]
        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(self.norm_adjs[domain], all_emb)
            layer_embs.append(all_emb)

        final = torch.stack(layer_embs, dim=1).mean(dim=1)
        return final[:self.num_users], final[self.num_users:]

    def forward(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Run per-domain propagation + cross-domain transfer.

        Returns:
            Dict mapping domain -> (user_emb, item_emb) after transfer.
        """
        # Step 1: Per-domain LightGCN propagation
        domain_embs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for d in self.domains:
            if d in self.norm_adjs:
                domain_embs[d] = self._domain_propagate(d)

        if len(domain_embs) < 2:
            return domain_embs

        # Step 2: Cross-domain user transfer via gates
        result: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for d in self.domains:
            if d not in domain_embs:
                continue
            user_emb_d, item_emb_d = domain_embs[d]
            # Aggregate transfer from all other domains
            transferred = user_emb_d
            for other_d in self.domains:
                if other_d == d or other_d not in domain_embs:
                    continue
                user_emb_other, _ = domain_embs[other_d]
                gate_key = f"{other_d}_to_{d}"
                if gate_key in self.transfer_gates:
                    transferred = self.transfer_gates[gate_key](transferred, user_emb_other)
            result[d] = (transferred, item_emb_d)

        return result


class BiTGCF:
    """Bi-directional Transfer Graph Collaborative Filtering."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        n_layers: int = 2,
        device: str = "cpu",
    ) -> None:
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        self.device = torch.device(device)
        self.model: Optional[BiTGCFModel] = None
        self.training_losses: list[float] = []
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
        align_lambda: float = 0.1,
        positive_threshold: float = 3.5,
    ) -> dict[str, float]:
        domains = tuple(sorted(interactions["domain"].unique()))
        self.model = BiTGCFModel(
            self.num_users, self.num_items, self.embedding_dim,
            self.n_layers, domains,
        ).to(self.device)

        # Build per-domain edges and positive sets
        domain_edges: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        domain_user_arr: dict[str, torch.Tensor] = {}
        domain_item_arr: dict[str, torch.Tensor] = {}
        domain_positives: dict[str, dict[int, set[int]]] = {}
        domain_neg_pools: dict[str, np.ndarray] = {}

        for domain in domains:
            df_d = interactions[
                (interactions["domain"] == domain) &
                (interactions["rating"] >= positive_threshold)
            ]
            users, items = [], []
            positives: dict[int, set[int]] = {}
            for _, row in df_d.iterrows():
                uid = user_to_idx.get(row["user_external_id"])
                iid = item_to_idx.get(row["item_external_id"])
                if uid is not None and iid is not None:
                    users.append(uid)
                    items.append(iid)
                    positives.setdefault(uid, set()).add(iid)

            u_arr = np.array(users, dtype=np.int64)
            i_arr = np.array(items, dtype=np.int64)
            domain_edges[domain] = (u_arr, i_arr)
            domain_user_arr[domain] = torch.tensor(u_arr, dtype=torch.long, device=self.device)
            domain_item_arr[domain] = torch.tensor(i_arr, dtype=torch.long, device=self.device)
            domain_positives[domain] = positives
            
            # Pre-compute negative pools for efficient sampling
            all_pos_items = set()
            for pos_set in positives.values():
                all_pos_items.update(pos_set)
            all_items = set(range(self.num_items))
            neg_pool = np.array(list(all_items - all_pos_items), dtype=np.int64)
            domain_neg_pools[domain] = neg_pool

        self.model.build_graphs(domain_edges, self.device)

        # Find overlapping users for alignment loss
        domain_user_sets = {d: set(e[0].tolist()) for d, e in domain_edges.items()}
        overlap_users: Optional[torch.Tensor] = None
        domain_list = list(domains)
        if len(domain_list) >= 2:
            overlap = domain_user_sets[domain_list[0]]
            for d in domain_list[1:]:
                overlap = overlap & domain_user_sets[d]
            if len(overlap) > 0:
                overlap_users = torch.tensor(sorted(overlap), dtype=torch.long, device=self.device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        total_pos = sum(len(d[0]) for d in domain_edges.values())
        logger.info(
            "Training Bi-TGCF: %d positive interactions, %d domains, %d overlap users, %d epochs",
            total_pos, len(domains), len(overlap_users) if overlap_users is not None else 0, epochs,
        )

        t0 = time.time()
        self.training_losses = []

        for epoch in range(1, epochs + 1):
            self.model.train()

            # Forward pass: get per-domain embeddings after transfer
            domain_embs = self.model()

            total_loss = torch.tensor(0.0, device=self.device)

            # BPR loss per domain
            for domain in domains:
                if domain not in domain_embs:
                    continue
                user_emb, item_emb = domain_embs[domain]
                u_t = domain_user_arr[domain]
                i_t = domain_item_arr[domain]

                if len(u_t) == 0:
                    continue

                # Ultra-efficient negative sampling - O(1) per sample
                neg_pool = domain_neg_pools[domain]
                if len(neg_pool) > 0:
                    neg_arr = np.random.choice(neg_pool, size=len(u_t), replace=True)
                else:
                    # Fallback if no negatives available
                    neg_arr = np.random.randint(0, self.num_items, size=len(u_t))
                neg_t = torch.tensor(neg_arr, dtype=torch.long, device=self.device)

                u = user_emb[u_t]
                pos = item_emb[i_t]
                neg = item_emb[neg_t]

                pos_scores = (u * pos).sum(dim=-1)
                neg_scores = (u * neg).sum(dim=-1)
                bpr = -F.logsigmoid(pos_scores - neg_scores).mean()

                # L2 regularisation on initial embeddings
                reg = (
                    self.model.user_embedding.weight[u_t].norm(2).pow(2)
                    + self.model.item_embeddings[domain].weight[i_t].norm(2).pow(2)
                ) / len(u_t)

                total_loss = total_loss + bpr + reg_lambda * reg

            # Alignment loss: transferred user embeddings should be similar across domains
            if overlap_users is not None and len(domain_list) >= 2 and align_lambda > 0:
                emb_list = []
                for d in domain_list:
                    if d in domain_embs:
                        user_emb_d, _ = domain_embs[d]
                        emb_list.append(user_emb_d[overlap_users])
                if len(emb_list) >= 2:
                    for i in range(len(emb_list)):
                        for j in range(i + 1, len(emb_list)):
                            align = F.mse_loss(emb_list[i], emb_list[j])
                            total_loss = total_loss + align_lambda * align

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            self.training_losses.append(total_loss.item())

            if epoch % max(1, epochs // 5) == 0 or epoch == 1:
                logger.info(
                    "Bi-TGCF Epoch %d/%d | Loss: %.4f | Time: %.1fs",
                    epoch, epochs, total_loss.item(), time.time() - t0,
                )

        self._refresh_embeddings()
        logger.info("Bi-TGCF training complete. Final loss: %.4f", self.training_losses[-1])
        return {"final_loss": self.training_losses[-1]}

    def _refresh_embeddings(self) -> None:
        self.model.eval()
        with torch.no_grad():
            domain_embs = self.model()
            # Average user embeddings across domains
            user_embs = [ue.cpu().numpy() for ue, _ in domain_embs.values()]
            item_embs = [ie.cpu().numpy() for _, ie in domain_embs.values()]
            self._user_emb_cache = np.mean(user_embs, axis=0).astype(np.float32)
            self._item_emb_cache = np.mean(item_embs, axis=0).astype(np.float32)

    def get_user_embeddings(self) -> np.ndarray:
        assert self._user_emb_cache is not None
        return self._user_emb_cache

    def get_item_embeddings(self) -> np.ndarray:
        assert self._item_emb_cache is not None
        return self._item_emb_cache

    def predict(self, user_idx: int, item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        """Use full Bi-TGCF model for better predictions with domain scoring."""
        assert self.model is not None, "Model not trained"
        self.model.eval()
        with torch.no_grad():
            # Get domain embeddings after transfer
            domain_embs = self.model()
            
            if item_indices is None:
                # Predict for all items using unified scoring
                item_tensor = torch.arange(self.num_items, dtype=torch.long, device=self.device)
                scores = torch.zeros(self.num_items, device=self.device)
                
                # Average scores across all domains
                for domain, (user_emb, item_emb) in domain_embs.items():
                    user_tensor = torch.tensor([user_idx], dtype=torch.long, device=self.device)
                    user_scores = user_emb[user_tensor]  # (1, dim)
                    item_scores = item_emb[item_tensor]  # (num_items, dim)
                    domain_scores = (item_scores @ user_scores.T).squeeze()  # (num_items,)
                    scores += domain_scores
                
                scores = scores / len(domain_embs)
                return scores.cpu().numpy()
            else:
                # Predict for specific items
                item_tensor = torch.tensor(item_indices, dtype=torch.long, device=self.device)
                scores = torch.zeros(len(item_indices), device=self.device)
                
                # Average scores across all domains
                for domain, (user_emb, item_emb) in domain_embs.items():
                    user_tensor = torch.tensor([user_idx], dtype=torch.long, device=self.device)
                    user_scores = user_emb[user_tensor]  # (1, dim)
                    item_scores = item_emb[item_tensor]  # (len(items), dim)
                    domain_scores = (item_scores @ user_scores.T).squeeze()  # (len(items),)
                    scores += domain_scores
                
                scores = scores / len(domain_embs)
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
                    scores[iid] = -np.inf
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path / "bi_tgcf_model.pt")
        with open(path / "bi_tgcf_meta.json", "w") as f:
            json.dump({
                "num_users": self.num_users,
                "num_items": self.num_items,
                "embedding_dim": self.embedding_dim,
                "n_layers": self.n_layers,
                "domains": list(self.model.domains),
            }, f, indent=2)

    def load(self, path: Path) -> None:
        path = Path(path)
        with open(path / "bi_tgcf_meta.json") as f:
            meta = json.load(f)
        self.model = BiTGCFModel(
            meta["num_users"], meta["num_items"], meta["embedding_dim"],
            meta["n_layers"], tuple(meta["domains"]),
        ).to(self.device)
        self.model.load_state_dict(
            torch.load(path / "bi_tgcf_model.pt", weights_only=True, map_location=self.device)
        )
        self._refresh_embeddings()
