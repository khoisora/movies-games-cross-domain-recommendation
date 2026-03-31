"""LightGCN recommendation model using PyTorch Geometric.

Paper: Xiangnan He et al. "LightGCN: Simplifying and Powering Graph Convolution
       Network for Recommendation", SIGIR 2020.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch_geometric.nn.models import LightGCN as _LightGCNModel

from ml.models.id_utils import normalize_maps

logger = logging.getLogger(__name__)


class LightGCN:
    """LightGCN wrapper backed by PyTorch Geometric's proper graph-convolution model."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        num_layers: int = 3,
        device: str = "cpu",
    ) -> None:
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.device = device

        self._model: Optional[_LightGCNModel] = None
        self._edge_index: Optional[torch.Tensor] = None
        self._user_to_idx: Optional[dict] = None
        self._item_to_idx: Optional[dict] = None

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        ratings: pd.DataFrame,
        user_to_idx: dict,
        item_to_idx: dict,
        epochs: int = 100,
        lr: float = 0.01,
        reg_lambda: float = 1e-4,
        batch_size: int = 2048,
        positive_threshold: float = 3.5,
    ) -> dict[str, float]:
        user_to_idx, item_to_idx = normalize_maps(user_to_idx, item_to_idx)
        self._user_to_idx = user_to_idx
        self._item_to_idx = item_to_idx

        # Keep only positives
        pos = ratings[ratings["rating"] >= positive_threshold].copy()
        logger.info(f"LightGCN: {len(pos)} positive interactions")

        # Map to contiguous indices
        uid_arr = np.array([user_to_idx[r] for r in pos["user_id"]], dtype=np.int64)
        iid_arr = np.array([item_to_idx[r] for r in pos["item_id"]], dtype=np.int64)

        # PyG bipartite graph: users [0, num_users), items [num_users, num_users+num_items)
        item_offset = self.num_users
        src = np.concatenate([uid_arr, iid_arr + item_offset])
        dst = np.concatenate([iid_arr + item_offset, uid_arr])

        edge_index = torch.tensor(
            np.stack([src, dst], axis=0), dtype=torch.long, device=self.device
        )
        self._edge_index = edge_index

        # Build positive interaction set for negative sampling (numpy-based)
        user_pos: dict[int, set] = {}
        for u, i in zip(uid_arr, iid_arr):
            user_pos.setdefault(int(u), set()).add(int(i))

        # PyG LightGCN model
        num_nodes = self.num_users + self.num_items
        model = _LightGCNModel(
            num_nodes=num_nodes,
            embedding_dim=self.embedding_dim,
            num_layers=self.num_layers,
        ).to(self.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        num_pos = len(uid_arr)
        uid_t = torch.tensor(uid_arr, dtype=torch.long, device=self.device)
        iid_t = torch.tensor(iid_arr, dtype=torch.long, device=self.device)

        # LightGCN mini-batch training to prevent overfitting
        t0 = time.time()
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            num_batches = 0

            # Create mini-batches
            batch_size = min(4096, num_pos)
            perm = torch.randperm(num_pos)

            for start_idx in range(0, num_pos, batch_size):
                end_idx = min(start_idx + batch_size, num_pos)
                batch_indices = perm[start_idx:end_idx]

                batch_uid = uid_t[batch_indices]
                batch_iid = iid_t[batch_indices]

                # Sample negatives for this batch
                batch_neg_arr = self._sample_negatives(batch_uid.cpu().numpy(), user_pos)
                batch_neg_t = torch.tensor(batch_neg_arr, dtype=torch.long, device=self.device)

                # GCN forward pass
                all_emb = model.get_embedding(edge_index)

                u_emb = all_emb[batch_uid]
                pi_emb = all_emb[item_offset + batch_iid]
                ni_emb = all_emb[item_offset + batch_neg_t]

                pos_rank = (u_emb * pi_emb).sum(dim=-1)
                neg_rank = (u_emb * ni_emb).sum(dim=-1)

                loss = model.recommendation_loss(pos_rank, neg_rank, lambda_reg=reg_lambda)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            avg_loss = total_loss / max(num_batches, 1)
            if epoch % 10 == 0:
                logger.info(f"LightGCN epoch {epoch}/{epochs}  loss={avg_loss:.4f}")

        train_time = time.time() - t0
        logger.info(f"LightGCN training done in {train_time:.1f}s")

        self._model = model
        return {"final_loss": avg_loss, "train_time": train_time}

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, user_idx: int, item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        if self._model is None:
            return np.zeros(self.num_items if item_indices is None else len(item_indices))

        self._model.eval()
        with torch.no_grad():
            all_emb = self._model.get_embedding(self._edge_index)
            u_emb = all_emb[user_idx]                     # [emb_dim]
            item_embs = all_emb[self.num_users:]           # [num_items, emb_dim]
            scores = (item_embs @ u_emb).cpu().numpy()    # [num_items]

        if item_indices is not None:
            return scores[item_indices]
        return scores

    # ------------------------------------------------------------------
    # Artifact helpers
    # ------------------------------------------------------------------

    def get_user_embeddings(self) -> np.ndarray:
        if self._model is None:
            return np.zeros((self.num_users, self.embedding_dim))
        self._model.eval()
        with torch.no_grad():
            all_emb = self._model.get_embedding(self._edge_index)
            return all_emb[: self.num_users].cpu().numpy()

    def get_item_embeddings(self) -> np.ndarray:
        if self._model is None:
            return np.zeros((self.num_items, self.embedding_dim))
        self._model.eval()
        with torch.no_grad():
            all_emb = self._model.get_embedding(self._edge_index)
            return all_emb[self.num_users :].cpu().numpy()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _sample_negatives(self, users: np.ndarray, user_pos: dict[int, set]) -> np.ndarray:
        """Sample one negative item per user, avoiding known positives."""
        negs = np.random.randint(0, self.num_items, size=len(users))
        for i, u in enumerate(users):
            pos_set = user_pos.get(int(u), set())
            if negs[i] in pos_set:
                negs[i] = np.random.randint(0, self.num_items)  # one resample
        return negs
