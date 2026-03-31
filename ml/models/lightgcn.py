"""LightGCN recommendation model using PyTorch Geometric.

Paper: Xiangnan He et al. "LightGCN: Simplifying and Powering Graph Convolution
       Network for Recommendation", SIGIR 2020.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
from torch_geometric.nn.models import LightGCN as _LightGCNModel

from ml.models.id_utils import normalize_id, normalize_maps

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
        dropout: float = 0.0,
    ) -> None:
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.device = device
        self.dropout = dropout

        self._model: Optional[_LightGCNModel] = None
        self._edge_index: Optional[torch.Tensor] = None
        self._user_to_idx: Optional[dict] = None
        self._item_to_idx: Optional[dict] = None
        self._cached_all_emb: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        ratings: pd.DataFrame,
        user_to_idx: dict,
        item_to_idx: dict,
        epochs: int = 100,
        lr: float = 0.001,
        reg_lambda: float = 1e-4,
        batch_size: int = 2048,
        positive_threshold: float = 3.5,
        neg_sampling: str = "popularity",
        neg_popularity_alpha: float = 0.75,
        neg_item_indices: Optional[np.ndarray] = None,
        early_stopping_patience: int = 10,
        val_metric_fn: Optional[Callable[["LightGCN"], float]] = None,
        val_every: int = 5,
    ) -> dict[str, float]:
        """Train LightGCN with BPR loss.

        Args:
            val_metric_fn: Optional callback ``fn(model) -> float`` evaluated
                every ``val_every`` epochs.  Higher = better.  When provided,
                early stopping and best-model selection are driven by the
                validation metric instead of training loss.
        """
        user_to_idx, item_to_idx = normalize_maps(user_to_idx, item_to_idx)
        self._user_to_idx = user_to_idx
        self._item_to_idx = item_to_idx
        self._cached_all_emb = None  # invalidate inference cache on retrain

        pos = ratings[ratings["rating"] >= positive_threshold].copy()
        logger.info("LightGCN: %d positive interactions", len(pos))

        uid_arr = np.array(
            [user_to_idx[normalize_id(r)] for r in pos["user_id"]], dtype=np.int64
        )
        iid_arr = np.array(
            [item_to_idx[normalize_id(r)] for r in pos["item_id"]], dtype=np.int64
        )

        item_offset = self.num_users
        src = np.concatenate([uid_arr, iid_arr + item_offset])
        dst = np.concatenate([iid_arr + item_offset, uid_arr])

        edge_index = torch.tensor(
            np.stack([src, dst], axis=0), dtype=torch.long, device=self.device
        )
        self._edge_index = edge_index

        num_nodes = self.num_users + self.num_items
        model = _LightGCNModel(
            num_nodes=num_nodes,
            embedding_dim=self.embedding_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device)

        with torch.no_grad():
            torch.nn.init.normal_(model.embedding.weight, std=0.1)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        num_pos = len(uid_arr)
        uid_t = torch.tensor(uid_arr, dtype=torch.long, device=self.device)
        iid_t = torch.tensor(iid_arr, dtype=torch.long, device=self.device)

        # Build per-user positives for collision-free negative sampling.
        # If we sample a user's true-positive as a "negative", BPR is trained
        # to push that item down, which can crater ranking metrics.
        user_pos: dict[int, set[int]] = {}
        for u, i in zip(uid_arr.tolist(), iid_arr.tolist()):
            user_pos.setdefault(int(u), set()).add(int(i))

        # Negative sampling distribution (harder than uniform):
        # sample items proportional to popularity^alpha (alpha in (0,1] is common).
        # This creates more "competitive" negatives which usually improves top-K metrics.
        neg_sampling = (neg_sampling or "uniform").lower().strip()
        if neg_sampling not in {"uniform", "popularity"}:
            raise ValueError(f"neg_sampling must be 'uniform' or 'popularity', got: {neg_sampling}")
        # Optional restriction: sample negatives from a subset of items
        # (e.g. game items only when evaluating on games only).
        neg_pool_t: Optional[torch.Tensor]
        if neg_item_indices is not None:
            pool = np.asarray(neg_item_indices, dtype=np.int64)
            if pool.size == 0:
                raise ValueError("neg_item_indices was provided but is empty")
            if pool.min() < 0 or pool.max() >= self.num_items:
                raise ValueError("neg_item_indices contains out-of-range item indices")
            neg_pool_t = torch.tensor(pool, dtype=torch.long, device=self.device)
        else:
            neg_pool_t = None

        if neg_sampling == "popularity":
            pop = np.bincount(iid_arr, minlength=self.num_items).astype(np.float64)
            pop = np.maximum(pop, 1.0) ** float(neg_popularity_alpha)
            if neg_item_indices is not None:
                mask = np.zeros(self.num_items, dtype=bool)
                mask[pool] = True
                pop[~mask] = 0.0
                if pop.sum() <= 0:
                    raise ValueError("Popularity distribution is empty after applying neg_item_indices mask")
            pop = pop / pop.sum()
            pop_t = torch.tensor(pop, dtype=torch.float32, device=self.device)
        else:
            pop_t = None

        t0 = time.time()
        best_score = -float("inf")      # for val-based stopping (higher=better)
        best_loss = float("inf")         # for loss-based stopping (lower=better)
        patience_counter = 0
        best_state = None
        use_val = val_metric_fn is not None

        self._model = model              # expose early so val_metric_fn can call predict()

        for epoch in range(1, epochs + 1):
            model.train()
            epoch_loss = 0.0
            num_batches = 0

            perm = torch.randperm(num_pos, device=self.device)

            for start_idx in range(0, num_pos, batch_size):
                end_idx = min(start_idx + batch_size, num_pos)
                idx = perm[start_idx:end_idx]
                b = end_idx - start_idx

                batch_uid = uid_t[idx]
                batch_iid = iid_t[idx]
                # Negative sampling (avoid sampling known positives for the user).
                if pop_t is None:
                    if neg_pool_t is None:
                        batch_neg = torch.randint(0, self.num_items, (b,), device=self.device)
                    else:
                        pool_idx = torch.randint(0, neg_pool_t.numel(), (b,), device=self.device)
                        batch_neg = neg_pool_t[pool_idx]
                else:
                    batch_neg = torch.multinomial(pop_t, num_samples=b, replacement=True)
                # Fast path: only fix collisions. We cap retries to avoid pathological loops.
                # This is intentionally simple/robust; benchmark datasets are sparse.
                for _ in range(10):
                    collisions = []
                    neg_cpu = batch_neg.detach().cpu().numpy()
                    uid_cpu = batch_uid.detach().cpu().numpy()
                    for j in range(b):
                        if int(neg_cpu[j]) in user_pos.get(int(uid_cpu[j]), ()):
                            collisions.append(j)
                    if not collisions:
                        break
                    # Resample only collision positions.
                    if pop_t is None:
                        if neg_pool_t is None:
                            repl = torch.randint(0, self.num_items, (len(collisions),), device=self.device)
                        else:
                            pool_idx = torch.randint(0, neg_pool_t.numel(), (len(collisions),), device=self.device)
                            repl = neg_pool_t[pool_idx]
                    else:
                        repl = torch.multinomial(pop_t, num_samples=len(collisions), replacement=True)
                    batch_neg[torch.tensor(collisions, device=self.device)] = repl

                optimizer.zero_grad()
                all_emb = model.get_embedding(edge_index)

                u_emb = all_emb[batch_uid]
                pi_emb = all_emb[item_offset + batch_iid]
                ni_emb = all_emb[item_offset + batch_neg]

                pos_scores = (u_emb * pi_emb).sum(dim=-1)
                neg_scores = (u_emb * ni_emb).sum(dim=-1)

                bpr_loss = torch.nn.functional.softplus(neg_scores - pos_scores).mean()

                unique_nodes = torch.cat(
                    [batch_uid, item_offset + batch_iid, item_offset + batch_neg]
                ).unique()
                reg_loss = (
                    reg_lambda
                    * model.embedding.weight[unique_nodes].pow(2).sum()
                    / unique_nodes.size(0)
                )

                loss = bpr_loss + reg_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                # Embeddings depend on current weights; invalidate inference cache.
                self._cached_all_emb = None

                epoch_loss += loss.item()
                num_batches += 1

            avg_loss = epoch_loss / max(num_batches, 1)

            # ── checkpoint / early-stopping logic ────────────────────────
            if use_val and (epoch % val_every == 0 or epoch == 1):
                model.eval()
                # Ensure validation uses the latest trained weights.
                self._cached_all_emb = None
                score = val_metric_fn(self)
                improved = score > best_score + 1e-6
                if improved:
                    best_score = score
                    patience_counter = 0
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                else:
                    patience_counter += 1
                logger.info(
                    "LightGCN epoch %d/%d  loss=%.6f  val=%.4f  best_val=%.4f  patience=%d/%d",
                    epoch, epochs, avg_loss, score, best_score,
                    patience_counter, early_stopping_patience,
                )
            else:
                improved = avg_loss < best_loss - 1e-6
                if improved:
                    best_loss = avg_loss
                    patience_counter = 0
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                else:
                    patience_counter += 1
                if epoch % 5 == 0 or epoch <= 5:
                    logger.info(
                        "LightGCN epoch %d/%d  loss=%.6f  best=%.6f  patience=%d/%d",
                        epoch, epochs, avg_loss, best_loss,
                        patience_counter, early_stopping_patience,
                    )

            if patience_counter >= early_stopping_patience:
                logger.info("LightGCN early stopping at epoch %d", epoch)
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        train_time = time.time() - t0
        logger.info("LightGCN training done in %.1fs", train_time)

        self._model = model
        return {"final_loss": avg_loss, "train_time": train_time}

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(
        self, user_idx: int, item_indices: Optional[np.ndarray] = None
    ) -> np.ndarray:
        if self._model is None:
            return np.zeros(
                self.num_items if item_indices is None else len(item_indices)
            )

        self._model.eval()
        with torch.no_grad():
            if self._cached_all_emb is None:
                self._cached_all_emb = self._model.get_embedding(self._edge_index)
            all_emb = self._cached_all_emb
            u_emb = all_emb[user_idx]
            item_embs = all_emb[self.num_users :]
            scores = (item_embs @ u_emb).cpu().numpy()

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
