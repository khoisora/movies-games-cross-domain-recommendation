"""EMCDR – Embedding and Mapping CDR (Man et al., IJCAI 2017).

Vendored recbole-cdr cross-domain recommender.

Three training phases:
  SOURCE  – train source MF on movie interactions
  TARGET  – train target MF on overlap-user game interactions
  OVERLAP – train mapping MLP (source_emb → target_emb) on overlap users

At inference:
  overlap users  (rb_u < overlapped_num_users): mapping(source_user_emb[rb_u])
  target-only    (overlapped_num_users ≤ rb_u < target_num_users): target_user_emb[rb_u]
  source-only    (rb_u ≥ target_num_users): mapping(source_user_emb[rb_u])  ← cold-start

recbole-cdr source lives at ml/models/recbole_cdr/ (tracked in git).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import torch

from ml.models._cdr_base import fit_cdr

logger = logging.getLogger(__name__)


class EMCDRWrapper:
    """EMCDR wrapper. Source = movies, target = games (benchmark evaluates on games)."""

    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64, device: str = "cpu") -> None:
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.device = device
        self._model = None
        self._rb_users: np.ndarray | None = None
        self._rb_items: np.ndarray | None = None
        self._valid_items: np.ndarray | None = None
        self._valid_users: np.ndarray | None = None
        self.user_embeddings: np.ndarray | None = None
        self.item_embeddings: np.ndarray | None = None

    def fit(self, ratings, user_to_idx, item_to_idx,
            epochs: int = 20, lr: float = 0.001, reg_lambda: float = 1e-4,
            batch_size: int = 4096, positive_threshold: float = 3.5,
            source_domain: str = "movie", target_domain: str = "game",
            model_hyperparams: Optional[dict[str, Any]] = None,
            ) -> dict[str, float]:
        import time
        t0 = time.time()

        # EMCDR phased training: 20 SOURCE + 20 TARGET + 10 OVERLAP epochs
        # Use MF (pointwise MSE on ratings) to avoid neg-item dataloader requirement
        extra: dict[str, Any] = {
            "train_epochs": ["SOURCE:20", "TARGET:20", "OVERLAP:10"],
            "latent_factor_model": "MF",
            "source_embedding_size": self.embedding_dim,
            "target_embedding_size": self.embedding_dim,
            "reg_weight": reg_lambda,
            "mapping_function": "mlp",
            "mlp_hidden_size": [self.embedding_dim],
        }
        if model_hyperparams:
            extra.update(model_hyperparams)

        self._model, self._rb_users, self._rb_items = fit_cdr(
            "EMCDR",
            extra,
            ratings, user_to_idx, item_to_idx,
            epochs, lr, reg_lambda, batch_size, positive_threshold,
            source_domain=source_domain, target_domain=target_domain,
        )

        self._model.eval()
        self._precompute_embeddings()

        train_time = time.time() - t0
        logger.info("EMCDR trained in %.1fs", train_time)
        return {"train_time": train_time}

    def _precompute_embeddings(self) -> None:
        """Pre-compute per-user and per-item embeddings for fast inference."""
        model = self._model
        overlap_n = model.overlapped_num_users
        target_n = model.target_num_users

        with torch.no_grad():
            # All user IDs in recbole space
            all_rb_users = torch.arange(model.total_num_users, device="cpu")

            src_emb = model.source_user_embedding.weight.cpu()  # (total_users, src_dim)
            tgt_emb = model.target_user_embedding.weight.cpu()  # (total_users, tgt_dim)

            mapped = model.mapping(src_emb)  # (total_users, tgt_dim)

            # Build per-rb_user embedding:
            # [0, overlap_n)         → mapping(src)
            # [overlap_n, target_n)  → target (trained on target-only interactions)
            # [target_n, total_n)    → mapping(src)  ← cold-start via source
            all_user_emb = mapped.clone()  # default: mapping(source)
            all_user_emb[overlap_n:target_n] = tgt_emb[overlap_n:target_n]

            # Target item embeddings (only target-domain items)
            tgt_item_emb = model.target_item_embedding.weight[:target_n].cpu()  # (target_n, dim)

        all_user_emb_np = all_user_emb.detach().numpy()
        tgt_item_emb_np = tgt_item_emb.detach().numpy()

        # Map to our index spaces
        n_users = len(self._rb_users)
        n_items = len(self._rb_items)

        emb_dim = all_user_emb_np.shape[1]
        self.user_embeddings = np.zeros((n_users, emb_dim), dtype=np.float32)
        self.item_embeddings = np.zeros((n_items, emb_dim), dtype=np.float32)

        for our_idx, rb_u in enumerate(self._rb_users):
            if rb_u != 0:
                self.user_embeddings[our_idx] = all_user_emb_np[rb_u]

        target_n_int = int(target_n)
        for our_idx, rb_i in enumerate(self._rb_items):
            if rb_i != 0 and rb_i < target_n_int:
                self.item_embeddings[our_idx] = tgt_item_emb_np[rb_i]

        self._valid_items = self._rb_items != 0
        self._valid_users = self._rb_users != 0

        n_valid_u = self._valid_users.sum()
        n_valid_i = self._valid_items.sum()
        logger.info("EMCDR user mapping: %d/%d valid; item mapping: %d/%d valid",
                    n_valid_u, n_users, n_valid_i, n_items)

    def predict(self, user_idx: int,
                item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        if self.user_embeddings is None:
            raise ValueError("Model not trained yet")
        if not self._valid_users[user_idx]:
            n = self.num_items if item_indices is None else len(item_indices)
            return np.full(n, -np.inf, dtype=np.float64)

        user_emb = self.user_embeddings[user_idx]
        items = self.item_embeddings if item_indices is None else self.item_embeddings[item_indices]
        scores = (items @ user_emb).astype(np.float64)
        valid = self._valid_items if item_indices is None else self._valid_items[item_indices]
        scores[~valid] = -np.inf
        return scores

    def get_user_embeddings(self) -> np.ndarray:
        if self.user_embeddings is None:
            raise ValueError("Model not trained yet")
        return self.user_embeddings

    def get_item_embeddings(self) -> np.ndarray:
        if self.item_embeddings is None:
            raise ValueError("Model not trained yet")
        return self.item_embeddings
