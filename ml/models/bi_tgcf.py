"""BiTGCF – vendored recbole-cdr cross-domain recommender.

Paper: Meng Liu et al. "Cross Domain Recommendation via Bi-directional Transfer
       Graph Collaborative Filtering Networks", CIKM 2020.

recbole-cdr source lives at ml/models/recbole_cdr/ (tracked in git).
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import torch

from ml.models._cdr_base import fit_cdr

logger = logging.getLogger(__name__)


class BiTGCFWrapper:
    """BiTGCF wrapper. Source = movies, target = games (benchmark evaluates on games)."""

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
            epochs: int = 50, lr: float = 0.001, reg_lambda: float = 1e-3,
            batch_size: int = 4096, positive_threshold: float = 3.5,
            source_domain: str = "movie", target_domain: str = "game",
            model_hyperparams: Optional[dict[str, Any]] = None,
            ) -> dict[str, float]:
        import time
        t0 = time.time()
        extra: dict[str, Any] = {
            "embedding_size": self.embedding_dim,
            "n_layers": 3,
            "reg_weight": reg_lambda,
            # BiTGCF already applies model-level reg_weight; disable optimizer decay
            # to avoid double regularization.
            "weight_decay": 0.0,
            "lambda_source": 0.5,
            "lambda_target": 0.4,
            "drop_rate": 0.15,
            "connect_way": "mean",
        }
        if model_hyperparams:
            extra.update(model_hyperparams)
        self._model, self._rb_users, self._rb_items = fit_cdr(
            "BiTGCF",
            extra,
            ratings, user_to_idx, item_to_idx,
            epochs, lr, reg_lambda, batch_size, positive_threshold,
            source_domain=source_domain, target_domain=target_domain,
        )

        # Pre-compute target-domain embeddings after GCN propagation
        self._model.eval()
        with torch.no_grad():
            _, _, target_user_e, target_item_e = self._model.forward()
        u = target_user_e.cpu().numpy()
        i = target_item_e.cpu().numpy()
        self.user_embeddings = u[self._rb_users]
        self.item_embeddings = i[self._rb_items]
        self._valid_items = self._rb_items != 0
        self._valid_users = self._rb_users != 0

        n_valid = self._valid_items.sum()
        logger.info("BiTGCF item mapping: %d/%d valid (%.1f%% unmapped)",
                    n_valid, len(self._rb_items),
                    100 * (1 - n_valid / len(self._rb_items)))

        train_time = time.time() - t0
        logger.info("BiTGCF trained in %.1fs", train_time)
        return {"train_time": train_time}

    def predict(self, user_idx: int,
                item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        if self.user_embeddings is None:
            raise ValueError("Model not trained yet")
        if self._valid_users is not None and not self._valid_users[user_idx]:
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
