"""DeepAPF – vendored recbole-cdr cross-domain recommender.

Paper: Yan et al., "DeepAPF: Deep Attentive Probabilistic Factorization
       for Multi-site Video Recommendation", IJCAI 2019.

recbole-cdr source lives at ml/models/recbole_cdr/ (tracked in git).
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch

from ml.models._cdr_base import fit_cdr

logger = logging.getLogger(__name__)


class DeepAPF:
    """DeepAPF wrapper. Source = movies, target = games (benchmark evaluates on games)."""

    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64, device: str = "cpu") -> None:
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.device = device
        self._model = None
        self._rb_users: np.ndarray | None = None
        self._rb_items: np.ndarray | None = None
        self._valid_users: np.ndarray | None = None

    def fit(self, ratings, user_to_idx, item_to_idx,
            epochs: int = 50, lr: float = 0.001, reg_lambda: float = 1e-4,
            batch_size: int = 4096, positive_threshold: float = 3.5,
            source_domain: str = "movie", target_domain: str = "game",
            ) -> dict[str, float]:
        import time
        t0 = time.time()
        self._model, self._rb_users, self._rb_items = fit_cdr(
            "DeepAPF",
            {"embedding_size": self.embedding_dim, "beta": 0.7},  # Higher beta = more target emphasis
            ratings, user_to_idx, item_to_idx,
            epochs, lr, reg_lambda, batch_size, positive_threshold,
            source_domain=source_domain, target_domain=target_domain,
        )
        self._model.eval()
        
        # Track items / users with valid recbole mapping (non-padding)
        self._valid_items = self._rb_items != 0
        self._valid_users = self._rb_users != 0
        n_valid = self._valid_items.sum()
        logger.info("DeepAPF item mapping: %d/%d valid (%.1f%% unmapped)",
                    n_valid, len(self._rb_items),
                    100 * (1 - n_valid / len(self._rb_items)))
        train_time = time.time() - t0
        logger.info("DeepAPF trained in %.1fs", train_time)
        return {"train_time": train_time}

    def predict(self, user_idx: int,
                item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        if self._model is None:
            raise ValueError("Model not trained yet")
        if self._valid_users is not None and not self._valid_users[user_idx]:
            n = self.num_items if item_indices is None else len(item_indices)
            return np.full(n, -np.inf, dtype=np.float64)

        rb_u = int(self._rb_users[user_idx])
        rb_items = self._rb_items if item_indices is None else self._rb_items[item_indices]
        valid = self._valid_items if item_indices is None else self._valid_items[item_indices]

        dev = next(self._model.parameters()).device
        rb_items_t = torch.from_numpy(rb_items).to(dev)

        with torch.no_grad():
            share_u = self._model.share_user_embedding.weight[rb_u]    # (E,)
            target_u = self._model.target_user_embedding.weight[rb_u]  # (E,)
            item_e = self._model.target_item_embedding(rb_items_t)     # (N, E)

            # Vectorized target_forward (overlap_users mode)
            alpha_share = self._model.user_mlp(share_u * item_e)   # (N, 1)
            alpha_target = self._model.user_mlp(target_u * item_e) # (N, 1)

            # Source-only users have no cross-domain signal → mask share contribution
            if rb_u > self._model.overlapped_num_users:
                alpha_share = alpha_share.fill_(-1e31)

            alpha = torch.softmax(
                torch.cat([alpha_share, alpha_target], dim=1), dim=1
            )  # (N, 2)

            user_emb = alpha[:, 0:1] * share_u + alpha[:, 1:2] * target_u  # (N, E)
            scores = self._model.sigmoid(
                self._model.predict_layer(user_emb * item_e)
            ).squeeze(-1).cpu().numpy()  # (N,)

        scores = scores.astype(np.float64)
        scores[~valid] = -np.inf
        return scores

    def get_user_embeddings(self) -> np.ndarray:
        """Return averaged (share+target)/2 user embeddings for artifact saving."""
        if self._model is None:
            raise ValueError("Model not trained yet")
        with torch.no_grad():
            u = ((self._model.target_user_embedding.weight +
                  self._model.share_user_embedding.weight) * 0.5).cpu().numpy()
        return u[self._rb_users]

    def get_item_embeddings(self) -> np.ndarray:
        """Return averaged (share+target)/2 item embeddings for artifact saving."""
        if self._model is None:
            raise ValueError("Model not trained yet")
        with torch.no_grad():
            i = ((self._model.target_item_embedding.weight +
                  self._model.share_item_embedding.weight) * 0.5).cpu().numpy()
        return i[self._rb_items]
