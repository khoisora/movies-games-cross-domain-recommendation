"""EASE^R: Embarrassingly Shallow Autoencoders for Sparse Data.

Steck (2019) - "Embarrassingly Shallow Autoencoders for Sparse Data"
https://arxiv.org/abs/1905.03375

Key design:
  - Linear autoencoder with closed-form solution (no iterative training)
  - Learns a dense item-item weight matrix B by solving:
        min_B  ||X - X*B||^2_F + lambda * ||B||^2_F
        s.t.   diag(B) = 0
  - The zero-diagonal constraint prevents trivial identity solutions
  - Solution: B = I - P * diagMat(1/diag(P))  where P = (X^T X + lambda*I)^{-1}
  - At inference: scores(u) = x_u * B  (simple matrix multiply)

This is fundamentally different from all other approaches:
  - No neural network, no training loop, no hyperparameter tuning beyond lambda
  - Closed-form solution computed in seconds
  - Often matches or beats deep models on standard benchmarks
  - Captures higher-order item co-occurrence patterns
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

logger = logging.getLogger(__name__)


class EASE:
    """EASE^R: Embarrassingly Shallow Autoencoders for Sparse Data.

    A closed-form linear model that learns item-item relationships
    from the user-item interaction matrix. No iterative training required.
    """

    def __init__(self, reg_lambda: float = 500.0) -> None:
        """
        Args:
            reg_lambda: L2 regularization strength. Higher values produce
                        sparser, more conservative recommendations.
                        Typical range: 100-1000.
        """
        self.reg_lambda = reg_lambda
        self.B: Optional[np.ndarray] = None  # Item-item weight matrix
        self._user_interaction_matrix: Optional[sp.csr_matrix] = None
        self.num_users = 0
        self.num_items = 0

    def fit(
        self,
        interactions: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        **kwargs,
    ) -> dict[str, float]:
        """Compute the closed-form EASE^R solution.

        Args:
            interactions: DataFrame with user_external_id, item_external_id, rating.
            user_to_idx: User ID -> integer index mapping.
            item_to_idx: Item ID -> integer index mapping.

        Returns:
            Training metrics dict.
        """
        self.num_users = len(user_to_idx)
        self.num_items = len(item_to_idx)

        # Build sparse user-item interaction matrix (binary implicit feedback)
        rows, cols = [], []
        for _, row in interactions.iterrows():
            uid = user_to_idx.get(row["user_external_id"])
            iid = item_to_idx.get(row["item_external_id"])
            if uid is not None and iid is not None:
                rows.append(uid)
                cols.append(iid)

        data = np.ones(len(rows), dtype=np.float32)
        X = sp.csr_matrix(
            (data, (rows, cols)), shape=(self.num_users, self.num_items)
        )
        self._user_interaction_matrix = X

        logger.info(
            "Computing EASE^R: %d users, %d items, %d interactions, lambda=%.1f",
            self.num_users, self.num_items, len(rows), self.reg_lambda,
        )

        t0 = time.time()

        # Gram matrix: G = X^T X  (item_dim x item_dim)
        G = (X.T @ X).toarray().astype(np.float64)

        # Add regularization: G + lambda * I
        G += self.reg_lambda * np.eye(self.num_items, dtype=np.float64)

        # Invert: P = (X^T X + lambda * I)^{-1}
        P = np.linalg.inv(G)

        # Compute B with zero-diagonal constraint:
        # B = I - P * diag(1 / diag(P))
        diag_P = np.diag(P).copy()
        diag_P[diag_P == 0] = 1e-10  # avoid division by zero
        P_div = P / diag_P[np.newaxis, :]
        self.B = np.eye(self.num_items) - P_div
        # Enforce zero diagonal
        np.fill_diagonal(self.B, 0.0)
        self.B = self.B.astype(np.float32)

        elapsed = time.time() - t0
        logger.info("EASE^R computed in %.2fs (B matrix: %d x %d)", elapsed, self.num_items, self.num_items)

        return {"compute_time": elapsed}

    def predict(self, user_idx: int) -> np.ndarray:
        """Compute scores for a user against all items.

        Returns:
            Score array of shape (num_items,).
        """
        assert self.B is not None, "Call fit() before predict()"
        assert self._user_interaction_matrix is not None

        x = self._user_interaction_matrix[user_idx].toarray().flatten().astype(np.float32)
        scores = x @ self.B
        return scores

    def recommend(
        self,
        user_idx: int,
        top_k: int = 20,
        exclude_items: Optional[set[int]] = None,
    ) -> list[tuple[int, float]]:
        """Generate top-K recommendations for a user.

        Returns:
            List of (item_idx, score) tuples sorted by score descending.
        """
        scores = self.predict(user_idx)
        if exclude_items:
            for iid in exclude_items:
                if 0 <= iid < len(scores):
                    scores[iid] = -np.inf
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]
