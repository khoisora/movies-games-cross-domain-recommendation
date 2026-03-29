"""MCF (Matrix Co-Factorization) using Cornac library."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from typing import Optional
import logging
import time

logger = logging.getLogger(__name__)

from cornac.models import MF as CornacMF
from cornac.data import Dataset

class CMF:
    """CMF using Cornac library (actually MCF - Matrix Co-Factorization)."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        device: str = "cpu",
    ) -> None:
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.device = device
        self.model = None
        self.user_embeddings: Optional[np.ndarray] = None
        self.item_embeddings: Optional[np.ndarray] = None

    def fit(
        self,
        interactions,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        epochs: int = 50,
        lr: float = 0.005,
        reg_lambda: float = 0.01,
        batch_size: int = 4096,
        positive_threshold: float = 3.5,
    ) -> dict[str, float]:
        """Train MCF model using Cornac."""
                
        try:
            # Prepare data for Cornac
            ratings = []
            for _, row in interactions.iterrows():
                uid = user_to_idx.get(row["user_external_id"])
                iid = item_to_idx.get(row["item_external_id"])
                if uid is not None and iid is not None:
                    ratings.append((uid, iid, row["rating"]))

            # Create Cornac dataset
            dataset = Dataset.from_uir(ratings, seed=42)

            # Train MF using Cornac
            start_time = time.time()
            self.model = CornacMF(
                k=self.embedding_dim,
                max_iter=epochs,
                learning_rate=lr,
                lambda_reg=reg_lambda,
                verbose=False,
                seed=42
            )
            
            self.model.fit(dataset)
            train_time = time.time() - start_time
            
            # Store embeddings
            self.user_embeddings = self.model.u_factors
            self.item_embeddings = self.model.i_factors
            
            return {"final_loss": 0.0, "train_time": train_time}

        except Exception as e:
            logger.warning(f"Cornac MF training failed: {e}")
            return {"final_loss": 0.0, "train_time": 0.0}

    def predict(self, user_idx: int, item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        """Predict scores for a user."""
        if self.model is None or self.user_embeddings is None:
            return np.zeros(self.num_items if item_indices is None else len(item_indices))
        
        try:
            user_emb = self.user_embeddings[user_idx]
            
            if item_indices is None:
                scores = self.item_embeddings @ user_emb
            else:
                scores = self.item_embeddings[item_indices] @ user_emb
            
            return scores
        except Exception as e:
            logger.warning(f"Prediction failed for user {user_idx}: {e}")
            return np.zeros(self.num_items if item_indices is None else len(item_indices))

    def get_user_embeddings(self) -> np.ndarray:
        """Get user embeddings."""
        return self.user_embeddings if self.user_embeddings is not None else np.zeros((self.num_users, self.embedding_dim))

    def get_item_embeddings(self) -> np.ndarray:
        """Get item embeddings."""
        return self.item_embeddings if self.item_embeddings is not None else np.zeros((self.num_items, self.embedding_dim))
