"""Matrix Factorization with BPR (Bayesian Personalized Ranking).

BPR optimizes for ranking rather than rating prediction and is
much stronger than simple implicit MF for recommendation tasks.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np
import pandas as pd

from .id_utils import map_user_item_columns, normalize_maps

logger = logging.getLogger(__name__)


class MatrixFactorizationBPR:
    """Matrix Factorization using BPR optimization.
    
    BPR learns to rank observed positive items higher than unobserved items
    through pairwise sampling. Much stronger than simple implicit MF.
    """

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
        self.user_embeddings: Optional[np.ndarray] = None
        self.item_embeddings: Optional[np.ndarray] = None
        self.user_to_idx = None
        self.item_to_idx = None

    def fit(
        self,
        ratings: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        epochs: int = 100,
        lr: float = 0.01,
        reg_lambda: float = 0.01,
        batch_size: int = 4096,
        positive_threshold: float = 3.5,
    ) -> dict[str, float]:
        """Train MF model using BPR optimization."""
        try:
            user_to_idx, item_to_idx = normalize_maps(user_to_idx, item_to_idx)
            self.user_to_idx = user_to_idx
            self.item_to_idx = item_to_idx

            # Filter positive interactions for implicit feedback
            positive_ratings = ratings[ratings["rating"] >= positive_threshold]
            mapped = map_user_item_columns(positive_ratings, user_to_idx, item_to_idx)
            if len(mapped) == 0:
                raise ValueError("No valid positive ratings after user/item ID alignment")
            logger.info(
                "BPR: %d positives (threshold=%s), %d after ID alignment",
                len(positive_ratings), positive_threshold, len(mapped),
            )

            # Build user-item interaction set for negative sampling
            user_items: dict[int, set[int]] = {}
            for _, row in mapped.iterrows():
                uid = int(row["_uidx"])
                iid = int(row["_iidx"])
                user_items.setdefault(uid, set()).add(iid)

            # Initialize embeddings randomly
            np.random.seed(42)
            self.user_embeddings = np.random.normal(0, 0.01, (self.num_users, self.embedding_dim))
            self.item_embeddings = np.random.normal(0, 0.01, (self.num_items, self.embedding_dim))

            # BPR training
            logger.info(f"Starting BPR training for {epochs} epochs...")
            start_time = time.time()
            
            # Pre-compute all positive pairs for sampling
            positive_pairs = []
            for uid, items in user_items.items():
                for iid in items:
                    positive_pairs.append((uid, iid))
            
            n_pairs = len(positive_pairs)
            logger.info(f"Training on {n_pairs} positive pairs")
            
            for epoch in range(epochs):
                total_loss = 0.0
                n_samples = 0
                
                # Shuffle positive pairs
                perm = np.random.permutation(n_pairs)
                
                for start_idx in range(0, n_pairs, batch_size):
                    end_idx = min(start_idx + batch_size, n_pairs)
                    batch_pairs = [positive_pairs[perm[i]] for i in range(start_idx, end_idx)]
                    
                    for uid, pos_iid in batch_pairs:
                        # Sample negative item (not interacted by user)
                        neg_iid = np.random.randint(0, self.num_items)
                        while neg_iid in user_items.get(uid, set()):
                            neg_iid = np.random.randint(0, self.num_items)
                        
                        # Get embeddings
                        u_emb = self.user_embeddings[uid]
                        pos_emb = self.item_embeddings[pos_iid]
                        neg_emb = self.item_embeddings[neg_iid]
                        
                        # Compute scores
                        pos_score = np.dot(u_emb, pos_emb)
                        neg_score = np.dot(u_emb, neg_emb)
                        
                        # BPR loss: -log(sigmoid(pos_score - neg_score))
                        diff = pos_score - neg_score
                        sigmoid_diff = 1.0 / (1.0 + np.exp(-diff))
                        loss = -np.log(sigmoid_diff)
                        total_loss += loss
                        n_samples += 1
                        
                        # Gradients
                        grad_factor = sigmoid_diff - 1.0  # derivative of -log(sigmoid(x))
                        
                        # Update embeddings
                        self.user_embeddings[uid] -= lr * (grad_factor * (pos_emb - neg_emb) + 2 * reg_lambda * u_emb)
                        self.item_embeddings[pos_iid] -= lr * (grad_factor * u_emb + 2 * reg_lambda * pos_emb)
                        self.item_embeddings[neg_iid] -= lr * (-grad_factor * u_emb + 2 * reg_lambda * neg_emb)

                if (epoch + 1) % 10 == 0:
                    avg_loss = total_loss / max(n_samples, 1)
                    logger.info(f"BPR epoch {epoch + 1}/{epochs}, avg loss: {avg_loss:.4f}")

            train_time = time.time() - start_time

            logger.info(f"MF (BPR) training completed in {train_time:.2f}s")
            logger.info(f"User embeddings shape: {self.user_embeddings.shape}")
            logger.info(f"Item embeddings shape: {self.item_embeddings.shape}")
            return {"final_loss": total_loss / max(n_samples, 1), "train_time": train_time}

        except Exception:
            import traceback
            logger.error("MF (BPR) training failed:\n%s", traceback.format_exc())
            raise

    def predict(self, user_idx: int, item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        """Predict scores using dot-product."""
        if self.user_embeddings is None or self.item_embeddings is None:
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
        return self.user_embeddings if self.user_embeddings is not None else np.zeros((self.num_users, self.embedding_dim))

    def get_item_embeddings(self) -> np.ndarray:
        return self.item_embeddings if self.item_embeddings is not None else np.zeros((self.num_items, self.embedding_dim))
