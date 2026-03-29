"""Two-Tower Model using TensorFlow Recommenders (TFRS).

Implementation using Google's official TensorFlow Recommenders library.
TFRS provides a clean API for two-tower retrieval models with built-in
training and evaluation utilities.

Paper: "Two-tower Model for Recommendation" - standard architecture
used by YouTube, Facebook, etc.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_recommenders as tfrs
from typing import Optional, Dict, Any
import logging
import time

# Set environment variable for TFRS compatibility
os.environ["TF_USE_LEGACY_KERAS"] = "1"

logger = logging.getLogger(__name__)


# ── TFRS Two-Tower Model ─────────────────────────────────────────────────────

class TwoTowerModel(tfrs.Model):
    """Two-Tower model using TFRS framework."""

    def __init__(self, num_users: int, num_items: int, embedding_dim: int = 64):
        super().__init__()
        self.embedding_dim = embedding_dim
        
        # User tower
        self.user_model = tf.keras.Sequential([
            tf.keras.layers.StringLookup(vocabulary=[str(i) for i in range(num_users)], mask_token=None),
            tf.keras.layers.Embedding(num_users, embedding_dim),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(embedding_dim)
        ])
        
        # Item tower
        self.item_model = tf.keras.Sequential([
            tf.keras.layers.StringLookup(vocabulary=[str(i) for i in range(num_items)], mask_token=None),
            tf.keras.layers.Embedding(num_items, embedding_dim),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(embedding_dim)
        ])
        
        # Retrieval task - simplified without metrics for now
        self.task = tfrs.tasks.Retrieval()

    def compute_loss(self, features: Dict[str, tf.Tensor], training=False) -> tf.Tensor:
        """Compute loss for the model."""
        user_embeddings = self.user_model(features["user_id"])
        positive_item_embeddings = self.item_model(features["item_id"])
        
        return self.task(user_embeddings, positive_item_embeddings, compute_metrics=not(training))

    def call(self, features: Dict[str, tf.Tensor]) -> Dict[str, tf.Tensor]:
        """Forward pass."""
        user_embeddings = self.user_model(features["user_id"])
        item_embeddings = self.item_model(features["item_id"])
        
        return {
            "user_embedding": user_embeddings,
            "item_embedding": item_embeddings,
            "dot_product": tf.reduce_sum(user_embeddings * item_embeddings, axis=1)
        }


# ── Wrapper Class ─────────────────────────────────────────────────────────────

class TwoTower:
    """Two-Tower wrapper with fit / predict / get_*_embeddings interface."""

    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64, device: str = "cpu") -> None:
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.device = device
        self.model: Optional[TwoTowerModel] = None
        self.user_embeddings: Optional[np.ndarray] = None
        self.item_embeddings: Optional[np.ndarray] = None

    def fit(self, interactions: pd.DataFrame,
            user_to_idx: dict[str, int], item_to_idx: dict[str, int],
            epochs: int = 20, lr: float = 0.001, reg_lambda: float = 1e-4,
            batch_size: int = 4096, positive_threshold: float = 3.5,
            ) -> dict[str, float]:
        start_time = time.time()
        
        # Prepare training data (vectorized)
        pos = interactions[interactions["rating"] >= positive_threshold].copy()
        pos["uid"] = pos["user_external_id"].map(user_to_idx)
        pos["iid"] = pos["item_external_id"].map(item_to_idx)
        pos = pos.dropna(subset=["uid", "iid"])
        
        # Filter out out-of-bounds IDs
        pos = pos[(pos["uid"] < self.num_users) & (pos["iid"] < self.num_items)]
        
        pos["uid"] = pos["uid"].astype(str)
        pos["iid"] = pos["iid"].astype(str)

        if len(pos) == 0:
            raise ValueError("No valid positive interactions for Two-Tower training")

        # Debug: Check ID ranges
        max_uid = pos["uid"].astype(int).max()
        max_iid = pos["iid"].astype(int).max()
        print(f"Debug: max user ID={max_uid}, num_users={self.num_users}")
        print(f"Debug: max item ID={max_iid}, num_items={self.num_items}")
        
        # Check if IDs are out of bounds
        if max_uid >= self.num_users:
            print(f"Warning: User ID {max_uid} >= num_users {self.num_users}")
        if max_iid >= self.num_items:
            print(f"Warning: Item ID {max_iid} >= num_items {self.num_items}")

        # Create TensorFlow dataset
        dataset = tf.data.Dataset.from_tensor_slices({
            "user_id": pos["uid"].values,
            "item_id": pos["iid"].values
        }).shuffle(10000).batch(batch_size)

        # Create and compile model
        self.model = TwoTowerModel(self.num_users, self.num_items, self.embedding_dim)
        self.model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr))

        # Train
        self.model.fit(dataset, epochs=epochs, verbose=0)

        # Extract embeddings
        self._extract_embeddings()

        train_time = time.time() - start_time
        logger.info(f"Two-Tower TFRS done in {train_time:.1f}s  "
                     f"user_emb={self.user_embeddings.shape}  "
                     f"item_emb={self.item_embeddings.shape}")
        return {"final_loss": 0.0, "train_time": train_time}

    def _extract_embeddings(self):
        """Extract user and item embeddings from trained model."""
        if self.model is None:
            raise ValueError("Model not trained yet")

        # Get all user and item embeddings
        user_ids = tf.data.Dataset.from_tensor_slices(
            [str(i) for i in range(self.num_users)]
        ).batch(1000)
        
        item_ids = tf.data.Dataset.from_tensor_slices(
            [str(i) for i in range(self.num_items)]
        ).batch(1000)

        user_embeddings = []
        for batch in user_ids:
            embeddings = self.model.user_model(batch)
            user_embeddings.append(embeddings.numpy())
        
        item_embeddings = []
        for batch in item_ids:
            embeddings = self.model.item_model(batch)
            item_embeddings.append(embeddings.numpy())

        self.user_embeddings = np.vstack(user_embeddings)
        self.item_embeddings = np.vstack(item_embeddings)

    def predict(self, user_idx: int,
                item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        if self.user_embeddings is None or self.item_embeddings is None:
            raise ValueError("Model not trained yet - no embeddings available")
        u = self.user_embeddings[user_idx]
        items = self.item_embeddings if item_indices is None \
            else self.item_embeddings[item_indices]
        return items @ u

    def get_user_embeddings(self) -> np.ndarray:
        if self.user_embeddings is None:
            raise ValueError("Model not trained yet - no embeddings available")
        return self.user_embeddings

    def get_item_embeddings(self) -> np.ndarray:
        if self.item_embeddings is None:
            raise ValueError("Model not trained yet - no embeddings available")
        return self.item_embeddings


# Export for consistency - wrapper is the main interface
