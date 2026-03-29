"""Matrix Factorization using scikit-surprise SVD - Fixed Version."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from typing import Optional
import logging
import time

logger = logging.getLogger(__name__)

from surprise import SVD, Dataset, Reader

class MatrixFactorization:
    """Matrix Factorization using scikit-surprise SVD."""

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
        self.user_to_idx_surprise: Optional[dict] = None
        self.item_to_idx_surprise: Optional[dict] = None
        self.idx_to_user_surprise: Optional[dict] = None
        self.idx_to_item_surprise: Optional[dict] = None
        self.original_user_to_idx: Optional[dict] = None
        self.original_item_to_idx: Optional[dict] = None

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
        """Train SVD model using scikit-surprise."""
                
        try:
            start_time = time.time()
            
            # Store original mappings
            self.original_user_to_idx = user_to_idx
            self.original_item_to_idx = item_to_idx
            
            # Prepare data for scikit-surprise
            # Convert to surprise format: user_item_rating
            surprise_data = []
            
            # Create mappings for surprise (needs continuous IDs starting from 0)
            self.user_to_idx_surprise = {}
            self.item_to_idx_surprise = {}
            self.idx_to_user_surprise = {}
            self.idx_to_item_surprise = {}
            
            user_counter = 0
            item_counter = 0
            
            for _, row in interactions.iterrows():
                user_id = row["user_external_id"]
                item_id = row["item_external_id"]
                rating = row["rating"]
                
                # Map user IDs to continuous indices
                if user_id not in self.user_to_idx_surprise:
                    self.user_to_idx_surprise[user_id] = user_counter
                    self.idx_to_user_surprise[user_counter] = user_id
                    user_counter += 1
                
                # Map item IDs to continuous indices
                if item_id not in self.item_to_idx_surprise:
                    self.item_to_idx_surprise[item_id] = item_counter
                    self.idx_to_item_surprise[item_counter] = item_id
                    item_counter += 1
                
                surprise_user_idx = self.user_to_idx_surprise[user_id]
                surprise_item_idx = self.item_to_idx_surprise[item_id]
                
                surprise_data.append([surprise_user_idx, surprise_item_idx, rating])
            
            # Create DataFrame for surprise
            df = pd.DataFrame(surprise_data, columns=['user', 'item', 'rating'])
            
            # Load data into surprise format
            reader = Reader(rating_scale=(1, 5))
            data = Dataset.load_from_df(df, reader)
            
            # Create trainset (surprise doesn't use separate train/test in the same way)
            trainset = data.build_full_trainset()
            
            # Train SVD model
            self.model = SVD(
                n_factors=self.embedding_dim,
                n_epochs=epochs,
                lr_all=lr,
                reg_all=reg_lambda,
                random_state=42,
                verbose=False
            )
            
            self.model.fit(trainset)
            train_time = time.time() - start_time
            
            # Extract embeddings from surprise model
            # Surprise uses pu (user factors) and qi (item factors)
            # pu shape: (n_users, n_factors), qi shape: (n_items, n_factors)
            self.user_embeddings = self.model.pu
            self.item_embeddings = self.model.qi  # Already in correct shape (n_items, n_factors)
            
            logger.info(f"SVD training completed in {train_time:.2f}s")
            logger.info(f"User embeddings shape: {self.user_embeddings.shape}")
            logger.info(f"Item embeddings shape: {self.item_embeddings.shape}")
            logger.info(f"Original users: {self.num_users}, items: {self.num_items}")
            
            return {"final_loss": 0.0, "train_time": train_time}

        except Exception as e:
            logger.warning(f"SVD training failed: {e}")
            return {"final_loss": 0.0, "train_time": 0.0}

    def predict(self, user_idx: int, item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        """Predict scores for a user."""
        if self.model is None or self.user_embeddings is None:
            return np.zeros(self.num_items if item_indices is None else len(item_indices))
        
        try:
            # Map our user_idx to original user_external_id, then to surprise user_idx
            # This is complex because we have multiple mapping layers
            
            # For now, let's create a simpler approach using the model's predict method
            scores = np.zeros(self.num_items if item_indices is None else len(item_indices))
            
            # Get the original user_external_id for this user_idx
            if self.original_user_to_idx:
                # Find the user_external_id that maps to this user_idx
                user_external_id = None
                for ext_id, idx in self.original_user_to_idx.items():
                    if idx == user_idx:
                        user_external_id = ext_id
                        break
                
                if user_external_id and user_external_id in self.user_to_idx_surprise:
                    surprise_user_idx = self.user_to_idx_surprise[user_external_id]
                    
                    # Predict for items
                    if item_indices is None:
                        # Predict for all items
                        for item_idx in range(self.num_items):
                            # Find the original item_external_id for this item_idx
                            item_external_id = None
                            for ext_id, idx in self.original_item_to_idx.items():
                                if idx == item_idx:
                                    item_external_id = ext_id
                                    break
                            
                            if item_external_id and item_external_id in self.item_to_idx_surprise:
                                surprise_item_idx = self.item_to_idx_surprise[item_external_id]
                                pred = self.model.predict(surprise_user_idx, surprise_item_idx)
                                scores[item_idx] = pred.est
                    else:
                        # Predict for specific items
                        for i, item_idx in enumerate(item_indices):
                            # Find the original item_external_id for this item_idx
                            item_external_id = None
                            for ext_id, idx in self.original_item_to_idx.items():
                                if idx == item_idx:
                                    item_external_id = ext_id
                                    break
                            
                            if item_external_id and item_external_id in self.item_to_idx_surprise:
                                surprise_item_idx = self.item_to_idx_surprise[item_external_id]
                                pred = self.model.predict(surprise_user_idx, surprise_item_idx)
                                scores[i] = pred.est
            
            return scores
        except Exception as e:
            logger.warning(f"Prediction failed for user {user_idx}: {e}")
            return np.zeros(self.num_items if item_indices is None else len(item_indices))

    def get_user_embeddings(self) -> np.ndarray:
        """Get user embeddings in original indexing order."""
        if self.user_embeddings is None:
            return np.zeros((self.num_users, self.embedding_dim))
        
        # Create embeddings array in original indexing order
        embeddings = np.zeros((self.num_users, self.embedding_dim))
        
        # Map surprise embeddings back to original indexing
        for user_external_id, original_idx in self.original_user_to_idx.items():
            if user_external_id in self.user_to_idx_surprise:
                surprise_idx = self.user_to_idx_surprise[user_external_id]
                if surprise_idx < len(self.user_embeddings):
                    embeddings[original_idx] = self.user_embeddings[surprise_idx]
        
        return embeddings

    def get_item_embeddings(self) -> np.ndarray:
        """Get item embeddings in original indexing order."""
        if self.item_embeddings is None:
            return np.zeros((self.num_items, self.embedding_dim))
        
        # Create embeddings array in original indexing order
        embeddings = np.zeros((self.num_items, self.embedding_dim))
        
        # Map surprise embeddings back to original indexing
        for item_external_id, original_idx in self.original_item_to_idx.items():
            if item_external_id in self.item_to_idx_surprise:
                surprise_idx = self.item_to_idx_surprise[item_external_id]
                if surprise_idx < len(self.item_embeddings):
                    embeddings[original_idx] = self.item_embeddings[surprise_idx]
        
        return embeddings

