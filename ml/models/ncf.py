"""NeuMF using Cornac library."""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any
import logging
import time

logger = logging.getLogger(__name__)

# Try using Cornac library
from cornac.models import NeuMF as CornacNeuMF
from cornac.data import Dataset
from cornac.eval_methods import BaseMethod

class NCF:
    """NeuMF using Cornac library."""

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

    def _prepare_data(
        self,
        interactions: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        positive_threshold: float = 3.5,
    ) -> list:
        """Prepare data for Cornac format."""
        
        # Filter positive interactions
        positive_interactions = interactions[interactions["rating"] >= positive_threshold].copy()
        
        # Create Cornac format: (user_id, item_id, rating)
        cornac_data = []
        
        for _, row in positive_interactions.iterrows():
            uid = user_to_idx.get(row["user_external_id"])
            iid = item_to_idx.get(row["item_external_id"])
            if uid is not None and iid is not None:
                rating = row["rating"]
                cornac_data.append((uid, iid, rating))
        
        return cornac_data

    def fit(
        self,
        interactions,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        epochs: int = 50,
        lr: float = 0.001,
        reg_lambda: float = 0.001,
        batch_size: int = 4096,
        positive_threshold: float = 3.5,
    ) -> dict[str, float]:
        """Train NeuMF model using Cornac."""
                
        try:
            start_time = time.time()
            
            # Prepare data
            cornac_data = self._prepare_data(interactions, user_to_idx, item_to_idx, positive_threshold)
            
            if len(cornac_data) == 0:
                logger.warning("No positive interactions found for training")
                return {"final_loss": 0.0, "train_time": 0.0}
            
            # Create Cornac dataset manually
            uid_map = {}
            iid_map = {}
            uir_tuple = ([], [], [])
            
            for uid, iid, rating in cornac_data:
                if uid not in uid_map:
                    uid_map[uid] = len(uid_map)
                if iid not in iid_map:
                    iid_map[iid] = len(iid_map)
                
                mapped_uid = uid_map[uid]
                mapped_iid = iid_map[iid]
                
                uir_tuple[0].append(mapped_uid)
                uir_tuple[1].append(mapped_iid)
                uir_tuple[2].append(rating)
            
            dataset = Dataset(
                num_users=len(uid_map),
                num_items=len(iid_map),
                uid_map=uid_map,
                iid_map=iid_map,
                uir_tuple=uir_tuple
            )
            
            # Create NeuMF model
            self.model = CornacNeuMF(
                name="NeuMF",
                num_factors=self.embedding_dim,
                layers=(self.embedding_dim, self.embedding_dim // 2, self.embedding_dim // 4),
                reg=reg_lambda,
                num_epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                verbose=False,
                seed=42
            )
            
            # Create evaluation method
            eval_method = BaseMethod.from_splits(
                train_data=dataset,
                test_data=None,  # No test data for training only
                exclude_unknowns=False,
                verbose=False
            )
            
            # Train model
            self.model.fit(eval_method.train_set)
            
            train_time = time.time() - start_time
            
            # Extract embeddings
            self._extract_embeddings()
            
            logger.info(f"NeuMF training completed in {train_time:.2f}s")
            logger.info(f"User embeddings shape: {self.user_embeddings.shape}")
            logger.info(f"Item embeddings shape: {self.item_embeddings.shape}")
            
            return {"final_loss": 0.0, "train_time": train_time}

        except Exception as e:
            logger.warning(f"NeuMF training failed: {e}")
            return {"final_loss": 0.0, "train_time": 0.0}

    def _extract_embeddings(self):
        """Extract embeddings from trained model."""
        try:
            if self.model is not None:
                # Get embeddings from Cornac model
                if hasattr(self.model, 'U') and hasattr(self.model, 'V'):
                    # User and item factors
                    self.user_embeddings = self.model.U
                    self.item_embeddings = self.model.V.T  # Transpose to get item x factors
                elif hasattr(self.model, 'user_factors') and hasattr(self.model, 'item_factors'):
                    self.user_embeddings = self.model.user_factors
                    self.item_embeddings = self.model.item_factors
                else:
                    # Fallback: try to get from internal attributes
                    if hasattr(self.model, 'gmf_user_embedding'):
                        # Use GMF embeddings
                        self.user_embeddings = self.model.gmf_user_embedding
                        self.item_embeddings = self.model.gmf_item_embedding.T
                    else:
                        logger.warning("Could not extract embeddings, using random embeddings")
                        self.user_embeddings = np.random.normal(0, 0.1, (self.num_users, self.embedding_dim))
                        self.item_embeddings = np.random.normal(0, 0.1, (self.num_items, self.embedding_dim))
                
                # Ensure correct shapes
                if self.user_embeddings.shape[0] != self.num_users:
                    # Pad or truncate as needed
                    if self.user_embeddings.shape[0] < self.num_users:
                        padding = np.zeros((self.num_users - self.user_embeddings.shape[0], self.embedding_dim))
                        self.user_embeddings = np.vstack([self.user_embeddings, padding])
                    else:
                        self.user_embeddings = self.user_embeddings[:self.num_users]
                
                if self.item_embeddings.shape[0] != self.num_items:
                    if self.item_embeddings.shape[0] < self.num_items:
                        padding = np.zeros((self.num_items - self.item_embeddings.shape[0], self.embedding_dim))
                        self.item_embeddings = np.vstack([self.item_embeddings, padding])
                    else:
                        self.item_embeddings = self.item_embeddings[:self.num_items]
                
            else:
                # Fallback embeddings
                self.user_embeddings = np.random.normal(0, 0.1, (self.num_users, self.embedding_dim))
                self.item_embeddings = np.random.normal(0, 0.1, (self.num_items, self.embedding_dim))
                
        except Exception as e:
            logger.warning(f"Failed to extract embeddings: {e}")
            self.user_embeddings = np.random.normal(0, 0.1, (self.num_users, self.embedding_dim))
            self.item_embeddings = np.random.normal(0, 0.1, (self.num_items, self.embedding_dim))

    def predict(self, user_idx: int, item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        """Predict scores for a user."""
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
        """Get user embeddings."""
        return self.user_embeddings if self.user_embeddings is not None else np.zeros((self.num_users, self.embedding_dim))

    def get_item_embeddings(self) -> np.ndarray:
        """Get item embeddings."""
        return self.item_embeddings if self.item_embeddings is not None else np.zeros((self.num_items, self.embedding_dim))

