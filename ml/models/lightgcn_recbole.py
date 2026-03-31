"""LightGCN using RecBole library."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from typing import Optional
import logging
import time
import tempfile
import os
import shutil

logger = logging.getLogger(__name__)

from .id_utils import normalize_id, normalize_maps

from recbole.model.general_recommender import LightGCN as RecBoleLightGCN
from recbole.data import create_dataset, data_preparation
from recbole.config import Config
from recbole.trainer import Trainer


class LightGCN:
    """LightGCN using RecBole library."""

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
        self.user_to_idx = None
        self.item_to_idx = None
        self.dataset = None

    def _prepare_recbole_data(
        self,
        ratings: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        positive_threshold: float = 3.5,
    ) -> tuple[str, str]:
        """Prepare data in RecBole format and return dataset info."""
        
        # Filter positive interactions
        positive_ratings = ratings[ratings["rating"] >= positive_threshold].copy()
        
        # Create temporary directory for RecBole data
        temp_dir = tempfile.mkdtemp()
        dataset_name = "lightgcn_temp"
        dataset_dir = os.path.join(temp_dir, dataset_name)
        os.makedirs(dataset_dir, exist_ok=True)
        
        # Prepare data in RecBole format (.inter file)
        inter_file = os.path.join(dataset_dir, f"{dataset_name}.inter")
        
        # RecBole expects user_id:token, item_id:token format
        recbole_data = []
        for _, row in positive_ratings.iterrows():
            try:
                user_id = normalize_id(row["user_id"])
                item_id = normalize_id(row["item_id"])
            except ValueError:
                continue
            if user_id in user_to_idx and item_id in item_to_idx:
                recbole_data.append({
                    "user_id:token": user_id,
                    "item_id:token": item_id,
                    "rating:float": 1.0  # Binary feedback for implicit
                })
        
        # Write to .inter file
        df_inter = pd.DataFrame(recbole_data)
        df_inter.to_csv(inter_file, sep='\t', index=False)
        
        logger.info(f"Created RecBole dataset with {len(df_inter)} interactions")
        
        return temp_dir, dataset_name

    def fit(
        self,
        ratings: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        epochs: int = 1000,
        lr: float = 0.001,
        reg_lambda: float = 0.01,
        batch_size: int = 4096,
        positive_threshold: float = 3.5,
        n_layers: int = 3,
    ) -> dict[str, float]:
        """Train LightGCN model using RecBole."""
                
        try:
            start_time = time.time()
            user_to_idx, item_to_idx = normalize_maps(user_to_idx, item_to_idx)
            self.user_to_idx = user_to_idx
            self.item_to_idx = item_to_idx

            logger.info("Preparing RecBole data format...")
            temp_dir, dataset_name = self._prepare_recbole_data(ratings, user_to_idx, item_to_idx, positive_threshold)
            
            # Configure RecBole
            config_dict = {
                'model': 'LightGCN',
                'dataset': dataset_name,
                'data_path': temp_dir,
                'load_col': {'inter': ['user_id', 'item_id', 'rating']},
                'USER_ID_FIELD': 'user_id',
                'ITEM_ID_FIELD': 'item_id',
                'RATING_FIELD': 'rating',
                'embedding_size': self.embedding_dim,
                'n_layers': n_layers,
                'reg_weight': reg_lambda,
                'epochs': epochs,
                'train_batch_size': batch_size,
                'learning_rate': lr,
                'eval_args': {'split': {'RS': [0.99, 0.005, 0.005]}, 'order': 'RO', 'mode': 'full'},
                'metrics': ['Recall', 'NDCG'],
                'topk': [10],
                'valid_metric': 'ndcg@10',  # Use ndcg@10 as validation metric
                # Skip per-epoch evaluation (too slow with full-item ranking)
                # Evaluation is done externally by the benchmark
                'eval_step': epochs + 1,
                'user_inter_num_interval': '[1,inf)',
                'item_inter_num_interval': '[1,inf)',
                'device': self.device,
                'show_progress': False,
                'state': 'INFO',
                'duplicate_removal': False,
            }
            
            config = Config(model='LightGCN', dataset=dataset_name, config_dict=config_dict)
            
            # Create dataset
            self.dataset = create_dataset(config)
            train_data, valid_data, test_data = data_preparation(config, self.dataset)
            
            logger.info(f"LightGCN training: {len(train_data.dataset)} interactions")
            
            # Initialize model
            self.model = RecBoleLightGCN(config, train_data.dataset).to(config['device'])
            
            # Train
            trainer = Trainer(config, self.model)
            trainer.fit(train_data, valid_data, show_progress=False, verbose=False)
            
            # Extract embeddings
            self._extract_embeddings()
            
            train_time = time.time() - start_time
            
            # Cleanup temp directory
            shutil.rmtree(temp_dir, ignore_errors=True)
            
            logger.info(f"LightGCN training completed in {train_time:.2f}s")
            logger.info(f"User embeddings shape: {self.user_embeddings.shape}")
            logger.info(f"Item embeddings shape: {self.item_embeddings.shape}")
            
            return {"final_loss": 0.0, "train_time": train_time}

        except Exception:
            import traceback
            logger.error("LightGCN training failed:\n%s", traceback.format_exc())
            raise
    
    def _extract_embeddings(self):
        """Extract GCN-propagated embeddings from trained RecBole model."""
        self.user_embeddings = np.zeros((self.num_users, self.embedding_dim))
        self.item_embeddings = np.zeros((self.num_items, self.embedding_dim))
        
        if self.model is None or self.dataset is None:
            return
        
        self.model.eval()
        with torch.no_grad():
            # CRITICAL: Use forward() to get GCN-propagated embeddings,
            # NOT user_embedding.weight which is just the raw lookup table.
            # LightGCN's value comes from graph convolution!
            try:
                user_all_emb, item_all_emb = self.model.forward()
                all_user_emb = user_all_emb.cpu().numpy()
                all_item_emb = item_all_emb.cpu().numpy()
            except Exception as e:
                logger.warning(f"Failed to get GCN embeddings, falling back to raw: {e}")
                all_user_emb = self.model.user_embedding.weight.cpu().numpy()
                all_item_emb = self.model.item_embedding.weight.cpu().numpy()
            
            # Map RecBole token IDs back to our indices
            token2id_user = self.dataset.field2token_id['user_id']
            token2id_item = self.dataset.field2token_id['item_id']
            
            for user_token, recbole_id in token2id_user.items():
                if recbole_id == 0:
                    continue
                try:
                    key = normalize_id(user_token)
                except ValueError:
                    continue
                our_idx = self.user_to_idx.get(key)
                if our_idx is not None and recbole_id < all_user_emb.shape[0]:
                    self.user_embeddings[our_idx] = all_user_emb[recbole_id]

            for item_token, recbole_id in token2id_item.items():
                if recbole_id == 0:
                    continue
                try:
                    key = normalize_id(item_token)
                except ValueError:
                    continue
                our_idx = self.item_to_idx.get(key)
                if our_idx is not None and recbole_id < all_item_emb.shape[0]:
                    self.item_embeddings[our_idx] = all_item_emb[recbole_id]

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
