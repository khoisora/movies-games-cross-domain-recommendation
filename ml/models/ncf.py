"""NCF (NeuMF) using RecBole with full model inference."""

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

from recbole.model.general_recommender import NeuMF as RecBoleNeuMF
from recbole.data import create_dataset, data_preparation
from recbole.config import Config
from recbole.trainer import Trainer


class NCF:
    """NCF / NeuMF using RecBole with full model inference (GMF + MLP + predict layer)."""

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
        # Maps: our_idx -> recbole token id
        self._idx_to_recbole_uid: Optional[dict] = None
        self._idx_to_recbole_iid: Optional[dict] = None
        # All recbole item token ids for batch scoring
        self._all_recbole_iids: Optional[torch.Tensor] = None

    def _prepare_recbole_data(
        self,
        ratings: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        positive_threshold: float = 3.5,
    ) -> tuple[str, str]:
        """Prepare data in RecBole format and return dataset info."""
        positive_ratings = ratings[ratings["rating"] >= positive_threshold].copy()

        temp_dir = tempfile.mkdtemp()
        dataset_name = "ncf_temp"
        dataset_dir = os.path.join(temp_dir, dataset_name)
        os.makedirs(dataset_dir, exist_ok=True)

        inter_file = os.path.join(dataset_dir, f"{dataset_name}.inter")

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
                    "rating:float": 1.0,
                })

        df_inter = pd.DataFrame(recbole_data)
        df_inter.to_csv(inter_file, sep='\t', index=False)

        logger.info(f"Created RecBole dataset with {len(df_inter)} interactions")
        return temp_dir, dataset_name

    def fit(
        self,
        ratings: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        epochs: int = 20,
        lr: float = 0.001,
        reg_lambda: float = 0.001,
        batch_size: int = 4096,
        positive_threshold: float = 3.5,
    ) -> dict[str, float]:
        """Train NeuMF model using RecBole."""
        try:
            start_time = time.time()
            user_to_idx, item_to_idx = normalize_maps(user_to_idx, item_to_idx)
            self.user_to_idx = user_to_idx
            self.item_to_idx = item_to_idx

            logger.info("Preparing RecBole data format...")
            temp_dir, dataset_name = self._prepare_recbole_data(
                ratings, user_to_idx, item_to_idx, positive_threshold
            )

            config_dict = {
                'model': 'NeuMF',
                'dataset': dataset_name,
                'data_path': temp_dir,
                'load_col': {'inter': ['user_id', 'item_id', 'rating']},
                'USER_ID_FIELD': 'user_id',
                'ITEM_ID_FIELD': 'item_id',
                'RATING_FIELD': 'rating',
                'mf_embedding_size': self.embedding_dim,
                'mlp_embedding_size': self.embedding_dim,
                'mlp_hidden_size': [self.embedding_dim * 2, self.embedding_dim, self.embedding_dim // 2],
                'dropout_prob': 0.2,
                'mf_train': True,
                'mlp_train': True,
                'epochs': epochs,
                'train_batch_size': batch_size,
                'learning_rate': lr,
                'reg_weight': reg_lambda,
                'eval_args': {'split': {'RS': [0.99, 0.005, 0.005]}, 'order': 'RO'},
                'metrics': ['Recall', 'NDCG'],
                'topk': [10],
                'valid_metric': 'ndcg@10',
                'eval_step': epochs + 1,
                # Keep all users/items – RecBole default k-core filtering would drop
                # users with few interactions, causing near-random predictions
                'user_inter_num_interval': '[1,inf)',
                'item_inter_num_interval': '[1,inf)',
                'device': self.device,
                'show_progress': False,
                'state': 'INFO',
            }

            config = Config(model='NeuMF', dataset=dataset_name, config_dict=config_dict)
            self.dataset = create_dataset(config)
            train_data, valid_data, test_data = data_preparation(config, self.dataset)

            logger.info(f"NCF training: {len(train_data.dataset)} interactions")

            self.model = RecBoleNeuMF(config, train_data.dataset).to(config['device'])
            trainer = Trainer(config, self.model)
            trainer.fit(train_data, valid_data, show_progress=False, verbose=False)

            # Build index maps and precompute item tensor for fast inference
            self._build_index_maps()
            # Extract GMF embeddings for artifact saving
            self._extract_embeddings()

            train_time = time.time() - start_time
            shutil.rmtree(temp_dir, ignore_errors=True)

            logger.info(f"NCF (RecBole NeuMF) training completed in {train_time:.2f}s")
            logger.info(f"User embeddings shape: {self.user_embeddings.shape}")
            logger.info(f"Item embeddings shape: {self.item_embeddings.shape}")
            return {"final_loss": 0.0, "train_time": train_time}

        except Exception:
            import traceback
            logger.error("NCF training failed:\n%s", traceback.format_exc())
            raise

    def _build_index_maps(self):
        """Build maps from our index space to RecBole token IDs."""
        token2id_user = self.dataset.field2token_id['user_id']
        token2id_item = self.dataset.field2token_id['item_id']

        self._idx_to_recbole_uid = {}
        for user_token, recbole_id in token2id_user.items():
            if recbole_id == 0:
                continue
            try:
                key = normalize_id(user_token)
            except ValueError:
                continue
            our_idx = self.user_to_idx.get(key)
            if our_idx is not None:
                self._idx_to_recbole_uid[our_idx] = recbole_id

        self._idx_to_recbole_iid = {}
        self._recbole_iid_to_idx = {}
        for item_token, recbole_id in token2id_item.items():
            if recbole_id == 0:
                continue
            try:
                key = normalize_id(item_token)
            except ValueError:
                continue
            our_idx = self.item_to_idx.get(key)
            if our_idx is not None:
                self._idx_to_recbole_iid[our_idx] = recbole_id
                self._recbole_iid_to_idx[recbole_id] = our_idx

        # Pre-build sorted arrays for vectorized scoring
        sorted_pairs = sorted(self._idx_to_recbole_iid.items())
        self._our_item_indices = np.array([p[0] for p in sorted_pairs])
        self._recbole_item_ids = torch.tensor(
            [p[1] for p in sorted_pairs], dtype=torch.long
        ).to(next(self.model.parameters()).device)

    def _extract_embeddings(self):
        """Extract GMF embeddings for artifact saving (visualization/demo)."""
        self.user_embeddings = np.zeros((self.num_users, self.embedding_dim))
        self.item_embeddings = np.zeros((self.num_items, self.embedding_dim))

        if self.model is None or self.dataset is None:
            return

        self.model.eval()
        with torch.no_grad():
            all_user_emb = self.model.user_mf_embedding.weight.cpu().numpy()
            all_item_emb = self.model.item_mf_embedding.weight.cpu().numpy()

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
        """Predict scores using FULL NeuMF model (GMF + MLP + predict layer)."""
        if self.model is None or self._idx_to_recbole_uid is None:
            return np.zeros(self.num_items if item_indices is None else len(item_indices))

        try:
            recbole_uid = self._idx_to_recbole_uid.get(user_idx)
            if recbole_uid is None:
                return np.zeros(self.num_items if item_indices is None else len(item_indices))

            self.model.eval()
            with torch.no_grad():
                device = next(self.model.parameters()).device

                # Fast path: score only a requested subset of items.
                if item_indices is not None:
                    req = np.asarray(item_indices, dtype=np.int64)
                    out = np.full(len(req), -np.inf, dtype=np.float32)

                    # Map our item indices -> recbole token ids (skip unknowns)
                    recbole_iids = []
                    out_pos = []
                    for pos, our_iidx in enumerate(req.tolist()):
                        rid = self._idx_to_recbole_iid.get(int(our_iidx))
                        if rid is None:
                            continue
                        recbole_iids.append(rid)
                        out_pos.append(pos)

                    if recbole_iids:
                        item_tensor = torch.tensor(recbole_iids, dtype=torch.long, device=device)
                        user_tensor = torch.full((len(recbole_iids),), recbole_uid, dtype=torch.long, device=device)
                        raw_scores = self.model.forward(user_tensor, item_tensor).detach().cpu().numpy().astype(np.float32)
                        out[np.asarray(out_pos, dtype=np.int64)] = raw_scores

                    return out

                # Full-catalog scoring (used for generic callers)
                n_items = len(self._recbole_item_ids)
                user_tensor = torch.full((n_items,), recbole_uid, dtype=torch.long, device=device)

                raw_scores = self.model.forward(user_tensor, self._recbole_item_ids).detach().cpu().numpy()

            # Map back to our index space (scores for items seen by RecBole; others left at 0)
            scores = np.zeros(self.num_items, dtype=np.float32)
            scores[self._our_item_indices] = raw_scores.astype(np.float32, copy=False)
            return scores
        except Exception as e:
            logger.warning(f"Prediction failed for user {user_idx}: {e}")
            return np.zeros(self.num_items if item_indices is None else len(item_indices))

    def get_user_embeddings(self) -> np.ndarray:
        return self.user_embeddings if self.user_embeddings is not None else np.zeros((self.num_users, self.embedding_dim))

    def get_item_embeddings(self) -> np.ndarray:
        return self.item_embeddings if self.item_embeddings is not None else np.zeros((self.num_items, self.embedding_dim))
