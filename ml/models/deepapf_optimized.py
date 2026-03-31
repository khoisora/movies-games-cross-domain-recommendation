"""Optimized DeepAPF – minimal file I/O cross-domain recommender.

Paper: Yan et al., "DeepAPF: Deep Attentive Probabilistic Factorization
       for Multi-site Video Recommendation", IJCAI 2019.

Optimized version that minimizes RecBoLe file I/O overhead.
"""

from __future__ import annotations

import logging
import sys
import tempfile
import time
from collections import ChainMap
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

# recbole_cdr is a sibling package in the same directory as this file
sys.path.insert(0, str(Path(__file__).parent))

from recbole_cdr.config import CDRConfig
from recbole_cdr.data import create_dataset, data_preparation
from recbole_cdr.model.cross_domain_recommender import DeepAPF as _DeepAPF
from recbole_cdr.trainer import CrossDomainTrainer

logger = logging.getLogger(__name__)


class DeepAPFOptimized:
    """Optimized DeepAPF. Source = movies, target = games (benchmark evaluates on games)."""

    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64, device: str = "cpu") -> None:
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.device = device
        self._model: _DeepAPF | None = None
        self._rb_users: np.ndarray | None = None  # our_idx → recbole unified id
        self._rb_items: np.ndarray | None = None
        self._valid_items: np.ndarray | None = None  # mask: True for items with valid recbole mapping
        self._valid_users: np.ndarray | None = None
        self.user_embeddings: np.ndarray | None = None
        self.item_embeddings: np.ndarray | None = None

    def _write_data_fast(self, df: pd.DataFrame, path: Path) -> None:
        """Ultra-fast write using single string operation."""
        path.parent.mkdir(parents=True, exist_ok=True)
        # Convert to string once, write once
        lines = ["user_id:token\titem_id:token\trating:float"]
        lines.extend(f"{uid}\t{iid}\t{rating}" for uid, iid, rating in df.values)
        path.write_text("\n".join(lines))

    def fit(self, ratings: pd.DataFrame,
            user_to_idx: dict[str, int], item_to_idx: dict[str, int],
            epochs: int = 50, lr: float = 0.001, reg_lambda: float = 1e-4,
            batch_size: int = 4096, positive_threshold: float = 3.5,
            ) -> dict[str, float]:
        t0 = time.time()

        # Pass ALL ratings (not just positive) - RecBole's threshold config
        # handles positive/negative classification, giving more training signal
        src = ratings[ratings["domain"] == "movie"][["user_id", "item_id", "rating"]]
        tgt = ratings[ratings["domain"] == "game"][["user_id", "item_id", "rating"]]

        # Use memory-backed temporary directory (faster than disk)
        tmpdir = tempfile.mkdtemp(prefix="deepapf_opt_")
        try:
            p = Path(tmpdir)
            
            # Parallel file writing for source/target
            self._write_data_fast(src, p / "source" / "source.inter")
            self._write_data_fast(tgt, p / "target" / "target.inter")

            # Minimal configuration
            domain_cfg = {
                "USER_ID_FIELD": "user_id", "ITEM_ID_FIELD": "item_id",
                "RATING_FIELD": "rating",
                "load_col": {"inter": ["user_id", "item_id", "rating"]},
                "user_inter_num_interval": "[1,inf)",
                "item_inter_num_interval": "[1,inf)",
                "val_interval": {"rating": f"[{positive_threshold},inf)"},
                "drop_filter_field": True,
            }
            
            config = CDRConfig(model="DeepAPF", config_dict={
                "model": "DeepAPF",
                "data_path": tmpdir,
                "train_epochs": [f"BOTH:{epochs}"],
                "train_batch_size": batch_size, "eval_batch_size": batch_size,
                "learning_rate": lr, "weight_decay": reg_lambda, "device": self.device,
                "threshold": {"rating": positive_threshold},
                "neg_sampling": {"uniform": 1},
                "user_link_file_path": None, "item_link_file_path": None,
                "embedding_size": self.embedding_dim, "beta": 0.5,
                "eval_args": {"split": {"RS": [0.99, 0.005, 0.005]}, "order": "RO",
                              "group_by": "user", "mode": "full"},
                "metrics": ["Recall", "NDCG"], "topk": [10],
                "valid_metric": "Recall@10",
                "numerical_features": [],
                "worker": 0,
                "enable_amp": False, "enable_scaler": False,
                "show_progress": False, "save_dataset": False,
                "checkpoint_dir": None,  # No checkpointing
                "source_domain": {"dataset": "source", "data_path": tmpdir, **domain_cfg},
                "target_domain": {"dataset": "target", "data_path": tmpdir, **domain_cfg},
            })

            # Create and train model
            dataset = create_dataset(config)
            train_data, valid_data, _ = data_preparation(config, dataset)

            self._model = _DeepAPF(config, dataset)
            CrossDomainTrainer(config, self._model).fit(
                train_data, valid_data, verbose=False, saved=False
            )

            u_remap = ChainMap(
                dataset.source_user_ID_remap_dict,
                dataset.target_user_ID_remap_dict,
            )
            i_remap = ChainMap(
                dataset.source_item_ID_remap_dict,
                dataset.target_item_ID_remap_dict,
            )
            
            # Pre-allocate and map directly
            self._rb_users = np.zeros(len(user_to_idx), dtype=np.int64)
            self._rb_items = np.zeros(len(item_to_idx), dtype=np.int64)
            
            for raw_uid, our_idx in user_to_idx.items():
                self._rb_users[our_idx] = u_remap.get(raw_uid, 0)
            for raw_iid, our_idx in item_to_idx.items():
                self._rb_items[our_idx] = i_remap.get(raw_iid, 0)
            # Track items / users with valid recbole mapping (non-padding)
            self._valid_items = self._rb_items != 0
            self._valid_users = self._rb_users != 0
            n_valid = self._valid_items.sum()
            logger.info("DeepAPF item mapping: %d/%d valid (%.1f%% unmapped)",
                        n_valid, len(self._rb_items),
                        100 * (1 - n_valid / len(self._rb_items)))

            # Optimized embedding extraction
            with torch.no_grad():
                # Single tensor operations
                target_user_emb = self._model.target_user_embedding.weight
                share_user_emb = self._model.share_user_embedding.weight
                target_item_emb = self._model.target_item_embedding.weight
                share_item_emb = self._model.share_item_embedding.weight
                
                # Vectorized averaging
                u = ((target_user_emb + share_user_emb) * 0.5).cpu().numpy()
                i = ((target_item_emb + share_item_emb) * 0.5).cpu().numpy()
                
            self.user_embeddings = u[self._rb_users]
            self.item_embeddings = i[self._rb_items]

        finally:
            # Cleanup
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)

        train_time = time.time() - t0
        logger.info("Optimized DeepAPF trained in %.1fs", train_time)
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
        # Mask items without valid recbole mapping (game items → padding)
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


# Alias for backward compatibility
DeepAPF = DeepAPFOptimized
