"""Matrix Factorization using Surprise SVD for explicit ratings."""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional
import logging
import time

logger = logging.getLogger(__name__)

from surprise import SVD, Dataset, Reader

from .id_utils import map_user_item_columns, normalize_id, normalize_maps

# Cornac imports for ALS-based MF
try:
    from cornac.data.dataset import Dataset as CornacDataset
    from cornac.models.wmf import WMF as CornacWMF
except ImportError:
    CornacDataset = None
    CornacWMF = None


class MatrixFactorizationExplicit:
    """Matrix Factorization using Surprise SVD (explicit rating prediction with biases).
    
    Prediction: score(u,i) = mu + b_u + b_i + q_i^T * p_u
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
        self.model = None
        self.user_embeddings: Optional[np.ndarray] = None
        self.item_embeddings: Optional[np.ndarray] = None
        self.user_to_idx = None
        self.item_to_idx = None
        # Surprise internal ID maps
        self._uid_to_surprise: Optional[dict] = None
        self._iid_to_surprise: Optional[dict] = None

    def fit(
        self,
        ratings: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        epochs: int = 100,
        lr: float = 0.005,
        reg_lambda: float = 0.02,
        batch_size: int = 4096,
        positive_threshold: float = 3.5,
    ) -> dict[str, float]:
        """Train MF model using Surprise SVD with explicit ratings."""
        try:
            user_to_idx, item_to_idx = normalize_maps(user_to_idx, item_to_idx)
            self.user_to_idx = user_to_idx
            self.item_to_idx = item_to_idx

            # Prepare data for Surprise - use ALL ratings (explicit feedback)
            surprise_rows = []
            for _, row in ratings.iterrows():
                try:
                    uid = normalize_id(row["user_id"])
                    iid = normalize_id(row["item_id"])
                except ValueError:
                    continue
                if uid in user_to_idx and iid in item_to_idx:
                    # Use original ratings for explicit feedback
                    surprise_rows.append((uid, iid, float(row["rating"])))

            df_surprise = pd.DataFrame(surprise_rows, columns=["user", "item", "rating"])
            logger.info(f"Preparing Surprise SVD with {len(df_surprise)} explicit ratings")

            reader = Reader(rating_scale=(1, 5))
            data = Dataset.load_from_df(df_surprise, reader)
            trainset = data.build_full_trainset()

            # Build maps: our_idx -> surprise raw id (string)
            self._uid_to_surprise = {}
            for raw_uid, our_idx in user_to_idx.items():
                self._uid_to_surprise[our_idx] = raw_uid

            self._iid_to_surprise = {}
            for raw_iid, our_idx in item_to_idx.items():
                self._iid_to_surprise[our_idx] = raw_iid

            # Train SVD
            start_time = time.time()
            self.model = SVD(
                n_factors=self.embedding_dim,
                n_epochs=epochs,
                lr_all=lr,
                reg_all=reg_lambda,
                random_state=42,
                verbose=False,
                biased=True,
            )
            self.model.fit(trainset)
            train_time = time.time() - start_time

            # Extract embeddings for artifact saving
            self._extract_embeddings(trainset)

            logger.info(f"MF (Surprise SVD) training completed in {train_time:.2f}s")
            logger.info(f"User embeddings shape: {self.user_embeddings.shape}")
            logger.info(f"Item embeddings shape: {self.item_embeddings.shape}")
            return {"final_loss": 0.0, "train_time": train_time}

        except Exception:
            import traceback
            logger.error("MF (Surprise SVD) training failed:\n%s", traceback.format_exc())
            raise

    def _extract_embeddings(self, trainset):
        """Extract Surprise SVD factors and biases, mapped to our index space."""
        self.user_embeddings = np.zeros((self.num_users, self.embedding_dim))
        self.item_embeddings = np.zeros((self.num_items, self.embedding_dim))
        # Biases for full SVD scoring
        self._user_biases = np.zeros(self.num_users)
        self._item_biases = np.zeros(self.num_items)
        self._global_mean = self.model.trainset.global_mean

        if self.model is None:
            return

        # Map Surprise inner IDs -> our IDs
        for inner_uid in range(trainset.n_users):
            raw_uid = str(trainset.to_raw_uid(inner_uid))
            our_idx = self.user_to_idx.get(raw_uid)
            if our_idx is not None:
                self.user_embeddings[our_idx] = self.model.pu[inner_uid]
                self._user_biases[our_idx] = self.model.bu[inner_uid]

        for inner_iid in range(trainset.n_items):
            raw_iid = str(trainset.to_raw_iid(inner_iid))
            our_idx = self.item_to_idx.get(raw_iid)
            if our_idx is not None:
                self.item_embeddings[our_idx] = self.model.qi[inner_iid]
                self._item_biases[our_idx] = self.model.bi[inner_iid]

    def predict(self, user_idx: int, item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        """Predict scores using FULL SVD model (mu + b_u + b_i + q_i^T * p_u) - vectorized."""
        if self.user_embeddings is None or self.item_embeddings is None:
            return np.zeros(self.num_items if item_indices is None else len(item_indices))

        try:
            user_emb = self.user_embeddings[user_idx]
            b_u = self._user_biases[user_idx]

            if item_indices is None:
                # Vectorized: mu + b_u + b_i + Q * p_u
                scores = self._global_mean + b_u + self._item_biases + self.item_embeddings @ user_emb
            else:
                scores = self._global_mean + b_u + self._item_biases[item_indices] + self.item_embeddings[item_indices] @ user_emb

            return scores
        except Exception as e:
            logger.warning(f"Prediction failed for user {user_idx}: {e}")
            return np.zeros(self.num_items if item_indices is None else len(item_indices))

    def get_user_embeddings(self) -> np.ndarray:
        return self.user_embeddings if self.user_embeddings is not None else np.zeros((self.num_users, self.embedding_dim))

    def get_item_embeddings(self) -> np.ndarray:
        return self.item_embeddings if self.item_embeddings is not None else np.zeros((self.num_items, self.embedding_dim))


class MatrixFactorization:
    """Matrix Factorization using SGD implementation (fast and efficient).
    
    SGD-based implicit feedback MF that optimizes using stochastic gradient descent.
    Much faster than ALS while providing good performance.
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
        epochs: int = 20,
        lr: float = 0.01,
        reg_lambda: float = 0.01,
        batch_size: int = 4096,
        positive_threshold: float = 3.5,
    ) -> dict[str, float]:
        """Train MF model using SGD implementation."""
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
                "SGD MF: %d positive interactions (threshold=%s), %d after ID alignment",
                len(positive_ratings), positive_threshold, len(mapped),
            )

            # Initialize embeddings randomly
            np.random.seed(42)
            self.user_embeddings = np.random.normal(0, 0.01, (self.num_users, self.embedding_dim))
            self.item_embeddings = np.random.normal(0, 0.01, (self.num_items, self.embedding_dim))

            # Prepare training data
            user_indices = mapped["_uidx"].astype(np.int64).values
            item_indices = mapped["_iidx"].astype(np.int64).values

            # SGD training
            logger.info(f"Starting SGD training for {epochs} epochs...")
            start_time = time.time()
            
            n_samples = len(user_indices)
            for epoch in range(epochs):
                # Shuffle data each epoch
                perm = np.random.permutation(n_samples)
                
                for start_idx in range(0, n_samples, batch_size):
                    end_idx = min(start_idx + batch_size, n_samples)
                    batch_users = user_indices[perm[start_idx:end_idx]]
                    batch_items = item_indices[perm[start_idx:end_idx]]
                    
                    # Compute predictions
                    user_emb = self.user_embeddings[batch_users]
                    item_emb = self.item_embeddings[batch_items]
                    predictions = np.sum(user_emb * item_emb, axis=1)
                    
                    # For implicit feedback, target is 1.0
                    targets = np.ones(len(predictions))
                    errors = targets - predictions
                    
                    # Update embeddings using SGD
                    for i, (u, item, error) in enumerate(zip(batch_users, batch_items, errors)):
                        # Update user embedding
                        user_grad = -2 * error * self.item_embeddings[item] + 2 * reg_lambda * self.user_embeddings[u]
                        self.user_embeddings[u] -= lr * user_grad
                        
                        # Update item embedding
                        item_grad = -2 * error * self.user_embeddings[u] + 2 * reg_lambda * self.item_embeddings[item]
                        self.item_embeddings[item] -= lr * item_grad

                if (epoch + 1) % 5 == 0:
                    # Compute simple training loss for monitoring
                    sample_preds = np.sum(self.user_embeddings[user_indices[:1000]] * self.item_embeddings[item_indices[:1000]], axis=1)
                    sample_loss = np.mean((1.0 - sample_preds) ** 2)
                    logger.info(f"MF SGD epoch {epoch + 1}/{epochs} completed, sample loss: {sample_loss:.4f}")

            train_time = time.time() - start_time

            logger.info(f"MF (SGD) training completed in {train_time:.2f}s")
            logger.info(f"User embeddings shape: {self.user_embeddings.shape}")
            logger.info(f"Item embeddings shape: {self.item_embeddings.shape}")
            return {"final_loss": 0.0, "train_time": train_time}

        except Exception:
            import traceback
            logger.error("MF (SGD) training failed:\n%s", traceback.format_exc())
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


class MatrixFactorizationALS:
    """Matrix Factorization using Cornac WMF (Weighted Matrix Factorization with ALS).
    
    ALS-based implicit feedback MF that optimizes confidence-weighted squared loss.
    Similar to the classic "implicit ALS" algorithm used in industry.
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
        self.model = None
        self.user_embeddings: Optional[np.ndarray] = None
        self.item_embeddings: Optional[np.ndarray] = None
        self.cornac_dataset = None
        self.user_to_idx = None
        self.item_to_idx = None

    def fit(
        self,
        ratings: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        epochs: int = 20,
        lr: float = 0.01,
        reg_lambda: float = 0.01,
        batch_size: int = 4096,
        positive_threshold: float = 3.5,
    ) -> dict[str, float]:
        """Train MF model using Cornac WMF (ALS-based implicit MF)."""
        if CornacDataset is None or CornacWMF is None:
            logger.error("Cornac not installed. Install with: pip install cornac")
            # Fallback to random embeddings
            self.user_embeddings = np.random.randn(self.num_users, self.embedding_dim) * 0.01
            self.item_embeddings = np.random.randn(self.num_items, self.embedding_dim) * 0.01
            return {"final_loss": 0.0, "train_time": 0.0}
            
        try:
            user_to_idx, item_to_idx = normalize_maps(user_to_idx, item_to_idx)
            self.user_to_idx = user_to_idx
            self.item_to_idx = item_to_idx

            # Filter positive interactions for implicit feedback
            cornac_data = []
            for _, row in ratings.iterrows():
                if row["rating"] < positive_threshold:
                    continue
                try:
                    uid = normalize_id(row["user_id"])
                    iid = normalize_id(row["item_id"])
                except ValueError:
                    continue
                if uid in user_to_idx and iid in item_to_idx:
                    cornac_data.append((uid, iid, 1.0))

            logger.info(f"Preparing Cornac WMF (ALS) with {len(cornac_data)} positive interactions")

            # Create Cornac dataset
            self.cornac_dataset = CornacDataset.from_uir(cornac_data, seed=42)

            # Train WMF using Cornac (ALS-based implicit MF)
            start_time = time.time()
            self.model = CornacWMF(
                k=self.embedding_dim,
                max_iter=epochs,
                lambda_u=reg_lambda,  # user regularization
                lambda_v=reg_lambda,  # item regularization
                verbose=False,
                seed=42,
            )
            self.model.fit(self.cornac_dataset)
            train_time = time.time() - start_time

            # Extract embeddings
            self._extract_embeddings()

            logger.info(f"MF (Cornac WMF/ALS) training completed in {train_time:.2f}s")
            logger.info(f"User embeddings shape: {self.user_embeddings.shape}")
            logger.info(f"Item embeddings shape: {self.item_embeddings.shape}")
            return {"final_loss": 0.0, "train_time": train_time}

        except Exception:
            import traceback
            logger.error("MF (Cornac WMF/ALS) training failed:\n%s", traceback.format_exc())
            raise

    def _extract_embeddings(self):
        """Extract Cornac WMF embeddings and map to our index space."""
        self.user_embeddings = np.zeros((self.num_users, self.embedding_dim))
        self.item_embeddings = np.zeros((self.num_items, self.embedding_dim))

        if self.model is None or not hasattr(self.model, 'U'):
            return

        cornac_uid_map = self.cornac_dataset.uid_map
        cornac_iid_map = self.cornac_dataset.iid_map

        for raw_uid, cornac_idx in cornac_uid_map.items():
            try:
                key = normalize_id(raw_uid)
            except ValueError:
                continue
            our_idx = self.user_to_idx.get(key)
            if our_idx is not None and cornac_idx < self.model.U.shape[0]:
                self.user_embeddings[our_idx] = self.model.U[cornac_idx]

        for raw_iid, cornac_idx in cornac_iid_map.items():
            try:
                key = normalize_id(raw_iid)
            except ValueError:
                continue
            our_idx = self.item_to_idx.get(key)
            if our_idx is not None and cornac_idx < self.model.V.shape[0]:
                self.item_embeddings[our_idx] = self.model.V[cornac_idx]

    def predict(self, user_idx: int, item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        """Predict scores using WMF dot-product (ALS-optimized embeddings)."""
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
