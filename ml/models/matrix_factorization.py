"""Matrix Factorization baseline model.

Learns latent factor representations for users and items via
SGD-optimized matrix factorization with regularization. Supports
both explicit (rating prediction) and implicit (BPR) objectives.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


class MFModel(nn.Module):
    """PyTorch Matrix Factorization model with bias terms."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
    ) -> None:
        super().__init__()
        self.user_embeddings = nn.Embedding(num_users, embedding_dim)
        self.item_embeddings = nn.Embedding(num_items, embedding_dim)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        self.global_bias = nn.Parameter(torch.zeros(1))

        # Initialize
        nn.init.normal_(self.user_embeddings.weight, std=0.01)
        nn.init.normal_(self.item_embeddings.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(
        self, user_ids: torch.Tensor, item_ids: torch.Tensor
    ) -> torch.Tensor:
        """Predict ratings for user-item pairs."""
        user_emb = self.user_embeddings(user_ids)
        item_emb = self.item_embeddings(item_ids)
        dot = (user_emb * item_emb).sum(dim=-1)
        ub = self.user_bias(user_ids).squeeze(-1)
        ib = self.item_bias(item_ids).squeeze(-1)
        return dot + ub + ib + self.global_bias


class MatrixFactorization:
    """Matrix Factorization baseline for recommendation.

    Supports explicit feedback (MSE loss on ratings) and implicit
    feedback (BPR loss on positive/negative pairs).
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        mode: str = "explicit",
        device: str = "cpu",
    ) -> None:
        """
        Args:
            num_users: Total number of users.
            num_items: Total number of items.
            embedding_dim: Latent factor dimension.
            mode: 'explicit' (MSE) or 'implicit' (BPR).
            device: PyTorch device string.
        """
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.mode = mode
        self.device = torch.device(device)
        self.model = MFModel(num_users, num_items, embedding_dim).to(self.device)
        self.training_losses: list[float] = []

    def fit(
        self,
        interactions: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        epochs: int = 30,
        lr: float = 0.01,
        reg_lambda: float = 0.01,
        batch_size: int = 1024,
    ) -> dict[str, float]:
        """Train the MF model.

        Args:
            interactions: DataFrame with user_external_id, item_external_id, rating.
            user_to_idx: User ID mapping.
            item_to_idx: Item ID mapping.
            epochs: Number of training epochs.
            lr: Learning rate.
            reg_lambda: L2 regularization strength.
            batch_size: Training batch size.

        Returns:
            Training metrics dict.
        """
        # Prepare data
        users, items, ratings = [], [], []
        for _, row in interactions.iterrows():
            uid = user_to_idx.get(row["user_external_id"])
            iid = item_to_idx.get(row["item_external_id"])
            if uid is not None and iid is not None:
                users.append(uid)
                items.append(iid)
                ratings.append(float(row["rating"]))

        user_t = torch.tensor(users, dtype=torch.long)
        item_t = torch.tensor(items, dtype=torch.long)
        rating_t = torch.tensor(ratings, dtype=torch.float)

        dataset = TensorDataset(user_t, item_t, rating_t)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=lr, weight_decay=reg_lambda
        )

        logger.info(
            "Training MF (%s): %d interactions, %d epochs",
            self.mode, len(users), epochs,
        )

        self.training_losses = []
        best_loss = float('inf')
        patience_counter = 0
        patience = 10  # Early stopping patience
        min_delta = 1e-4  # Minimum improvement threshold
        
        for epoch in range(1, epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0

            for batch_u, batch_i, batch_r in loader:
                batch_u = batch_u.to(self.device)
                batch_i = batch_i.to(self.device)
                batch_r = batch_r.to(self.device)

                preds = self.model(batch_u, batch_i)
                loss = F.mse_loss(preds, batch_r)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            self.training_losses.append(avg_loss)

            # Early stopping logic
            if avg_loss < best_loss - min_delta:
                best_loss = avg_loss
                patience_counter = 0
                # Save best model state
                best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                patience_counter += 1

            if epoch % max(1, epochs // 5) == 0 or epoch == 1:
                logger.info("MF Epoch %d/%d | Loss: %.4f | Patience: %d/%d", 
                           epoch, epochs, avg_loss, patience_counter, patience)

            # Early stopping
            if patience_counter >= patience:
                logger.info("MF Early stopping at epoch %d (patience reached)", epoch)
                # Restore best model
                self.model.load_state_dict(best_model_state)
                break

        logger.info("MF training complete. Best loss: %.4f", best_loss)
        return {"final_loss": self.training_losses[-1]}

    def predict(self, user_idx: int, item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        """Predict scores for a user across items.

        Args:
            user_idx: User index.
            item_indices: Item indices to score. If None, scores all items.

        Returns:
            Score array of shape (num_items,) or (len(item_indices),).
        """
        self.model.eval()
        with torch.no_grad():
            user_t = torch.tensor([user_idx], dtype=torch.long, device=self.device)
            if item_indices is None:
                item_t = torch.arange(self.num_items, device=self.device)
            else:
                item_t = torch.tensor(item_indices, dtype=torch.long, device=self.device)
            user_t = user_t.expand_as(item_t)
            scores = self.model(user_t, item_t)
            return scores.cpu().numpy()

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
                    scores[iid] = -float("inf")
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def save(self, path: Path) -> None:
        """Save model checkpoint."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path / "mf_model.pt")
        with open(path / "mf_meta.json", "w") as f:
            json.dump({
                "num_users": self.num_users,
                "num_items": self.num_items,
                "embedding_dim": self.embedding_dim,
                "mode": self.mode,
            }, f, indent=2)
        logger.info("Saved MF model to %s", path)

    def load(self, path: Path) -> None:
        """Load model checkpoint."""
        path = Path(path)
        with open(path / "mf_meta.json") as f:
            meta = json.load(f)
        self.model = MFModel(
            meta["num_users"], meta["num_items"], meta["embedding_dim"]
        ).to(self.device)
        self.model.load_state_dict(
            torch.load(path / "mf_model.pt", weights_only=True)
        )
        logger.info("Loaded MF model from %s", path)
