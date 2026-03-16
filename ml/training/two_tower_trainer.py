"""Two-tower model training loop.

Trains the two-tower retrieval model on top of GraphSAGE-enriched
embeddings (or raw text embeddings as fallback). Uses contrastive loss
with in-batch negatives and hard negative sampling.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ml.config import MLConfig
from ml.data.dataset import InteractionDataset
from ml.models.two_tower import TwoTowerModel, save_two_tower

logger = logging.getLogger(__name__)


class TwoTowerTrainer:
    """Trainer for the two-tower retrieval model."""

    def __init__(self, config: MLConfig) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self.model: Optional[TwoTowerModel] = None
        self.training_losses: list[float] = []
        self.val_losses: list[float] = []
        self._learned_user_embs: Optional[np.ndarray] = None
        self._learned_item_embs: Optional[np.ndarray] = None

    def train(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        item_embeddings: np.ndarray,
        user_embeddings: Optional[np.ndarray] = None,
    ) -> dict[str, float]:
        """Train the two-tower model.

        Args:
            train_df: Training interactions DataFrame.
            val_df: Validation interactions DataFrame.
            user_to_idx: User external ID to index mapping.
            item_to_idx: Item external ID to index mapping.
            item_embeddings: Item feature embeddings (num_items, dim).
            user_embeddings: Optional user feature embeddings. If None,
                             will be computed from item interactions.

        Returns:
            Training metrics dict.
        """
        num_users = len(user_to_idx)
        num_items = len(item_to_idx)
        item_dim = item_embeddings.shape[1]
        positive_threshold = 3.5
        positive_train_df = train_df[train_df["rating"] >= positive_threshold].copy()
        if positive_train_df.empty:
            logger.warning(
                "No positive interactions found for Two-Tower at threshold %.1f; falling back to all interactions",
                positive_threshold,
            )
            positive_train_df = train_df

        # Compute user embeddings if not provided
        if user_embeddings is None:
            from ml.features.user_features import compute_user_interaction_features
            user_embeddings = compute_user_interaction_features(
                positive_train_df, user_to_idx, item_to_idx, item_embeddings, num_users
            )
        user_dim = user_embeddings.shape[1]

        # Fully learnable embeddings warm-started from content features
        user_id_emb = torch.nn.Embedding(num_users, user_dim).to(self.device)
        user_id_emb.weight.data.copy_(torch.tensor(user_embeddings, dtype=torch.float))
        item_id_emb = torch.nn.Embedding(num_items, item_dim).to(self.device)
        item_id_emb.weight.data.copy_(torch.tensor(item_embeddings, dtype=torch.float))

        # Build training data
        train_users = np.array([
            user_to_idx[uid] for uid in positive_train_df["user_external_id"]
            if uid in user_to_idx
        ])
        train_items = np.array([
            item_to_idx[iid] for iid in positive_train_df["item_external_id"]
            if iid in item_to_idx
        ])
        train_ratings = positive_train_df["rating"].values[:len(train_users)]

        train_dataset = InteractionDataset(
            user_ids=train_users,
            item_ids=train_items,
            ratings=train_ratings,
            num_items=num_items,
            num_negatives=self.config.two_tower_neg_samples,
        )
        loader_workers = min(4, max(1, mp.cpu_count() // 2))
        use_pinned_memory = self.device.type == "cuda"
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.two_tower_batch_size,
            shuffle=True,
            num_workers=loader_workers,
            pin_memory=use_pinned_memory,
            persistent_workers=loader_workers > 0,
            drop_last=False,
        )

        # Initialize model
        self.model = TwoTowerModel(
            user_input_dim=user_dim,
            item_input_dim=item_dim,
            hidden_dim=self.config.two_tower_hidden_dim,
            output_dim=self.config.two_tower_out_dim,
        ).to(self.device)

        optimizer = torch.optim.Adam(
            list(self.model.parameters())
            + list(user_id_emb.parameters())
            + list(item_id_emb.parameters()),
            lr=self.config.two_tower_lr,
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.config.two_tower_lr,
            epochs=self.config.two_tower_epochs,
            steps_per_epoch=max(len(train_loader), 1),
            pct_start=0.1,
        )

        logger.info(
            "Training two-tower: positives=%d/%d, user_dim=%d, item_dim=%d, %d params, %d epochs, loader_workers=%d",
            len(positive_train_df), len(train_df),
            user_dim, item_dim,
            sum(p.numel() for p in self.model.parameters()),
            self.config.two_tower_epochs,
            loader_workers,
        )

        best_loss = float("inf")
        self.training_losses = []

        for epoch in range(1, self.config.two_tower_epochs + 1):
            t0 = time.time()
            self.model.train()
            epoch_losses = []

            for batch in train_loader:
                user_ids = batch["user_id"].to(self.device)
                pos_item_ids = batch["pos_item_id"].to(self.device)
                neg_item_ids = batch["neg_item_ids"].to(self.device)

                # Look up fully learnable embeddings
                user_emb = user_id_emb(user_ids)
                pos_emb = item_id_emb(pos_item_ids)

                B, N = neg_item_ids.shape
                neg_emb_full = item_id_emb(neg_item_ids.view(-1)).view(B, N, -1)

                ratings = batch["rating"].to(self.device)
                loss = self.model.compute_contrastive_loss(user_emb, pos_emb, neg_emb_full, ratings=ratings)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.model.parameters())
                    + list(user_id_emb.parameters())
                    + list(item_id_emb.parameters()),
                    max_norm=1.0,
                )
                optimizer.step()

                epoch_losses.append(loss.item())
                scheduler.step()

            avg_loss = np.mean(epoch_losses)
            self.training_losses.append(avg_loss)
            elapsed = time.time() - t0

            if avg_loss < best_loss:
                best_loss = avg_loss

            if epoch % max(1, self.config.two_tower_epochs // 10) == 0 or epoch == 1:
                logger.info(
                    "Epoch %d/%d | Loss: %.4f | Best: %.4f | LR: %.6f | Time: %.1fs",
                    epoch, self.config.two_tower_epochs, avg_loss, best_loss,
                    scheduler.get_last_lr()[0], elapsed,
                )

        # SECOND PASS: Train rating prediction head on ALL interactions (like MF)
        logger.info("Training rating prediction head on ALL interactions...")
        
        # Create dataset with ALL interactions for rating prediction
        # Map user/item strings to integer indices
        user_ids_series = train_df["user_external_id"].map(user_to_idx)
        item_ids_series = train_df["item_external_id"].map(item_to_idx)
        ratings_series = train_df["rating"]
        
        # Filter out any unmapped users/items
        valid_mask = (~user_ids_series.isna()) & (~item_ids_series.isna())
        all_user_ids = user_ids_series[valid_mask].astype(np.int64).values
        all_item_ids = item_ids_series[valid_mask].astype(np.int64).values
        all_ratings = ratings_series[valid_mask].astype(np.float32).values
        
        all_train_dataset = InteractionDataset(
            all_user_ids,
            all_item_ids,
            all_ratings,
            num_items=len(item_to_idx),
            num_negatives=0,  # No negatives needed for rating prediction
            positive_threshold=0.0,  # Use ALL interactions
        )
        
        all_train_loader = DataLoader(
            all_train_dataset,
            batch_size=self.config.two_tower_batch_size,
            shuffle=True,
            num_workers=loader_workers,
            pin_memory=use_pinned_memory,
            persistent_workers=loader_workers > 0,
            drop_last=False,
        )
        
        # Train rating head for additional epochs
        rating_epochs = min(50, self.config.two_tower_epochs // 2)
        for epoch in range(1, rating_epochs + 1):
            self.model.train()
            epoch_losses = []
            
            for batch in all_train_loader:
                user_ids = batch["user_id"].to(self.device)
                item_ids = batch["pos_item_id"].to(self.device)
                ratings = batch["rating"].to(self.device)
                
                # Look up fully learnable embeddings
                user_emb = user_id_emb(user_ids)
                item_emb = item_id_emb(item_ids)
                
                # Rating prediction loss on ALL interactions
                loss = self.model.compute_rating_loss(user_emb, item_emb, ratings)
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.model.parameters())
                    + list(user_id_emb.parameters())
                    + list(item_id_emb.parameters()),
                    max_norm=1.0,
                )
                optimizer.step()
                
                epoch_losses.append(loss.item())
            
            avg_loss = np.mean(epoch_losses)
            self.training_losses.append(avg_loss)
            logger.info(f"Rating epoch {epoch}/{rating_epochs} | Loss: {avg_loss:.4f}")

        # Store fully learned embeddings for inference
        self._learned_user_embs = user_id_emb.weight.detach().cpu().numpy()
        self._learned_item_embs = item_id_emb.weight.detach().cpu().numpy()

        logger.info("Two-tower training complete. Best loss: %.4f", best_loss)
        return {"best_loss": best_loss, "final_loss": float(self.training_losses[-1])}

    def compute_all_item_embeddings(
        self, item_embeddings: np.ndarray
    ) -> np.ndarray:
        """Compute tower output embeddings for all items (for ANN indexing).

        Uses learned item embeddings if available (from training).

        Args:
            item_embeddings: Raw item embeddings (num_items, item_dim).

        Returns:
            Tower output embeddings (num_items, output_dim).
        """
        if self.model is None:
            raise RuntimeError("Model not trained yet")

        # Use fully learned embeddings when available
        if self._learned_item_embs is not None and len(item_embeddings) == len(self._learned_item_embs):
            item_embeddings = self._learned_item_embs

        self.model.eval()
        with torch.no_grad():
            item_tensor = torch.tensor(
                item_embeddings, dtype=torch.float, device=self.device
            )
            # Process in batches to avoid memory issues
            batch_size = 1024
            outputs = []
            for i in range(0, len(item_tensor), batch_size):
                batch = item_tensor[i : i + batch_size]
                out = self.model.compute_item_embedding(batch)
                outputs.append(out.cpu().numpy())
            return np.vstack(outputs)

    def compute_all_user_embeddings(
        self, user_embeddings: np.ndarray
    ) -> np.ndarray:
        """Compute tower output embeddings for all users.

        Automatically adds learned per-user offsets if available.

        Args:
            user_embeddings: Raw user embeddings (num_users, user_dim).

        Returns:
            Tower output embeddings (num_users, output_dim).
        """
        if self.model is None:
            raise RuntimeError("Model not trained yet")

        # Use fully learned embeddings when available
        if self._learned_user_embs is not None and len(user_embeddings) == len(self._learned_user_embs):
            user_embeddings = self._learned_user_embs

        self.model.eval()
        with torch.no_grad():
            user_tensor = torch.tensor(
                user_embeddings, dtype=torch.float, device=self.device
            )
            batch_size = 1024
            outputs = []
            for i in range(0, len(user_tensor), batch_size):
                batch = user_tensor[i : i + batch_size]
                out = self.model.compute_user_embedding(batch)
                outputs.append(out.cpu().numpy())
            return np.vstack(outputs)

    def compute_user_embedding(
        self, user_embedding: np.ndarray
    ) -> np.ndarray:
        """Compute tower output for a single user embedding.

        Args:
            user_embedding: User embedding (dim,) or (1, dim).

        Returns:
            Tower output embedding (output_dim,).
        """
        if self.model is None:
            raise RuntimeError("Model not trained yet")

        self.model.eval()
        with torch.no_grad():
            if user_embedding.ndim == 1:
                user_embedding = user_embedding[np.newaxis, :]
            user_tensor = torch.tensor(
                user_embedding, dtype=torch.float, device=self.device
            )
            out = self.model.compute_user_embedding(user_tensor)
            return out.cpu().numpy().squeeze(0)

    def save(self, path: Path) -> None:
        """Save trained model."""
        if self.model is None:
            raise RuntimeError("No model to save")
        save_two_tower(
            self.model,
            path,
            metadata={
                "hidden_dim": self.config.two_tower_hidden_dim,
                "out_dim": self.config.two_tower_out_dim,
                "training_losses": self.training_losses[-5:],
            },
        )
