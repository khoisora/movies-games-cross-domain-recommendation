"""Two-tower retrieval model for efficient recommendation serving.

Architecture:
- User tower: transforms user embedding into retrieval space
- Item tower: transforms item embedding into retrieval space
- Scoring: dot product between user and item tower outputs

The two-tower model consumes GraphSAGE-enriched embeddings as input.
Item tower outputs are precomputed and indexed in FAISS for fast ANN lookup.
At serving time, only the user tower runs, then ANN retrieves top-K items.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class TowerNetwork(nn.Module):
    """A single tower (user or item) of the two-tower model.

    Architecture: Input → Linear → ReLU → Dropout → Linear → L2Norm
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        output_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with L2 normalization."""
        out = self.net(x)
        return F.normalize(out, p=2, dim=-1)


class TwoTowerModel(nn.Module):
    """Two-tower retrieval model.

    Produces normalized embeddings for users and items in a shared
    retrieval space, optimized for dot-product scoring.
    """

    def __init__(
        self,
        user_input_dim: int,
        item_input_dim: int,
        hidden_dim: int = 256,
        output_dim: int = 128,
        dropout: float = 0.2,
        temperature: float = 0.07,
    ) -> None:
        """
        Args:
            user_input_dim: Dimension of user input embeddings (from GraphSAGE).
            item_input_dim: Dimension of item input embeddings (from GraphSAGE).
            hidden_dim: Hidden layer dimension for both towers.
            output_dim: Output embedding dimension (shared space).
            dropout: Dropout rate.
            temperature: Temperature for contrastive loss scaling.
        """
        super().__init__()
        self.user_tower = TowerNetwork(user_input_dim, hidden_dim, output_dim, dropout)
        self.item_tower = TowerNetwork(item_input_dim, hidden_dim, output_dim, dropout)
        self.temperature = temperature
        
        # Rating prediction head (MF-style) trained on ALL interactions
        self.rating_bias = nn.Parameter(torch.zeros(1))
        self.user_bias = nn.Parameter(torch.zeros(1))
        self.item_bias = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        user_emb: torch.Tensor,
        item_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute tower outputs for user and item embeddings.

        Args:
            user_emb: User input embeddings (batch_size, user_input_dim).
            item_emb: Item input embeddings (batch_size, item_input_dim).

        Returns:
            (user_output, item_output) — both (batch_size, output_dim).
        """
        user_out = self.user_tower(user_emb)
        item_out = self.item_tower(item_emb)
        return user_out, item_out

    def score(
        self,
        user_emb: torch.Tensor,
        item_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Compute relevance scores between user and item embeddings.

        Args:
            user_emb: User input embeddings (batch_size, user_input_dim).
            item_emb: Item input embeddings (batch_size, item_input_dim).

        Returns:
            Scores (batch_size,) via dot product.
        """
        user_out, item_out = self.forward(user_emb, item_emb)
        scores = (user_out * item_out).sum(dim=-1)
        return scores + self.rating_bias + self.user_bias + self.item_bias

    def compute_user_embedding(self, user_emb: torch.Tensor) -> torch.Tensor:
        """Compute user tower output only (for serving)."""
        return self.user_tower(user_emb)

    def compute_item_embedding(self, item_emb: torch.Tensor) -> torch.Tensor:
        """Compute item tower output only (for indexing)."""
        return self.item_tower(item_emb)

    def compute_contrastive_loss(
        self,
        user_emb: torch.Tensor,
        pos_item_emb: torch.Tensor,
        neg_item_embs: torch.Tensor,
        ratings: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute in-batch contrastive loss with hard negatives.

        Uses all positive items in the batch as in-batch negatives for
        every other user (CLIP-style), plus explicit hard negatives.
        Optionally adds a rating prediction auxiliary loss.

        Args:
            user_emb: User input embeddings (B, user_dim).
            pos_item_emb: Positive item embeddings (B, item_dim).
            neg_item_embs: Negative item embeddings (B, N, item_dim).
            ratings: Optional actual ratings (B,) for auxiliary MSE loss.

        Returns:
            Scalar loss value.
        """
        user_out = self.user_tower(user_emb)  # (B, D)
        pos_out = self.item_tower(pos_item_emb)  # (B, D)

        # In-batch scores: each user against ALL positive items in batch
        in_batch_scores = torch.mm(user_out, pos_out.T) / self.temperature  # (B, B)

        # Explicit hard negative scores
        B, N, _ = neg_item_embs.shape
        neg_out = self.item_tower(
            neg_item_embs.view(B * N, -1)
        ).view(B, N, -1)  # (B, N, D)
        neg_scores = torch.bmm(
            neg_out, user_out.unsqueeze(-1)
        ).squeeze(-1) / self.temperature  # (B, N)

        # Combine: [in-batch (B cols), explicit negatives (N cols)]
        logits = torch.cat([in_batch_scores, neg_scores], dim=-1)  # (B, B+N)
        # For user i, the correct positive is at position i (diagonal)
        labels = torch.arange(B, device=logits.device)

        contrastive_loss = F.cross_entropy(logits, labels)

        # Rating prediction auxiliary loss
        if ratings is not None:
            pos_scores = (user_out * pos_out).sum(dim=-1)  # [-1, 1]
            pred_rating = (pos_scores + 1) / 2  # map to [0, 1]
            target_rating = (ratings - 1.0) / 4.0  # map [1,5] to [0, 1]
            rating_loss = F.mse_loss(pred_rating, target_rating)
            return 0.5 * contrastive_loss + 5.0 * rating_loss

        return contrastive_loss

    def compute_rating_loss(
        self,
        user_emb: torch.Tensor,
        item_emb: torch.Tensor,
        ratings: torch.Tensor,
    ) -> torch.Tensor:
        """Compute MF-style rating prediction loss on ALL interactions.

        Args:
            user_emb: User input embeddings (B, user_dim).
            item_emb: Item input embeddings (B, item_dim).
            ratings: Actual ratings (B,) in [1,5].

        Returns:
            Scalar MSE loss.
        """
        user_out = self.user_tower(user_emb)  # (B, D)
        item_out = self.item_tower(item_emb)  # (B, D)
        
        # MF-style dot product with biases
        scores = (user_out * item_out).sum(dim=-1)  # [-1, 1]
        scores = scores + self.rating_bias + self.user_bias + self.item_bias
        
        # Map to [0, 1] and compare with normalized ratings
        pred_rating = (scores + 1) / 2  # map to [0, 1]
        target_rating = (ratings - 1.0) / 4.0  # map [1,5] to [0, 1]
        
        return F.mse_loss(pred_rating, target_rating)


def save_two_tower(
    model: TwoTowerModel,
    path: Path,
    metadata: Optional[dict] = None,
) -> None:
    """Save two-tower model checkpoint with architecture metadata."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / "two_tower_model.pt")

    # Always persist architecture dims so load_two_tower can reconstruct
    meta = metadata or {}
    meta["user_input_dim"] = model.user_tower.net[0].in_features
    meta["item_input_dim"] = model.item_tower.net[0].in_features
    meta["hidden_dim"] = model.user_tower.net[0].out_features
    meta["output_dim"] = model.user_tower.net[-1].out_features

    with open(path / "two_tower_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    logger.info("Saved two-tower model to %s", path)


def load_two_tower(
    path: Path,
    user_input_dim: Optional[int] = None,
    item_input_dim: Optional[int] = None,
    hidden_dim: int = 256,
    output_dim: int = 128,
) -> TwoTowerModel:
    """Load a two-tower model from checkpoint.

    Reads architecture dimensions from saved metadata if not provided.
    """
    path = Path(path)

    # Load metadata for architecture dims
    meta_path = path / "two_tower_meta.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        user_input_dim = user_input_dim or meta.get("user_input_dim")
        item_input_dim = item_input_dim or meta.get("item_input_dim")
        hidden_dim = meta.get("hidden_dim", hidden_dim)
        output_dim = meta.get("output_dim", output_dim)

    if user_input_dim is None or item_input_dim is None:
        raise ValueError(
            "Cannot determine model dimensions. Provide them explicitly or "
            "ensure two_tower_meta.json exists."
        )

    model = TwoTowerModel(
        user_input_dim=user_input_dim,
        item_input_dim=item_input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
    )
    model.load_state_dict(torch.load(path / "two_tower_model.pt", weights_only=True))
    logger.info("Loaded two-tower model from %s", path)
    return model
