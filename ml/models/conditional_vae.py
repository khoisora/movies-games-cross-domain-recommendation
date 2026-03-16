"""Conditional Multi-VAE with Item Feature Support.

Extends Multi-VAE to condition the decoder on item features,
enabling content-aware generative recommendations.

Key design:
  - Encoder: q(z|x) remains unchanged (user interaction distribution)
  - Decoder: p(x|z, features) conditions on item features
  - Features: Precomputed embeddings (text, tags, etc.)
  - Training: ELBO loss with feature-conditioned reconstruction
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class ConditionalVAEDecoder(nn.Module):
    """Conditional decoder: p(x|z, item_features)."""

    def __init__(
        self,
        latent_dim: int,
        feature_dim: int,
        hidden_dim: int,
        output_dim: int,
    ) -> None:
        super().__init__()
        # Process latent code
        self.latent_processor = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.Tanh(),
        )
        
        # Process item features
        self.feature_processor = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
        )
        
        # Combine and decode
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z: torch.Tensor, item_features: torch.Tensor) -> torch.Tensor:
        """Decode with feature conditioning."""
        latent_h = self.latent_processor(z)  # (B, hidden)
        feature_h = self.feature_processor(item_features)  # (num_items, hidden)
        
        # Broadcast latent to all items
        latent_h_expanded = latent_h.unsqueeze(1).expand(-1, feature_h.size(0), -1)  # (B, num_items, hidden)
        feature_h_expanded = feature_h.unsqueeze(0).expand(latent_h.size(0), -1, -1)  # (B, num_items, hidden)
        
        # Combine and decode
        combined = torch.cat([latent_h_expanded, feature_h_expanded], dim=-1)
        logits = self.decoder(combined)  # (B, num_items, output_dim)
        
        return logits.squeeze(-1)  # (B, num_items)


class ConditionalMultiVAEModel(nn.Module):
    """Conditional Multi-VAE: Generative CF with item features."""

    def __init__(
        self,
        num_items: int,
        feature_dim: int,
        hidden_dim: int = 600,
        latent_dim: int = 200,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        # Encoder (same as original Multi-VAE)
        self.encoder_fc1 = nn.Linear(num_items, hidden_dim)
        self.encoder_fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.encoder_fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.encoder_drop = nn.Dropout(dropout)
        
        # Conditional decoder
        self.decoder = ConditionalVAEDecoder(
            latent_dim=latent_dim,
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            output_dim=1,  # Single logit per item
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode user interactions to latent distribution."""
        h = F.tanh(self.encoder_fc1(self.encoder_drop(x)))
        return self.encoder_fc_mu(h), self.encoder_fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def forward(self, x: torch.Tensor, item_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass with feature conditioning."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decoder(z, item_features)
        return logits, mu, logvar


def conditional_vae_loss(
    logits: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> torch.Tensor:
    """ELBO loss for conditional VAE."""
    # Multinomial negative log-likelihood
    log_softmax = F.log_softmax(logits, dim=-1)
    neg_ll = -(log_softmax * x).sum(dim=-1).mean()

    # KL divergence
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()

    return neg_ll + beta * kl


class ConditionalMultiVAE:
    """Conditional Multi-VAE with item feature support."""

    def __init__(
        self,
        num_items: int,
        feature_dim: int,
        hidden_dim: int = 600,
        latent_dim: int = 200,
        dropout: float = 0.5,
        device: str = "cpu",
    ) -> None:
        self.num_items = num_items
        self.feature_dim = feature_dim
        self.device = torch.device(device)
        self.model = ConditionalMultiVAEModel(
            num_items, feature_dim, hidden_dim, latent_dim, dropout
        ).to(self.device)
        self._user_interaction_matrix: Optional[sp.csr_matrix] = None
        self.item_features: Optional[torch.Tensor] = None
        self.num_users = 0

    def set_item_features(self, item_features: np.ndarray) -> None:
        """Set precomputed item features."""
        self.item_features = torch.tensor(
            item_features, dtype=torch.float32, device=self.device
        )

    def fit(
        self,
        interactions: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        epochs: int = 50,
        lr: float = 1e-3,
        batch_size: int = 512,
        beta_max: float = 0.2,
        anneal_steps: int = 2000,
    ) -> dict[str, float]:
        """Train conditional Multi-VAE."""
        if self.item_features is None:
            raise ValueError("Call set_item_features() before training")

        self.num_users = len(user_to_idx)

        # Build sparse user-item interaction matrix
        rows, cols = [], []
        for _, row in interactions.iterrows():
            uid = user_to_idx.get(row["user_external_id"])
            iid = item_to_idx.get(row["item_external_id"])
            if uid is not None and iid is not None:
                rows.append(uid)
                cols.append(iid)

        data = np.ones(len(rows), dtype=np.float32)
        self._user_interaction_matrix = sp.csr_matrix(
            (data, (rows, cols)), shape=(self.num_users, self.num_items)
        )

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(
            "Training Conditional Multi-VAE: %d users, %d items, %d interactions, %d params, %d epochs",
            self.num_users, self.num_items, len(rows), n_params, epochs,
        )

        t0 = time.time()
        global_step = 0
        losses: list[float] = []
        user_indices = np.arange(self.num_users)

        for epoch in range(1, epochs + 1):
            self.model.train()
            np.random.shuffle(user_indices)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, self.num_users, batch_size):
                batch_idx = user_indices[start: start + batch_size]
                batch_x = self._user_interaction_matrix[batch_idx].toarray()
                batch_x = torch.tensor(batch_x, dtype=torch.float32, device=self.device)

                # KL annealing
                beta = min(beta_max, beta_max * global_step / max(anneal_steps, 1))

                logits, mu, logvar = self.model(batch_x, self.item_features)
                loss = conditional_vae_loss(logits, batch_x, mu, logvar, beta=beta)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1
                global_step += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            losses.append(avg_loss)

            if epoch % max(1, epochs // 5) == 0 or epoch == 1:
                logger.info(
                    "Conditional Multi-VAE Epoch %d/%d | Loss: %.4f | beta: %.4f | Time: %.1fs",
                    epoch, epochs, avg_loss, beta, time.time() - t0,
                )

        logger.info("Conditional Multi-VAE training complete. Final loss: %.4f", losses[-1])
        return {"final_loss": losses[-1]}

    def predict(self, user_idx: int) -> np.ndarray:
        """Compute scores for a user."""
        assert self._user_interaction_matrix is not None, "Call fit() before predict()"
        assert self.item_features is not None

        self.model.eval()
        with torch.no_grad():
            x = self._user_interaction_matrix[user_idx].toarray()
            x = torch.tensor(x, dtype=torch.float32, device=self.device)
            logits, _, _ = self.model(x, self.item_features)
            return logits.squeeze(0).cpu().numpy()

    def recommend(
        self,
        user_idx: int,
        top_k: int = 20,
        exclude_items: Optional[set[int]] = None,
    ) -> list[tuple[int, float]]:
        """Generate top-K recommendations."""
        scores = self.predict(user_idx)
        if exclude_items:
            for iid in exclude_items:
                if 0 <= iid < len(scores):
                    scores[iid] = -np.inf
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]
