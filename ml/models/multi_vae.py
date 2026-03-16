"""Variational Autoencoder for Collaborative Filtering (Multi-VAE).

Liang et al. (2018) - "Variational Autoencoders for Collaborative Filtering"
https://arxiv.org/abs/1802.05814

Key design:
  - Encodes each user's interaction vector (multi-hot over items) into a
    latent Gaussian distribution via an inference network.
  - Decodes the sampled latent code back to a multinomial distribution
    over all items.
  - Trained with multinomial likelihood + KL divergence (ELBO), with
    KL annealing for stable training.
  - At inference, the mean of the posterior is used (no sampling).

This is a fundamentally different paradigm from MF/GNN approaches:
  - Generative (models p(x|z)) vs. discriminative
  - Learns a full distribution over items per user
  - Naturally handles implicit feedback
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


class VAEEncoder(nn.Module):
    """Inference network: q(z|x) = N(mu, sigma^2 I)."""

    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int, dropout: float = 0.5) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.tanh(self.fc1(self.drop(x)))
        return self.fc_mu(h), self.fc_logvar(h)


class VAEDecoder(nn.Module):
    """Generative network: p(x|z) = Multinomial(softmax(f(z)))."""

    def __init__(self, latent_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = F.tanh(self.fc1(z))
        return self.fc2(h)


class MultiVAEModel(nn.Module):
    """Multi-VAE: Variational Autoencoder for Collaborative Filtering."""

    def __init__(
        self,
        num_items: int,
        hidden_dim: int = 600,
        latent_dim: int = 200,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.encoder = VAEEncoder(num_items, hidden_dim, latent_dim, dropout)
        self.decoder = VAEDecoder(latent_dim, hidden_dim, num_items)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decoder(z)
        return logits, mu, logvar


def vae_loss(
    logits: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> torch.Tensor:
    """ELBO loss = negative multinomial log-likelihood + beta * KL divergence."""
    # Multinomial negative log-likelihood
    log_softmax = F.log_softmax(logits, dim=-1)
    neg_ll = -(log_softmax * x).sum(dim=-1).mean()

    # KL divergence: KL(q(z|x) || p(z)) where p(z) = N(0, I)
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()

    return neg_ll + beta * kl


class MultiVAE:
    """Multi-VAE collaborative filtering recommender.

    Learns user preference distributions via variational inference
    on the user-item interaction matrix.
    """

    def __init__(
        self,
        num_items: int,
        hidden_dim: int = 600,
        latent_dim: int = 200,
        dropout: float = 0.5,
        device: str = "cpu",
    ) -> None:
        self.num_items = num_items
        self.device = torch.device(device)
        self.model = MultiVAEModel(num_items, hidden_dim, latent_dim, dropout).to(self.device)
        self._user_interaction_matrix: Optional[sp.csr_matrix] = None
        self.num_users = 0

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
        """Train Multi-VAE with KL annealing.

        Args:
            interactions: DataFrame with user_external_id, item_external_id, rating.
            user_to_idx: User ID -> integer index mapping.
            item_to_idx: Item ID -> integer index mapping.
            epochs: Training epochs.
            lr: Learning rate.
            batch_size: Training batch size.
            beta_max: Maximum KL weight (controls regularization strength).
            anneal_steps: Number of gradient steps over which to linearly
                          anneal beta from 0 to beta_max.

        Returns:
            Training metrics dict.
        """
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
            "Training Multi-VAE: %d users, %d items, %d interactions, %d params, %d epochs",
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

                logits, mu, logvar = self.model(batch_x)
                loss = vae_loss(logits, batch_x, mu, logvar, beta=beta)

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
                    "Multi-VAE Epoch %d/%d | Loss: %.4f | beta: %.4f | Time: %.1fs",
                    epoch, epochs, avg_loss, beta, time.time() - t0,
                )

        logger.info("Multi-VAE training complete. Final loss: %.4f", losses[-1])
        return {"final_loss": losses[-1]}

    def predict(self, user_idx: int) -> np.ndarray:
        """Compute scores for a user against all items.

        Returns:
            Score array of shape (num_items,).
        """
        assert self._user_interaction_matrix is not None, "Call fit() before predict()"
        self.model.eval()
        with torch.no_grad():
            x = self._user_interaction_matrix[user_idx].toarray()
            x = torch.tensor(x, dtype=torch.float32, device=self.device)
            logits, _, _ = self.model(x)
            return logits.squeeze(0).cpu().numpy()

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
                    scores[iid] = -np.inf
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]
