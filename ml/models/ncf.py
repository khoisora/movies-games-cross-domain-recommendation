"""Neural Collaborative Filtering (NCF / NeuMF).

He et al. (2017) - "Neural Collaborative Filtering"

Key idea:
  - Fuses Generalised Matrix Factorisation (GMF) and a Multi-Layer
    Perceptron (MLP) into a single model (NeuMF).
  - GMF captures linear user-item interactions via element-wise product.
  - MLP captures non-linear interactions via learned hidden layers.
  - Final prediction concatenates both pathways.

For embedding export we use the concatenation of GMF + MLP user/item
embeddings projected through a learned output layer so that dot-product
scoring approximates the full NeuMF prediction.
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


class NeuMFModel(nn.Module):
    """NeuMF: GMF + MLP fusion model."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        gmf_dim: int = 32,
        mlp_dim: int = 32,
        mlp_layers: tuple[int, ...] = (128, 64),
    ) -> None:
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.gmf_dim = gmf_dim
        self.mlp_dim = mlp_dim

        # GMF pathway
        self.gmf_user = nn.Embedding(num_users, gmf_dim)
        self.gmf_item = nn.Embedding(num_items, gmf_dim)

        # MLP pathway
        self.mlp_user = nn.Embedding(num_users, mlp_dim)
        self.mlp_item = nn.Embedding(num_items, mlp_dim)

        mlp_input_dim = mlp_dim * 2
        layers = []
        for hidden in mlp_layers:
            layers.append(nn.Linear(mlp_input_dim, hidden))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
            mlp_input_dim = hidden
        self.mlp = nn.Sequential(*layers)

        # Fusion: GMF output (gmf_dim) + MLP output (last mlp_layer)
        fusion_dim = gmf_dim + mlp_layers[-1]
        self.output = nn.Linear(fusion_dim, 1)

        # Projection heads for exportable embeddings (dot-product compatible)
        export_dim = gmf_dim + mlp_layers[-1]
        self.user_projection = nn.Linear(export_dim, gmf_dim + mlp_layers[-1] // 2, bias=False)
        self.item_projection = nn.Linear(export_dim, gmf_dim + mlp_layers[-1] // 2, bias=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for emb in [self.gmf_user, self.gmf_item, self.mlp_user, self.mlp_item]:
            nn.init.normal_(emb.weight, std=0.01)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self, user_ids: torch.Tensor, item_ids: torch.Tensor
    ) -> torch.Tensor:
        # GMF
        gmf_u = self.gmf_user(user_ids)
        gmf_i = self.gmf_item(item_ids)
        gmf_out = gmf_u * gmf_i  # element-wise product

        # MLP
        mlp_u = self.mlp_user(user_ids)
        mlp_i = self.mlp_item(item_ids)
        mlp_input = torch.cat([mlp_u, mlp_i], dim=-1)
        mlp_out = self.mlp(mlp_input)

        # Fusion
        fusion = torch.cat([gmf_out, mlp_out], dim=-1)
        return self.output(fusion).squeeze(-1)

    def get_user_representations(self) -> torch.Tensor:
        """Export user embeddings for dot-product scoring."""
        gmf_u = self.gmf_user.weight  # (N, gmf_dim)
        mlp_u = self.mlp_user.weight  # (N, mlp_dim)
        # Pass through MLP to get user's MLP representation
        # For export we use a zero-item approximation:
        # concatenate GMF user emb + MLP user emb passed through projection
        dummy_mlp = torch.zeros(self.num_users, self.mlp_item.weight.shape[1],
                                device=gmf_u.device)
        mlp_input = torch.cat([mlp_u, dummy_mlp], dim=-1)
        mlp_out = self.mlp(mlp_input)
        combined = torch.cat([gmf_u, mlp_out], dim=-1)
        return self.user_projection(combined)

    def get_item_representations(self) -> torch.Tensor:
        """Export item embeddings for dot-product scoring."""
        gmf_i = self.gmf_item.weight
        mlp_i = self.mlp_item.weight
        dummy_mlp = torch.zeros(self.num_items, self.mlp_user.weight.shape[1],
                                device=gmf_i.device)
        mlp_input = torch.cat([dummy_mlp, mlp_i], dim=-1)
        mlp_out = self.mlp(mlp_input)
        combined = torch.cat([gmf_i, mlp_out], dim=-1)
        return self.item_projection(combined)


class NCF:
    """Neural Collaborative Filtering (NeuMF) recommender."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        gmf_dim: int = 32,
        mlp_dim: int = 32,
        mlp_layers: tuple[int, ...] = (128, 64),
        device: str = "cpu",
    ) -> None:
        self.num_users = num_users
        self.num_items = num_items
        self.gmf_dim = gmf_dim
        self.mlp_dim = mlp_dim
        self.mlp_layers = mlp_layers
        self.device = torch.device(device)
        self.model = NeuMFModel(
            num_users, num_items, gmf_dim, mlp_dim, mlp_layers
        ).to(self.device)
        self.training_losses: list[float] = []
        self._user_emb_cache: Optional[np.ndarray] = None
        self._item_emb_cache: Optional[np.ndarray] = None

    def fit(
        self,
        interactions: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        epochs: int = 20,
        lr: float = 0.001,
        batch_size: int = 1024,
        num_negatives: int = 4,
        positive_threshold: float = 3.5,
    ) -> dict[str, float]:
        # Build positive pairs
        pos_users, pos_items = [], []
        user_positives: dict[int, set[int]] = {}
        for _, row in interactions.iterrows():
            uid = user_to_idx.get(row["user_external_id"])
            iid = item_to_idx.get(row["item_external_id"])
            if uid is not None and iid is not None:
                if row["rating"] >= positive_threshold:
                    pos_users.append(uid)
                    pos_items.append(iid)
                    user_positives.setdefault(uid, set()).add(iid)

        logger.info(
            "Training NCF/NeuMF: %d positive interactions, %d neg/pos, %d epochs",
            len(pos_users), num_negatives, epochs,
        )

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        t0 = time.time()
        self.training_losses = []

        for epoch in range(1, epochs + 1):
            self.model.train()

            # Build training data: positives + sampled negatives
            all_users, all_items, all_labels = [], [], []
            for uid, iid in zip(pos_users, pos_items):
                all_users.append(uid)
                all_items.append(iid)
                all_labels.append(1.0)
                # Negative sampling
                pos_set = user_positives.get(uid, set())
                for _ in range(num_negatives):
                    for __ in range(50):
                        neg = int(np.random.randint(0, self.num_items))
                        if neg not in pos_set:
                            break
                    all_users.append(uid)
                    all_items.append(neg)
                    all_labels.append(0.0)

            u_t = torch.tensor(all_users, dtype=torch.long)
            i_t = torch.tensor(all_items, dtype=torch.long)
            l_t = torch.tensor(all_labels, dtype=torch.float)

            dataset = TensorDataset(u_t, i_t, l_t)
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

            epoch_loss = 0.0
            n_batches = 0
            for bu, bi, bl in loader:
                bu = bu.to(self.device)
                bi = bi.to(self.device)
                bl = bl.to(self.device)

                preds = self.model(bu, bi)
                loss = F.binary_cross_entropy_with_logits(preds, bl)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            self.training_losses.append(avg_loss)

            if epoch % max(1, epochs // 5) == 0 or epoch == 1:
                logger.info(
                    "NCF Epoch %d/%d | Loss: %.4f | Time: %.1fs",
                    epoch, epochs, avg_loss, time.time() - t0,
                )

        self._refresh_embeddings()
        logger.info("NCF training complete. Final loss: %.4f", self.training_losses[-1])
        return {"final_loss": self.training_losses[-1]}

    def _refresh_embeddings(self) -> None:
        self.model.eval()
        with torch.no_grad():
            self._user_emb_cache = self.model.get_user_representations().cpu().numpy()
            self._item_emb_cache = self.model.get_item_representations().cpu().numpy()

    def get_user_embeddings(self) -> np.ndarray:
        assert self._user_emb_cache is not None
        return self._user_emb_cache

    def get_item_embeddings(self) -> np.ndarray:
        assert self._item_emb_cache is not None
        return self._item_emb_cache

    def predict(self, user_idx: int, item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        """Use full NCF model for accurate predictions (slower but correct)."""
        self.model.eval()
        with torch.no_grad():
            if item_indices is None:
                # Predict for all items
                user_tensor = torch.tensor([user_idx] * self.num_items, dtype=torch.long, device=self.device)
                item_tensor = torch.tensor(list(range(self.num_items)), dtype=torch.long, device=self.device)
                predictions = self.model(user_tensor, item_tensor).cpu().numpy()
            else:
                # Predict for specific items
                user_tensor = torch.tensor([user_idx] * len(item_indices), dtype=torch.long, device=self.device)
                item_tensor = torch.tensor(item_indices, dtype=torch.long, device=self.device)
                predictions = self.model(user_tensor, item_tensor).cpu().numpy()
        return predictions

    def recommend(
        self,
        user_idx: int,
        top_k: int = 20,
        exclude_items: Optional[set[int]] = None,
    ) -> list[tuple[int, float]]:
        scores = self.predict(user_idx)
        if exclude_items:
            for iid in exclude_items:
                if 0 <= iid < len(scores):
                    scores[iid] = -float("inf")
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path / "ncf_model.pt")
        with open(path / "ncf_meta.json", "w") as f:
            json.dump({
                "num_users": self.num_users,
                "num_items": self.num_items,
                "gmf_dim": self.gmf_dim,
                "mlp_dim": self.mlp_dim,
                "mlp_layers": list(self.mlp_layers),
            }, f, indent=2)

    def load(self, path: Path) -> None:
        path = Path(path)
        with open(path / "ncf_meta.json") as f:
            meta = json.load(f)
        self.model = NeuMFModel(
            meta["num_users"], meta["num_items"],
            meta["gmf_dim"], meta["mlp_dim"], tuple(meta["mlp_layers"]),
        ).to(self.device)
        self.model.load_state_dict(
            torch.load(path / "ncf_model.pt", weights_only=True, map_location=self.device)
        )
        self._refresh_embeddings()
