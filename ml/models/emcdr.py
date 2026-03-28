"""EMCDR: Embedding and Mapping for Cross-Domain Recommendation.

Man et al. (2017) - "Cross-Domain Recommendation: An Embedding and Mapping Approach"

Key idea:
  - Train separate MF models per domain to learn domain-specific embeddings.
  - For overlapping (cross-domain) users, learn a MAPPING FUNCTION that
    transforms user embeddings from one domain to another.
  - At inference, a user's source-domain embedding can be mapped to the
    target domain to generate cross-domain recommendations.

Architecture:
  1. Domain-specific MF: user_emb_d, item_emb_d for each domain d
  2. Mapping network f: R^k -> R^k (MLP) trained on overlapping users
  3. Cross-domain scoring: score(u, i_target) = f(user_emb_source[u]) · item_emb_target[i]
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


class DomainMF(nn.Module):
    """Single-domain MF model used as a building block."""

    def __init__(self, num_users: int, num_items: int, embedding_dim: int = 64) -> None:
        super().__init__()
        self.user_embeddings = nn.Embedding(num_users, embedding_dim)
        self.item_embeddings = nn.Embedding(num_items, embedding_dim)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        self.global_bias = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.user_embeddings.weight, std=0.01)
        nn.init.normal_(self.item_embeddings.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        u = self.user_embeddings(user_ids)
        i = self.item_embeddings(item_ids)
        dot = (u * i).sum(dim=-1)
        return dot + self.user_bias(user_ids).squeeze(-1) + self.item_bias(item_ids).squeeze(-1) + self.global_bias


class MappingNetwork(nn.Module):
    """MLP that maps user embedding from source domain to target domain."""

    def __init__(self, embedding_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, embedding_dim),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EMCDR:
    """EMCDR cross-domain recommender.

    Trains per-domain MF then learns mapping functions between domains.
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
        self.device = torch.device(device)
        self.domain_models: dict[str, DomainMF] = {}
        self.mapping_nets: dict[str, MappingNetwork] = {}  # key: "src->tgt"
        self.domains: list[str] = []
        self.training_losses: list[float] = []
        self._user_emb_cache: Optional[np.ndarray] = None
        self._item_emb_cache: Optional[np.ndarray] = None

    def fit(
        self,
        interactions: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        epochs_mf: int = 30,
        epochs_map: int = 50,
        lr: float = 0.01,
        lr_map: float = 0.001,
        batch_size: int = 1024,
    ) -> dict[str, float]:
        self.domains = sorted(interactions["domain"].unique().tolist())

        # ── Phase 1: Train per-domain MF models ───────────────────────────
        logger.info("EMCDR Phase 1: Training per-domain MF models...")
        domain_losses: dict[str, float] = {}

        for domain in self.domains:
            df_d = interactions[interactions["domain"] == domain]
            users, items, ratings = [], [], []
            for _, row in df_d.iterrows():
                uid = user_to_idx.get(row["user_external_id"])
                iid = item_to_idx.get(row["item_external_id"])
                if uid is not None and iid is not None:
                    users.append(uid)
                    items.append(iid)
                    ratings.append(float(row["rating"]))

            model = DomainMF(self.num_users, self.num_items, self.embedding_dim).to(self.device)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.01)

            u_t = torch.tensor(users, dtype=torch.long)
            i_t = torch.tensor(items, dtype=torch.long)
            r_t = torch.tensor(ratings, dtype=torch.float)
            dataset = TensorDataset(u_t, i_t, r_t)
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

            logger.info("  Training MF for domain '%s': %d interactions", domain, len(users))
            for epoch in range(1, epochs_mf + 1):
                model.train()
                epoch_loss = 0.0
                nb = 0
                for bu, bi, br in loader:
                    bu, bi, br = bu.to(self.device), bi.to(self.device), br.to(self.device)
                    loss = F.mse_loss(model(bu, bi), br)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.item()
                    nb += 1
                if epoch == epochs_mf:
                    domain_losses[domain] = epoch_loss / max(nb, 1)

            self.domain_models[domain] = model
            logger.info("  Domain '%s' MF done. Loss: %.4f", domain, domain_losses[domain])

        # ── Phase 2: Train mapping networks for overlapping users ─────────
        logger.info("EMCDR Phase 2: Training cross-domain mapping networks...")

        # Find overlapping users (users present in multiple domains)
        domain_users: dict[str, set[int]] = {}
        for domain in self.domains:
            df_d = interactions[interactions["domain"] == domain]
            uids = set()
            for ext_id in df_d["user_external_id"].unique():
                uid = user_to_idx.get(ext_id)
                if uid is not None:
                    uids.add(uid)
            domain_users[domain] = uids

        for i, src in enumerate(self.domains):
            for tgt in self.domains[i + 1:]:
                overlap = domain_users[src] & domain_users[tgt]
                if len(overlap) < 10:
                    logger.info("  Skip mapping %s->%s: only %d overlapping users", src, tgt, len(overlap))
                    continue

                overlap_list = sorted(overlap)
                overlap_t = torch.tensor(overlap_list, dtype=torch.long, device=self.device)

                # Get source and target embeddings for overlapping users
                src_model = self.domain_models[src]
                tgt_model = self.domain_models[tgt]

                with torch.no_grad():
                    src_emb = src_model.user_embeddings(overlap_t)  # (N, D)
                    tgt_emb = tgt_model.user_embeddings(overlap_t)  # (N, D)

                # Train mapping: src -> tgt
                map_net = MappingNetwork(self.embedding_dim).to(self.device)
                map_opt = torch.optim.Adam(map_net.parameters(), lr=lr_map)

                logger.info("  Training mapping %s->%s: %d overlapping users", src, tgt, len(overlap))
                for epoch in range(1, epochs_map + 1):
                    map_net.train()
                    mapped = map_net(src_emb)
                    loss = F.mse_loss(mapped, tgt_emb)
                    map_opt.zero_grad()
                    loss.backward()
                    map_opt.step()

                self.mapping_nets[f"{src}->{tgt}"] = map_net

                # Train reverse mapping: tgt -> src
                rev_net = MappingNetwork(self.embedding_dim).to(self.device)
                rev_opt = torch.optim.Adam(rev_net.parameters(), lr=lr_map)

                logger.info("  Training mapping %s->%s: %d overlapping users", tgt, src, len(overlap))
                for epoch in range(1, epochs_map + 1):
                    rev_net.train()
                    mapped = rev_net(tgt_emb)
                    loss = F.mse_loss(mapped, src_emb)
                    rev_opt.zero_grad()
                    loss.backward()
                    rev_opt.step()

                self.mapping_nets[f"{tgt}->{src}"] = rev_net

        self._refresh_embeddings()
        avg_loss = sum(domain_losses.values()) / max(len(domain_losses), 1)
        self.training_losses = [avg_loss]
        logger.info("EMCDR training complete.")
        return {"final_loss": avg_loss}

    def _refresh_embeddings(self) -> None:
        """Build unified user/item embeddings by averaging domain + mapped embeddings."""
        user_embs = []
        item_embs = []

        for domain in self.domains:
            model = self.domain_models[domain]
            model.eval()
            with torch.no_grad():
                user_embs.append(model.user_embeddings.weight.cpu().numpy())
                item_embs.append(model.item_embeddings.weight.cpu().numpy())

        # For each domain pair with a mapping, add mapped embeddings
        for key, map_net in self.mapping_nets.items():
            src, tgt = key.split("->")
            src_model = self.domain_models[src]
            map_net.eval()
            with torch.no_grad():
                src_user = src_model.user_embeddings.weight.to(self.device)
                mapped = map_net(src_user).cpu().numpy()
                user_embs.append(mapped)

        # Average all user embeddings (native + mapped)
        self._user_emb_cache = np.mean(user_embs, axis=0).astype(np.float32)
        # Average all item embeddings across domains
        self._item_emb_cache = np.mean(item_embs, axis=0).astype(np.float32)

    def get_user_embeddings(self) -> np.ndarray:
        assert self._user_emb_cache is not None
        return self._user_emb_cache

    def get_item_embeddings(self) -> np.ndarray:
        assert self._item_emb_cache is not None
        return self._item_emb_cache

    def predict(self, user_idx: int, item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        """Use full EMCDR models for better predictions."""
        if item_indices is None:
            # Predict for all items using ensemble of domain models
            item_tensor = torch.arange(self.num_items, dtype=torch.long, device=self.device)
            scores = torch.zeros(self.num_items, device=self.device)
            
            for domain in self.domains:
                model = self.domain_models[domain]
                model.eval()
                with torch.no_grad():
                    user_tensor = torch.tensor([user_idx] * self.num_items, dtype=torch.long, device=self.device)
                    domain_scores = model(user_tensor, item_tensor)
                    scores += domain_scores
            
            scores = scores / len(self.domains)
            return scores.cpu().numpy()
        else:
            # Predict for specific items
            item_tensor = torch.tensor(item_indices, dtype=torch.long, device=self.device)
            scores = torch.zeros(len(item_indices), device=self.device)
            
            for domain in self.domains:
                model = self.domain_models[domain]
                model.eval()
                with torch.no_grad():
                    user_tensor = torch.tensor([user_idx] * len(item_indices), dtype=torch.long, device=self.device)
                    domain_scores = model(user_tensor, item_tensor)
                    scores += domain_scores
            
            scores = scores / len(self.domains)
            return scores.cpu().numpy()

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
        for domain, model in self.domain_models.items():
            torch.save(model.state_dict(), path / f"emcdr_mf_{domain}.pt")
        for key, net in self.mapping_nets.items():
            safe_key = key.replace("->", "_to_")
            torch.save(net.state_dict(), path / f"emcdr_map_{safe_key}.pt")
        with open(path / "emcdr_meta.json", "w") as f:
            json.dump({
                "num_users": self.num_users,
                "num_items": self.num_items,
                "embedding_dim": self.embedding_dim,
                "domains": self.domains,
                "mapping_keys": list(self.mapping_nets.keys()),
            }, f, indent=2)

    def load(self, path: Path) -> None:
        path = Path(path)
        with open(path / "emcdr_meta.json") as f:
            meta = json.load(f)
        self.domains = meta["domains"]
        for domain in self.domains:
            model = DomainMF(meta["num_users"], meta["num_items"], meta["embedding_dim"]).to(self.device)
            model.load_state_dict(torch.load(path / f"emcdr_mf_{domain}.pt", weights_only=True, map_location=self.device))
            self.domain_models[domain] = model
        for key in meta["mapping_keys"]:
            safe_key = key.replace("->", "_to_")
            net = MappingNetwork(meta["embedding_dim"]).to(self.device)
            net.load_state_dict(torch.load(path / f"emcdr_map_{safe_key}.pt", weights_only=True, map_location=self.device))
            self.mapping_nets[key] = net
        self._refresh_embeddings()
