"""PTUPCDR – Personalized Transfer of User Preferences for CDR.

Simplified implementation inspired by:
  "Personalized Transfer of User Preferences for Cross-domain Recommendation"
  Yiqing Wu et al., WSDM 2022.

Key idea vs EMCDR:
  EMCDR:   mapping = global_MLP(source_user_embedding[u])
  PTUPCDR: mapping = hypernetwork(preference_u)
             where preference_u = mean(source_item_emb[user u's rated movies])

Using each user's item-derived preference (not just their learnt user-embedding)
produces a richer, more personalized input to the mapping function, especially
for cold-start users whose user-emb is random/uninformative.

For few-shot users (k≥1 game interactions in training):
  final_emb = source_weight * mapped_pref + (1 - source_weight) * target_emb
  source_weight = 1 / (1 + k)   → decays as game evidence grows
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

from ml.models._cdr_base import fit_cdr

logger = logging.getLogger(__name__)


class _HyperMapper(nn.Module):
    """Mixture-of-experts mapping: preference → target embedding space.

    K expert matrices W_k are linearly combined with user-specific gate weights
    derived from the preference vector.  Output = (sum_k gate_k * W_k) @ pref + bias.
    """

    def __init__(self, d: int, n_experts: int = 8) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(d, d * 2), nn.ReLU(),
            nn.Linear(d * 2, n_experts),
        )
        # Expert weight matrices: each (d_out, d_in) = (d, d)
        self.experts = nn.Parameter(torch.randn(n_experts, d, d) * (1.0 / (d ** 0.5)))
        self.bias = nn.Linear(d, d, bias=True)

    def forward(self, pref: torch.Tensor) -> torch.Tensor:
        """pref: (B, d) → target_emb: (B, d)."""
        gate_w = torch.softmax(self.gate(pref), dim=-1)          # (B, K)
        F = torch.einsum("bk,kij->bij", gate_w, self.experts)    # (B, d, d)
        mapped = torch.bmm(F, pref.unsqueeze(-1)).squeeze(-1)     # (B, d)
        return mapped + self.bias(pref)


class PTUPCDRWrapper:
    """PTUPCDR wrapper. Source = movies, target = games."""

    def __init__(self, num_users: int, num_items: int,
                 embedding_dim: int = 64, device: str = "cpu") -> None:
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.device = device
        self._model = None
        self._rb_users: np.ndarray | None = None
        self._rb_items: np.ndarray | None = None
        self._valid_items: np.ndarray | None = None
        self._valid_users: np.ndarray | None = None
        self.user_embeddings: np.ndarray | None = None
        self.item_embeddings: np.ndarray | None = None

    def fit(
        self,
        ratings,
        user_to_idx: dict,
        item_to_idx: dict,
        epochs: int = 20,
        lr: float = 0.001,
        reg_lambda: float = 1e-4,
        batch_size: int = 4096,
        positive_threshold: float = 3.5,
        source_domain: str = "movie",
        target_domain: str = "game",
        meta_epochs: int = 30,
        meta_lr: float = 0.001,
        n_experts: int = 8,
        model_hyperparams: Optional[dict[str, Any]] = None,
    ) -> dict[str, float]:
        import time
        t0 = time.time()

        # ── Phase 1+2: Train source + target MF (skip OVERLAP mapping) ───
        extra: dict[str, Any] = {
            "train_epochs": [f"SOURCE:{epochs}", f"TARGET:{epochs}"],
            "latent_factor_model": "MF",
            "source_embedding_size": self.embedding_dim,
            "target_embedding_size": self.embedding_dim,
            "reg_weight": reg_lambda,
            "mapping_function": "mlp",
            "mlp_hidden_size": [self.embedding_dim],
        }
        if model_hyperparams:
            extra.update(model_hyperparams)

        self._model, self._rb_users, self._rb_items = fit_cdr(
            "EMCDR", extra,
            ratings, user_to_idx, item_to_idx,
            epochs, lr, reg_lambda, batch_size, positive_threshold,
            source_domain=source_domain, target_domain=target_domain,
        )
        logger.info("PTUPCDR: source+target MF done in %.1fs", time.time() - t0)

        # ── Phase 3: Compute per-user preference representations ──────────
        # preference_u = mean(source_item_emb[movies user rated])
        model = self._model
        model.eval()
        with torch.no_grad():
            src_item_emb_all = model.source_item_embedding.weight.cpu()  # (total_items, d)
            src_user_emb_all = model.source_user_embedding.weight.cpu()  # (total_users, d)
            tgt_user_emb_all = model.target_user_embedding.weight.cpu()  # (total_users, d)
            tgt_item_emb_all = model.target_item_embedding.weight.cpu()  # (total_items, d)

        d = self.embedding_dim
        overlap_n  = int(model.overlapped_num_users)
        target_n   = int(model.target_num_users)

        # Build source item embedding lookup in our item index space
        rb_items = self._rb_items  # our_idx → rb_idx
        src_item_np = src_item_emb_all.detach().numpy()  # (total_rb_items, d)

        # Map our item indices to source embeddings
        src_item_our = np.zeros((len(item_to_idx), d), dtype=np.float32)
        for our_i, rb_i in enumerate(rb_items):
            if rb_i > 0 and rb_i < src_item_np.shape[0]:
                src_item_our[our_i] = src_item_np[rb_i]

        # Per-user preference: aggregate over rated source-domain items
        from ml.models.id_utils import normalize_id
        src_ratings = ratings[ratings["domain"] == source_domain].copy()
        src_ratings["_uid"] = src_ratings["user_id"].map(
            lambda x: user_to_idx.get(normalize_id(x))
        )
        src_ratings["_iid"] = src_ratings["item_id"].map(
            lambda x: item_to_idx.get(normalize_id(x))
        )
        src_ratings = src_ratings.dropna(subset=["_uid", "_iid"])
        src_ratings["_uid"] = src_ratings["_uid"].astype(int)
        src_ratings["_iid"] = src_ratings["_iid"].astype(int)

        # Count game training interactions per user for blend weight
        tgt_ratings = ratings[ratings["domain"] == target_domain].copy()
        tgt_ratings["_uid"] = tgt_ratings["user_id"].map(
            lambda x: user_to_idx.get(normalize_id(x))
        )
        tgt_ratings = tgt_ratings.dropna(subset=["_uid"])
        tgt_ratings["_uid"] = tgt_ratings["_uid"].astype(int)
        game_counts = tgt_ratings.groupby("_uid").size().to_dict()  # our_idx → count

        n_users = len(user_to_idx)
        pref_np = np.zeros((n_users, d), dtype=np.float32)
        for uid_idx, grp in src_ratings.groupby("_uid"):
            iids = grp["_iid"].values
            valid_embs = src_item_our[iids]
            norms = np.linalg.norm(valid_embs, axis=1, keepdims=True)
            valid_mask = norms.squeeze() > 1e-8
            if valid_mask.any():
                pref_np[uid_idx] = valid_embs[valid_mask].mean(axis=0)
            else:
                # Fall back to source user embedding if no item embs available
                rb_u = self._rb_users[uid_idx]
                if rb_u > 0:
                    pref_np[uid_idx] = src_user_emb_all[rb_u].detach().numpy()

        logger.info("PTUPCDR: preference vectors computed (%.1fs)", time.time() - t0)

        # ── Phase 4: Train HyperMapper on overlap users ───────────────────
        # Overlap users: rb_u ∈ [1, overlap_n) — have both source and target embeddings
        rb_users_arr = self._rb_users
        overlap_mask = (rb_users_arr > 0) & (rb_users_arr < overlap_n)
        overlap_our_indices = np.where(overlap_mask)[0]

        if len(overlap_our_indices) == 0:
            logger.warning("No overlap users found — PTUPCDR degrades to preference-mean scoring")
        else:
            pref_tensor = torch.tensor(pref_np[overlap_our_indices], dtype=torch.float32)
            rb_ov = rb_users_arr[overlap_our_indices]
            tgt_emb_tensor = torch.tensor(
                tgt_user_emb_all[rb_ov].detach().numpy(), dtype=torch.float32
            )

            mapper = _HyperMapper(d=d, n_experts=n_experts)
            optimizer = torch.optim.Adam(mapper.parameters(), lr=meta_lr, weight_decay=1e-5)
            bs = min(512, len(overlap_our_indices))

            for ep in range(meta_epochs):
                perm = torch.randperm(len(overlap_our_indices))
                total_loss = 0.0
                n_batches = 0
                for start in range(0, len(overlap_our_indices), bs):
                    idx = perm[start:start + bs]
                    pred = mapper(pref_tensor[idx])
                    loss = nn.functional.mse_loss(pred, tgt_emb_tensor[idx])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                    n_batches += 1
                if (ep + 1) % 10 == 0:
                    logger.info("  HyperMapper epoch %d/%d  loss=%.4f",
                                ep + 1, meta_epochs, total_loss / max(n_batches, 1))

            logger.info("PTUPCDR: HyperMapper trained in %.1fs", time.time() - t0)

        # ── Phase 5: Precompute user embeddings ───────────────────────────
        # For ALL users: mapped = HyperMapper(pref)
        # For few-shot users (k game training interactions):
        #   blend mapped with their target embedding
        #   source_weight = 1/(1+k): full mapping at k=0, fades as k grows
        mapper.eval()
        with torch.no_grad():
            all_pref = torch.tensor(pref_np, dtype=torch.float32)
            batch_size_infer = 1024
            mapped_all = []
            for start in range(0, n_users, batch_size_infer):
                batch = all_pref[start:start + batch_size_infer]
                mapped_all.append(mapper(batch).detach().numpy())
            mapped_np = np.concatenate(mapped_all, axis=0)  # (n_users, d)

        # Build final user embeddings with blending
        tgt_user_np = tgt_user_emb_all.detach().numpy()
        final_user_emb = np.zeros((n_users, d), dtype=np.float32)
        for our_idx in range(n_users):
            rb_u = rb_users_arr[our_idx]
            if rb_u == 0:
                # Unknown user
                final_user_emb[our_idx] = 0.0
                continue
            mapped = mapped_np[our_idx]
            k = game_counts.get(our_idx, 0)
            if k == 0 or rb_u >= target_n:
                # Cold-start: pure mapped preference
                final_user_emb[our_idx] = mapped
            else:
                # Few-shot or warm: blend mapped with target embedding
                src_weight = 1.0 / (1.0 + k)
                tgt_emb = tgt_user_np[rb_u]
                final_user_emb[our_idx] = src_weight * mapped + (1 - src_weight) * tgt_emb

        # Target item embeddings (game items only)
        tgt_item_np = tgt_item_emb_all.detach().numpy()
        final_item_emb = np.zeros((len(item_to_idx), d), dtype=np.float32)
        valid_items_mask = np.zeros(len(item_to_idx), dtype=bool)
        for our_i, rb_i in enumerate(rb_items):
            if rb_i > 0 and rb_i < target_n:
                final_item_emb[our_i] = tgt_item_np[rb_i]
                valid_items_mask[our_i] = True

        self.user_embeddings = final_user_emb
        self.item_embeddings = final_item_emb
        self._valid_items = valid_items_mask
        # Valid users: rb_u != 0 AND have non-zero preference
        valid_users_mask = np.zeros(n_users, dtype=bool)
        pref_norms = np.linalg.norm(pref_np, axis=1)
        for our_idx in range(n_users):
            if rb_users_arr[our_idx] != 0 and pref_norms[our_idx] > 1e-8:
                valid_users_mask[our_idx] = True
        self._valid_users = valid_users_mask

        n_valid_u = valid_users_mask.sum()
        n_valid_i = valid_items_mask.sum()
        logger.info(
            "PTUPCDR ready: %d/%d users valid, %d/%d items valid, total %.1fs",
            n_valid_u, n_users, n_valid_i, len(item_to_idx), time.time() - t0,
        )
        return {"train_time": time.time() - t0}

    def predict(self, user_idx: int,
                item_indices: Optional[np.ndarray] = None) -> np.ndarray:
        if self.user_embeddings is None:
            raise ValueError("Model not trained yet")
        if not self._valid_users[user_idx]:
            n = self.num_items if item_indices is None else len(item_indices)
            return np.full(n, -np.inf, dtype=np.float64)

        user_emb = self.user_embeddings[user_idx]
        items = self.item_embeddings if item_indices is None else self.item_embeddings[item_indices]
        scores = (items @ user_emb).astype(np.float64)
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
