"""SSCDR — Semi-Supervised Cross-Domain Recommendation.

Extends EMCDR with a 4th training phase that uses the learned mapping to
generate pseudo target-domain embeddings for non-overlap source users, then
fine-tunes via consistency regularisation.

Training phases:
  SOURCE  (20 epochs) — train source MF on movie interactions
  TARGET  (20 epochs) — train target MF on overlap-user game interactions
  OVERLAP (10 epochs) — train mapping MLP (source_emb → target_emb) on overlap users
  SEMI    (10 epochs) — consistency fine-tuning:
                         for all source-having users (not just overlap),
                         minimise ||target_emb[u] - mapping(source_emb[u]).detach()||²
                         This anchors non-overlap target rows to the source signal
                         without requiring game interaction labels.

Why this helps low-overlap scenarios:
  - EMCDR's mapping is trained on ~9K overlap users (5.9% of game users)
  - The other 150K source-having users get mapping(source_emb) at inference,
    but their target rows were never trained → noisy dot products with item embs
  - SEMI phase forces target_emb to align with mapping output for ALL source users,
    making the embedding space coherent for cold-start inference
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

from ml.models._cdr_base import fit_cdr

logger = logging.getLogger(__name__)


class SSCDRWrapper:
    """SSCDR wrapper. Source = movies, target = games."""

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

    def fit(self, ratings, user_to_idx, item_to_idx,
            epochs: int = 20, lr: float = 0.001, reg_lambda: float = 1e-4,
            batch_size: int = 4096, positive_threshold: float = 3.5,
            source_domain: str = "movie", target_domain: str = "game",
            semi_epochs: int = 10, semi_lr: float = 0.001,
            model_hyperparams: Optional[dict[str, Any]] = None,
            ) -> dict[str, float]:
        import time
        t0 = time.time()

        extra: dict[str, Any] = {
            "train_epochs": ["SOURCE:20", "TARGET:20", "OVERLAP:10"],
            "latent_factor_model": "MF",
            "source_embedding_size": self.embedding_dim,
            "target_embedding_size": self.embedding_dim,
            "reg_weight": reg_lambda,
            "mapping_function": "mlp",
            "mlp_hidden_size": [self.embedding_dim],
        }
        if model_hyperparams:
            extra.update(model_hyperparams)

        logger.info("SSCDR phase 1-3: SOURCE + TARGET + OVERLAP training…")
        self._model, self._rb_users, self._rb_items = fit_cdr(
            "EMCDR",
            extra,
            ratings, user_to_idx, item_to_idx,
            epochs, lr, reg_lambda, batch_size, positive_threshold,
            source_domain=source_domain, target_domain=target_domain,
        )
        self._model.eval()

        logger.info("SSCDR phase 4: semi-supervised consistency fine-tuning (%d epochs)…", semi_epochs)
        self._semi_supervised_finetune(semi_epochs, semi_lr, reg_lambda)

        self._precompute_embeddings()
        train_time = time.time() - t0
        logger.info("SSCDR trained in %.1fs", train_time)
        return {"train_time": train_time}

    def _semi_supervised_finetune(self, epochs: int, lr: float, reg_lambda: float) -> None:
        """Phase 4: consistency fine-tuning for non-overlap source users.

        For each source-having user u:
            pseudo_tgt = mapping(source_emb[u]).detach()   ← fixed pseudo-label
            loss = ||target_emb[u] - pseudo_tgt||²  +  reg * ||target_emb[u]||²

        Only target_user_embedding is updated (source_emb and mapping are frozen).
        This anchors non-trained target rows to the cross-domain signal.
        """
        model = self._model
        model.train()

        overlap_n = int(model.overlapped_num_users)
        target_n = int(model.target_num_users)
        total_n = int(model.total_num_users)

        # Identify non-overlap source users (those with valid source embeddings
        # but not in the overlap set). In RecBole-CDR: source-only users have
        # indices in [target_num_users, total_num_users).
        # We also include overlap users so they stay consistent.
        # Exclude target-only users (indices [overlap_n, target_n)) since they
        # have no source signal to transfer from.
        source_user_ids = torch.cat([
            torch.arange(0, overlap_n),                     # overlap users
            torch.arange(target_n, total_n),                # source-only users
        ])

        if len(source_user_ids) == 0:
            logger.warning("No source users found for SEMI phase; skipping.")
            return

        logger.info(
            "SEMI: %d source users (overlap=%d + source-only=%d); "
            "fine-tuning target_user_embedding for %d epochs",
            len(source_user_ids), overlap_n, total_n - target_n, epochs,
        )

        # Freeze everything except target_user_embedding
        for name, param in model.named_parameters():
            param.requires_grad = (name == "target_user_embedding.weight")

        optimizer = torch.optim.Adam(
            [model.target_user_embedding.weight], lr=lr, weight_decay=0.0
        )
        mse = nn.MSELoss()
        reg_loss = nn.MSELoss()  # used for L2 via ||emb||² = MSE(emb, zeros)

        batch_size = 4096
        n = len(source_user_ids)

        with torch.no_grad():
            # Pre-compute pseudo-labels (fixed throughout SEMI training)
            src_embs = model.source_user_embedding(source_user_ids)  # (n, src_dim)
            pseudo_targets = model.mapping(src_embs).detach()        # (n, tgt_dim)

        for epoch in range(epochs):
            perm = torch.randperm(n)
            total_loss = 0.0
            n_batches = 0

            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                user_ids = source_user_ids[idx]
                pseudo_tgt = pseudo_targets[idx]

                tgt_emb = model.target_user_embedding(user_ids)

                consistency = mse(tgt_emb, pseudo_tgt)
                reg = reg_lambda * (tgt_emb ** 2).mean()
                loss = consistency + reg

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1

            logger.info("SEMI epoch %d/%d loss=%.4f", epoch + 1, epochs, total_loss / max(n_batches, 1))

        # Restore all params to requires_grad=True for clean state
        for param in model.parameters():
            param.requires_grad = True

        model.eval()

    def _precompute_embeddings(self) -> None:
        """Pre-compute user/item embeddings using EMCDR's inference logic."""
        model = self._model
        overlap_n = model.overlapped_num_users
        target_n = model.target_num_users

        with torch.no_grad():
            src_emb = model.source_user_embedding.weight.cpu()
            tgt_emb = model.target_user_embedding.weight.cpu()
            mapped = model.mapping(src_emb)

            # overlap → mapping(src); target-only → target; source-only → mapping(src)
            all_user_emb = mapped.clone()
            all_user_emb[overlap_n:target_n] = tgt_emb[overlap_n:target_n]

            tgt_item_emb = model.target_item_embedding.weight[:target_n].cpu()

        all_user_np = all_user_emb.detach().numpy()
        tgt_item_np = tgt_item_emb.detach().numpy()

        n_users = len(self._rb_users)
        n_items = len(self._rb_items)
        emb_dim = all_user_np.shape[1]

        self.user_embeddings = np.zeros((n_users, emb_dim), dtype=np.float32)
        self.item_embeddings = np.zeros((n_items, emb_dim), dtype=np.float32)

        for our_idx, rb_u in enumerate(self._rb_users):
            if rb_u != 0:
                self.user_embeddings[our_idx] = all_user_np[rb_u]

        target_n_int = int(target_n)
        for our_idx, rb_i in enumerate(self._rb_items):
            if rb_i != 0 and rb_i < target_n_int:
                self.item_embeddings[our_idx] = tgt_item_np[rb_i]

        self._valid_items = self._rb_items != 0
        self._valid_users = self._rb_users != 0

        n_valid_u = self._valid_users.sum()
        n_valid_i = self._valid_items.sum()
        logger.info("SSCDR user mapping: %d/%d valid; item mapping: %d/%d valid",
                    n_valid_u, n_users, n_valid_i, n_items)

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
