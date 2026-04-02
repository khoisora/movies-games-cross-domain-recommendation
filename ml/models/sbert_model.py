"""SBERT (Sentence-BERT) content-based item embedding model.

Encodes item metadata (title, domain, categories, description) using a
pre-trained sentence-transformer to produce dense semantic embeddings.
Similarity is cosine similarity (dot product of L2-normalised vectors).

User embeddings are built as the L2-normalised mean of their positively
rated items' embeddings — no model training required.
"""

from __future__ import annotations

import json
import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Text helpers ──────────────────────────────────────────────────────────────

def _parse_text_field(value: Optional[str], max_items: int = 8) -> str:
    """Parse a JSON list or plain comma string into a short readable string."""
    if not value:
        return ""
    try:
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return ", ".join(str(x).strip() for x in parsed[:max_items] if x)
    except (json.JSONDecodeError, TypeError):
        pass
    return str(value).strip()


# ── Model ─────────────────────────────────────────────────────────────────────

class SBERTModel:
    """Content-based similarity via Sentence-BERT embeddings.

    All embeddings are L2-normalised so cosine similarity reduces to dot product.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._encoder = None          # lazy-loaded on first encode call
        self.item_embeddings: Optional[np.ndarray] = None   # (num_items, dim)
        self.user_embeddings: Optional[np.ndarray] = None   # (num_users, dim)
        self.num_items: int = 0
        self.num_users: int = 0
        self.embedding_dim: int = 384  # default for all-MiniLM-L6-v2

    # ── Private helpers ───────────────────────────────────────────────────────

    def _get_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading SBERT model '%s' …", self.model_name)
            self._encoder = SentenceTransformer(self.model_name)
            self.embedding_dim = self._encoder.get_sentence_embedding_dimension()
            logger.info("SBERT embedding dim: %d", self.embedding_dim)
        return self._encoder

    def _build_item_text(self, item: dict) -> str:
        """Build a single text string from item metadata fields."""
        domain = (item.get("domain") or "").strip().capitalize()
        title  = (item.get("title")  or "").strip()
        cats   = _parse_text_field(item.get("categories"), max_items=6)
        feats  = _parse_text_field(item.get("features"),   max_items=4)
        desc   = (item.get("description") or "").strip()[:300]

        parts: list[str] = []
        if domain:
            parts.append(f"{domain}:")
        if title:
            parts.append(f"{title}.")
        if cats:
            parts.append(f"Genres: {cats}.")
        if feats:
            parts.append(f"Tags: {feats}.")
        if desc:
            parts.append(desc)
        return " ".join(parts) or title

    # ── Public API ────────────────────────────────────────────────────────────

    def encode_items(
        self,
        items: list[dict],
        item_to_idx: dict[str, int],
        batch_size: int = 64,
    ) -> None:
        """Encode item metadata → L2-normalised item embedding matrix.

        Args:
            items:        List of item dicts (must have external_id + metadata fields).
            item_to_idx:  Mapping from external_id (str) → row index (int).
            batch_size:   SBERT encoding batch size.
        """
        encoder = self._get_encoder()
        num_items = len(item_to_idx)
        self.num_items = num_items

        texts: list[str] = [""] * num_items
        n_matched = 0

        for item in items:
            ext_id = str(item.get("external_id", ""))
            idx = item_to_idx.get(ext_id)
            if idx is None:
                continue
            texts[idx] = self._build_item_text(item)
            n_matched += 1

        logger.info(
            "Encoding %d/%d items with SBERT '%s' (batch=%d)…",
            n_matched, num_items, self.model_name, batch_size,
        )

        embs = encoder.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,   # L2-normalise each vector
            convert_to_numpy=True,
        )
        self.item_embeddings = embs.astype(np.float32)
        logger.info("Item embeddings: %s", self.item_embeddings.shape)

    def compute_user_embeddings(
        self,
        ratings: pd.DataFrame,
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        positive_threshold: float = 3.5,
    ) -> None:
        """Build user embeddings as L2-normalised mean of their positive item embeddings.

        Args:
            ratings:            DataFrame with columns user_id, item_id, rating.
            user_to_idx:        user external_id → row index.
            item_to_idx:        item external_id → row index.
            positive_threshold: Minimum rating to treat as a positive interaction.
        """
        if self.item_embeddings is None:
            raise RuntimeError("Call encode_items() before compute_user_embeddings()")

        num_users = len(user_to_idx)
        self.num_users = num_users
        dim = self.item_embeddings.shape[1]
        accum = np.zeros((num_users, dim), dtype=np.float64)

        pos = ratings[ratings["rating"] >= positive_threshold]
        logger.info(
            "Building user embeddings from %d positive ratings (threshold=%.1f)…",
            len(pos), positive_threshold,
        )

        for _, row in pos.iterrows():
            u_idx = user_to_idx.get(str(row["user_id"]))
            i_idx = item_to_idx.get(str(row["item_id"]))
            if u_idx is None or i_idx is None:
                continue
            accum[u_idx] += self.item_embeddings[i_idx]

        norms = np.linalg.norm(accum, axis=1, keepdims=True)
        norms[norms == 0] = 1.0  # keep zero-vector users as zero
        self.user_embeddings = (accum / norms).astype(np.float32)
        logger.info("User embeddings: %s", self.user_embeddings.shape)

    def predict(self, user_idx: int) -> np.ndarray:
        """Return cosine-similarity scores for all items for this user."""
        if self.item_embeddings is None or self.user_embeddings is None:
            return np.zeros(self.num_items, dtype=np.float32)
        return self.item_embeddings @ self.user_embeddings[user_idx]

    def get_item_embeddings(self) -> np.ndarray:
        if self.item_embeddings is None:
            return np.zeros((self.num_items, self.embedding_dim), dtype=np.float32)
        return self.item_embeddings

    def get_user_embeddings(self) -> np.ndarray:
        if self.user_embeddings is None:
            return np.zeros((self.num_users, self.embedding_dim), dtype=np.float32)
        return self.user_embeddings
