"""In-memory artifact store for the demo portal.

Loads all precomputed numpy arrays, JSON metadata, and mappings into memory
on startup. No database required — everything is served from artifacts/demo/.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

DEMO_DIR = Path(__file__).resolve().parent.parent.parent / "artifacts" / "demo"

# Runtime blocklist keywords — items matching these in title are hidden from recommendations
_BLOCK_KEYWORDS = [
    "500gb console", "1tb console", "console [old", "console [new",
    "[digital code]", "digital code]", "gift card", "membership [digital",
    "membership [online", "playstation plus", "ps plus", "xbox live gold",
    "xbox game pass", "psn card", "eshop card", "nintendo eshop",
    "xbox gift", "store credit", "month membership",
    "ps4 console", "ps5 console", "xbox one console", "xbox one s ",
    "xbox one x ", "xbox series", "nintendo switch console",
    "playstation 4 pro console", "playstation vr",
]


class DemoStore:
    """Singleton in-memory store for all demo artifacts."""

    _instance: Optional["DemoStore"] = None

    def __init__(self) -> None:
        self.loaded = False

    @classmethod
    def get(cls) -> "DemoStore":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def load(self) -> None:
        if self.loaded:
            return
        logger.info("Loading demo artifacts from %s", DEMO_DIR)

        # Mappings
        self.user_to_idx: dict[str, int] = json.loads((DEMO_DIR / "user_to_idx.json").read_text())
        self.item_to_idx: dict[str, int] = json.loads((DEMO_DIR / "item_to_idx.json").read_text())
        self.idx_to_item: dict[int, str] = {int(k): v for k, v in json.loads((DEMO_DIR / "idx_to_item.json").read_text()).items()}
        self.idx_to_user: dict[int, str] = {v: k for k, v in self.user_to_idx.items()}

        # Item catalogue (list of dicts, indexed by item_to_idx order)
        self.items_list: list[dict] = json.loads((DEMO_DIR / "items.json").read_text())
        self.items_by_idx: dict[int, dict] = {c["idx"]: c for c in self.items_list}
        self.items_by_ext: dict[str, dict] = {c["external_id"]: c for c in self.items_list}

        # Sample users
        self.sample_users: list[dict] = json.loads((DEMO_DIR / "users.json").read_text())
        self.sample_users_by_id: dict[int, dict] = {u["id"]: u for u in self.sample_users}

        # LightGCN embeddings
        self.lgcn_user: np.ndarray = np.load(DEMO_DIR / "lightgcn_user.npy")
        self.lgcn_item: np.ndarray = np.load(DEMO_DIR / "lightgcn_item.npy")

        # MF embeddings (mutable — updated on new ratings)
        self.mf_user: np.ndarray = np.load(DEMO_DIR / "mf_user.npy").copy()
        self.mf_item: np.ndarray = np.load(DEMO_DIR / "mf_item.npy").copy()
        self.mf_user_bias: np.ndarray = np.load(DEMO_DIR / "mf_user_bias.npy").copy()
        self.mf_item_bias: np.ndarray = np.load(DEMO_DIR / "mf_item_bias.npy").copy()
        self.mf_global_bias: float = float(np.load(DEMO_DIR / "mf_global_bias.npy"))

        # Content embeddings
        self.content_emb: np.ndarray = np.load(DEMO_DIR / "content_emb.npy")

        # Precomputed content similarity graph
        self.content_sim_indices: np.ndarray = np.load(DEMO_DIR / "content_sim_indices.npy")
        self.content_sim_scores: np.ndarray = np.load(DEMO_DIR / "content_sim_scores.npy")

        # Feature-Enhanced MF embeddings (optional)
        self.feat_mf_user: Optional[np.ndarray] = None
        self.feat_mf_item: Optional[np.ndarray] = None
        if (DEMO_DIR / "feat_mf_user.npy").exists():
            self.feat_mf_user = np.load(DEMO_DIR / "feat_mf_user.npy")
            self.feat_mf_item = np.load(DEMO_DIR / "feat_mf_item.npy")
            logger.info("Loaded Feature-Enhanced MF embeddings")

        # Conditional Multi-VAE embeddings (optional)
        self.cond_vae_user: Optional[np.ndarray] = None
        self.cond_vae_item: Optional[np.ndarray] = None
        if (DEMO_DIR / "cond_vae_user.npy").exists():
            self.cond_vae_user = np.load(DEMO_DIR / "cond_vae_user.npy")
            self.cond_vae_item = np.load(DEMO_DIR / "cond_vae_item.npy")
            logger.info("Loaded Conditional Multi-VAE embeddings")

        # Cross-Domain Transfer MF embeddings (optional)
        self.cd_transfer_user: Optional[np.ndarray] = None
        self.cd_transfer_item: Optional[np.ndarray] = None
        if (DEMO_DIR / "cd_transfer_user.npy").exists():
            self.cd_transfer_user = np.load(DEMO_DIR / "cd_transfer_user.npy")
            self.cd_transfer_item = np.load(DEMO_DIR / "cd_transfer_item.npy")
            logger.info("Loaded Cross-Domain Transfer MF embeddings")

        # Multi-Task MF embeddings (optional)
        self.mt_mf_user: Optional[np.ndarray] = None
        self.mt_mf_item: Optional[np.ndarray] = None
        if (DEMO_DIR / "mt_mf_user.npy").exists():
            self.mt_mf_user = np.load(DEMO_DIR / "mt_mf_user.npy")
            self.mt_mf_item = np.load(DEMO_DIR / "mt_mf_item.npy")
            logger.info("Loaded Multi-Task MF embeddings")

        # LNAHGN embeddings (optional)
        self.lnahgn_user: Optional[np.ndarray] = None
        self.lnahgn_item: Optional[np.ndarray] = None
        if (DEMO_DIR / "lnahgn_user.npy").exists():
            self.lnahgn_user = np.load(DEMO_DIR / "lnahgn_user.npy")
            self.lnahgn_item = np.load(DEMO_DIR / "lnahgn_item.npy")
            logger.info("Loaded LNAHGN embeddings")

        # Train interactions (for building per-user history)
        raw_interactions: list[dict] = json.loads((DEMO_DIR / "train_interactions.json").read_text())
        self.user_ratings: dict[str, list[dict]] = {}
        for r in raw_interactions:
            uid = r["user_external_id"]
            self.user_ratings.setdefault(uid, []).append(r)

        self.num_users = self.lgcn_user.shape[0]
        self.num_items = self.lgcn_item.shape[0]

        # Build runtime blocklist
        self.blocked_indices: set[int] = set()
        for item in self.items_list:
            t = item.get("title", "").lower()
            if item.get("domain") == "game":
                if any(kw in t for kw in _BLOCK_KEYWORDS):
                    self.blocked_indices.add(item["idx"])
        if self.blocked_indices:
            logger.info("Runtime blocklist: %d items blocked", len(self.blocked_indices))

        self.loaded = True

        logger.info(
            "Demo store loaded: %d users, %d items, lgcn=%s, mf=%s, content=%s",
            self.num_users, self.num_items,
            self.lgcn_user.shape, self.mf_user.shape, self.content_emb.shape,
        )

    # ── Convenience helpers ─────────────────────────────────────────────

    def get_user_rated_items(self, user_ext_id: str) -> list[dict]:
        """Return list of {item_external_id, rating} for a user."""
        return self.user_ratings.get(user_ext_id, [])

    def get_user_rated_item_indices(self, user_ext_id: str) -> set[int]:
        """Return set of item indices the user has rated."""
        indices = set()
        for r in self.user_ratings.get(user_ext_id, []):
            idx = self.item_to_idx.get(r["item_external_id"])
            if idx is not None:
                indices.add(idx)
        return indices

    def get_recent_liked_items(self, user_ext_id: str, n: int = 10, threshold: float = 3.5) -> list[tuple[int, float]]:
        """Return (item_idx, rating) for recently liked items."""
        ratings = self.user_ratings.get(user_ext_id, [])
        liked = [(self.item_to_idx[r["item_external_id"]], r["rating"])
                 for r in ratings
                 if r["rating"] >= threshold and r["item_external_id"] in self.item_to_idx]
        # Return most recent n
        return liked[-n:]

    def add_rating(self, user_ext_id: str, item_ext_id: str, rating: float) -> None:
        """Add or update a rating in the in-memory store and update MF embeddings."""
        ratings = self.user_ratings.setdefault(user_ext_id, [])
        # Update existing rating if present
        for r in ratings:
            if r["item_external_id"] == item_ext_id:
                r["rating"] = rating
                break
        else:
            ratings.append({
                "user_external_id": user_ext_id,
                "item_external_id": item_ext_id,
                "rating": rating,
            })
        # Online MF update (SGD step)
        user_idx = self.user_to_idx.get(user_ext_id)
        item_idx = self.item_to_idx.get(item_ext_id)
        if user_idx is not None and item_idx is not None:
            self._online_mf_update(user_idx, item_idx, rating)

    def _online_mf_update(self, user_idx: int, item_idx: int, rating: float, lr: float = 0.01, reg: float = 0.001) -> None:
        """Single SGD step to update MF user embedding for new rating."""
        u = self.mf_user[user_idx]
        v = self.mf_item[item_idx]
        pred = u @ v + self.mf_user_bias[user_idx] + self.mf_item_bias[item_idx] + self.mf_global_bias
        err = rating - pred
        # Update user embedding and bias
        self.mf_user[user_idx] += lr * (err * v - reg * u)
        self.mf_user_bias[user_idx] += lr * (err - reg * self.mf_user_bias[user_idx])

    def search_items(self, query: str, limit: int = 20) -> list[dict]:
        """Simple substring search over item titles."""
        q = query.lower()
        results = []
        for item in self.items_list:
            if q in item["title"].lower():
                results.append(item)
                if len(results) >= limit:
                    break
        return results
