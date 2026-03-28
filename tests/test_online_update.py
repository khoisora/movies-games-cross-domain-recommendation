"""Tests for the online user embedding update service."""

import numpy as np
import pytest

from backend.services.online_update_service import OnlineUserUpdateService


class TestOnlineUserUpdateService:
    def setup_method(self):
        np.random.seed(42)
        self.user_embs = np.random.randn(5, 8).astype(np.float32)
        norms = np.linalg.norm(self.user_embs, axis=1, keepdims=True)
        self.user_embs = self.user_embs / norms

        self.item_embs = np.random.randn(10, 8).astype(np.float32)
        norms = np.linalg.norm(self.item_embs, axis=1, keepdims=True)
        self.item_embs = self.item_embs / norms

        self.service = OnlineUserUpdateService(
            user_embeddings=self.user_embs.copy(),
            item_embeddings=self.item_embs.copy(),
        )

    def test_positive_rating_moves_toward_item(self):
        original = self.service.user_embeddings[0].copy()
        item_emb = self.service.item_embeddings[0]

        updated = self.service.update_user_embedding(
            user_idx=0, item_idx=0, rating=5.0
        )

        # Cosine similarity with item should increase
        orig_sim = np.dot(original, item_emb)
        new_sim = np.dot(updated, item_emb)
        assert new_sim > orig_sim

    def test_negative_rating_moves_away_from_item(self):
        original = self.service.user_embeddings[0].copy()
        item_emb = self.service.item_embeddings[0]

        updated = self.service.update_user_embedding(
            user_idx=0, item_idx=0, rating=1.0
        )

        orig_sim = np.dot(original, item_emb)
        new_sim = np.dot(updated, item_emb)
        assert new_sim < orig_sim

    def test_embedding_remains_normalized(self):
        updated = self.service.update_user_embedding(
            user_idx=0, item_idx=0, rating=5.0
        )
        norm = np.linalg.norm(updated)
        assert abs(norm - 1.0) < 1e-5

    def test_recompute_from_history(self):
        embedding = self.service.recompute_from_history(
            user_idx=0,
            item_ids=[0, 1, 2],
            ratings=[5.0, 4.0, 3.0],
        )
        assert embedding.shape == (8,)
        assert abs(np.linalg.norm(embedding) - 1.0) < 1e-5

    def test_cold_user_initialization(self):
        embedding = self.service.initialize_cold_user(
            user_idx=0,
            preferred_item_ids=[0, 1, 2],
        )
        assert embedding.shape == (8,)
        assert abs(np.linalg.norm(embedding) - 1.0) < 1e-5

    def test_adaptive_learning_rate(self):
        """Multiple updates should use decreasing learning rate."""
        original = self.service.user_embeddings[0].copy()

        # First update
        self.service.update_user_embedding(0, 0, 5.0)
        first_diff = np.linalg.norm(self.service.user_embeddings[0] - original)

        # Reset and do two updates — second should change less
        self.service.user_embeddings[0] = original.copy()
        self.service._update_counts[0] = 10  # Simulate many prior updates
        self.service.update_user_embedding(0, 0, 5.0)
        second_diff = np.linalg.norm(self.service.user_embeddings[0] - original)

        assert second_diff < first_diff
