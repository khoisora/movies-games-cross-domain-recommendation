"""Tests for PyTorch dataset implementations."""

import numpy as np
import pytest

from ml.data.dataset import EmbeddingLookupDataset, InteractionDataset


class TestInteractionDataset:
    def test_length(self):
        ds = InteractionDataset(
            user_ids=np.array([0, 1, 2]),
            item_ids=np.array([0, 1, 2]),
            ratings=np.array([5.0, 4.0, 3.0]),
            num_items=10,
            num_negatives=3,
        )
        assert len(ds) == 3

    def test_getitem_keys(self):
        ds = InteractionDataset(
            user_ids=np.array([0, 1]),
            item_ids=np.array([0, 1]),
            ratings=np.array([5.0, 4.0]),
            num_items=10,
            num_negatives=2,
        )
        sample = ds[0]
        assert "user_id" in sample
        assert "pos_item_id" in sample
        assert "neg_item_ids" in sample
        assert "rating" in sample
        assert "label" in sample

    def test_negative_count(self):
        ds = InteractionDataset(
            user_ids=np.array([0]),
            item_ids=np.array([0]),
            ratings=np.array([5.0]),
            num_items=100,
            num_negatives=7,
        )
        sample = ds[0]
        assert sample["neg_item_ids"].shape == (7,)

    def test_label_threshold(self):
        ds = InteractionDataset(
            user_ids=np.array([0, 1]),
            item_ids=np.array([0, 1]),
            ratings=np.array([5.0, 2.0]),
            num_items=10,
            positive_threshold=3.5,
        )
        assert ds[0]["label"].item() == 1.0
        assert ds[1]["label"].item() == 0.0


class TestEmbeddingLookupDataset:
    def test_length_and_shapes(self):
        ds = EmbeddingLookupDataset(
            user_ids=np.array([0, 1, 2]),
            item_ids=np.array([0, 1, 2]),
            labels=np.array([1.0, 0.0, 1.0]),
            user_embeddings=np.random.randn(3, 8).astype(np.float32),
            item_embeddings=np.random.randn(3, 8).astype(np.float32),
        )
        assert len(ds) == 3
        sample = ds[0]
        assert sample["user_embedding"].shape == (8,)
        assert sample["item_embedding"].shape == (8,)
        assert sample["label"].ndim == 0
