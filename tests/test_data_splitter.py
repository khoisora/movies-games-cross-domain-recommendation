"""Tests for data splitting utilities."""

import pandas as pd
import pytest

from ml.data.data_splitter import leave_last_out_split, random_split, temporal_split


@pytest.fixture
def interactions_df():
    return pd.DataFrame({
        "user_external_id": ["u1", "u1", "u1", "u2", "u2", "u2", "u3", "u3", "u3", "u3"],
        "item_external_id": ["i1", "i2", "i3", "i1", "i3", "i4", "i2", "i4", "i1", "i3"],
        "rating": [5.0, 4.0, 3.0, 4.0, 5.0, 2.0, 3.0, 5.0, 4.0, 1.0],
        "domain": ["movie"] * 5 + ["game"] * 5,
        "timestamp": [100, 200, 300, 150, 250, 350, 180, 280, 380, 400],
    })


class TestTemporalSplit:
    def test_sizes(self, interactions_df):
        train, val, test = temporal_split(interactions_df)
        assert len(train) + len(val) + len(test) == len(interactions_df)
        assert len(train) > 0
        assert len(val) > 0
        assert len(test) > 0

    def test_temporal_ordering(self, interactions_df):
        train, val, test = temporal_split(interactions_df)
        assert train["timestamp"].max() <= val["timestamp"].min()
        assert val["timestamp"].max() <= test["timestamp"].min()


class TestRandomSplit:
    def test_sizes(self, interactions_df):
        train, val, test = random_split(interactions_df, seed=42)
        assert len(train) + len(val) + len(test) == len(interactions_df)

    def test_no_overlap(self, interactions_df):
        train, val, test = random_split(interactions_df, seed=42)
        train_idx = set(train.index)
        val_idx = set(val.index)
        test_idx = set(test.index)
        assert len(train_idx & val_idx) == 0
        assert len(train_idx & test_idx) == 0
        assert len(val_idx & test_idx) == 0


class TestLeaveLastOutSplit:
    def test_each_user_has_test_item(self, interactions_df):
        train, val, test = leave_last_out_split(interactions_df)
        test_users = set(test["user_external_id"])
        original_users = set(interactions_df["user_external_id"])
        # All users should be in test
        assert test_users == original_users

    def test_total_preserved(self, interactions_df):
        train, val, test = leave_last_out_split(interactions_df)
        assert len(train) + len(val) + len(test) == len(interactions_df)
