"""Tests for item deduplication utilities."""

import pandas as pd
import pytest

from ml.data.item_dedup import (
    build_dedup_mapping,
    deduplicate_dataset,
    normalise_title,
    remap_interactions,
)


@pytest.fixture
def items_df():
    """Sample items with duplicates (DVD vs Blu-ray variants)."""
    return pd.DataFrame({
        "external_id": ["movie_1_dvd", "movie_1_bluray", "movie_2", "game_1"],
        "domain": ["movie", "movie", "movie", "game"],
        "title": ["The Matrix [DVD]", "The Matrix [Blu-ray]", "Inception", "Zelda"],
        "description": ["Neo discovers...", "Neo discovers the truth", "Dreams within dreams", "Adventure game"],
    })


@pytest.fixture
def interactions_df():
    """Sample interactions including items in items_df."""
    return pd.DataFrame({
        "user_external_id": ["u1", "u1", "u2", "u2", "u3"],
        "item_external_id": ["movie_1_dvd", "movie_2", "movie_1_bluray", "game_1", "movie_2"],
        "rating": [4.0, 5.0, 3.0, 4.5, 3.5],
        "domain": ["movie", "movie", "movie", "game", "movie"],
    })


class TestNormaliseTitle:
    def test_removes_dvd_suffix(self):
        assert normalise_title("The Matrix [DVD]", "movie") == "The Matrix"

    def test_removes_bluray_suffix(self):
        assert normalise_title("The Matrix [Blu-ray]", "movie") == "The Matrix"

    def test_removes_platform_suffix_for_games(self):
        result = normalise_title("Zelda (Nintendo Switch)", "game")
        assert "switch" not in result.lower()


class TestBuildDedupMapping:
    def test_creates_mapping_for_all_items(self, items_df):
        ext_id_remap, deduped_items = build_dedup_mapping(items_df)
        # All original IDs should be in the mapping
        assert set(ext_id_remap.keys()) == set(items_df["external_id"])

    def test_maps_variants_to_canonical(self, items_df):
        ext_id_remap, deduped_items = build_dedup_mapping(items_df)
        # Both Matrix variants should map to the same canonical ID
        assert ext_id_remap["movie_1_dvd"] == ext_id_remap["movie_1_bluray"]

    def test_deduped_items_only_has_canonical(self, items_df):
        ext_id_remap, deduped_items = build_dedup_mapping(items_df)
        # Should have 3 items: one Matrix (canonical), Inception, Zelda
        assert len(deduped_items) == 3
        # All IDs in deduped_items should be canonical (values in ext_id_remap)
        canonical_ids = set(ext_id_remap.values())
        assert set(deduped_items["external_id"]) == canonical_ids


class TestRemapInteractions:
    def test_remaps_to_canonical_ids(self, items_df, interactions_df):
        ext_id_remap, _ = build_dedup_mapping(items_df)
        remapped = remap_interactions(interactions_df, ext_id_remap)
        # All item IDs should now be canonical
        canonical_ids = set(ext_id_remap.values())
        assert set(remapped["item_external_id"]).issubset(canonical_ids)

    def test_preserves_unknown_ids(self, items_df):
        """Test that IDs not in ext_id_remap are preserved (edge case)."""
        ext_id_remap, _ = build_dedup_mapping(items_df)
        
        # Interactions with an unknown item (not in items_df)
        interactions_with_unknown = pd.DataFrame({
            "user_external_id": ["u1", "u2"],
            "item_external_id": ["movie_1_dvd", "unknown_item_xyz"],
            "rating": [4.0, 3.0],
            "domain": ["movie", "movie"],
        })
        
        remapped = remap_interactions(interactions_with_unknown, ext_id_remap)
        # The unknown item should still be there (preserved by fillna)
        assert "unknown_item_xyz" in remapped["item_external_id"].values


class TestDeduplicateDataset:
    def test_full_pipeline(self, items_df, interactions_df):
        deduped_interactions, deduped_items = deduplicate_dataset(
            interactions_df, items_df
        )
        # All interaction item IDs should exist in deduped_items
        valid_ids = set(deduped_items["external_id"])
        assert set(deduped_interactions["item_external_id"]).issubset(valid_ids)

    def test_filters_interactions_with_unknown_items(self, items_df):
        """KEY TEST: Verify that the filtering step is necessary.
        
        This tests the edge case where interactions reference items
        that don't exist in items_df at all.
        """
        # Interactions including an item NOT in items_df
        interactions_with_orphan = pd.DataFrame({
            "user_external_id": ["u1", "u2", "u3"],
            "item_external_id": ["movie_1_dvd", "orphan_item_not_in_catalog", "movie_2"],
            "rating": [4.0, 3.0, 5.0],
            "domain": ["movie", "movie", "movie"],
        })
        
        deduped_interactions, deduped_items = deduplicate_dataset(
            interactions_with_orphan, items_df
        )
        
        # The orphan item should be filtered out
        assert "orphan_item_not_in_catalog" not in deduped_interactions["item_external_id"].values
        # Valid interactions should remain
        assert len(deduped_interactions) == 2

    def test_filtering_is_necessary_for_orphan_items(self, items_df):
        """Explicitly test that without filtering, orphan items would remain."""
        # Create interactions with orphan item
        interactions_with_orphan = pd.DataFrame({
            "user_external_id": ["u1", "u2"],
            "item_external_id": ["movie_1_dvd", "orphan_item"],
            "rating": [4.0, 3.0],
            "domain": ["movie", "movie"],
        })
        
        ext_id_remap, deduped_items = build_dedup_mapping(items_df)
        remapped = remap_interactions(interactions_with_orphan, ext_id_remap)
        
        # After remap_interactions alone, orphan item is still there
        assert "orphan_item" in remapped["item_external_id"].values
        
        # But after full deduplicate_dataset, it should be filtered
        deduped_interactions, _ = deduplicate_dataset(interactions_with_orphan, items_df)
        assert "orphan_item" not in deduped_interactions["item_external_id"].values
