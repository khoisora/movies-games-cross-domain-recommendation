"""Tests for the recommendation explainability engine."""

import numpy as np
import pytest

from ml.explainability.explainer import ItemMeta, RecommendationExplainer


@pytest.fixture
def explainer():
    np.random.seed(42)
    embeddings = np.random.randn(5, 8).astype(np.float32)
    # Normalize
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / norms

    metadata = {
        0: ItemMeta(item_id=0, title="The Matrix", domain="movie", genres="Action, Sci-Fi"),
        1: ItemMeta(item_id=1, title="Inception", domain="movie", genres="Action, Thriller"),
        2: ItemMeta(item_id=2, title="Halo", domain="game", genres="Action, Sci-Fi", tags="fps, open-world"),
        3: ItemMeta(item_id=3, title="Portal 2", domain="game", genres="Puzzle", tags="co-op, comedy"),
        4: ItemMeta(item_id=4, title="Interstellar", domain="movie", genres="Sci-Fi, Drama"),
    }
    return RecommendationExplainer(item_embeddings=embeddings, item_metadata=metadata)


class TestExplainer:
    def test_source_interaction_explanation(self, explainer):
        results = explainer.explain_recommendation(
            recommended_item_id=4,
            user_history=[(0, 5.0), (1, 4.0), (2, 3.0)],
            top_k_reasons=3,
        )
        assert len(results) > 0
        types = [r.explanation_type for r in results]
        assert "source_interaction" in types

    def test_shared_genre_explanation(self, explainer):
        results = explainer.explain_recommendation(
            recommended_item_id=4,
            user_history=[(0, 5.0), (2, 4.0)],
            top_k_reasons=5,
        )
        types = [r.explanation_type for r in results]
        assert "shared_genre" in types

    def test_cross_domain_explanation(self, explainer):
        results = explainer.explain_recommendation(
            recommended_item_id=4,
            user_history=[(2, 5.0), (3, 4.0)],
            target_domain="movie",
            source_domain="game",
            top_k_reasons=5,
        )
        types = [r.explanation_type for r in results]
        assert "cross_domain" in types

    def test_empty_history(self, explainer):
        results = explainer.explain_recommendation(
            recommended_item_id=4,
            user_history=[],
        )
        assert isinstance(results, list)
