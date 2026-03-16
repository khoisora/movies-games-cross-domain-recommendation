"""Recommendation explainability engine.

Provides multiple levels of explanation:
1. User-facing local explanation per recommended item
2. Graph-based contribution inspection
3. Global analysis of cross-domain transfer patterns
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ExplanationResult:
    """Container for a single recommendation explanation."""

    recommended_item_id: int
    recommended_item_title: str
    explanation_type: str  # "source_interaction", "shared_genre", "cross_domain", "popularity"
    text: str
    source_item_id: Optional[int] = None
    source_item_title: Optional[str] = None
    weight: float = 0.0


@dataclass
class ItemMeta:
    """Lightweight item metadata for explanation generation."""

    item_id: int
    title: str
    domain: str
    genres: Optional[str] = None
    tags: Optional[str] = None


class RecommendationExplainer:
    """Generates human-readable explanations for recommendations.

    Explanation strategies:
    - Source interaction: "Recommended because you liked [item]"
    - Shared metadata: "Shares genres [X, Y] with items you enjoyed"
    - Cross-domain: "Because you liked these games, here are movies"
    - Embedding similarity: identifies which past items are most similar
    """

    def __init__(
        self,
        item_embeddings: Optional[np.ndarray] = None,
        item_metadata: Optional[dict[int, ItemMeta]] = None,
    ) -> None:
        """
        Args:
            item_embeddings: Precomputed item embeddings for similarity.
            item_metadata: Mapping from item_id to ItemMeta.
        """
        self.item_embeddings = item_embeddings
        self.item_metadata = item_metadata or {}

    def explain_recommendation(
        self,
        recommended_item_id: int,
        user_history: list[tuple[int, float]],
        target_domain: Optional[str] = None,
        source_domain: Optional[str] = None,
        top_k_reasons: int = 3,
    ) -> list[ExplanationResult]:
        """Generate explanations for a single recommended item.

        Args:
            recommended_item_id: The ID of the recommended item.
            user_history: List of (item_id, rating) from user's history.
            target_domain: Domain of the recommended item.
            source_domain: Domain used as recommendation source (for cross-domain).
            top_k_reasons: Number of explanation reasons to return.

        Returns:
            List of ExplanationResult objects.
        """
        explanations: list[ExplanationResult] = []
        rec_meta = self.item_metadata.get(recommended_item_id)
        rec_title = rec_meta.title if rec_meta else f"Item {recommended_item_id}"

        # 1. Find most similar source items via embedding similarity
        if self.item_embeddings is not None and user_history:
            sim_explanations = self._explain_by_embedding_similarity(
                recommended_item_id, user_history, rec_title,
                source_domain=source_domain, top_k=top_k_reasons,
            )
            explanations.extend(sim_explanations)

        # 2. Find shared genres/tags
        if rec_meta and user_history:
            genre_explanations = self._explain_by_shared_metadata(
                rec_meta, user_history, top_k=top_k_reasons,
            )
            explanations.extend(genre_explanations)

        # 3. Cross-domain explanation
        if source_domain and target_domain and source_domain != target_domain:
            cross_exp = self._explain_cross_domain(
                rec_title, user_history, source_domain, target_domain,
            )
            if cross_exp:
                explanations.append(cross_exp)

        # Deduplicate and limit
        seen = set()
        unique = []
        for exp in explanations:
            key = (exp.explanation_type, exp.source_item_id, exp.text[:50])
            if key not in seen:
                seen.add(key)
                unique.append(exp)

        # Sort by weight descending
        unique.sort(key=lambda e: e.weight, reverse=True)
        return unique[:top_k_reasons]

    def _explain_by_embedding_similarity(
        self,
        rec_item_id: int,
        user_history: list[tuple[int, float]],
        rec_title: str,
        source_domain: Optional[str] = None,
        top_k: int = 3,
    ) -> list[ExplanationResult]:
        """Find user's past items most similar to the recommended item."""
        if self.item_embeddings is None:
            return []

        if rec_item_id >= len(self.item_embeddings):
            return []

        rec_emb = self.item_embeddings[rec_item_id]
        similarities = []

        for hist_item_id, rating in user_history:
            if hist_item_id >= len(self.item_embeddings):
                continue
            hist_meta = self.item_metadata.get(hist_item_id)
            # Filter by source domain if specified
            if source_domain and hist_meta and hist_meta.domain != source_domain:
                continue

            hist_emb = self.item_embeddings[hist_item_id]
            sim = float(np.dot(rec_emb, hist_emb))
            similarities.append((hist_item_id, sim, rating))

        # Sort by similarity * rating_weight
        similarities.sort(key=lambda x: x[1] * (x[2] / 5.0), reverse=True)

        results = []
        for hist_id, sim, rating in similarities[:top_k]:
            hist_meta = self.item_metadata.get(hist_id)
            hist_title = hist_meta.title if hist_meta else f"Item {hist_id}"
            results.append(ExplanationResult(
                recommended_item_id=rec_item_id,
                recommended_item_title=rec_title,
                explanation_type="source_interaction",
                text=f"Recommended because you rated '{hist_title}' {rating:.0f}/5",
                source_item_id=hist_id,
                source_item_title=hist_title,
                weight=sim * (rating / 5.0),
            ))

        return results

    def _explain_by_shared_metadata(
        self,
        rec_meta: ItemMeta,
        user_history: list[tuple[int, float]],
        top_k: int = 2,
    ) -> list[ExplanationResult]:
        """Find shared genres/tags between rec item and user history."""
        rec_genres = set()
        if rec_meta.genres:
            rec_genres = {g.strip().lower() for g in rec_meta.genres.split(",")}
        rec_tags = set()
        if rec_meta.tags:
            rec_tags = {t.strip().lower() for t in rec_meta.tags.split(",")}

        if not rec_genres and not rec_tags:
            return []

        # Count genre/tag matches across user history
        genre_counts: dict[str, int] = {}
        for hist_id, rating in user_history:
            hist_meta = self.item_metadata.get(hist_id)
            if not hist_meta:
                continue
            if hist_meta.genres:
                for g in hist_meta.genres.split(","):
                    g = g.strip().lower()
                    if g in rec_genres:
                        genre_counts[g] = genre_counts.get(g, 0) + 1
            if hist_meta.tags:
                for t in hist_meta.tags.split(","):
                    t = t.strip().lower()
                    if t in rec_tags:
                        genre_counts[t] = genre_counts.get(t, 0) + 1

        if not genre_counts:
            return []

        top_shared = sorted(genre_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        shared_names = [name for name, _ in top_shared]

        return [ExplanationResult(
            recommended_item_id=rec_meta.item_id,
            recommended_item_title=rec_meta.title,
            explanation_type="shared_genre",
            text=f"Matches your interests in: {', '.join(shared_names)}",
            weight=sum(c for _, c in top_shared) / max(len(user_history), 1),
        )]

    def _explain_cross_domain(
        self,
        rec_title: str,
        user_history: list[tuple[int, float]],
        source_domain: str,
        target_domain: str,
    ) -> Optional[ExplanationResult]:
        """Generate cross-domain transfer explanation."""
        source_items = []
        for hist_id, rating in user_history:
            hist_meta = self.item_metadata.get(hist_id)
            if hist_meta and hist_meta.domain == source_domain and rating >= 3.5:
                source_items.append(hist_meta.title)

        if not source_items:
            return None

        source_names = ", ".join(source_items[:3])
        domain_label = "movies" if source_domain == "movie" else "games"

        return ExplanationResult(
            recommended_item_id=0,
            recommended_item_title=rec_title,
            explanation_type="cross_domain",
            text=f"Because you liked these {domain_label}: {source_names}",
            weight=0.5,
        )

    def analyze_cross_domain_transfer(
        self,
        item_metadata: dict[int, ItemMeta],
        item_embeddings: np.ndarray,
        top_k: int = 20,
    ) -> dict[str, list[tuple[str, float]]]:
        """Global analysis: which genres transfer strongly across domains.

        Returns:
            Dict with 'games_to_movies' and 'movies_to_games' keys,
            each mapping to a list of (genre, transfer_strength) tuples.
        """
        movie_genres: dict[str, list[int]] = {}
        game_genres: dict[str, list[int]] = {}

        for item_id, meta in item_metadata.items():
            if item_id >= len(item_embeddings) or not meta.genres:
                continue
            for g in meta.genres.split(","):
                g = g.strip()
                if not g:
                    continue
                if meta.domain == "movie":
                    movie_genres.setdefault(g, []).append(item_id)
                else:
                    game_genres.setdefault(g, []).append(item_id)

        def compute_transfer(source_genres, target_genres):
            transfer = []
            for sg, s_items in source_genres.items():
                s_emb = np.mean(item_embeddings[s_items], axis=0)
                best_sim = 0.0
                best_target = ""
                for tg, t_items in target_genres.items():
                    t_emb = np.mean(item_embeddings[t_items], axis=0)
                    sim = float(np.dot(s_emb, t_emb) / (
                        np.linalg.norm(s_emb) * np.linalg.norm(t_emb) + 1e-8
                    ))
                    if sim > best_sim:
                        best_sim = sim
                        best_target = tg
                transfer.append((f"{sg} → {best_target}", best_sim))
            transfer.sort(key=lambda x: x[1], reverse=True)
            return transfer[:top_k]

        return {
            "games_to_movies": compute_transfer(game_genres, movie_genres),
            "movies_to_games": compute_transfer(movie_genres, game_genres),
        }
