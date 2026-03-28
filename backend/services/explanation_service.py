"""Explanation service — bridges the ML explainer with the API layer."""

from __future__ import annotations

import logging
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession

from backend.repositories.item_repo import ItemRepository
from backend.repositories.rating_repo import RatingRepository
from backend.schemas.recommendation import ExplanationDetail

logger = logging.getLogger(__name__)


class ExplanationService:
    """Generates user-facing explanations for recommended items.

    Coordinates between the ML explainability engine and database
    to produce readable explanation strings for the frontend.
    """

    def __init__(self, db: AsyncSession) -> None:
        self.db = db
        self.item_repo = ItemRepository(db)
        self.rating_repo = RatingRepository(db)

    async def explain_recommendation(
        self,
        user_id: int,
        recommended_item_id: int,
        source_domain: Optional[str] = None,
        top_k: int = 3,
    ) -> list[ExplanationDetail]:
        """Generate explanations for why an item was recommended.

        Args:
            user_id: The user receiving the recommendation.
            recommended_item_id: The recommended item.
            source_domain: If cross-domain, the source domain.
            top_k: Number of explanation reasons.

        Returns:
            List of ExplanationDetail objects.
        """
        explanations: list[ExplanationDetail] = []

        # Get the recommended item
        rec_item = await self.item_repo.get_by_id(recommended_item_id)
        if not rec_item:
            return explanations

        # Get user's recent ratings
        user_ratings = await self.rating_repo.get_user_ratings(
            user_id, domain=source_domain, limit=50
        )

        if not user_ratings:
            explanations.append(ExplanationDetail(
                explanation_type="popularity",
                text=f"Popular {rec_item.domain} with {rec_item.rating_count} ratings",
            ))
            return explanations

        # Find shared genres between recommended item and user's highly rated items
        rec_genres = set()
        if rec_item.genres:
            rec_genres = {g.strip().lower() for g in rec_item.genres.split(",")}

        genre_matches = []
        source_items = []

        for rating in user_ratings:
            if rating.rating < 3.5:
                continue
            item = await self.item_repo.get_by_id(rating.item_id)
            if not item:
                continue

            source_items.append((item, rating.rating))

            if item.genres and rec_genres:
                item_genres = {g.strip().lower() for g in item.genres.split(",")}
                shared = rec_genres & item_genres
                if shared:
                    genre_matches.append((item, shared, rating.rating))

        # Source interaction explanations
        top_sources = sorted(source_items, key=lambda x: x[1], reverse=True)[:top_k]
        for item, rating_val in top_sources:
            explanations.append(ExplanationDetail(
                explanation_type="source_interaction",
                text=f"Because you rated '{item.title}' {rating_val:.0f}/5",
                source_item_id=item.id,
                source_item_title=item.title,
                weight=rating_val / 5.0,
            ))

        # Shared genre explanations
        if genre_matches:
            all_shared = set()
            for _, shared, _ in genre_matches:
                all_shared.update(shared)
            top_genres = list(all_shared)[:5]
            explanations.append(ExplanationDetail(
                explanation_type="shared_genre",
                text=f"Matches your interests: {', '.join(g.title() for g in top_genres)}",
                weight=len(top_genres) / max(len(rec_genres), 1),
            ))

        # Cross-domain explanation
        if source_domain and source_domain != rec_item.domain:
            domain_items = [
                item.title for item, _ in source_items
                if item.domain == source_domain
            ][:3]
            if domain_items:
                src_label = "movies" if source_domain == "movie" else "games"
                explanations.append(ExplanationDetail(
                    explanation_type="cross_domain",
                    text=f"Because you liked these {src_label}: {', '.join(domain_items)}",
                    weight=0.5,
                ))

        return explanations[:top_k]
