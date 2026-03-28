"""Recommendation API routes."""

from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.deps import get_db
from backend.schemas.recommendation import RecommendationResponse
from backend.services.recommendation_service import RecommendationService

router = APIRouter(prefix="/recommendations", tags=["recommendations"])


@router.get("/movies/{user_id}", response_model=RecommendationResponse)
async def get_movie_recommendations(
    user_id: int,
    top_k: int = Query(20, ge=1, le=100),
    model_type: Optional[str] = Query(None),
    db: AsyncSession = Depends(get_db),
) -> RecommendationResponse:
    """Get movie recommendations for a user."""
    svc = RecommendationService(db)
    return await svc.get_recommendations(
        user_id=user_id, target_domain="movie",
        top_k=top_k, model_type=model_type or "hybrid",
    )


@router.get("/games/{user_id}", response_model=RecommendationResponse)
async def get_game_recommendations(
    user_id: int,
    top_k: int = Query(20, ge=1, le=100),
    model_type: Optional[str] = Query(None),
    db: AsyncSession = Depends(get_db),
) -> RecommendationResponse:
    """Get game recommendations for a user."""
    svc = RecommendationService(db)
    return await svc.get_recommendations(
        user_id=user_id, target_domain="game",
        top_k=top_k, model_type=model_type or "hybrid",
    )


@router.get("/cross-domain/games-to-movies/{user_id}", response_model=RecommendationResponse)
async def get_cross_domain_movies(
    user_id: int,
    top_k: int = Query(20, ge=1, le=100),
    model_type: Optional[str] = Query(None),
    db: AsyncSession = Depends(get_db),
) -> RecommendationResponse:
    """Get movie recommendations based on user's game history."""
    svc = RecommendationService(db)
    return await svc.get_recommendations(
        user_id=user_id, target_domain="movie", source_domain="game",
        top_k=top_k, model_type=model_type or "hybrid",
    )


@router.get("/cross-domain/movies-to-games/{user_id}", response_model=RecommendationResponse)
async def get_cross_domain_games(
    user_id: int,
    top_k: int = Query(20, ge=1, le=100),
    model_type: Optional[str] = Query(None),
    db: AsyncSession = Depends(get_db),
) -> RecommendationResponse:
    """Get game recommendations based on user's movie history."""
    svc = RecommendationService(db)
    return await svc.get_recommendations(
        user_id=user_id, target_domain="game", source_domain="movie",
        top_k=top_k, model_type=model_type or "hybrid",
    )
