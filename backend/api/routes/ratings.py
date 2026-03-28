"""Rating / interaction API routes."""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.deps import get_db
from backend.schemas.rating import RatingCreate, RatingRead
from backend.services.rating_service import RatingService

router = APIRouter(prefix="/ratings", tags=["ratings"])


@router.post("/", response_model=RatingRead, status_code=201)
async def submit_rating(
    data: RatingCreate,
    db: AsyncSession = Depends(get_db),
) -> RatingRead:
    """Submit a user rating for an item.

    After saving, this will trigger an online user embedding update
    so recommendations refresh immediately.
    """
    svc = RatingService(db)
    try:
        rating = await svc.submit_rating(data)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return RatingRead.model_validate(rating)


@router.get("/user/{user_id}", response_model=list[RatingRead])
async def get_user_ratings(
    user_id: int,
    domain: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    db: AsyncSession = Depends(get_db),
) -> list[RatingRead]:
    """Get all ratings for a user."""
    svc = RatingService(db)
    ratings = await svc.get_user_ratings(user_id, domain=domain, limit=limit)
    return [RatingRead.model_validate(r) for r in ratings]
