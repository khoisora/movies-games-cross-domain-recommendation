"""User API routes."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.deps import get_db
from backend.schemas.user import UserCreate, UserProfile, UserRead
from backend.services.user_service import UserService

router = APIRouter(prefix="/users", tags=["users"])


@router.post("/", response_model=UserRead, status_code=201)
async def create_user(
    data: UserCreate,
    db: AsyncSession = Depends(get_db),
) -> UserRead:
    """Create a new user."""
    svc = UserService(db)
    try:
        user = await svc.create_user(data)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return UserRead.model_validate(user)


@router.post("/demo", response_model=UserRead, status_code=201)
async def create_demo_user(
    db: AsyncSession = Depends(get_db),
) -> UserRead:
    """Create a demo user for quick onboarding."""
    svc = UserService(db)
    user = await svc.create_demo_user()
    return UserRead.model_validate(user)


@router.get("/{user_id}", response_model=UserRead)
async def get_user(
    user_id: int,
    db: AsyncSession = Depends(get_db),
) -> UserRead:
    """Get user by ID."""
    svc = UserService(db)
    user = await svc.get_user(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return UserRead.model_validate(user)


@router.get("/{user_id}/profile", response_model=UserProfile)
async def get_user_profile(
    user_id: int,
    db: AsyncSession = Depends(get_db),
) -> UserProfile:
    """Get detailed user profile with interaction statistics."""
    svc = UserService(db)
    try:
        return await svc.get_profile(user_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
