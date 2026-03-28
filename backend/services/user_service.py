"""User business logic service."""

from __future__ import annotations

import logging
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.user import User
from backend.repositories.rating_repo import RatingRepository
from backend.repositories.user_repo import UserRepository
from backend.schemas.user import UserCreate, UserProfile

logger = logging.getLogger(__name__)


class UserService:
    """Handles user-related business logic."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db
        self.user_repo = UserRepository(db)
        self.rating_repo = RatingRepository(db)

    async def create_user(self, data: UserCreate) -> User:
        """Create a new user."""
        existing = await self.user_repo.get_by_username(data.username)
        if existing:
            raise ValueError(f"Username '{data.username}' already taken")
        user = User(
            username=data.username,
            display_name=data.display_name,
            is_demo=data.is_demo,
        )
        return await self.user_repo.create(user)

    async def create_demo_user(self) -> User:
        """Create a demo user with auto-generated username."""
        count = await self.user_repo.count()
        username = f"demo_user_{count + 1}"
        user = User(username=username, display_name=f"Demo User {count + 1}", is_demo=True)
        return await self.user_repo.create(user)

    async def get_user(self, user_id: int) -> Optional[User]:
        """Get a user by ID."""
        return await self.user_repo.get_by_id(user_id)

    async def get_profile(self, user_id: int) -> UserProfile:
        """Build a full user profile with interaction stats."""
        user = await self.user_repo.get_by_id(user_id)
        if not user:
            raise ValueError(f"User {user_id} not found")

        movie_ratings = await self.rating_repo.get_user_ratings(user_id, domain="movie")
        game_ratings = await self.rating_repo.get_user_ratings(user_id, domain="game")

        avg_movie = (
            sum(r.rating for r in movie_ratings) / len(movie_ratings)
            if movie_ratings
            else None
        )
        avg_game = (
            sum(r.rating for r in game_ratings) / len(game_ratings)
            if game_ratings
            else None
        )

        all_ratings = sorted(
            movie_ratings + game_ratings,
            key=lambda r: r.created_at,
            reverse=True,
        )[:10]
        recent = [
            {
                "item_id": r.item_id,
                "rating": r.rating,
                "domain": r.domain,
                "timestamp": r.created_at.isoformat() if r.created_at else None,
            }
            for r in all_ratings
        ]

        return UserProfile(
            id=user.id,
            username=user.username,
            display_name=user.display_name,
            total_ratings=len(movie_ratings) + len(game_ratings),
            movie_ratings=len(movie_ratings),
            game_ratings=len(game_ratings),
            avg_movie_rating=round(avg_movie, 2) if avg_movie else None,
            avg_game_rating=round(avg_game, 2) if avg_game else None,
            recent_items=recent,
            created_at=user.created_at,
        )
