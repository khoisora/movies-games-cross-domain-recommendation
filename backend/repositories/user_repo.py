"""User data access repository."""

from __future__ import annotations

from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.user import User


class UserRepository:
    """Data access layer for User entities."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def get_by_id(self, user_id: int) -> Optional[User]:
        """Get a user by primary key."""
        result = await self.db.execute(select(User).where(User.id == user_id))
        return result.scalar_one_or_none()

    async def get_by_username(self, username: str) -> Optional[User]:
        """Get a user by username."""
        result = await self.db.execute(select(User).where(User.username == username))
        return result.scalar_one_or_none()

    async def get_by_external_id(self, external_id: str) -> Optional[User]:
        """Get a user by external ID (e.g., Amazon reviewer ID)."""
        result = await self.db.execute(
            select(User).where(User.external_id == external_id)
        )
        return result.scalar_one_or_none()

    async def create(self, user: User) -> User:
        """Insert a new user."""
        self.db.add(user)
        await self.db.flush()
        await self.db.refresh(user)
        return user

    async def get_or_create_by_external_id(
        self, external_id: str, defaults: dict
    ) -> tuple[User, bool]:
        """Get existing user or create new one. Returns (user, created)."""
        existing = await self.get_by_external_id(external_id)
        if existing:
            return existing, False
        user = User(external_id=external_id, **defaults)
        self.db.add(user)
        await self.db.flush()
        await self.db.refresh(user)
        return user, True

    async def count(self) -> int:
        """Count total users."""
        result = await self.db.execute(select(func.count(User.id)))
        return result.scalar_one()

    async def list_users(self, offset: int = 0, limit: int = 50) -> list[User]:
        """List users with pagination."""
        result = await self.db.execute(
            select(User).offset(offset).limit(limit).order_by(User.id)
        )
        return list(result.scalars().all())
