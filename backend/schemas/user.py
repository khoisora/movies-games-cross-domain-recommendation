"""User-related Pydantic schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class UserCreate(BaseModel):
    """Schema for creating a new user."""

    username: str = Field(..., min_length=1, max_length=255)
    display_name: Optional[str] = None
    is_demo: bool = False


class UserRead(BaseModel):
    """Schema for reading user data."""

    id: int
    username: str
    display_name: Optional[str] = None
    is_demo: bool
    created_at: datetime

    model_config = {"from_attributes": True}


class UserProfile(BaseModel):
    """Extended user profile with interaction statistics."""

    id: int
    username: str
    display_name: Optional[str] = None
    total_ratings: int = 0
    movie_ratings: int = 0
    game_ratings: int = 0
    avg_movie_rating: Optional[float] = None
    avg_game_rating: Optional[float] = None
    recent_items: list[dict] = Field(default_factory=list)
    created_at: datetime

    model_config = {"from_attributes": True}
