"""Item-related Pydantic schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


class ItemCreate(BaseModel):
    """Schema for creating / ingesting a new item."""

    external_id: Optional[str] = None
    domain: Literal["movie", "game"]
    title: str = Field(..., min_length=1, max_length=512)
    description: Optional[str] = None
    genres: Optional[str] = None
    tags: Optional[str] = None
    release_date: Optional[str] = None
    developer: Optional[str] = None
    publisher: Optional[str] = None
    image_url: Optional[str] = None
    metadata_source: Optional[str] = None


class ItemRead(BaseModel):
    """Full item detail schema."""

    id: int
    external_id: Optional[str] = None
    domain: str
    title: str
    description: Optional[str] = None
    genres: Optional[str] = None
    tags: Optional[str] = None
    release_date: Optional[str] = None
    developer: Optional[str] = None
    publisher: Optional[str] = None
    image_url: Optional[str] = None
    avg_rating: Optional[float] = None
    rating_count: int = 0
    metadata_source: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class ItemBrief(BaseModel):
    """Compact item representation for lists."""

    id: int
    domain: str
    title: str
    genres: Optional[str] = None
    image_url: Optional[str] = None
    avg_rating: Optional[float] = None
    rating_count: int = 0

    model_config = {"from_attributes": True}


class ItemSearch(BaseModel):
    """Query parameters for item search."""

    query: Optional[str] = None
    domain: Optional[Literal["movie", "game"]] = None
    genres: Optional[str] = None
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=20, ge=1, le=100)
