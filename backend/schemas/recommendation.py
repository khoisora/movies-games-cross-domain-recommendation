"""Recommendation Pydantic schemas."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class RecommendationRequest(BaseModel):
    """Request schema for generating recommendations."""

    user_id: int
    target_domain: Optional[Literal["movie", "game"]] = None
    source_domain: Optional[Literal["movie", "game"]] = None
    top_k: int = Field(default=20, ge=1, le=100)
    model_type: Optional[str] = None  # e.g., "hybrid", "mf", "item_cf", "popularity"


class ExplanationDetail(BaseModel):
    """A single explanation element for a recommended item."""

    explanation_type: str  # "source_interaction", "shared_genre", "cross_domain"
    text: str
    source_item_id: Optional[int] = None
    source_item_title: Optional[str] = None
    weight: Optional[float] = None


class RecommendationItem(BaseModel):
    """A single recommended item with metadata and explanation."""

    item_id: int
    domain: str
    title: str
    genres: Optional[str] = None
    image_url: Optional[str] = None
    score: float
    rank: int
    explanations: list[ExplanationDetail] = Field(default_factory=list)


class RecommendationResponse(BaseModel):
    """Full recommendation response."""

    user_id: int
    target_domain: Optional[str] = None
    source_domain: Optional[str] = None
    model_type: str
    model_version: Optional[str] = None
    items: list[RecommendationItem]
    total: int
