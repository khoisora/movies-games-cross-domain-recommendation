"""Rating / interaction Pydantic schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


class RatingCreate(BaseModel):
    """Schema for submitting a new rating."""

    user_id: int
    item_id: int
    rating: float = Field(..., ge=1.0, le=5.0)
    review_text: Optional[str] = None
    interaction_type: Literal["explicit", "implicit"] = "explicit"


class RatingRead(BaseModel):
    """Schema for reading a rating."""

    id: int
    user_id: int
    item_id: int
    rating: float
    review_text: Optional[str] = None
    interaction_type: str
    domain: str
    timestamp: Optional[datetime] = None
    created_at: datetime

    model_config = {"from_attributes": True}
