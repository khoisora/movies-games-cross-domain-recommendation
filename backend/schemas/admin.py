"""Admin / MLOps Pydantic schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel


class ModelVersionRead(BaseModel):
    """Read schema for a model version entry."""

    id: int
    model_type: str
    version: str
    artifact_path: str
    is_active: bool
    ndcg_at_10: Optional[float] = None
    recall_at_10: Optional[float] = None
    training_data_cutoff: Optional[datetime] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class RetrainJobRead(BaseModel):
    """Read schema for a retrain job entry."""

    id: int
    status: str
    triggered_by: str
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    new_interactions_count: int
    result_model_version: Optional[str] = None
    error_message: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class RetrainTrigger(BaseModel):
    """Schema for manually triggering a retrain job."""

    mode: str = "full"  # "full" or "incremental"
    reason: Optional[str] = None


class SystemStatus(BaseModel):
    """Overall system status."""

    active_models: list[ModelVersionRead] = []
    latest_retrain_job: Optional[RetrainJobRead] = None
    total_users: int = 0
    total_items: int = 0
    total_ratings: int = 0
    index_version: Optional[str] = None
