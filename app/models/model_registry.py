"""Model registry and retraining job ORM models."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base


class ModelVersion(Base):
    """Tracks trained model versions and their artifacts."""

    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_type: Mapped[str] = mapped_column(
        String(50), nullable=False,
        comment="graphsage, two_tower, mf, item_cf, user_cf, popularity",
    )
    version: Mapped[str] = mapped_column(String(100), nullable=False)
    artifact_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    metrics_json: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True,
        comment="JSON with evaluation metrics",
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    training_data_cutoff: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )
    ndcg_at_10: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    recall_at_10: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False,
    )

    def __repr__(self) -> str:
        return f"<ModelVersion {self.model_type}:{self.version} active={self.is_active}>"


class RetrainJob(Base):
    """Tracks background retraining job executions."""

    __tablename__ = "retrain_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    status: Mapped[str] = mapped_column(
        String(20), default="pending",
        comment="pending, running, completed, failed, cancelled",
    )
    triggered_by: Mapped[str] = mapped_column(
        String(50), default="scheduler",
        comment="scheduler, manual, api",
    )
    started_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )
    new_interactions_count: Mapped[int] = mapped_column(Integer, default=0)
    result_model_version: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    log_path: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False,
    )

    def __repr__(self) -> str:
        return f"<RetrainJob id={self.id} status={self.status!r}>"
