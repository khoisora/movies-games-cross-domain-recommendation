"""Model registry data access repository."""

from __future__ import annotations

from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.model_registry import ModelVersion, RetrainJob


class ModelRepository:
    """Data access layer for model versioning and retrain jobs."""

    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    # ── ModelVersion ─────────────────────────────────────────────────────

    async def create_version(self, version: ModelVersion) -> ModelVersion:
        """Register a new model version."""
        self.db.add(version)
        await self.db.flush()
        await self.db.refresh(version)
        return version

    async def get_active_version(self, model_type: str) -> Optional[ModelVersion]:
        """Get the currently active version for a model type."""
        result = await self.db.execute(
            select(ModelVersion).where(
                ModelVersion.model_type == model_type,
                ModelVersion.is_active == True,  # noqa: E712
            )
        )
        return result.scalar_one_or_none()

    async def promote_version(self, version_id: int) -> None:
        """Activate a model version and deactivate the previous active one."""
        version = await self.db.get(ModelVersion, version_id)
        if not version:
            return
        # Deactivate current active version of same type
        current = await self.get_active_version(version.model_type)
        if current:
            current.is_active = False
        version.is_active = True
        await self.db.flush()

    async def list_versions(
        self, model_type: Optional[str] = None, limit: int = 20
    ) -> list[ModelVersion]:
        """List model versions, newest first."""
        stmt = select(ModelVersion)
        if model_type:
            stmt = stmt.where(ModelVersion.model_type == model_type)
        result = await self.db.execute(
            stmt.order_by(ModelVersion.created_at.desc()).limit(limit)
        )
        return list(result.scalars().all())

    async def get_all_active(self) -> list[ModelVersion]:
        """Get all currently active model versions."""
        result = await self.db.execute(
            select(ModelVersion).where(ModelVersion.is_active == True)  # noqa: E712
        )
        return list(result.scalars().all())

    # ── RetrainJob ───────────────────────────────────────────────────────

    async def create_job(self, job: RetrainJob) -> RetrainJob:
        """Create a new retrain job record."""
        self.db.add(job)
        await self.db.flush()
        await self.db.refresh(job)
        return job

    async def get_job(self, job_id: int) -> Optional[RetrainJob]:
        """Get a retrain job by ID."""
        return await self.db.get(RetrainJob, job_id)

    async def get_latest_job(self) -> Optional[RetrainJob]:
        """Get the most recent retrain job."""
        result = await self.db.execute(
            select(RetrainJob).order_by(RetrainJob.created_at.desc()).limit(1)
        )
        return result.scalar_one_or_none()

    async def list_jobs(self, limit: int = 20) -> list[RetrainJob]:
        """List retrain jobs, newest first."""
        result = await self.db.execute(
            select(RetrainJob).order_by(RetrainJob.created_at.desc()).limit(limit)
        )
        return list(result.scalars().all())
