"""Admin / MLOps API routes."""

import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)

from backend.api.deps import get_db
from backend.repositories.item_repo import ItemRepository
from backend.repositories.model_repo import ModelRepository
from backend.repositories.rating_repo import RatingRepository
from backend.repositories.user_repo import UserRepository
from backend.schemas.admin import (
    ModelVersionRead,
    RetrainJobRead,
    RetrainTrigger,
    SystemStatus,
)

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/status", response_model=SystemStatus)
async def get_system_status(
    db: AsyncSession = Depends(get_db),
) -> SystemStatus:
    """Get overall system status including active models and data counts."""
    model_repo = ModelRepository(db)
    user_repo = UserRepository(db)
    item_repo = ItemRepository(db)
    rating_repo = RatingRepository(db)

    active_models = await model_repo.get_all_active()
    latest_job = await model_repo.get_latest_job()

    return SystemStatus(
        active_models=[ModelVersionRead.model_validate(m) for m in active_models],
        latest_retrain_job=RetrainJobRead.model_validate(latest_job) if latest_job else None,
        total_users=await user_repo.count(),
        total_items=await item_repo.count(),
        total_ratings=await rating_repo.count(),
    )


@router.get("/models", response_model=list[ModelVersionRead])
async def list_model_versions(
    model_type: str = None,
    limit: int = 20,
    db: AsyncSession = Depends(get_db),
) -> list[ModelVersionRead]:
    """List registered model versions."""
    repo = ModelRepository(db)
    versions = await repo.list_versions(model_type=model_type, limit=limit)
    return [ModelVersionRead.model_validate(v) for v in versions]


@router.get("/jobs", response_model=list[RetrainJobRead])
async def list_retrain_jobs(
    limit: int = 20,
    db: AsyncSession = Depends(get_db),
) -> list[RetrainJobRead]:
    """List retraining job history."""
    repo = ModelRepository(db)
    jobs = await repo.list_jobs(limit=limit)
    return [RetrainJobRead.model_validate(j) for j in jobs]


@router.post("/retrain", response_model=RetrainJobRead, status_code=202)
async def trigger_retrain(
    data: RetrainTrigger,
    db: AsyncSession = Depends(get_db),
) -> RetrainJobRead:
    """Manually trigger a model retraining job.

    The actual retraining is dispatched asynchronously. This endpoint
    creates the job record and returns immediately.
    """
    from backend.models.model_registry import RetrainJob

    repo = ModelRepository(db)
    job = RetrainJob(
        status="pending",
        triggered_by="api",
    )
    job = await repo.create_job(job)
    await db.commit()

    # Dispatch the retrain job via the background scheduler
    try:
        from backend.jobs.scheduler import trigger_manual_retrain
        trigger_manual_retrain()
    except Exception as exc:
        logger.warning("Failed to dispatch retrain job: %s", exc)

    return RetrainJobRead.model_validate(job)


@router.get("/evaluation", response_model=dict)
async def get_evaluation_summary(
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Get summary of latest model evaluation results."""
    repo = ModelRepository(db)
    active = await repo.get_all_active()
    results = {}
    for model in active:
        results[model.model_type] = {
            "version": model.version,
            "ndcg_at_10": model.ndcg_at_10,
            "recall_at_10": model.recall_at_10,
            "metrics_json": model.metrics_json,
        }
    return {"evaluation_summary": results}
