"""Background job scheduler using APScheduler.

Manages periodic retraining jobs and metadata refresh tasks.
Supports cron-compatible scheduling and manual trigger.
"""

from __future__ import annotations

import logging
from typing import Optional

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from backend.config.settings import get_settings

logger = logging.getLogger(__name__)

_scheduler: Optional[AsyncIOScheduler] = None


def get_scheduler() -> AsyncIOScheduler:
    """Get or create the global scheduler instance."""
    global _scheduler
    if _scheduler is None:
        _scheduler = AsyncIOScheduler()
    return _scheduler


def setup_scheduler() -> AsyncIOScheduler:
    """Configure and start the background job scheduler.

    Registers:
    - Model retraining job (cron-based)
    - Metadata refresh job (daily)
    """
    settings = get_settings()
    scheduler = get_scheduler()

    # Parse cron expression
    # Format: "minute hour day_of_month month day_of_week"
    cron_parts = settings.retrain_cron.split()
    if len(cron_parts) == 5:
        trigger = CronTrigger(
            minute=cron_parts[0],
            hour=cron_parts[1],
            day=cron_parts[2],
            month=cron_parts[3],
            day_of_week=cron_parts[4],
        )
    else:
        # Default: 2 AM daily
        trigger = CronTrigger(hour=2, minute=0)

    scheduler.add_job(
        run_retrain_job,
        trigger=trigger,
        id="model_retrain",
        name="Periodic model retraining",
        replace_existing=True,
        max_instances=1,
    )

    # Metadata refresh: daily at 4 AM
    scheduler.add_job(
        run_metadata_refresh,
        CronTrigger(hour=4, minute=0),
        id="metadata_refresh",
        name="Metadata refresh from APIs",
        replace_existing=True,
        max_instances=1,
    )

    if not scheduler.running:
        scheduler.start()
        logger.info(
            "Scheduler started. Retrain cron: %s", settings.retrain_cron
        )

    return scheduler


async def run_retrain_job() -> None:
    """Execute the model retraining job.

    This is called by the scheduler on cron trigger or manually.
    Runs the full retrain pipeline in a thread to avoid blocking.
    """
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    settings = get_settings()

    logger.info("Retrain job triggered by scheduler")

    from backend.jobs.retrain_runner import RetrainRunner

    runner = RetrainRunner(
        artifacts_dir=settings.artifacts_path,
        data_dir=settings.data_path,
        min_new_interactions=settings.retrain_min_new_interactions,
        validation_threshold=settings.retrain_validation_threshold,
        device=settings.ml_device,
    )

    # Run in thread pool to not block the event loop
    loop = asyncio.get_event_loop()
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = await loop.run_in_executor(executor, runner.run)

    if result.get("status") == "completed":
        version = result.get("version")
        if version:
            runner.promote_version(version)
            logger.info("Retrain job completed. New version: %s", version)
    else:
        logger.warning("Retrain job did not complete: %s", result.get("error"))


async def run_metadata_refresh() -> None:
    """Refresh metadata for items from external APIs.

    Placeholder — will be expanded with actual API refresh logic.
    """
    logger.info("Metadata refresh job triggered")
    # This would iterate over items missing metadata and fetch from APIs
    # For now, just log
    logger.info("Metadata refresh completed (no-op)")


def trigger_manual_retrain() -> None:
    """Manually trigger a retrain job outside the scheduler."""
    scheduler = get_scheduler()
    scheduler.add_job(
        run_retrain_job,
        id="manual_retrain",
        name="Manual retrain trigger",
        replace_existing=True,
    )
    logger.info("Manual retrain job scheduled")
