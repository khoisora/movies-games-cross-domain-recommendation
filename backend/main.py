"""FastAPI application entry point."""

import logging
from contextlib import asynccontextmanager
from collections.abc import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.router import api_router
from backend.config.settings import get_settings
from backend.db.init_db import create_tables
from backend.db.session import async_engine
from backend.utils.logging import setup_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan: startup and shutdown hooks."""
    settings = get_settings()
    setup_logging("DEBUG" if settings.app_debug else "INFO")
    logger.info("Starting MoviesGamesRecommender API (env=%s)", settings.app_env)

    # Create database tables on startup (dev convenience)
    await create_tables(async_engine)
    logger.info("Database tables ensured.")

    # Start background job scheduler (retrain cron, metadata refresh)
    scheduler = None
    try:
        from backend.jobs.scheduler import setup_scheduler
        scheduler = setup_scheduler()
        logger.info("Background scheduler started.")
    except Exception as exc:
        logger.warning("Scheduler setup skipped: %s", exc)

    yield

    # Shutdown scheduler
    if scheduler and scheduler.running:
        scheduler.shutdown(wait=False)
        logger.info("Scheduler shut down.")

    await async_engine.dispose()
    logger.info("Database engine disposed. Shutting down.")


def create_app() -> FastAPI:
    """Factory function to create and configure the FastAPI app."""
    settings = get_settings()

    app = FastAPI(
        title="MoviesGamesRecommender API",
        description="Cross-domain recommendation system for movies and games",
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # CORS for frontend
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount API routes
    app.include_router(api_router)

    @app.get("/health")
    async def health_check() -> dict:
        return {"status": "ok", "version": "0.1.0"}

    return app


app = create_app()
