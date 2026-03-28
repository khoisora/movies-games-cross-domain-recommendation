"""Root API router that mounts all sub-routers."""

from fastapi import APIRouter

from backend.api.routes import admin, items, ratings, recommendations, users

api_router = APIRouter(prefix="/api/v1")

api_router.include_router(users.router)
api_router.include_router(items.router)
api_router.include_router(ratings.router)
api_router.include_router(recommendations.router)
api_router.include_router(admin.router)
