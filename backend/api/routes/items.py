"""Item API routes."""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.deps import get_db
from backend.schemas.item import ItemBrief, ItemCreate, ItemRead
from backend.services.item_service import ItemService
from backend.services.metadata_service import MetadataService

router = APIRouter(prefix="/items", tags=["items"])


@router.get("/", response_model=dict)
async def list_items(
    query: Optional[str] = Query(None, description="Search query"),
    domain: Optional[str] = Query(None, description="Filter by domain: movie or game"),
    genres: Optional[str] = Query(None, description="Filter by genre"),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """List and search items with pagination."""
    svc = ItemService(db)
    items, total = await svc.search_items(
        query=query, domain=domain, genres=genres,
        page=page, page_size=page_size,
    )
    return {
        "items": [ItemBrief.model_validate(i) for i in items],
        "total": total,
        "page": page,
        "page_size": page_size,
    }


@router.get("/popular", response_model=list[ItemBrief])
async def get_popular_items(
    domain: Optional[str] = Query(None),
    limit: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
) -> list[ItemBrief]:
    """Get popular items by rating count."""
    svc = ItemService(db)
    items = await svc.get_popular(domain=domain, limit=limit)
    return [ItemBrief.model_validate(i) for i in items]


@router.get("/{item_id}", response_model=ItemRead)
async def get_item(
    item_id: int,
    db: AsyncSession = Depends(get_db),
) -> ItemRead:
    """Get item details by ID."""
    svc = ItemService(db)
    item = await svc.get_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")
    return ItemRead.model_validate(item)


@router.post("/", response_model=ItemRead, status_code=201)
async def create_item(
    data: ItemCreate,
    db: AsyncSession = Depends(get_db),
) -> ItemRead:
    """Create a new item manually."""
    svc = ItemService(db)
    item = await svc.create_item(data)
    return ItemRead.model_validate(item)


@router.post("/ingest/movie/{tmdb_id}", response_model=ItemRead)
async def ingest_movie_from_tmdb(
    tmdb_id: str,
    db: AsyncSession = Depends(get_db),
) -> ItemRead:
    """Fetch and ingest a movie from TMDb."""
    svc = MetadataService(db)
    try:
        item = await svc.ingest_movie_from_tmdb(tmdb_id)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"TMDb fetch failed: {e}")
    return ItemRead.model_validate(item)


@router.post("/ingest/game/{rawg_slug}", response_model=ItemRead)
async def ingest_game_from_rawg(
    rawg_slug: str,
    db: AsyncSession = Depends(get_db),
) -> ItemRead:
    """Fetch and ingest a game from RAWG."""
    svc = MetadataService(db)
    try:
        item = await svc.ingest_game_from_rawg(rawg_slug)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"RAWG fetch failed: {e}")
    return ItemRead.model_validate(item)


@router.post("/{item_id}/refresh", response_model=ItemRead)
async def refresh_item_metadata(
    item_id: int,
    db: AsyncSession = Depends(get_db),
) -> ItemRead:
    """Re-fetch metadata for an existing item from its source."""
    svc = MetadataService(db)
    item = await svc.refresh_item_metadata(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Item not found or cannot be refreshed")
    return ItemRead.model_validate(item)
