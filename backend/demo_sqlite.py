"""Simple FastAPI backend using SQLite and trained model artifacts."""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(title="CrossRec API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
app.mount("/static", StaticFiles(directory="../frontend-jquery"), name="static")

# Pydantic models
class User(BaseModel):
    external_id: str
    total_ratings: Optional[int] = 0

class Item(BaseModel):
    external_id: str
    title: str
    description: Optional[str] = ""
    domain: str
    categories: Optional[str] = ""
    image_url: Optional[str] = ""
    price: Optional[float] = 0.0
    main_category: Optional[str] = ""

class Rating(BaseModel):
    user_external_id: str
    item_external_id: str
    rating: float

class RecommendationItem(BaseModel):
    item_external_id: str
    title: str
    description: Optional[str] = ""
    domain: str
    image_url: Optional[str] = ""
    score: float
    algorithm: str

# Import services after app creation to avoid circular imports
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.db.database import db_service
from backend.services.recommendation_service_sqlite import recommendation_service

@app.get("/")
async def root():
    """Root endpoint."""
    return {"message": "CrossRec API", "version": "1.0.0"}

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return db_service.health_check()

# User endpoints
@app.get("/api/users", response_model=List[User])
async def get_users(limit: int = 100, offset: int = 0):
    """Get users with pagination."""
    try:
        users = db_service.get_users(limit=limit, offset=offset)
        return [User(**user) for user in users]
    except Exception as e:
        logger.error(f"Failed to get users: {e}")
        raise HTTPException(status_code=500, detail="Failed to get users")

@app.get("/api/users/{user_id}", response_model=User)
async def get_user(user_id: str):
    """Get user by ID."""
    try:
        user = db_service.get_user(user_id)
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        return User(**user)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get user: {e}")
        raise HTTPException(status_code=500, detail="Failed to get user")

@app.get("/api/users/{user_id}/stats")
async def get_user_stats(user_id: str):
    """Get user statistics."""
    try:
        stats = db_service.get_user_stats(user_id)
        if not stats:
            raise HTTPException(status_code=404, detail="User not found")
        return stats
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get user stats: {e}")
        raise HTTPException(status_code=500, detail="Failed to get user stats")

# Item endpoints
@app.get("/api/items", response_model=List[Item])
async def get_items(page: int = 1, limit: int = 20, domain: str = "", search: str = ""):
    """Get items with pagination and filtering."""
    try:
        offset = (page - 1) * limit
        items = db_service.get_items(limit=limit, offset=offset, domain=domain, search=search)
        return [Item(**item) for item in items]
    except Exception as e:
        logger.error(f"Failed to get items: {e}")
        raise HTTPException(status_code=500, detail="Failed to get items")

@app.get("/api/items/{item_id}", response_model=Item)
async def get_item(item_id: str):
    """Get item by ID."""
    try:
        item = db_service.get_item(item_id)
        if not item:
            raise HTTPException(status_code=404, detail="Item not found")
        
        # Add rating information
        stats = db_service.get_item_stats(item_id)
        if stats:
            item['average_rating'] = stats['average_rating']
            item['rating_count'] = stats['rating_count']
        else:
            item['average_rating'] = 0.0
            item['rating_count'] = 0
        
        return Item(**item)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get item: {e}")
        raise HTTPException(status_code=500, detail="Failed to get item")

@app.get("/api/items/{item_id}/similar", response_model=List[Item])
async def get_similar_items(item_id: str, limit: int = 10):
    """Get similar items."""
    try:
        items = db_service.get_similar_items(item_id, limit=limit)
        return [Item(**item) for item in items]
    except Exception as e:
        logger.error(f"Failed to get similar items: {e}")
        raise HTTPException(status_code=500, detail="Failed to get similar items")

# Rating endpoints
@app.get("/api/ratings/{user_id}")
async def get_user_ratings(user_id: str, limit: int = 100, offset: int = 0):
    """Get user's ratings."""
    try:
        ratings = db_service.get_user_ratings(user_id, limit=limit, offset=offset)
        return ratings
    except Exception as e:
        logger.error(f"Failed to get user ratings: {e}")
        raise HTTPException(status_code=500, detail="Failed to get user ratings")

@app.post("/api/ratings")
async def create_rating(rating: Rating):
    """Create or update a rating."""
    try:
        success = db_service.add_rating(
            rating.user_external_id,
            rating.item_external_id,
            rating.rating
        )
        if not success:
            raise HTTPException(status_code=500, detail="Failed to save rating")
        return {"message": "Rating saved successfully"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to create rating: {e}")
        raise HTTPException(status_code=500, detail="Failed to create rating")

# Recommendation endpoints
@app.get("/api/recommendations/{user_id}", response_model=List[RecommendationItem])
async def get_recommendations(user_id: str, algorithm: str = "hybrid", limit: int = 20):
    """Get recommendations for a user."""
    try:
        recommendations = recommendation_service.get_recommendations(
            user_id, algorithm, limit
        )
        return [RecommendationItem(**rec) for rec in recommendations]
    except Exception as e:
        logger.error(f"Failed to get recommendations: {e}")
        raise HTTPException(status_code=500, detail="Failed to get recommendations")

# Search endpoints
@app.get("/api/search", response_model=List[Item])
async def search_items(q: str, domain: str = "", limit: int = 20):
    """Search items."""
    try:
        items = db_service.search_items(q, domain=domain, limit=limit)
        return [Item(**item) for item in items]
    except Exception as e:
        logger.error(f"Failed to search items: {e}")
        raise HTTPException(status_code=500, detail="Failed to search items")

@app.get("/api/trending", response_model=List[Item])
async def get_trending_items(domain: str = "", limit: int = 10):
    """Get trending items."""
    try:
        items = db_service.get_trending_items(domain=domain, limit=limit)
        return [Item(**item) for item in items]
    except Exception as e:
        logger.error(f"Failed to get trending items: {e}")
        raise HTTPException(status_code=500, detail="Failed to get trending items")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
