"""Data access repositories."""

from backend.repositories.user_repo import UserRepository
from backend.repositories.item_repo import ItemRepository
from backend.repositories.rating_repo import RatingRepository
from backend.repositories.model_repo import ModelRepository

__all__ = ["UserRepository", "ItemRepository", "RatingRepository", "ModelRepository"]
