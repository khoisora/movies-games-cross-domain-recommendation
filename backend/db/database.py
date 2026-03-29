"""SQLite Database Service for Movies & Games Recommender."""

import sqlite3
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from contextlib import contextmanager

logger = logging.getLogger(__name__)

class DatabaseService:
    """SQLite database service for the recommender system."""
    
    def __init__(self, db_path: str = "../data/amazon_2023/movies_games.db"):
        self.db_path = Path(db_path)
        self._ensure_database_exists()
    
    def _ensure_database_exists(self):
        """Ensure database file exists."""
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found at {self.db_path}")
    
    @contextmanager
    def get_connection(self):
        """Get database connection with automatic cleanup."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row  # Enable dictionary-like access
        try:
            yield conn
        finally:
            conn.close()
    
    def execute_query(self, query: str, params: tuple = None) -> List[Dict[str, Any]]:
        """Execute a SELECT query and return results."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if params:
                cursor.execute(query, params)
            else:
                cursor.execute(query)
            return [dict(row) for row in cursor.fetchall()]
    
    def execute_update(self, query: str, params: tuple = None) -> int:
        """Execute an INSERT/UPDATE/DELETE query and return affected rows."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if params:
                cursor.execute(query, params)
            else:
                cursor.execute(query)
            conn.commit()
            return cursor.rowcount
    
    # User operations
    def get_users(self, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        """Get users with pagination."""
        query = """
            SELECT external_id, created_at,
                   (SELECT COUNT(*) FROM interactions WHERE user_external_id = users.external_id) as total_ratings
            FROM users
            ORDER BY total_ratings DESC
            LIMIT ? OFFSET ?
        """
        return self.execute_query(query, (limit, offset))
    
    def get_user(self, user_external_id: str) -> Optional[Dict[str, Any]]:
        """Get user by external ID."""
        query = """
            SELECT external_id, created_at,
                   (SELECT COUNT(*) FROM interactions WHERE user_external_id = users.external_id) as total_ratings
            FROM users
            WHERE external_id = ?
        """
        results = self.execute_query(query, (user_external_id,))
        return results[0] if results else None
    
    def get_user_stats(self, user_external_id: str) -> Optional[Dict[str, Any]]:
        """Get detailed user statistics."""
        query = """
            SELECT 
                COUNT(*) as total_ratings,
                SUM(CASE WHEN domain = 'movie' THEN 1 ELSE 0 END) as movie_ratings,
                SUM(CASE WHEN domain = 'game' THEN 1 ELSE 0 END) as game_ratings,
                AVG(rating) as avg_rating,
                MIN(rating) as min_rating,
                MAX(rating) as max_rating
            FROM interactions
            WHERE user_external_id = ?
        """
        results = self.execute_query(query, (user_external_id,))
        return results[0] if results else None
    
    # Item operations
    def get_items(self, limit: int = 20, offset: int = 0, domain: str = "", search: str = "") -> List[Dict[str, Any]]:
        """Get items with pagination and filtering."""
        query = """
            SELECT external_id, title, description, domain, categories, image_url, price, main_category
            FROM items
            WHERE 1=1
        """
        params = []
        
        if domain:
            query += " AND domain = ?"
            params.append(domain)
        
        if search:
            query += " AND (title LIKE ? OR description LIKE ?)"
            params.extend([f"%{search}%", f"%{search}%"])
        
        query += " ORDER BY title LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        
        return self.execute_query(query, tuple(params))
    
    def get_item(self, item_external_id: str) -> Optional[Dict[str, Any]]:
        """Get item by external ID."""
        query = """
            SELECT external_id, title, description, domain, categories, image_url, price, main_category
            FROM items
            WHERE external_id = ?
        """
        results = self.execute_query(query, (item_external_id,))
        return results[0] if results else None
    
    def get_items_count(self, domain: str = "", search: str = "") -> int:
        """Get total count of items matching filters."""
        query = "SELECT COUNT(*) as count FROM items WHERE 1=1"
        params = []
        
        if domain:
            query += " AND domain = ?"
            params.append(domain)
        
        if search:
            query += " AND (title LIKE ? OR description LIKE ?)"
            params.extend([f"%{search}%", f"%{search}%"])
        
        result = self.execute_query(query, tuple(params))
        return result[0]['count'] if result else 0
    
    # Interaction operations
    def get_user_ratings(self, user_external_id: str, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        """Get user's ratings with item details."""
        query = """
            SELECT i.user_external_id, i.item_external_id, i.rating, i.timestamp, i.domain,
                   it.title, it.description, it.image_url, it.price
            FROM interactions i
            JOIN items it ON i.item_external_id = it.external_id
            WHERE i.user_external_id = ?
            ORDER BY i.timestamp DESC
            LIMIT ? OFFSET ?
        """
        return self.execute_query(query, (user_external_id, limit, offset))
    
    def get_item_ratings(self, item_external_id: str, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        """Get item's ratings."""
        query = """
            SELECT user_external_id, rating, timestamp
            FROM interactions
            WHERE item_external_id = ?
            ORDER BY timestamp DESC
            LIMIT ? OFFSET ?
        """
        return self.execute_query(query, (item_external_id, limit, offset))
    
    def get_item_stats(self, item_external_id: str) -> Optional[Dict[str, Any]]:
        """Get item statistics."""
        query = """
            SELECT 
                COUNT(*) as rating_count,
                AVG(rating) as average_rating,
                MIN(rating) as min_rating,
                MAX(rating) as max_rating
            FROM interactions
            WHERE item_external_id = ?
        """
        results = self.execute_query(query, (item_external_id,))
        return results[0] if results else None
    
    def add_rating(self, user_external_id: str, item_external_id: str, rating: float) -> bool:
        """Add or update a user rating."""
        # Check if rating already exists
        existing = self.execute_query(
            "SELECT 1 FROM interactions WHERE user_external_id = ? AND item_external_id = ?",
            (user_external_id, item_external_id)
        )
        
        if existing:
            # Update existing rating
            query = """
                UPDATE interactions 
                SET rating = ?, timestamp = strftime('%s', 'now')
                WHERE user_external_id = ? AND item_external_id = ?
            """
            params = (rating, user_external_id, item_external_id)
        else:
            # Insert new rating
            query = """
                INSERT INTO interactions (user_external_id, item_external_id, rating, timestamp, domain)
                VALUES (?, ?, ?, strftime('%s', 'now'), (SELECT domain FROM items WHERE external_id = ?))
            """
            params = (user_external_id, item_external_id, rating, item_external_id)
        
        try:
            self.execute_update(query, params)
            return True
        except Exception as e:
            logger.error(f"Failed to save rating: {e}")
            return False
    
    # Search operations
    def search_items(self, query: str, domain: str = "", limit: int = 20) -> List[Dict[str, Any]]:
        """Search items by title or description."""
        sql_query = """
            SELECT external_id, title, description, domain, categories, image_url, price, main_category
            FROM items
            WHERE (title LIKE ? OR description LIKE ?)
        """
        params = [f"%{query}%", f"%{query}%"]
        
        if domain:
            sql_query += " AND domain = ?"
            params.append(domain)
        
        sql_query += " ORDER BY title LIMIT ?"
        params.append(limit)
        
        return self.execute_query(sql_query, tuple(params))
    
    # Trending operations
    def get_trending_items(self, domain: str = "", limit: int = 10) -> List[Dict[str, Any]]:
        """Get trending items (most rated items)."""
        query = """
            SELECT i.external_id, i.title, i.description, i.domain, i.image_url, i.price,
                   COUNT(*) as rating_count, AVG(ir.rating) as avg_rating
            FROM items i
            JOIN interactions ir ON i.external_id = ir.item_external_id
            WHERE 1=1
        """
        params = []
        
        if domain:
            query += " AND i.domain = ?"
            params.append(domain)
        
        query += """
            GROUP BY i.external_id, i.title, i.description, i.domain, i.image_url, i.price
            ORDER BY rating_count DESC, avg_rating DESC
            LIMIT ?
        """
        params.append(limit)
        
        return self.execute_query(query, tuple(params))
    
    # Similar items (basic implementation)
    def get_similar_items(self, item_external_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Get similar items (same domain, similar category)."""
        query = """
            SELECT i.external_id, i.title, i.description, i.domain, i.image_url, i.price
            FROM items i
            WHERE i.domain = (SELECT domain FROM items WHERE external_id = ?)
            AND i.external_id != ?
            ORDER BY RANDOM()
            LIMIT ?
        """
        return self.execute_query(query, (item_external_id, item_external_id, limit))
    
    # Health check
    def health_check(self) -> Dict[str, Any]:
        """Check database health."""
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) as users FROM users")
                user_count = cursor.fetchone()['users']
                
                cursor.execute("SELECT COUNT(*) as items FROM items")
                item_count = cursor.fetchone()['items']
                
                cursor.execute("SELECT COUNT(*) as interactions FROM interactions")
                interaction_count = cursor.fetchone()['interactions']
                
                return {
                    "status": "healthy",
                    "database": str(self.db_path),
                    "users": user_count,
                    "items": item_count,
                    "interactions": interaction_count
                }
        except Exception as e:
            logger.error(f"Database health check failed: {e}")
            return {
                "status": "unhealthy",
                "error": str(e)
            }

# Global database instance
db_service = DatabaseService()
