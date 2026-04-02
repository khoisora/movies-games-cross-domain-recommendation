"""SQLite Database Service for Movies & Games Recommender."""

import sqlite3
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from contextlib import contextmanager

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_DB_PATH = _PROJECT_ROOT / "ml" / "data" / "amazon_2023" / "movies_games.db"


class DatabaseService:
    """SQLite database service for the recommender system."""

    def __init__(self, db_path: str | Path = _DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self._ensure_database_exists()

    def _ensure_database_exists(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.db_path.exists():
            logger.warning("Database not found at %s — creating empty DB. Run dump_to_sqlite.py first.", self.db_path)
            conn = sqlite3.connect(self.db_path)
            conn.close()

    @contextmanager
    def get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def execute_query(self, query: str, params: tuple = None) -> List[Dict[str, Any]]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params or ())
            return [dict(row) for row in cursor.fetchall()]

    def execute_update(self, query: str, params: tuple = None) -> int:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params or ())
            conn.commit()
            return cursor.rowcount

    # ── Users ─────────────────────────────────────────────────────────────────

    def get_users(self, limit: int = 100, offset: int = 0,
                  min_ratings: int = 0, max_ratings: int = 0) -> List[Dict[str, Any]]:
        """Return sample users ordered by rating count."""
        query = """SELECT id, external_id, name, avatar, taste_summary,
                          total_ratings, avg_rating, movie_ratings, game_ratings
                   FROM users WHERE 1=1"""
        params: list = []
        if min_ratings > 0:
            query += " AND total_ratings >= ?"
            params.append(min_ratings)
        if max_ratings > 0:
            query += " AND total_ratings <= ?"
            params.append(max_ratings)
        query += " ORDER BY total_ratings DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        return self.execute_query(query, tuple(params))

    def get_user(self, user_id: int) -> Optional[Dict[str, Any]]:
        """Get user by integer id."""
        rows = self.execute_query(
            """SELECT id, external_id, name, avatar, taste_summary,
                      total_ratings, avg_rating, movie_ratings, game_ratings
               FROM users WHERE id = ?""",
            (user_id,),
        )
        return rows[0] if rows else None

    def get_user_by_external_id(self, external_id: str) -> Optional[Dict[str, Any]]:
        rows = self.execute_query(
            """SELECT id, external_id, name, avatar, taste_summary,
                      total_ratings, avg_rating, movie_ratings, game_ratings
               FROM users WHERE external_id = ?""",
            (external_id,),
        )
        return rows[0] if rows else None

    def get_user_stats(self, user_id: int) -> Optional[Dict[str, Any]]:
        user = self.get_user(user_id)
        if not user:
            return None
        return {
            "total_ratings": user["total_ratings"],
            "movie_ratings": user["movie_ratings"],
            "game_ratings":  user["game_ratings"],
            "avg_rating":    user["avg_rating"],
        }

    def create_user(self, name: str) -> Optional[Dict[str, Any]]:
        """Insert a brand-new user and return it."""
        import uuid
        external_id = f"new_{uuid.uuid4().hex[:12]}"
        avatars = ["🎬", "🎮", "🌟", "🎭", "🎯", "🏆", "🎪", "🎸", "🎲", "🎃"]
        with self.get_connection() as conn:
            c = conn.cursor()
            c.execute("SELECT COALESCE(MAX(id), -1) + 1 FROM users")
            new_id = c.fetchone()[0]
            avatar = avatars[new_id % len(avatars)]
            c.execute(
                """INSERT INTO users
                   (id, external_id, name, avatar, taste_summary,
                    total_ratings, avg_rating, movie_ratings, game_ratings, created_at)
                   VALUES (?, ?, ?, ?, ?, 0, 0.0, 0, 0, datetime('now'))""",
                (new_id, external_id, name, avatar, "New User"),
            )
            conn.commit()
        return self.get_user(new_id)

    # ── Items ─────────────────────────────────────────────────────────────────

    _ITEM_COLS = """idx, external_id, title, description, domain,
                    categories, features, main_category, price, image_url,
                    rating_count, avg_rating"""

    def get_item_by_idx(self, idx: int) -> Optional[Dict[str, Any]]:
        rows = self.execute_query(
            f"SELECT {self._ITEM_COLS} FROM items WHERE idx = ?", (idx,)
        )
        return rows[0] if rows else None

    def get_item(self, item_id: str) -> Optional[Dict[str, Any]]:
        rows = self.execute_query(
            f"SELECT {self._ITEM_COLS} FROM items WHERE external_id = ?", (item_id,)
        )
        return rows[0] if rows else None

    def get_items_bulk(self, item_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """Return {external_id: item_dict} for a list of external_ids."""
        if not item_ids:
            return {}
        placeholders = ",".join("?" * len(item_ids))
        rows = self.execute_query(
            f"SELECT {self._ITEM_COLS} FROM items WHERE external_id IN ({placeholders})",
            tuple(item_ids),
        )
        return {r["external_id"]: r for r in rows}

    def get_items(self, limit: int = 20, offset: int = 0, domain: str = "", search: str = "") -> List[Dict[str, Any]]:
        query = f"SELECT {self._ITEM_COLS} FROM items WHERE 1=1"
        params: list = []
        if domain:
            query += " AND domain = ?"
            params.append(domain)
        if search:
            query += " AND (title LIKE ? OR description LIKE ?)"
            params.extend([f"%{search}%", f"%{search}%"])
        query += " ORDER BY rating_count DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        return self.execute_query(query, tuple(params))

    def get_items_count(self, domain: str = "", search: str = "") -> int:
        query = "SELECT COUNT(*) as count FROM items WHERE 1=1"
        params: list = []
        if domain:
            query += " AND domain = ?"
            params.append(domain)
        if search:
            query += " AND (title LIKE ? OR description LIKE ?)"
            params.extend([f"%{search}%", f"%{search}%"])
        result = self.execute_query(query, tuple(params))
        return result[0]["count"] if result else 0

    def search_items(self, query: str, domain: str = "", limit: int = 20) -> List[Dict[str, Any]]:
        sql = f"""SELECT {self._ITEM_COLS} FROM items
                  WHERE (title LIKE ? OR description LIKE ?)"""
        params: list = [f"%{query}%", f"%{query}%"]
        if domain:
            sql += " AND domain = ?"
            params.append(domain)
        sql += " ORDER BY rating_count DESC LIMIT ?"
        params.append(limit)
        return self.execute_query(sql, tuple(params))

    def get_similar_items(self, item_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        return self.execute_query(
            f"""SELECT {self._ITEM_COLS} FROM items
                WHERE domain = (SELECT domain FROM items WHERE external_id = ?)
                  AND external_id != ?
                ORDER BY rating_count DESC
                LIMIT ?""",
            (item_id, item_id, limit),
        )

    def get_similar_items_by_idx(self, idx: int, limit: int = 10) -> List[Dict[str, Any]]:
        return self.execute_query(
            f"""SELECT {self._ITEM_COLS} FROM items
                WHERE domain = (SELECT domain FROM items WHERE idx = ?)
                  AND idx != ?
                ORDER BY rating_count DESC
                LIMIT ?""",
            (idx, idx, limit),
        )

    def get_trending_items(self, domain: str = "", limit: int = 10) -> List[Dict[str, Any]]:
        query = f"SELECT {self._ITEM_COLS} FROM items WHERE rating_count > 0"
        params: list = []
        if domain:
            query += " AND domain = ?"
            params.append(domain)
        query += " ORDER BY rating_count DESC, avg_rating DESC LIMIT ?"
        params.append(limit)
        return self.execute_query(query, tuple(params))

    # ── Ratings ───────────────────────────────────────────────────────────────

    def get_user_ratings(self, external_id: str, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        return self.execute_query(
            """SELECT r.user_id, r.item_id, r.rating, r.timestamp, r.domain,
                      it.idx as item_idx, it.title, it.description, it.image_url,
                      it.price, it.categories, it.features
               FROM ratings r
               JOIN items it ON r.item_id = it.external_id
               WHERE r.user_id = ?
               ORDER BY r.timestamp DESC
               LIMIT ? OFFSET ?""",
            (external_id, limit, offset),
        )

    def get_user_ratings_by_id(self, user_id: int, limit: int = 100) -> List[Dict[str, Any]]:
        user = self.get_user(user_id)
        if not user:
            return []
        return self.get_user_ratings(user["external_id"], limit=limit)

    def add_rating(self, user_id: str, item_id: str, rating: float) -> bool:
        existing = self.execute_query(
            "SELECT 1 FROM ratings WHERE user_id = ? AND item_id = ?",
            (user_id, item_id),
        )
        if existing:
            query = """UPDATE ratings SET rating = ?, timestamp = datetime('now')
                       WHERE user_id = ? AND item_id = ?"""
            params = (rating, user_id, item_id)
        else:
            query = """INSERT INTO ratings (user_id, item_id, rating, timestamp, domain)
                       VALUES (?, ?, ?, datetime('now'),
                               (SELECT domain FROM items WHERE external_id = ?))"""
            params = (user_id, item_id, rating, item_id)
        try:
            self.execute_update(query, params)
            return True
        except Exception as e:
            logger.error("Failed to save rating: %s", e)
            return False

    def add_rating_by_idx(self, user_id: int, item_idx: int, rating: float) -> bool:
        user = self.get_user(user_id)
        if not user:
            return False
        item = self.get_item_by_idx(item_idx)
        if not item:
            return False
        return self.add_rating(user["external_id"], item["external_id"], rating)

    def get_user_rating_for_item_idx(self, user_id: int, item_idx: int) -> Optional[float]:
        """Return the user's rating for an item (by idx), if any."""
        user = self.get_user(user_id)
        if not user:
            return None
        item = self.get_item_by_idx(item_idx)
        if not item:
            return None
        rows = self.execute_query(
            "SELECT rating FROM ratings WHERE user_id = ? AND item_id = ? LIMIT 1",
            (user["external_id"], item["external_id"]),
        )
        if not rows:
            return None
        try:
            return float(rows[0]["rating"])
        except Exception:
            return None

    def get_user_rating_map_by_idx(self, user_id: int, limit: int = 5000) -> Dict[int, float]:
        """Return {item_idx: rating} for a user's recent ratings."""
        user = self.get_user(user_id)
        if not user:
            return {}
        out: Dict[int, float] = {}
        for r in self.get_user_ratings(user["external_id"], limit=limit):
            iidx = r.get("item_idx")
            if iidx is None:
                continue
            try:
                out[int(iidx)] = float(r.get("rating") or 0.0)
            except Exception:
                continue
        return out

    # ── Health ────────────────────────────────────────────────────────────────

    def health_check(self) -> Dict[str, Any]:
        try:
            with self.get_connection() as conn:
                c = conn.cursor()
                users   = c.execute("SELECT COUNT(*) FROM users").fetchone()[0]
                items   = c.execute("SELECT COUNT(*) FROM items").fetchone()[0]
                ratings = c.execute("SELECT COUNT(*) FROM ratings").fetchone()[0]
                return {"status": "healthy", "database": str(self.db_path),
                        "users": users, "items": items, "ratings": ratings}
        except Exception as e:
            logger.error("Database health check failed: %s", e)
            return {"status": "unhealthy", "error": str(e)}


db_service = DatabaseService()
