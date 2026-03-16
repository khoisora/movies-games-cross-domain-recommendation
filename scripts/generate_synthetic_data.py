"""Generate synthetic interaction data for benchmarking models.

Creates realistic user-item interaction patterns with:
- Power-law rating distribution
- Domain preferences (movies vs games)
- Temporal patterns
- Varying user activity levels
"""

import argparse
import logging
import random
import sys
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config.settings import get_settings
from app.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def generate_synthetic_data(
    num_users: int = 1000,
    num_movies: int = 500,
    num_games: int = 300,
    avg_interactions_per_user: float = 20.0,
    output_dir: Path = Path("data/processed"),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate synthetic users, items, and interactions."""
    
    random.seed(42)
    np.random.seed(42)
    
    # Generate users
    users = []
    for i in range(num_users):
        # Domain preference (0=movies only, 1=games only, 0.5=mixed)
        domain_pref = np.random.beta(2, 2)  # Beta distribution for variety
        
        users.append({
            "id": i,
            "user_external_id": f"user_{i}",
            "domain_preference": domain_pref,
        })
    
    # Generate items
    items = []
    
    # Movies
    movie_genres = ["Action", "Comedy", "Drama", "Thriller", "Sci-Fi", "Romance"]
    for i in range(num_movies):
        items.append({
            "id": i,
            "item_external_id": f"movie_{i}",
            "title": f"Movie {i}",
            "genres": random.choice(movie_genres),
            "domain": "movie",
            "description": f"Description for movie {i}",
        })
    
    # Games
    game_genres = ["Action", "RPG", "Strategy", "Simulation", "Sports", "Adventure"]
    for i in range(num_games):
        items.append({
            "id": num_movies + i,
            "item_external_id": f"game_{i}",
            "title": f"Game {i}",
            "genres": random.choice(game_genres),
            "domain": "game",
            "description": f"Description for game {i}",
        })
    
    # Generate interactions
    interactions = []
    
    for user in users:
        # Number of interactions follows power-law
        num_interactions = np.random.pareto(1.5) * avg_interactions_per_user
        num_interactions = max(1, min(int(num_interactions), 100))  # Clamp between 1-100
        
        for _ in range(num_interactions):
            # Choose domain based on user preference
            if random.random() < user["domain_preference"]:
                # Prefer movies
                item_id = random.randint(0, num_movies - 1)
                domain = "movie"
            else:
                # Prefer games
                item_id = random.randint(num_movies, num_movies + num_games - 1)
                domain = "game"
            
            # Rating follows normal distribution centered around 3.5
            rating = np.clip(np.random.normal(3.5, 1.2), 1.0, 5.0)
            
            # Random timestamp in last 2 years
            timestamp = pd.Timestamp.now() - pd.Timedelta(
                days=random.randint(0, 730),
                hours=random.randint(0, 23),
                minutes=random.randint(0, 59)
            )
            
            interactions.append({
                "user_external_id": user["user_external_id"],
                "item_external_id": str(item_id),
                "rating": rating,
                "timestamp": timestamp,
                "domain": domain,
                "review_text": f"Review for item {item_id}",
            })
    
    # Convert to DataFrames
    users_df = pd.DataFrame(users)
    items_df = pd.DataFrame(items)
    interactions_df = pd.DataFrame(interactions)
    
    logger.info(f"Generated synthetic data:")
    logger.info(f"  Users: {len(users_df)}")
    logger.info(f"  Items: {len(items_df)} (movies: {num_movies}, games: {num_games})")
    logger.info(f"  Interactions: {len(interactions_df)}")
    logger.info(f"  Avg interactions per user: {len(interactions_df) / len(users_df):.1f}")
    
    return users_df, items_df, interactions_df


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Generate synthetic benchmark data")
    parser.add_argument("--num-users", type=int, default=1000, help="Number of users")
    parser.add_argument("--num-movies", type=int, default=500, help="Number of movies")
    parser.add_argument("--num-games", type=int, default=300, help="Number of games")
    parser.add_argument("--avg-interactions", type=float, default=20.0, help="Avg interactions per user")
    parser.add_argument("--output-dir", type=str, default="data/processed", help="Output directory")
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    users_df, items_df, interactions_df = generate_synthetic_data(
        num_users=args.num_users,
        num_movies=args.num_movies,
        num_games=args.num_games,
        avg_interactions_per_user=args.avg_interactions,
        output_dir=output_dir,
    )
    
    # Save to parquet files
    users_df.to_parquet(output_dir / "users.parquet", index=False)
    items_df.to_parquet(output_dir / "items.parquet", index=False)
    interactions_df.to_parquet(output_dir / "interactions.parquet", index=False)
    
    logger.info(f"Saved synthetic data to {output_dir}")


if __name__ == "__main__":
    main()
