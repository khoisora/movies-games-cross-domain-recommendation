"""Local Amazon Cross-Domain Dataset Builder.

Uses the existing Movies + Games Amazon data we have locally to build
a 2-domain dataset with real data patterns.
"""

from __future__ import annotations

import gzip
import json
import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def load_local_amazon_data(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load existing Amazon Movies + Games data."""
    logger.info("Loading local Amazon Movies + Games data...")
    
    # Load movies data
    movies_reviews_file = data_dir / "movies_reviews.jsonl.gz"
    movies_meta_file = data_dir / "movies_meta.jsonl.gz"
    
    movies_reviews = []
    with gzip.open(movies_reviews_file, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                movies_reviews.append({
                    "user_id": data["user_id"],
                    "item_id": data["asin"],
                    "rating": data["rating"],
                    "timestamp": data["timestamp"],
                    "domain": "movies",
                })
            except (json.JSONDecodeError, KeyError):
                continue
    
    movies_meta = []
    with gzip.open(movies_meta_file, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                movies_meta.append({
                    "item_id": data["parent_asin"],
                    "title": data["title"],
                    "description": data.get("description", ""),
                    "categories": data.get("categories", []),
                    "domain": "movies",
                })
            except (json.JSONDecodeError, KeyError):
                continue
    
    # Load games data
    games_reviews_file = data_dir / "games_reviews.jsonl.gz"
    games_meta_file = data_dir / "games_meta.jsonl.gz"
    
    games_reviews = []
    with gzip.open(games_reviews_file, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                games_reviews.append({
                    "user_id": data["user_id"],
                    "item_id": data["asin"],
                    "rating": data["rating"],
                    "timestamp": data["timestamp"],
                    "domain": "games",
                })
            except (json.JSONDecodeError, KeyError):
                continue
    
    games_meta = []
    with gzip.open(games_meta_file, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                games_meta.append({
                    "item_id": data["parent_asin"],
                    "title": data["title"],
                    "description": data.get("description", ""),
                    "categories": data.get("categories", []),
                    "domain": "games",
                })
            except (json.JSONDecodeError, KeyError):
                continue
    
    # Combine real data
    all_reviews = pd.DataFrame(movies_reviews + games_reviews)
    all_meta = pd.DataFrame(movies_meta + games_meta)
    
    logger.info(f"Loaded real data: {len(all_reviews):,} interactions, {len(all_meta):,} items")
    return all_reviews, all_meta


def build_two_domain_real_dataset(
    data_dir: Path,
    output_dir: Path,
    min_user_interactions: int = 5,
    min_item_interactions: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    """Build 2-domain dataset using real Movies + Games data."""
    logger.info("Building 2-domain dataset with real Movies + Games...")
    
    # Load existing real data
    real_reviews, real_meta = load_local_amazon_data(data_dir)
    
    logger.info(f"Loaded real data: {len(real_reviews):,} interactions, {len(real_meta):,} items")
    
    # Use only the real data (no books)
    all_reviews = real_reviews
    all_meta = real_meta
    
    # Filter by minimum interactions
    logger.info("Filtering by minimum interactions...")
    
    user_counts = all_reviews["user_id"].value_counts()
    valid_users = user_counts[user_counts >= min_user_interactions].index
    filtered_reviews = all_reviews[all_reviews["user_id"].isin(valid_users)]
    
    item_counts = filtered_reviews["item_id"].value_counts()
    valid_items = item_counts[item_counts >= min_item_interactions].index
    filtered_reviews = filtered_reviews[filtered_reviews["item_id"].isin(valid_items)]
    
    # Filter metadata
    filtered_meta = all_meta[all_meta["item_id"].isin(valid_items)]
    
    # Create unified DataFrames
    interactions_df = filtered_reviews.rename(columns={
        "user_id": "user_external_id",
        "item_id": "item_external_id",
        "rating": "rating",
        "timestamp": "timestamp",
        "domain": "domain",
    }).copy()
    
    items_df = filtered_meta.rename(columns={
        "item_id": "external_id",
        "title": "title",
        "description": "description",
        "categories": "categories",
        "domain": "domain",
    }).copy()
    
    # Convert categories to string
    items_df["categories"] = items_df["categories"].apply(
        lambda cats: ", ".join(cats) if isinstance(cats, list) else str(cats)
    )
    
    # Remove duplicates
    interactions_df = interactions_df.drop_duplicates(
        subset=["user_external_id", "item_external_id"]
    )
    items_df = items_df.drop_duplicates(subset=["external_id"])
    
    # Calculate density
    n_users = interactions_df["user_external_id"].nunique()
    n_items = interactions_df["item_external_id"].nunique()
    n_interactions = len(interactions_df)
    density = n_interactions / (n_users * n_items)
    
    # Log statistics
    logger.info(f"Two-Domain Real Dataset Statistics:")
    logger.info(f"  Users: {n_users:,}")
    logger.info(f"  Items: {n_items:,}")
    logger.info(f"  Interactions: {n_interactions:,}")
    logger.info(f"  Density: {density:.6f}")
    
    # Domain distribution
    domain_stats = interactions_df.groupby("domain").agg({
        "user_external_id": "nunique",
        "item_external_id": "nunique", 
        "rating": "count",
    }).rename(columns={
        "user_external_id": "users",
        "item_external_id": "items",
        "rating": "interactions"
    })
    
    logger.info(f"Domain Distribution:")
    for domain, stats in domain_stats.iterrows():
        logger.info(f"  {domain}: {stats['users']:,} users, {stats['items']:,} items, {stats['interactions']:,} interactions")
    
    # Rating distribution
    rating_dist = interactions_df["rating"].value_counts().sort_index()
    logger.info(f"Rating Distribution:")
    for rating, count in rating_dist.items():
        logger.info(f"  {rating} stars: {count:,} ({count/n_interactions*100:.1f}%)")
    
    # Save dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    interactions_df.to_json(output_dir / "interactions.jsonl", orient="records", lines=True)
    items_df.to_json(output_dir / "items.jsonl", orient="records", lines=True)
    
    logger.info(f"Saved two-domain real dataset to {output_dir}")
    return interactions_df, items_df, density


if __name__ == "__main__":
    import logging
    from pathlib import Path
    
    logging.basicConfig(level=logging.INFO)
    
    # Build dataset
    data_dir = Path("data/raw")
    output_dir = Path("data/two_domain_real")
    
    try:
        interactions, items, density = build_two_domain_real_dataset(
            data_dir=data_dir,
            output_dir=output_dir,
            min_user_interactions=5,
            min_item_interactions=5,
        )
        
        logger.info(f"Successfully built two-domain real dataset!")
        logger.info(f"Final density: {density:.6f}")
        
    except Exception as e:
        logger.error(f"Failed to build dataset: {e}")
        import traceback
        traceback.print_exc()
