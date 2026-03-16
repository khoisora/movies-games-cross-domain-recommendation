"""Amazon Movies + Games cross-domain dataset builder.

Creates a balanced cross-domain dataset from Amazon Movies & TV and Video Games
categories to test cross-domain recommendation models under different
sparsity conditions.
"""

from __future__ import annotations

import gzip
import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def load_amazon_category(
    category_path: Path,
    max_reviews: Optional[int] = None,
    min_rating: float = 1.0,
    min_helpful: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Amazon category data from jsonl.gz files.
    
    Args:
        category_path: Path to category directory (should contain reviews.jsonl.gz and meta.jsonl.gz)
        max_reviews: Maximum number of reviews to load per category
        min_rating: Minimum rating to include (1-5)
        min_helpful: Minimum helpful votes to include
        
    Returns:
        (reviews_df, meta_df) tuple
    """
    reviews_path = category_path / "reviews.jsonl.gz"
    meta_path = category_path / "meta.jsonl.gz"
    
    if not reviews_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Missing data files in {category_path}")
    
    # Load reviews
    reviews = []
    with gzip.open(reviews_path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                if data.get("overall", 0) >= min_rating:
                    if data.get("helpful", [0, 0])[0] >= min_helpful:
                        reviews.append({
                            "user_id": data["reviewerID"],
                            "item_id": data["asin"],
                            "rating": data["overall"],
                            "timestamp": data.get("unixReviewTime", 0),
                            "helpful": data.get("helpful", [0, 0])[0],
                            "text": data.get("reviewText", ""),
                        })
                if max_reviews and len(reviews) >= max_reviews:
                    break
            except (json.JSONDecodeError, KeyError) as e:
                continue
    
    reviews_df = pd.DataFrame(reviews)
    
    # Load metadata
    meta = []
    with gzip.open(meta_path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                meta.append({
                    "item_id": data["asin"],
                    "title": data.get("title", ""),
                    "description": data.get("description", ""),
                    "categories": data.get("categories", []),
                    "brand": data.get("brand", ""),
                    "price": data.get("price", ""),
                })
            except (json.JSONDecodeError, KeyError):
                continue
    
    meta_df = pd.DataFrame(meta)
    
    logger.info(f"Loaded {len(reviews_df)} reviews and {len(meta_df)} items from {category_path.name}")
    return reviews_df, meta_df


def build_two_domain_dataset(
    movies_path: Optional[Path] = None,
    games_path: Optional[Path] = None,
    max_reviews_per_domain: int = 50000,
    min_user_interactions: int = 5,
    min_item_interactions: int = 5,
    positive_threshold: float = 4.0,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Build unified Movies + Games cross-domain dataset.
    
    Args:
        movies_path: Path to Movies & TV category directory
        games_path: Path to Video Games category directory
        max_reviews_per_domain: Maximum reviews per domain
        min_user_interactions: Minimum interactions per user
        min_item_interactions: Minimum interactions per item
        positive_threshold: Rating threshold for positive interactions
        
    Returns:
        (interactions_df, items_df, density) tuple
    """
    logger.info("Building Movies + Games cross-domain dataset...")
    
    # Load available domains
    domain_data = []
    
    if movies_path and movies_path.exists():
        movies_reviews, movies_meta = load_amazon_category(
            movies_path, max_reviews=max_reviews_per_domain, min_rating=1.0
        )
        movies_reviews["domain"] = "movies"
        movies_meta["domain"] = "movies"
        domain_data.append(("movies", movies_reviews, movies_meta))
    
    if games_path and games_path.exists():
        games_reviews, games_meta = load_amazon_category(
            games_path, max_reviews=max_reviews_per_domain, min_rating=1.0
        )
        games_reviews["domain"] = "games"
        games_meta["domain"] = "games"
        domain_data.append(("games", games_reviews, games_meta))
    
    if not domain_data:
        raise ValueError("No valid domain paths provided")
    
    # Combine all domains
    all_reviews = pd.concat([data[1] for data in domain_data], ignore_index=True)
    all_meta = pd.concat([data[2] for data in domain_data], ignore_index=True)
    
    # Filter to users with minimum interactions
    user_counts = all_reviews["user_id"].value_counts()
    valid_users = user_counts[user_counts >= min_user_interactions].index
    filtered_reviews = all_reviews[all_reviews["user_id"].isin(valid_users)]
    
    # Filter to items with minimum interactions
    item_counts = filtered_reviews["item_id"].value_counts()
    valid_items = item_counts[item_counts >= min_item_interactions].index
    filtered_reviews = filtered_reviews[filtered_reviews["item_id"].isin(valid_items)]
    
    # Filter metadata to only include valid items
    filtered_meta = all_meta[all_meta["item_id"].isin(valid_items)]
    
    # Create unified interactions DataFrame
    interactions_df = filtered_reviews.rename(columns={
        "user_id": "user_external_id",
        "item_id": "item_external_id",
        "rating": "rating",
        "timestamp": "timestamp",
        "domain": "domain",
    }).copy()
    
    # Create unified items DataFrame
    items_df = filtered_meta.rename(columns={
        "item_id": "external_id",
        "title": "title",
        "description": "description",
        "categories": "categories",
        "brand": "brand",
        "price": "price",
        "domain": "domain",
    }).copy()
    
    # Add categories as string for compatibility
    items_df["categories"] = items_df["categories"].apply(
        lambda cats: ", ".join(cats[0]) if cats and isinstance(cats, list) and cats else ""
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
    logger.info(f"Two-Domain Dataset Statistics:")
    logger.info(f"  Users: {n_users}")
    logger.info(f"  Items: {n_items}")
    logger.info(f"  Interactions: {n_interactions}")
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
        logger.info(f"  {domain}: {stats['users']} users, {stats['items']} items, {stats['interactions']} interactions")
    
    # Calculate domain ratios
    if len(domain_stats) >= 2:
        base_interactions = domain_stats.iloc[0]["interactions"]
        logger.info(f"Domain Ratios (relative to {domain_stats.index[0]}):")
        for domain, stats in domain_stats.iterrows():
            ratio = stats["interactions"] / base_interactions
            logger.info(f"  {domain}: 1:{ratio:.1f}")
    
    # Rating distribution
    rating_dist = interactions_df["rating"].value_counts().sort_index()
    logger.info(f"Rating Distribution:")
    for rating, count in rating_dist.items():
        logger.info(f"  {rating} stars: {count} ({count/n_interactions*100:.1f}%)")
    
    # Positive interactions (for implicit models)
    positive_interactions = interactions_df[interactions_df["rating"] >= positive_threshold]
    logger.info(f"Positive interactions (≥{positive_threshold}): {len(positive_interactions)} ({len(positive_interactions)/n_interactions*100:.1f}%)")
    
    return interactions_df, items_df, density




if __name__ == "__main__":
    import logging
    from pathlib import Path
    
    logging.basicConfig(level=logging.INFO)
    
    # This file now only contains real data processing functions
    # Use build_two_domain_dataset() with real Amazon data paths
    logger.info("Amazon Movies + Games dataset builder ready")
    logger.info("Use build_two_domain_dataset() with real data paths to process datasets")
