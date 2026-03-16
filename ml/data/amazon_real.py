"""Real Amazon Cross-Domain Dataset Builder.

Downloads and processes actual Amazon datasets for Books, Movies & TV, 
and Video Games to create high-quality cross-domain recommendation data.
"""

from __future__ import annotations

import gzip
import json
import logging
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import requests

logger = logging.getLogger(__name__)

# Amazon dataset URLs (5-core subsets only)
AMAZON_DATASETS = {
    "movies": {
        "reviews": "https://jmcauley.ucsd.edu/data/amazon_v2/categoryFilesSmall/Movies_and_TV_5.json.gz",
        "meta": "https://nijianmo.github.io/amazon/data/meta_Movies_and_TV.json.gz",
    },
    "games": {
        "reviews": "https://jmcauley.ucsd.edu/data/amazon_v2/categoryFilesSmall/Video_Games_5.json.gz",
        "meta": "https://nijianmo.github.io/amazon/data/meta_Video_Games.json.gz",
    },
}


def download_file(url: str, output_path: Path, chunk_size: int = 8192) -> bool:
    """Download file with progress reporting."""
    try:
        logger.info(f"Downloading {url} to {output_path}")
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        downloaded = 0
        
        with open(output_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        progress = (downloaded / total_size) * 100
                        print(f"\rProgress: {progress:.1f}%", end='', flush=True)
        
        print()  # New line after progress
        logger.info(f"Downloaded {downloaded / (1024*1024):.1f} MB")
        return True
        
    except Exception as e:
        logger.error(f"Failed to download {url}: {e}")
        return False


def load_amazon_reviews_gz(file_path: Path, max_reviews: Optional[int] = None) -> pd.DataFrame:
    """Load Amazon reviews from gzipped JSON file."""
    reviews = []
    
    try:
        with gzip.open(file_path, 'rt', encoding='utf-8') as f:
            for line_num, line in enumerate(f):
                if max_reviews and len(reviews) >= max_reviews:
                    break
                    
                try:
                    data = json.loads(line.strip())
                    
                    # Extract relevant fields
                    review = {
                        "user_id": data.get("reviewerID", ""),
                        "item_id": data.get("asin", ""),
                        "rating": float(data.get("overall", 0)),
                        "timestamp": int(data.get("unixReviewTime", 0)),
                        "review_text": data.get("reviewText", ""),
                        "summary": data.get("summary", ""),
                        "helpful": data.get("helpful", [0, 0])[0],
                        "verified": data.get("verified", False),
                    }
                    
                    # Filter valid reviews
                    if review["user_id"] and review["item_id"] and review["rating"] > 0:
                        reviews.append(review)
                        
                except (json.JSONDecodeError, KeyError, ValueError) as e:
                    continue
                    
                if line_num % 100000 == 0:
                    logger.info(f"Processed {line_num:,} lines, {len(reviews):,} valid reviews")
                    
    except Exception as e:
        logger.error(f"Error reading reviews file {file_path}: {e}")
        return pd.DataFrame()
    
    logger.info(f"Loaded {len(reviews):,} valid reviews from {file_path}")
    return pd.DataFrame(reviews)


def load_amazon_meta_gz(file_path: Path, max_items: Optional[int] = None) -> pd.DataFrame:
    """Load Amazon metadata from gzipped JSON file."""
    items = []
    
    try:
        with gzip.open(file_path, 'rt', encoding='utf-8') as f:
            for line_num, line in enumerate(f):
                if max_items and len(items) >= max_items:
                    break
                    
                try:
                    data = json.loads(line.strip())
                    
                    # Extract relevant fields
                    item = {
                        "item_id": data.get("asin", ""),
                        "title": data.get("title", ""),
                        "description": data.get("description", ""),
                        "brand": data.get("brand", ""),
                        "price": data.get("price", ""),
                        "categories": data.get("categories", []),
                        "sales_rank": data.get("salesRank", {}),
                        "also_bought": data.get("also_buy", []),
                        "also_viewed": data.get("also_view", []),
                    }
                    
                    # Clean up categories
                    if item["categories"]:
                        # Flatten category hierarchy
                        flat_categories = []
                        for cat_list in item["categories"]:
                            if isinstance(cat_list, list):
                                flat_categories.extend(cat_list)
                        item["categories"] = flat_categories
                    
                    # Filter valid items
                    if item["item_id"] and item["title"]:
                        items.append(item)
                        
                except (json.JSONDecodeError, KeyError, ValueError) as e:
                    continue
                    
                if line_num % 50000 == 0:
                    logger.info(f"Processed {line_num:,} lines, {len(items):,} valid items")
                    
    except Exception as e:
        logger.error(f"Error reading metadata file {file_path}: {e}")
        return pd.DataFrame()
    
    logger.info(f"Loaded {len(items):,} valid items from {file_path}")
    return pd.DataFrame(items)


def build_real_amazon_dataset(
    output_dir: Path,
    domains: list[str] = ["movies", "games"],
    max_reviews_per_domain: int = 100000,
    max_items_per_domain: int = 50000,
    min_user_interactions: int = 5,
    min_item_interactions: int = 5,
    force_download: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    """Build real Amazon cross-domain dataset using 5-core subsets.
    
    Args:
        output_dir: Directory to save processed dataset
        domains: List of domains to include
        max_reviews_per_domain: Maximum reviews per domain
        max_items_per_domain: Maximum items per domain
        min_user_interactions: Minimum interactions per user
        min_item_interactions: Minimum interactions per item
        force_download: Force re-download even if files exist
        
    Returns:
        (interactions_df, items_df, density) tuple
    """
    logger.info(f"Building real Amazon dataset for domains: {domains}")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    all_reviews = []
    all_items = []
    
    for domain in domains:
        logger.info(f"Processing {domain} domain...")
        
        # Use 5-core dataset URLs
        reviews_url = AMAZON_DATASETS[domain]["reviews"]
        meta_url = AMAZON_DATASETS[domain]["meta"]
        reviews_file = output_dir / f"{domain}_reviews_5core.json.gz"
        meta_file = output_dir / f"{domain}_meta_5core.json.gz"
        
        # Download files if needed
        if not reviews_file.exists() or force_download:
            if not download_file(reviews_url, reviews_file):
                logger.error(f"Failed to download {domain} reviews")
                continue
                
        if not meta_file.exists() or force_download:
            if not download_file(meta_url, meta_file):
                logger.error(f"Failed to download {domain} metadata")
                continue
        
        # Load data
        logger.info(f"Loading {domain} reviews...")
        reviews_df = load_amazon_reviews_gz(reviews_file, max_reviews_per_domain)
        
        logger.info(f"Loading {domain} metadata...")
        meta_df = load_amazon_meta_gz(meta_file, max_items_per_domain)
        
        # Add domain labels
        reviews_df["domain"] = domain
        meta_df["domain"] = domain
        
        all_reviews.append(reviews_df)
        all_items.append(meta_df)
        
        logger.info(f"{domain.title()}: {len(reviews_df):,} reviews, {len(meta_df):,} items")
    
    if not all_reviews:
        raise ValueError("No domains successfully processed")
    
    # Combine all domains
    interactions_df = pd.concat(all_reviews, ignore_index=True)
    items_df = pd.concat(all_items, ignore_index=True)
    
    logger.info(f"Combined dataset: {len(interactions_df):,} interactions, {len(items_df):,} items")
    
    # Filter by minimum interactions
    logger.info("Filtering by minimum interactions...")
    
    # Filter users
    user_counts = interactions_df["user_id"].value_counts()
    valid_users = user_counts[user_counts >= min_user_interactions].index
    interactions_df = interactions_df[interactions_df["user_id"].isin(valid_users)]
    
    # Filter items
    item_counts = interactions_df["item_id"].value_counts()
    valid_items = item_counts[item_counts >= min_item_interactions].index
    interactions_df = interactions_df[interactions_df["item_id"].isin(valid_items)]
    
    # Filter items metadata
    items_df = items_df[items_df["item_id"].isin(valid_items)]
    
    # Create unified DataFrames
    interactions_df = interactions_df.rename(columns={
        "user_id": "user_external_id",
        "item_id": "item_external_id",
        "rating": "rating",
        "timestamp": "timestamp",
        "domain": "domain",
    }).copy()
    
    items_df = items_df.rename(columns={
        "item_id": "external_id",
        "title": "title",
        "description": "description",
        "categories": "categories",
        "brand": "brand",
        "price": "price",
        "domain": "domain",
    }).copy()
    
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
    logger.info(f"Real Amazon Dataset Statistics:")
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
    
    # Save processed dataset
    interactions_df.to_json(output_dir / "interactions.jsonl", orient="records", lines=True)
    items_df.to_json(output_dir / "items.jsonl", orient="records", lines=True)
    
    logger.info(f"Saved real Amazon dataset to {output_dir}")
    return interactions_df, items_df, density


def check_existing_data(data_dir: Path) -> dict[str, bool]:
    """Check what Amazon 5-core data we already have."""
    status = {}
    
    for domain in ["movies", "games"]:
        reviews_file = data_dir / f"{domain}_reviews_5core.json.gz"
        meta_file = data_dir / f"{domain}_meta_5core.json.gz"
        
        status[domain] = {
            "has_5core": reviews_file.exists() and meta_file.exists(),
        }
    
    return status


if __name__ == "__main__":
    import logging
    from pathlib import Path
    
    logging.basicConfig(level=logging.INFO)
    
    # Check what we have
    data_dir = Path("data/raw")
    existing = check_existing_data(data_dir)
    
    logger.info("Existing Amazon 5-core data:")
    for domain, status in existing.items():
        logger.info(f"  {domain}: 5-core={status['has_5core']}")
    
    # Build dataset with existing data
    output_dir = Path("data/amazon_real")
    
    try:
        interactions, items, density = build_real_amazon_dataset(
            output_dir=output_dir,
            domains=["movies", "games"],
            max_reviews_per_domain=50000,
            max_items_per_domain=25000,
            min_user_interactions=5,
            min_item_interactions=5,
            force_download=False,  # Use existing if available
        )
        
        logger.info(f"Successfully built real Amazon dataset!")
        logger.info(f"Final density: {density:.6f}")
        
    except Exception as e:
        logger.error(f"Failed to build dataset: {e}")
        logger.info("Try downloading the data first or check network connectivity")
