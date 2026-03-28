"""Amazon review dataset ingestion and normalization.

Supports the Amazon Reviews 2023 dataset format (McAuley Lab):
- Movies_and_TV reviews
- Video_Games reviews

Dataset files are expected to be JSONL (one JSON object per line),
either plain or gzip-compressed.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import requests
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator, Literal, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Amazon Reviews 2023 download URLs
AMAZON_REVIEW_URLS = {
    "movies": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Movies_and_TV.jsonl.gz",
    "games": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Video_Games.jsonl.gz",
}

AMAZON_META_URLS = {
    "movies": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Movies_and_TV.jsonl.gz",
    "games": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Video_Games.jsonl.gz",
}


def download_file(url: str, output_path: Path, chunk_size: int = 8192) -> bool:
    """Download file with progress reporting."""
    try:
        logger.info(f"Downloading {url} to {output_path}")
        response = requests.get(url, stream=True, verify=False)  # Skip SSL verification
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
                        logger.info(f"Download progress: {progress:.1f}%")
        
        logger.info(f"Successfully downloaded {output_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to download {url}: {e}")
        return False


def filter_users_and_items_with_min_reviews(interactions: pd.DataFrame, min_user_interactions: int = 5, min_item_interactions: int = 20) -> pd.DataFrame:
    """Apply filtering to keep users and items with minimum interactions.
    
    Args:
        interactions: DataFrame with user-item interactions
        min_user_interactions: Minimum interactions per user (default 5)
        min_item_interactions: Minimum interactions per item (default 20)
    """
    logger.info(f"Applying filtering (min {min_user_interactions} user interactions, min {min_item_interactions} item interactions)...")
    
    original_count = len(interactions)
    
    # Filter users first (lower threshold)
    user_counts = interactions['user_external_id'].value_counts()
    valid_users = user_counts[user_counts >= min_user_interactions].index
    interactions = interactions[interactions['user_external_id'].isin(valid_users)]
    
    # Then filter items (stricter threshold)
    item_counts = interactions['item_external_id'].value_counts()
    valid_items = item_counts[item_counts >= min_item_interactions].index
    interactions = interactions[interactions['item_external_id'].isin(valid_items)]
    
    filtered_count = len(interactions)
    logger.info(f"Filtering: {original_count:,} → {filtered_count:,} interactions ({filtered_count/original_count*100:.1f}% retained)")
    
    return interactions

@dataclass
class RawInteraction:
    """A single parsed interaction from the Amazon dataset."""

    user_external_id: str
    item_external_id: str  # ASIN
    rating: float
    review_text: Optional[str]
    timestamp: Optional[datetime]
    domain: Literal["movie", "game"]


@dataclass
class RawItemMeta:
    """Parsed item metadata from the Amazon metadata files."""

    external_id: str  # ASIN
    domain: Literal["movie", "game"]
    title: str
    description: Optional[str]
    categories: Optional[str]
    features: Optional[str]
    main_category: Optional[str]
    price: Optional[str]
    image_url: Optional[str]


def parse_review_line(line: str, domain: Literal["movie", "game"]) -> Optional[RawInteraction]:
    """Parse a single JSONL review line into a RawInteraction."""
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return None

    user_id = obj.get("user_id") or obj.get("reviewerID")
    asin = obj.get("parent_asin") or obj.get("asin")
    rating = obj.get("rating") or obj.get("overall")
    text = obj.get("text") or obj.get("reviewText")
    ts_raw = obj.get("timestamp") or obj.get("unixReviewTime")

    if not user_id or not asin or rating is None:
        return None

    ts = None
    if ts_raw:
        try:
            if isinstance(ts_raw, (int, float)):
                ts = datetime.fromtimestamp(ts_raw / 1000 if ts_raw > 1e12 else ts_raw)
            else:
                ts = datetime.fromisoformat(str(ts_raw))
        except (ValueError, OSError):
            pass

    return RawInteraction(
        user_external_id=str(user_id),
        item_external_id=str(asin),
        rating=float(rating),
        review_text=str(text)[:5000] if text else None,
        timestamp=ts,
        domain=domain,
    )


def parse_meta_line(line: str, domain: Literal["movie", "game"]) -> Optional[RawItemMeta]:
    """Parse a single JSONL metadata line into a RawItemMeta."""
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return None

    asin = obj.get("parent_asin") or obj.get("asin")
    title = obj.get("title")
    if not asin or not title:
        return None

    description = None
    desc_list = obj.get("description")
    if isinstance(desc_list, list):
        description = " ".join(str(d) for d in desc_list)[:2000]
    elif isinstance(desc_list, str):
        description = desc_list[:2000]

    features = None
    feat_list = obj.get("features") or obj.get("feature")
    if isinstance(feat_list, list):
        features = ", ".join(str(f) for f in feat_list)[:1000]
    elif isinstance(feat_list, str):
        features = feat_list[:1000]

    main_category = obj.get("main_category")

    categories = None
    cats = obj.get("categories") or obj.get("category")
    if isinstance(cats, list):
        flat = []
        for c in cats:
            if isinstance(c, list):
                flat.extend(c)
            else:
                flat.append(str(c))
        categories = ", ".join(flat)
    elif isinstance(cats, str):
        categories = cats

    images = obj.get("images") or obj.get("imageURL") or obj.get("imUrl")
    image_url = None
    if isinstance(images, list) and images:
        first = images[0]
        if isinstance(first, dict):
            image_url = first.get("large") or first.get("hi_res") or first.get("thumb")
        else:
            image_url = str(first)
    elif isinstance(images, str):
        image_url = images

    return RawItemMeta(
        external_id=str(asin),
        domain=domain,
        title=str(title)[:512],
        description=description,
        categories=categories,
        features=features,
        main_category=str(main_category) if main_category else None,
        price=str(obj.get("price", "")) if obj.get("price") else None,
        image_url=str(image_url)[:1024] if image_url else None,
    )


def iter_jsonl_file(
    filepath: Path, domain: Literal["movie", "game"], file_type: Literal["review", "meta"]
) -> Iterator[RawInteraction | RawItemMeta]:
    """Iterate over a JSONL file (plain or gzip), yielding parsed records."""
    parser = parse_review_line if file_type == "review" else parse_meta_line
    opener = gzip.open if filepath.suffix == ".gz" else open
    count = 0
    errors = 0

    with opener(filepath, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = parser(line, domain)
            if record:
                count += 1
                if count == 1:
                    logger.info(f"sample record from {filepath.name}: {record}")
                yield record
            else:
                errors += 1
            if count % 100_000 == 0:
                logger.info("Parsed %d records from %s (%d errors)", count, filepath.name, errors)

    logger.info(
        "Finished parsing %s: %d records, %d errors", filepath.name, count, errors
    )


def load_reviews_to_dataframe(
    filepath: Path, domain: Literal["movie", "game"], max_rows: Optional[int] = None
) -> pd.DataFrame:
    """Load review data from a JSONL file into a DataFrame.

    Args:
        filepath: Path to the JSONL(.gz) review file.
        domain: 'movie' or 'game'.
        max_rows: Optional limit on number of rows to read.

    Returns:
        DataFrame with columns: user_external_id, item_external_id,
        rating, review_text, timestamp, domain.
    """
    records = []
    for interaction in iter_jsonl_file(filepath, domain, "review"):
        records.append({
            "user_external_id": interaction.user_external_id,
            "item_external_id": interaction.item_external_id,
            "rating": interaction.rating,
            "review_text": interaction.review_text,
            "timestamp": interaction.timestamp,
            "domain": interaction.domain,
        })
        if max_rows and len(records) >= max_rows:
            break

    df = pd.DataFrame(records)
    logger.info(
        "Loaded %d %s reviews from %s", len(df), domain, filepath.name
    )
    return df


def load_metadata_to_dataframe(
    filepath: Path, domain: Literal["movie", "game"], max_rows: Optional[int] = None
) -> pd.DataFrame:
    """Load item metadata from a JSONL file into a DataFrame."""
    records = []
    for meta in iter_jsonl_file(filepath, domain, "meta"):
        records.append({
            "external_id": meta.external_id,
            "domain": meta.domain,
            "title": meta.title,
            "description": meta.description,
            "categories": meta.categories,
            "features": meta.features,
            "main_category": meta.main_category,
            "price": meta.price,
            "image_url": meta.image_url,
        })
        if max_rows and len(records) >= max_rows:
            break

    df = pd.DataFrame(records)
    logger.info(
        "Loaded %d %s metadata records from %s", len(df), domain, filepath.name
    )
    return df


def build_unified_dataset(
    movie_reviews_path: Path,
    game_reviews_path: Path,
    movie_meta_path: Optional[Path] = None,
    game_meta_path: Optional[Path] = None,
    max_reviews_per_domain: Optional[int] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a unified cross-domain dataset from Amazon data files.

    Returns:
        (interactions_df, items_df) — unified DataFrames ready for
        canonical ID assignment and database ingestion.
    """
    logger.info("Building unified cross-domain dataset...")

    # Load reviews
    movie_reviews = load_reviews_to_dataframe(
        movie_reviews_path, "movie", max_rows=max_reviews_per_domain
    )
    game_reviews = load_reviews_to_dataframe(
        game_reviews_path, "game", max_rows=max_reviews_per_domain
    )
    interactions = pd.concat([movie_reviews, game_reviews], ignore_index=True)

    # Deduplicate on (user, item)
    interactions = interactions.drop_duplicates(
        subset=["user_external_id", "item_external_id"], keep="last"
    )

    # Load metadata if available
    items_records = []
    if movie_meta_path and movie_meta_path.exists():
        movie_meta = load_metadata_to_dataframe(movie_meta_path, "movie")
        items_records.append(movie_meta)
    if game_meta_path and game_meta_path.exists():
        game_meta = load_metadata_to_dataframe(game_meta_path, "game")
        items_records.append(game_meta)

    if items_records:
        items_df = pd.concat(items_records, ignore_index=True)
        items_df = items_df.drop_duplicates(subset=["external_id"], keep="last")
    else:
        logger.error("No item metadata records found. Cannot proceed without item data.")
        logger.error("Please check if metadata files exist and are accessible.")
        raise SystemExit("No item records found in dataset files.")

    logger.info(
        "Unified dataset: %d interactions, %d items (%d users)",
        len(interactions),
        len(items_df),
        interactions["user_external_id"].nunique(),
    )
    return interactions, items_df


def build_cross_domain_dataset(
    output_dir: Path,
    min_user_interactions: int = 5,
    min_item_interactions: int = 20,
    max_reviews_per_domain: Optional[int] = None,
    force_download: bool = False,
    force_reprocess: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Download and build cross-domain Amazon 2023 dataset with filtering.
    
    Args:
        output_dir: Directory to save processed dataset
        min_user_interactions: Minimum interactions per user (default 5)
        min_item_interactions: Minimum interactions per item (default 20)
        max_reviews_per_domain: Maximum reviews per domain to process
        force_download: Force re-download even if files exist
        force_reprocess: Force reprocessing even if processed data exists
        
    Returns:
        (interactions_df, items_df, density) tuple
    """
    logger.info("Building cross-domain Amazon 2023 dataset with 5-core filtering...")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if processed dataset already exists
    raw_dir = output_dir / "raw"
    processed_dir = output_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    interactions_parquet_file = processed_dir / "interactions.parquet"
    movies_parquet_file = processed_dir / "movies.parquet"
    games_parquet_file = processed_dir / "games.parquet"
    metadata_file = processed_dir / "dataset_metadata.json"
    
    if (metadata_file.exists() and 
        not force_reprocess):
        
        # Check for parquet files
        parquet_exists = interactions_parquet_file.exists() and movies_parquet_file.exists() and games_parquet_file.exists()
        
        if parquet_exists:
            
            logger.info("Loading existing processed dataset...")
            
            # Load parquet files
            logger.info("Using parquet format...")
            interactions = pd.read_parquet(interactions_parquet_file)
            movies = pd.read_parquet(movies_parquet_file)
            games = pd.read_parquet(games_parquet_file)
            # Combine movies and games for compatibility
            items = pd.concat([movies, games], ignore_index=True)
            
            # Load and verify metadata
            import json
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
            
            # Verify processing parameters match
            expected_params = {
                'min_user_interactions': min_user_interactions,
                'min_item_interactions': min_item_interactions,
                'max_reviews_per_domain': max_reviews_per_domain
            }
            
            params_match = all(
                metadata.get(key) == expected_value 
                for key, expected_value in expected_params.items()
            )
            
            if params_match:
                n_users = interactions['user_external_id'].nunique()
                n_items = interactions['item_external_id'].nunique()
                n_interactions = len(interactions)
                density = n_interactions / (n_users * n_items)
                
                logger.info(f"Loaded existing dataset with matching parameters:")
                logger.info(f"  Users: {n_users:,}")
                logger.info(f"  Items: {n_items:,}")
                logger.info(f"  Interactions: {n_interactions:,}")
                logger.info(f"  Density: {density:.6f}")
                logger.info(f"  Processing date: {metadata.get('processing_date')}")
                
                return interactions, items, density
            else:
                logger.info("Parameters changed, reprocessing dataset...")
    
    # Download datasets to raw directory
    raw_dir.mkdir(parents=True, exist_ok=True)
    movies_reviews_file = raw_dir / "movies_reviews_2023.jsonl.gz"
    movies_meta_file = raw_dir / "movies_meta_2023.jsonl.gz"
    games_reviews_file = raw_dir / "games_reviews_2023.jsonl.gz"
    games_meta_file = raw_dir / "games_meta_2023.jsonl.gz"
    
    # Download movies data
    if not movies_reviews_file.exists() or force_download:
        download_file(AMAZON_REVIEW_URLS["movies"], movies_reviews_file)
    if not movies_meta_file.exists() or force_download:
        download_file(AMAZON_META_URLS["movies"], movies_meta_file)
    
    # Download games data
    if not games_reviews_file.exists() or force_download:
        download_file(AMAZON_REVIEW_URLS["games"], games_reviews_file)
    if not games_meta_file.exists() or force_download:
        download_file(AMAZON_META_URLS["games"], games_meta_file)
    
    # Build unified dataset
    interactions, items = build_unified_dataset(
        movies_reviews_file,
        games_reviews_file,
        movies_meta_file,
        games_meta_file,
        max_reviews_per_domain
    )
    
    # Apply item deduplication before filtering
    logger.info("Applying item deduplication...")
    logger.info(f"Before dedup: {len(interactions)} interactions, {len(items)} items")
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    from ml.data.item_dedup import deduplicate_dataset
    interactions, items = deduplicate_dataset(interactions, items)
    logger.info(f"After dedup: {len(interactions)} interactions, {len(items)} items")
    
    # Apply filtering
    filtered_interactions = filter_users_and_items_with_min_reviews(interactions, min_user_interactions, min_item_interactions)
    
    # Filter items to only keep those that survived filtering
    valid_items = set(filtered_interactions['item_external_id'])
    filtered_items = items[items['external_id'].isin(valid_items)].copy()
    
    # Calculate density
    n_users = filtered_interactions['user_external_id'].nunique()
    n_items = filtered_interactions['item_external_id'].nunique()
    n_interactions = len(filtered_interactions)
    density = n_interactions / (n_users * n_items)
    
    # Log statistics
    logger.info(f"Final Cross-Domain 2023 Dataset Statistics:")
    logger.info(f"  Users: {n_users:,}")
    logger.info(f"  Items: {n_items:,}")
    logger.info(f"  Interactions: {n_interactions:,}")
    logger.info(f"  Density: {density:.6f}")
    
    # Domain distribution
    domain_stats = filtered_interactions.groupby('domain').agg({
        'user_external_id': 'nunique',
        'item_external_id': 'nunique', 
        'rating': 'count',
    }).rename(columns={
        'user_external_id': 'users',
        'item_external_id': 'items',
        'rating': 'interactions'
    })
    
    logger.info(f"Final Domain Distribution:")
    for domain, stats in domain_stats.iterrows():
        logger.info(f"  {domain}: {stats['users']:,} users, {stats['items']:,} items, {stats['interactions']:,} interactions")
    
    # Cross-domain overlap
    movie_users = set(filtered_interactions[filtered_interactions['domain'] == 'movie']['user_external_id'])
    game_users = set(filtered_interactions[filtered_interactions['domain'] == 'game']['user_external_id'])
    overlap_users = movie_users & game_users
    
    logger.info(f"Cross-domain users: {len(overlap_users):,} ({len(overlap_users)/(len(movie_users | game_users))*100:.1f}% of all users)")
    
    # Save processed dataset as parquet
    logger.info("Saving processed dataset for future use...")
    
    # Split items by domain
    movies = filtered_items[filtered_items['domain'] == 'movie'].copy()
    games = filtered_items[filtered_items['domain'] == 'game'].copy()
    
    # Split interactions: single-domain and cross-domain
    movie_interactions = filtered_interactions[filtered_interactions['domain'] == 'movie'].copy()
    game_interactions = filtered_interactions[filtered_interactions['domain'] == 'game'].copy()
    cross_domain_interactions = filtered_interactions[filtered_interactions['user_external_id'].isin(overlap_users)].copy()
    
    movie_interactions_file = processed_dir / "movie_interactions.parquet"
    game_interactions_file = processed_dir / "game_interactions.parquet"
    cross_domain_file = processed_dir / "cross_domain_interactions.parquet"
    
    logger.info("Converting to parquet format...")
    filtered_interactions.to_parquet(interactions_parquet_file, compression='snappy')
    movie_interactions.to_parquet(movie_interactions_file, compression='snappy')
    game_interactions.to_parquet(game_interactions_file, compression='snappy')
    cross_domain_interactions.to_parquet(cross_domain_file, compression='snappy')
    movies.to_parquet(movies_parquet_file, compression='snappy')
    games.to_parquet(games_parquet_file, compression='snappy')
    
    # Save metadata
    import json
    from datetime import datetime
    metadata = {
        'processing_date': datetime.now().isoformat(),
        'min_user_interactions': min_user_interactions,
        'min_item_interactions': min_item_interactions,
        'max_reviews_per_domain': max_reviews_per_domain,
        'total_users': n_users,
        'total_items': n_items,
        'total_interactions': n_interactions,
        'density': density,
        'cross_domain_users': len(overlap_users),
        'cross_domain_percentage': len(overlap_users)/(len(movie_users | game_users))*100,
        'domain_stats': domain_stats.to_dict(),
        'split_stats': {
            'movie_interactions': len(movie_interactions),
            'game_interactions': len(game_interactions),
            'cross_domain_interactions': len(cross_domain_interactions),
            'cross_domain_users': len(overlap_users),
        },
        'source_data': {
            'movies_reviews': str(movies_reviews_file),
            'games_reviews': str(games_reviews_file),
            'movies_meta': str(movies_meta_file),
            'games_meta': str(games_meta_file)
        },
        'output_files': {
            'interactions_parquet': str(interactions_parquet_file),
            'movie_interactions_parquet': str(movie_interactions_file),
            'game_interactions_parquet': str(game_interactions_file),
            'cross_domain_interactions_parquet': str(cross_domain_file),
            'movies_parquet': str(movies_parquet_file),
            'games_parquet': str(games_parquet_file),
            'metadata': str(metadata_file)
        }
    }
    
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"Saved processed dataset to {processed_dir}")
    logger.info(f"  - interactions.parquet: {len(filtered_interactions):,} interactions (all)")
    logger.info(f"  - movie_interactions.parquet: {len(movie_interactions):,} interactions (single-domain)")
    logger.info(f"  - game_interactions.parquet: {len(game_interactions):,} interactions (single-domain)")
    logger.info(f"  - cross_domain_interactions.parquet: {len(cross_domain_interactions):,} interactions ({len(overlap_users):,} users)")
    logger.info(f"  - movies.parquet: {len(movies):,} items")
    logger.info(f"  - games.parquet: {len(games):,} items")
    logger.info(f"  - dataset_metadata.json: processing parameters and statistics")
    
    return filtered_interactions, filtered_items, density


if __name__ == "__main__":
    import logging
    from pathlib import Path
    
    logging.basicConfig(level=logging.INFO)
    
    # Build dataset
    output_dir = Path("data/amazon_2023")
    
    try:
        interactions, items, density = build_cross_domain_dataset(
            output_dir=output_dir,
            min_user_interactions=10,
            min_item_interactions=20,
            max_reviews_per_domain=None,  # Load ALL available data (no limit)
            force_download=False,  # Use existing if available
            force_reprocess=True,  # Force reprocessing to see deduplication
        )
        
        logger.info(f"Successfully built Amazon 2023 dataset!")
        logger.info(f"Final density: {density:.6f}")
        
    except Exception as e:
        logger.error(f"Failed to build dataset: {e}")
        import traceback
        traceback.print_exc()
