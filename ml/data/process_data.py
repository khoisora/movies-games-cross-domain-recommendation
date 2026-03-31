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
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator, Literal, Optional

import pandas as pd

try:
    from .item_dedup import deduplicate_dataset
except ImportError:
    from ml.data.item_dedup import deduplicate_dataset

logger = logging.getLogger(__name__)

# Local file paths (assuming data exists in data/amazon_2023/raw)
# Use absolute path from script location
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
# Common path components
AMAZON_DATASET_PATH = PROJECT_ROOT / "ml" / "data" / "amazon_2023"

RAW_DATA_DIR = AMAZON_DATASET_PATH / "raw"
OUTPUT_DIR = AMAZON_DATASET_PATH / "processed"

AMAZON_REVIEW_FILES = {
    "movies": RAW_DATA_DIR / "movies_reviews_2023.jsonl.gz",
    "games": RAW_DATA_DIR / "games_reviews_2023.jsonl.gz",
}

AMAZON_META_FILES = {
    "movies": RAW_DATA_DIR / "movies_meta_2023.jsonl.gz",
    "games": RAW_DATA_DIR / "games_meta_2023.jsonl.gz",
}

# Download URLs for Amazon Reviews 2023 dataset (McAuley Lab)
AMAZON_REVIEW_URLS = {
    "movies": "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Movies_and_TV_5.json.gz",
    "games": "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Video_Games_5.json.gz",
}

AMAZON_META_URLS = {
    "movies": "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Movies_and_TV.json.gz",
    "games": "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Video_Games.json.gz",
}


def check_local_file(file_path: Path) -> bool:
    """Check if local file exists and is accessible."""
    if file_path.exists():
        logger.info(f"Found local file: {file_path}")
        return True
    else:
        logger.error(f"Local file not found: {file_path}")
        return False


def filter_users_and_items_with_min_reviews(ratings: pd.DataFrame, min_user_ratings: int = 5, min_item_ratings: int = 20) -> pd.DataFrame:
    """Apply filtering to keep users and items with minimum ratings.
    
    Args:
        ratings: DataFrame with user-item ratings
        min_user_ratings: Minimum ratings per user (default 5)
        min_item_ratings: Minimum ratings per item (default 20)
    """
    logger.info(f"Applying filtering (min {min_user_ratings} user ratings, min {min_item_ratings} item ratings)...")
    
    original_count = len(ratings)
    
    # Filter users first (lower threshold)
    user_counts = ratings['user_id'].value_counts()
    valid_users = user_counts[user_counts >= min_user_ratings].index
    ratings = ratings[ratings['user_id'].isin(valid_users)]
    
    # Then filter items (stricter threshold)
    item_counts = ratings['item_id'].value_counts()
    valid_items = item_counts[item_counts >= min_item_ratings].index
    ratings = ratings[ratings['item_id'].isin(valid_items)]
    
    filtered_count = len(ratings)
    logger.info(f"Filtering: {original_count:,} → {filtered_count:,} ratings ({filtered_count/original_count*100:.1f}% retained)")
    
    return ratings

@dataclass
class Rawrating:
    """A single parsed rating from the Amazon dataset."""

    user_id: str
    item_id: str  # ASIN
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


def parse_review_line(line: str, domain: Literal["movie", "game"]) -> Optional[Rawrating]:
    """Parse a single JSONL review line into a Rawrating."""
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return None

    user_id = obj.get("user_id") or obj.get("reviewerID")
    asin = obj.get("parent_asin") or obj.get("asin")
    rating = obj.get("rating") if obj.get("rating") is not None else obj.get("overall")
    text = obj.get("text") or obj.get("reviewText")
    ts_raw = obj.get("timestamp") or obj.get("unixReviewTime")

    if not user_id or not asin or rating is None:
        return None

    _AMAZON_LAUNCH = datetime(1994, 1, 1)
    _TS_CEILING = datetime(2035, 1, 1)
    ts = None
    if ts_raw:
        try:
            if isinstance(ts_raw, (int, float)):
                epoch = ts_raw / 1000 if ts_raw > 1e12 else float(ts_raw)
                candidate = datetime.fromtimestamp(epoch)
            else:
                candidate = datetime.fromisoformat(str(ts_raw))
            if _AMAZON_LAUNCH <= candidate <= _TS_CEILING:
                ts = candidate
        except (ValueError, OSError):
            pass

    return Rawrating(
        user_id=str(user_id),
        item_id=str(asin),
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
) -> Iterator[Rawrating | RawItemMeta]:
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
        DataFrame with columns: user_id, item_id,
        rating, review_text, timestamp, domain.
    """
    records = []
    for rating in iter_jsonl_file(filepath, domain, "review"):
        records.append({
            "user_id": rating.user_id,
            "item_id": rating.item_id,
            "rating": rating.rating,
            "review_text": rating.review_text,
            "timestamp": rating.timestamp,
            "domain": rating.domain,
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


def _is_actual_game(categories: Optional[str]) -> bool:
    """Check if item is an actual game (not accessories, consoles, subscriptions, etc).
    
    Actual games have ', Games' or ', Games,' in their categories string.
    e.g. 'Video Games, PlayStation 4, Games' -> True
         'Video Games, PlayStation 4, Accessories, Controllers' -> False
    """
    if not categories:
        return False
    # Check for Games as a standalone category segment
    return ", Games" in categories or categories.endswith(", Games")


def build_unified_dataset(
    movie_reviews_path: Path,
    game_reviews_path: Path,
    movie_meta_path: Optional[Path] = None,
    game_meta_path: Optional[Path] = None,
    max_reviews_per_domain: Optional[int] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a unified cross-domain dataset from Amazon data files.

    Returns:
        (ratings_df, items_df) — unified DataFrames ready for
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
    ratings = pd.concat([movie_reviews, game_reviews], ignore_index=True)

    # Deduplicate on (user, item)
    ratings = ratings.drop_duplicates(
        subset=["user_id", "item_id"], keep="last"
    )

    # Load metadata if available
    items_records = []
    if movie_meta_path and movie_meta_path.exists():
        movie_meta = load_metadata_to_dataframe(movie_meta_path, "movie")
        items_records.append(movie_meta)
    if game_meta_path and game_meta_path.exists():
        game_meta = load_metadata_to_dataframe(game_meta_path, "game")
        # Filter game items to only include actual games (not accessories, consoles, etc)
        before_count = len(game_meta)
        game_meta = game_meta[game_meta["categories"].apply(_is_actual_game)].copy()
        logger.info(
            "Filtered game items: %d -> %d (removed %d non-game items like accessories/consoles)",
            before_count, len(game_meta), before_count - len(game_meta),
        )
        items_records.append(game_meta)

    if items_records:
        items_df = pd.concat(items_records, ignore_index=True)
        items_df = items_df.drop_duplicates(subset=["external_id"], keep="last")
    else:
        logger.error("No item metadata records found. Cannot proceed without item data.")
        logger.error("Please check if metadata files exist and are accessible.")
        raise SystemExit("No item records found in dataset files.")

    # Filter ratings to only keep items that exist in items_df
    valid_items = set(items_df["external_id"])
    ratings_before = len(ratings)
    ratings = ratings[ratings["item_id"].isin(valid_items)].copy()
    logger.info(
        "Filtered ratings after item filtering: %d -> %d",
        ratings_before, len(ratings),
    )

    logger.info(
        "Unified dataset: %d ratings, %d items (%d users)",
        len(ratings),
        len(items_df),
        ratings["user_id"].nunique(),
    )
    return ratings, items_df


def build_cross_domain_dataset(
    processed_dir: Path,
    min_user_ratings: int = 5,
    min_item_ratings: int = 20,
    max_reviews_per_domain: Optional[int] = None,
    force_reprocess: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Download and build cross-domain Amazon 2023 dataset with filtering.
    
    Args:
        processed_dir: Directory to save processed dataset
        min_user_ratings: Minimum ratings per user (default 5)
        min_item_ratings: Minimum ratings per item (default 20)
        max_reviews_per_domain: Maximum reviews per domain to process
        force_reprocess: Force reprocessing even if processed data exists
        
    Returns:
        (ratings_df, items_df, density) tuple
    """
    logger.info("Building cross-domain Amazon 2023 dataset with x-core filtering...")
    
    # Check if processed dataset already exists
    ratings_parquet_file = processed_dir / "ratings.parquet"
    movies_parquet_file = processed_dir / "movies.parquet"
    games_parquet_file = processed_dir / "games.parquet"
    metadata_file = processed_dir / "dataset_metadata.json"
    
    if (metadata_file.exists() and 
        not force_reprocess):
        
        # Check for parquet files
        parquet_exists = ratings_parquet_file.exists() and movies_parquet_file.exists() and games_parquet_file.exists()
        
        if parquet_exists:
            
            logger.info("Loading existing processed dataset...")
            
            # Load parquet files
            logger.info("Using parquet format...")
            ratings = pd.read_parquet(ratings_parquet_file)
            movies = pd.read_parquet(movies_parquet_file)
            games = pd.read_parquet(games_parquet_file)
            # Combine movies and games for compatibility
            items = pd.concat([movies, games], ignore_index=True)
            
            # Load and verify metadata
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
            
            # Verify processing parameters match
            expected_params = {
                'min_user_ratings': min_user_ratings,
                'min_item_ratings': min_item_ratings,
                'max_reviews_per_domain': max_reviews_per_domain
            }
            
            params_match = all(
                metadata.get(key) == expected_value
                for key, expected_value in expected_params.items()
            )

            _source_file_map = {
                'movies_reviews': AMAZON_REVIEW_FILES['movies'],
                'games_reviews': AMAZON_REVIEW_FILES['games'],
                'movies_meta': AMAZON_META_FILES['movies'],
                'games_meta': AMAZON_META_FILES['games'],
            }
            saved_mtimes = metadata.get('source_mtimes', {})
            mtimes_match = all(
                saved_mtimes.get(name) == (path.stat().st_mtime if path.exists() else None)
                for name, path in _source_file_map.items()
            )

            if params_match and mtimes_match:
                n_users = ratings['user_id'].nunique()
                n_items = ratings['item_id'].nunique()
                n_ratings = len(ratings)
                density = n_ratings / (n_users * n_items)

                logger.info(f"Loaded existing dataset with matching parameters:")
                logger.info(f"  Users: {n_users:,}")
                logger.info(f"  Items: {n_items:,}")
                logger.info(f"  Ratings: {n_ratings:,}")
                logger.info(f"  Density: {density:.6f}")
                logger.info(f"  Processing date: {metadata.get('processing_date')}")

                return ratings, items, density
            elif not params_match:
                logger.info("Parameters changed, reprocessing dataset...")
            else:
                logger.info("Source files changed, reprocessing dataset...")
    
    # Check for local datasets in raw directory
    
    # Verify required files exist
    required_files = [
        AMAZON_REVIEW_FILES["movies"],
        AMAZON_REVIEW_FILES["games"], 
        AMAZON_META_FILES["movies"],
        AMAZON_META_FILES["games"]
    ]
    
    missing_files = [f for f in required_files if not check_local_file(f)]
    if missing_files:
        logger.error("Missing required files:")
        for f in missing_files:
            logger.error(f"  - {f}")
        raise FileNotFoundError("Please ensure all Amazon dataset files are in data/amazon_2023/raw/")
    
    # Build unified dataset from local files
    ratings, items = build_unified_dataset(
        AMAZON_REVIEW_FILES["movies"],
        AMAZON_REVIEW_FILES["games"],
        AMAZON_META_FILES["movies"],
        AMAZON_META_FILES["games"],
        max_reviews_per_domain
    )
    
    # Apply item deduplication before filtering
    logger.info("Applying item deduplication...")
    logger.info(f"Before dedup: {len(ratings)} ratings, {len(items)} items")
    ratings, items = deduplicate_dataset(ratings, items)
    logger.info(f"After dedup: {len(ratings)} ratings, {len(items)} items")
    
    # Apply filtering
    filtered_ratings = filter_users_and_items_with_min_reviews(ratings, min_user_ratings, min_item_ratings)
    
    # Filter items to only keep those that survived filtering
    valid_items = set(filtered_ratings['item_id'])
    filtered_items = items[items['external_id'].isin(valid_items)].copy()
    
    # Calculate density
    n_users = filtered_ratings['user_id'].nunique()
    n_items = filtered_ratings['item_id'].nunique()
    n_ratings = len(filtered_ratings)
    density = n_ratings / (n_users * n_items)
    
    # Log statistics
    logger.info(f"Final Cross-Domain 2023 Dataset Statistics:")
    logger.info(f"  Users: {n_users:,}")
    logger.info(f"  Items: {n_items:,}")
    logger.info(f"  Ratings: {n_ratings:,}")
    logger.info(f"  Density: {density:.6f}")
    
    # Domain distribution
    domain_stats = filtered_ratings.groupby('domain').agg({
        'user_id': 'nunique',
        'item_id': 'nunique', 
        'rating': 'count',
    }).rename(columns={
        'user_id': 'users',
        'item_id': 'items',
        'rating': 'ratings'
    })
    
    logger.info(f"Final Domain Distribution:")
    for domain, stats in domain_stats.iterrows():
        logger.info(f"  {domain}: {stats['users']:,} users, {stats['items']:,} items, {stats['ratings']:,} ratings")
    
    # Cross-domain overlap
    movie_users = set(filtered_ratings[filtered_ratings['domain'] == 'movie']['user_id'])
    game_users = set(filtered_ratings[filtered_ratings['domain'] == 'game']['user_id'])
    overlap_users = movie_users & game_users
    
    logger.info(f"Cross-domain users: {len(overlap_users):,} ({len(overlap_users)/(len(movie_users | game_users))*100:.1f}% of all users)")
    
    # Save processed dataset as parquet
    logger.info("Saving processed dataset for future use...")
    
    # Split items by domain
    movies = filtered_items[filtered_items['domain'] == 'movie'].copy()
    games = filtered_items[filtered_items['domain'] == 'game'].copy()
    
    # Split ratings: single-domain and cross-domain
    movie_ratings = filtered_ratings[filtered_ratings['domain'] == 'movie'].copy()
    game_ratings = filtered_ratings[filtered_ratings['domain'] == 'game'].copy()
    cross_domain_ratings = filtered_ratings[filtered_ratings['user_id'].isin(overlap_users)].copy()
    
    movie_ratings_file = processed_dir / "movie_ratings.parquet"
    game_ratings_file = processed_dir / "game_ratings.parquet"
    cross_domain_file = processed_dir / "cross_domain_ratings.parquet"
    
    logger.info("Converting to parquet format...")
    filtered_ratings.to_parquet(ratings_parquet_file, compression='snappy')
    movie_ratings.to_parquet(movie_ratings_file, compression='snappy')
    game_ratings.to_parquet(game_ratings_file, compression='snappy')
    cross_domain_ratings.to_parquet(cross_domain_file, compression='snappy')
    movies.to_parquet(movies_parquet_file, compression='snappy')
    games.to_parquet(games_parquet_file, compression='snappy')
    
    # Save metadata
    metadata = {
        'processing_date': datetime.now().isoformat(),
        'min_user_ratings': min_user_ratings,
        'min_item_ratings': min_item_ratings,
        'max_reviews_per_domain': max_reviews_per_domain,
        'total_users': n_users,
        'total_items': n_items,
        'total_ratings': n_ratings,
        'density': density,
        'cross_domain_users': len(overlap_users),
        'cross_domain_percentage': len(overlap_users)/(len(movie_users | game_users))*100,
        'domain_stats': domain_stats.to_dict(),
        'split_stats': {
            'movie_ratings': len(movie_ratings),
            'game_ratings': len(game_ratings),
            'cross_domain_ratings': len(cross_domain_ratings),
            'cross_domain_users': len(overlap_users),
        },
        'source_mtimes': {
            'movies_reviews': AMAZON_REVIEW_FILES['movies'].stat().st_mtime if AMAZON_REVIEW_FILES['movies'].exists() else None,
            'games_reviews': AMAZON_REVIEW_FILES['games'].stat().st_mtime if AMAZON_REVIEW_FILES['games'].exists() else None,
            'movies_meta': AMAZON_META_FILES['movies'].stat().st_mtime if AMAZON_META_FILES['movies'].exists() else None,
            'games_meta': AMAZON_META_FILES['games'].stat().st_mtime if AMAZON_META_FILES['games'].exists() else None,
        },
        'source_data': {
            'movies_reviews': str(AMAZON_REVIEW_FILES['movies']),
            'games_reviews': str(AMAZON_REVIEW_FILES['games']),
            'movies_meta': str(AMAZON_META_FILES['movies']),
            'games_meta': str(AMAZON_META_FILES['games'])
        },
        'output_files': {
            'ratings_parquet': str(ratings_parquet_file),
            'movie_ratings_parquet': str(movie_ratings_file),
            'game_ratings_parquet': str(game_ratings_file),
            'cross_domain_ratings_parquet': str(cross_domain_file),
            'movies_parquet': str(movies_parquet_file),
            'games_parquet': str(games_parquet_file),
            'metadata': str(metadata_file)
        }
    }
    
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"Saved processed dataset to {processed_dir}")
    logger.info(f"  - ratings.parquet: {len(filtered_ratings):,} ratings (all)")
    logger.info(f"  - movie_ratings.parquet: {len(movie_ratings):,} ratings (single-domain)")
    logger.info(f"  - game_ratings.parquet: {len(game_ratings):,} ratings (single-domain)")
    logger.info(f"  - cross_domain_ratings.parquet: {len(cross_domain_ratings):,} ratings ({len(overlap_users):,} users)")
    logger.info(f"  - movies.parquet: {len(movies):,} items")
    logger.info(f"  - games.parquet: {len(games):,} items")
    logger.info(f"  - dataset_metadata.json: processing parameters and statistics")
    
    return filtered_ratings, filtered_items, density


if __name__ == "__main__":
    import logging
    from pathlib import Path
    
    logging.basicConfig(level=logging.INFO)
    
    try:
        ratings, items, density = build_cross_domain_dataset(
            processed_dir=OUTPUT_DIR,
            min_user_ratings=10,
            min_item_ratings=20,
            max_reviews_per_domain=None,  # Load ALL available data (no limit)
            force_reprocess=True,  # Force reprocessing to see deduplication
        )
        
        logger.info(f"Successfully built Amazon 2023 dataset!")
        logger.info(f"Final density: {density:.6f}")
        
    except Exception as e:
        logger.error(f"Failed to build dataset: {e}")
        import traceback
        traceback.print_exc()
