# """Amazon review dataset ingestion and normalization.
#
# Supports the Amazon Reviews 2023 dataset format (McAuley Lab):
# - Movies_and_TV reviews
# - Video_Games reviews
#
# Dataset files are expected to be JSONL (one JSON object per line),
# either plain or gzip-compressed.
# """
#
# from __future__ import annotations
#
# import gzip
# import json
# import logging
# from dataclasses import dataclass
# from datetime import datetime
# from pathlib import Path
# from typing import Iterator, Literal, Optional
#
# import pandas as pd
#
# logger = logging.getLogger(__name__)
#
# # Amazon Reviews 2023 download URLs
# AMAZON_REVIEW_URLS = {
#     "movies": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Movies_and_TV.jsonl.gz",
#     "games": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Video_Games.jsonl.gz",
# }
#
# AMAZON_META_URLS = {
#     "movies": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Movies_and_TV.jsonl.gz",
#     "games": "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Video_Games.jsonl.gz",
# }
#
#
# @dataclass
# class RawInteraction:
#     """A single parsed interaction from the Amazon dataset."""
#
#     user_external_id: str
#     item_external_id: str  # ASIN
#     rating: float
#     review_text: Optional[str]
#     timestamp: Optional[datetime]
#     domain: Literal["movie", "game"]
#
#
# @dataclass
# class RawItemMeta:
#     """Parsed item metadata from the Amazon metadata files."""
#
#     external_id: str  # ASIN
#     domain: Literal["movie", "game"]
#     title: str
#     description: Optional[str]
#     categories: Optional[str]
#     features: Optional[str]
#     main_category: Optional[str]
#     price: Optional[str]
#     image_url: Optional[str]
#
#
# def parse_review_line(line: str, domain: Literal["movie", "game"]) -> Optional[RawInteraction]:
#     """Parse a single JSONL review line into a RawInteraction."""
#     try:
#         obj = json.loads(line)
#     except json.JSONDecodeError:
#         return None
#
#     user_id = obj.get("user_id") or obj.get("reviewerID")
#     asin = obj.get("parent_asin") or obj.get("asin")
#     rating = obj.get("rating") or obj.get("overall")
#     text = obj.get("text") or obj.get("reviewText")
#     ts_raw = obj.get("timestamp") or obj.get("unixReviewTime")
#
#     if not user_id or not asin or rating is None:
#         return None
#
#     ts = None
#     if ts_raw:
#         try:
#             if isinstance(ts_raw, (int, float)):
#                 ts = datetime.fromtimestamp(ts_raw / 1000 if ts_raw > 1e12 else ts_raw)
#             else:
#                 ts = datetime.fromisoformat(str(ts_raw))
#         except (ValueError, OSError):
#             pass
#
#     return RawInteraction(
#         user_external_id=str(user_id),
#         item_external_id=str(asin),
#         rating=float(rating),
#         review_text=str(text)[:5000] if text else None,
#         timestamp=ts,
#         domain=domain,
#     )
#
#
# def parse_meta_line(line: str, domain: Literal["movie", "game"]) -> Optional[RawItemMeta]:
#     """Parse a single JSONL metadata line into a RawItemMeta."""
#     try:
#         obj = json.loads(line)
#     except json.JSONDecodeError:
#         return None
#
#     asin = obj.get("parent_asin") or obj.get("asin")
#     title = obj.get("title")
#     if not asin or not title:
#         return None
#
#     description = None
#     desc_list = obj.get("description")
#     if isinstance(desc_list, list):
#         description = " ".join(str(d) for d in desc_list)[:2000]
#     elif isinstance(desc_list, str):
#         description = desc_list[:2000]
#
#     features = None
#     feat_list = obj.get("features") or obj.get("feature")
#     if isinstance(feat_list, list):
#         features = ", ".join(str(f) for f in feat_list)[:1000]
#     elif isinstance(feat_list, str):
#         features = feat_list[:1000]
#
#     main_category = obj.get("main_category")
#
#     categories = None
#     cats = obj.get("categories") or obj.get("category")
#     if isinstance(cats, list):
#         flat = []
#         for c in cats:
#             if isinstance(c, list):
#                 flat.extend(c)
#             else:
#                 flat.append(str(c))
#         categories = ", ".join(flat)
#     elif isinstance(cats, str):
#         categories = cats
#
#     images = obj.get("images") or obj.get("imageURL") or obj.get("imUrl")
#     image_url = None
#     if isinstance(images, list) and images:
#         first = images[0]
#         if isinstance(first, dict):
#             image_url = first.get("large") or first.get("hi_res") or first.get("thumb")
#         else:
#             image_url = str(first)
#     elif isinstance(images, str):
#         image_url = images
#
#     return RawItemMeta(
#         external_id=str(asin),
#         domain=domain,
#         title=str(title)[:512],
#         description=description,
#         categories=categories,
#         features=features,
#         main_category=str(main_category) if main_category else None,
#         price=str(obj.get("price", "")) if obj.get("price") else None,
#         image_url=str(image_url)[:1024] if image_url else None,
#     )
#
#
# def iter_jsonl_file(
#     filepath: Path, domain: Literal["movie", "game"], file_type: Literal["review", "meta"]
# ) -> Iterator[RawInteraction | RawItemMeta]:
#     """Iterate over a JSONL file (plain or gzip), yielding parsed records."""
#     parser = parse_review_line if file_type == "review" else parse_meta_line
#     opener = gzip.open if filepath.suffix == ".gz" else open
#     count = 0
#     errors = 0
#
#     with opener(filepath, "rt", encoding="utf-8") as f:
#         for line in f:
#             line = line.strip()
#             if not line:
#                 continue
#             record = parser(line, domain)
#             if record:
#                 count += 1
#                 yield record
#             else:
#                 errors += 1
#             if count % 100_000 == 0:
#                 logger.info("Parsed %d records from %s (%d errors)", count, filepath.name, errors)
#
#     logger.info(
#         "Finished parsing %s: %d records, %d errors", filepath.name, count, errors
#     )
#
#
# def load_reviews_to_dataframe(
#     filepath: Path, domain: Literal["movie", "game"], max_rows: Optional[int] = None
# ) -> pd.DataFrame:
#     """Load review data from a JSONL file into a DataFrame.
#
#     Args:
#         filepath: Path to the JSONL(.gz) review file.
#         domain: 'movie' or 'game'.
#         max_rows: Optional limit on number of rows to read.
#
#     Returns:
#         DataFrame with columns: user_external_id, item_external_id,
#         rating, review_text, timestamp, domain.
#     """
#     records = []
#     for interaction in iter_jsonl_file(filepath, domain, "review"):
#         records.append({
#             "user_external_id": interaction.user_external_id,
#             "item_external_id": interaction.item_external_id,
#             "rating": interaction.rating,
#             "review_text": interaction.review_text,
#             "timestamp": interaction.timestamp,
#             "domain": interaction.domain,
#         })
#         if max_rows and len(records) >= max_rows:
#             break
#
#     df = pd.DataFrame(records)
#     logger.info(
#         "Loaded %d %s reviews from %s", len(df), domain, filepath.name
#     )
#     return df
#
#
# def load_metadata_to_dataframe(
#     filepath: Path, domain: Literal["movie", "game"], max_rows: Optional[int] = None
# ) -> pd.DataFrame:
#     """Load item metadata from a JSONL file into a DataFrame."""
#     records = []
#     for meta in iter_jsonl_file(filepath, domain, "meta"):
#         records.append({
#             "external_id": meta.external_id,
#             "domain": meta.domain,
#             "title": meta.title,
#             "description": meta.description,
#             "categories": meta.categories,
#             "features": meta.features,
#             "main_category": meta.main_category,
#             "price": meta.price,
#             "image_url": meta.image_url,
#         })
#         if max_rows and len(records) >= max_rows:
#             break
#
#     df = pd.DataFrame(records)
#     logger.info(
#         "Loaded %d %s metadata records from %s", len(df), domain, filepath.name
#     )
#     return df
#
#
# def build_unified_dataset(
#     movie_reviews_path: Path,
#     game_reviews_path: Path,
#     movie_meta_path: Optional[Path] = None,
#     game_meta_path: Optional[Path] = None,
#     max_reviews_per_domain: Optional[int] = None,
# ) -> tuple[pd.DataFrame, pd.DataFrame]:
#     """Build a unified cross-domain dataset from Amazon data files.
#
#     Returns:
#         (interactions_df, items_df) — unified DataFrames ready for
#         canonical ID assignment and database ingestion.
#     """
#     logger.info("Building unified cross-domain dataset...")
#
#     # Load reviews
#     movie_reviews = load_reviews_to_dataframe(
#         movie_reviews_path, "movie", max_rows=max_reviews_per_domain
#     )
#     game_reviews = load_reviews_to_dataframe(
#         game_reviews_path, "game", max_rows=max_reviews_per_domain
#     )
#     interactions = pd.concat([movie_reviews, game_reviews], ignore_index=True)
#
#     # Deduplicate on (user, item)
#     interactions = interactions.drop_duplicates(
#         subset=["user_external_id", "item_external_id"], keep="last"
#     )
#
#     # Load metadata if available
#     items_records = []
#     if movie_meta_path and movie_meta_path.exists():
#         movie_meta = load_metadata_to_dataframe(movie_meta_path, "movie")
#         items_records.append(movie_meta)
#     if game_meta_path and game_meta_path.exists():
#         game_meta = load_metadata_to_dataframe(game_meta_path, "game")
#         items_records.append(game_meta)
#
#     if items_records:
#         items_df = pd.concat(items_records, ignore_index=True)
#         items_df = items_df.drop_duplicates(subset=["external_id"], keep="last")
#     else:
#         # Build minimal item table from interactions
#         item_domains = (
#             interactions.groupby("item_external_id")["domain"]
#             .first()
#             .reset_index()
#         )
#         items_df = pd.DataFrame({
#             "external_id": item_domains["item_external_id"],
#             "domain": item_domains["domain"],
#             "title": item_domains["item_external_id"],  # Placeholder
#             "description": None,
#             "categories": None,
#             "price": None,
#             "image_url": None,
#         })
#
#     logger.info(
#         "Unified dataset: %d interactions, %d items (%d users)",
#         len(interactions),
#         len(items_df),
#         interactions["user_external_id"].nunique(),
#     )
#     return interactions, items_df
