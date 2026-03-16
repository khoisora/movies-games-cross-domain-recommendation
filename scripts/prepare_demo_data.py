"""Prepare all demo artifacts for the hybrid recommender portal.

Outputs (all under artifacts/demo/):
  items.json          – item metadata catalogue
  users.json          – sample user profiles + rating histories
  lightgcn_user.npy   – LightGCN user embeddings  (num_users, D)
  lightgcn_item.npy   – LightGCN item embeddings  (num_items, D)
  mf_user.npy         – MF user embeddings         (num_users, D)
  mf_item.npy         – MF item embeddings         (num_items, D)
  content_emb.npy     – content text embeddings     (num_items, 384)
  user_to_idx.json    – external_id → int mapping
  item_to_idx.json    – external_id → int mapping
  idx_to_item.json    – int → external_id mapping
  content_sim.npy     – top-K content-similar items precomputed
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config.settings import get_settings
from app.utils.logging import setup_logging
from app.utils.seeds import set_global_seed
from ml.data.amazon_dataset import build_unified_dataset
from ml.data.data_splitter import leave_last_out_split
from ml.data.item_dedup import deduplicate_dataset
from ml.features.text_embeddings import TextEmbeddingPipeline, build_item_text
from ml.models.cross_domain_transfer_mf import CrossDomainTransferMF
from ml.models.lightgcn import LightGCN
from ml.models.matrix_factorization import MatrixFactorization
from ml.models.multi_task_mf import MultiTaskMF
from ml.models.lnahgn import LNAHGN

logger = logging.getLogger(__name__)

DEMO_DIR = Path("artifacts/demo")
POSITIVE_THRESHOLD = 3.5


# Keywords that indicate a game-category item is actually an accessory, not a game
GAME_ACCESSORY_KEYWORDS = [
    "screen protector", "tempered glass", "cable", "charger", "adapter",
    "case ", "stand ", "mount", "holder", "skin ", "cover ", "dock",
    "headset", "keyboard", "mouse pad", "memory card", "hdmi", "battery",
    "cleaning", "carrying", "storage bag", "grip ", "thumb grip",
    "controller stand", "charging station", "wall charger", "car charger",
    "usb hub", "cooling fan", "dust cover", "silicone", "decal",
    "sticker", "travel case", "hard case", "protective", "earbuds",
    "av cable", "component cable", "composite", "power supply",
    "replacement", "repair", "extension", "splitter",
    # Consoles and hardware
    "console [old model]", "console [new model]", "500gb console", "1tb console",
    "playstation 4 500gb", "playstation 4 1tb", "playstation 4 pro",
    "playstation 5 console", "xbox one console", "xbox one s console",
    "xbox one x console", "xbox series", "nintendo switch console",
    "ps4 console", "ps5 console",
    # Digital codes / currency / memberships
    "digital code", "digital code]", "[digital code]", "gift card",
    "membership [digital", "membership [online", "subscription",
    "ps plus", "playstation plus", "xbox live gold", "xbox game pass",
    "psn card", "eshop card", "nintendo eshop", "xbox gift",
    "wallet top-up", "store credit", "currency",
    "12 month membership", "3 month membership", "1 month membership",
]

# Categories that confirm an item is an actual game (not accessory)
GAME_CONFIRM_CATEGORIES = ["games", "digital games", "downloadable content"]

# Categories that confirm a movie/TV item
MOVIE_CONFIRM_CATEGORIES = ["movies", "tv", "dvd", "blu-ray", "television"]


def is_real_game(title: str, categories: str, features: str) -> bool:
    """Check if a game-domain item is an actual game (not an accessory)."""
    t = title.lower()
    c = categories.lower()
    # If categories contain 'Games' as a leaf category (not just 'Video Games' root)
    cats_list = [x.strip().lower() for x in c.split(",")]
    has_game_cat = any(gc in cats_list for gc in GAME_CONFIRM_CATEGORIES)
    # Check accessory keywords in title
    is_accessory = any(kw in t for kw in GAME_ACCESSORY_KEYWORDS)
    if is_accessory and not has_game_cat:
        return False
    # If title is very short or looks like an accessory-only item
    if "accessories" in cats_list and not has_game_cat:
        return False
    return True


def is_real_movie(title: str, categories: str) -> bool:
    """Check if a movie-domain item is an actual movie/TV show."""
    c = categories.lower()
    cats_list = [x.strip().lower() for x in c.split(",")]
    # Must have at least one movie/TV category marker
    has_movie_cat = any(mc in cat for cat in cats_list for mc in MOVIE_CONFIRM_CATEGORIES)
    return has_movie_cat or not categories  # allow items with no categories (might still be movies)


def filter_dense(df: pd.DataFrame, min_u: int = 5, min_i: int = 10) -> pd.DataFrame:
    for _ in range(3):  # iterate to convergence
        uc = df["user_external_id"].value_counts()
        df = df[df["user_external_id"].isin(uc[uc >= min_u].index)]
        ic = df["item_external_id"].value_counts()
        df = df[df["item_external_id"].isin(ic[ic >= min_i].index)]
    return df.reset_index(drop=True)


def clean_items_with_metadata(
    interactions: pd.DataFrame, metadata_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter interactions to only items with metadata, remove accessories.

    Returns (filtered_interactions, metadata_indexed_by_ext_id).
    """
    meta_indexed = metadata_df.set_index("external_id")
    # Only keep interactions whose item has metadata
    valid_items = set(meta_indexed.index)
    before = len(interactions)
    interactions = interactions[interactions["item_external_id"].isin(valid_items)].copy()
    logger.info("Metadata filter: %d -> %d interactions", before, len(interactions))

    # Now filter out accessories from games, non-movies from movies
    items_to_remove = set()
    for ext_id in interactions["item_external_id"].unique():
        if ext_id not in meta_indexed.index:
            continue
        r = meta_indexed.loc[ext_id]
        row = r.iloc[0] if isinstance(r, pd.DataFrame) else r

        def _g(col, default=""):
            v = row.get(col)
            if v is None or (isinstance(v, float) and pd.isna(v)):
                return default
            return str(v)

        domain = _g("domain")
        title = _g("title")
        categories = _g("categories")
        features = _g("features")

        if domain == "game" and not is_real_game(title, categories, features):
            items_to_remove.add(ext_id)
        elif domain == "movie" and not is_real_movie(title, categories):
            items_to_remove.add(ext_id)

    before2 = len(interactions)
    interactions = interactions[~interactions["item_external_id"].isin(items_to_remove)].copy()
    logger.info("Content filter: removed %d accessory/non-content items (%d -> %d interactions)",
                len(items_to_remove), before2, len(interactions))

    return interactions, meta_indexed


def build_item_catalogue(interactions: pd.DataFrame, meta_indexed: pd.DataFrame) -> list[dict]:
    """Build item catalogue from metadata joined with interactions."""
    import re

    item_ids = interactions["item_external_id"].unique()
    item_stats = interactions.groupby("item_external_id")["rating"].agg(["mean", "count"])

    catalogue = []
    for ext_id in sorted(item_ids):
        if ext_id not in meta_indexed.index:
            continue
        r = meta_indexed.loc[ext_id]
        row = r.iloc[0] if isinstance(r, pd.DataFrame) else r
        stats = item_stats.loc[ext_id] if ext_id in item_stats.index else None

        def _get(col: str, default=""):
            val = row.get(col)
            if val is None or (isinstance(val, float) and pd.isna(val)):
                return default
            return str(val)

        title = _get("title", ext_id)
        description = _get("description")[:500]
        features = _get("features")
        categories = _get("categories")

        image_url = ""
        img_raw = _get("image_url")
        if img_raw:
            if img_raw.startswith("[") or img_raw.startswith("{"):
                urls = re.findall(r'https?://[^\'"\s]+', img_raw)
                image_url = urls[0] if urls else ""
            elif img_raw.startswith("http"):
                image_url = img_raw

        domain = _get("domain") or ("game" if ext_id.startswith("B0") else "movie")

        entry = {
            "external_id": ext_id,
            "domain": domain,
            "title": title,
            "description": description,
            "genres": categories,
            "tags": features,
            "image_url": image_url,
            "year": "",
            "avg_rating": round(float(stats["mean"]), 2) if stats is not None else 0.0,
            "rating_count": int(stats["count"]) if stats is not None else 0,
        }
        catalogue.append(entry)
    return catalogue


def pick_sample_users(interactions: pd.DataFrame, item_cat_lookup: dict, n: int = 6) -> list[dict]:
    """Select sample users with diverse taste profiles."""
    user_stats = interactions.groupby("user_external_id").agg(
        n_ratings=("rating", "count"),
        avg_rating=("rating", "mean"),
        n_items=("item_external_id", "nunique"),
    )
    # Pick users with enough ratings
    candidates = user_stats[(user_stats["n_ratings"] >= 15) & (user_stats["n_ratings"] <= 200)]
    if len(candidates) < n:
        candidates = user_stats[user_stats["n_ratings"] >= 8]

    # Prefer users who have rated BOTH movies and games for diversity
    user_domains = interactions.groupby("user_external_id")["domain"].nunique()
    cross_domain_users = set(user_domains[user_domains >= 2].index)
    cross_candidates = candidates[candidates.index.isin(cross_domain_users)]
    if len(cross_candidates) >= n:
        selected = cross_candidates.sample(n=n, random_state=42)
    elif len(cross_candidates) >= n // 2:
        # Mix cross-domain + single-domain
        cd_sample = cross_candidates.sample(n=min(len(cross_candidates), n - 2), random_state=42)
        remaining = candidates[~candidates.index.isin(cd_sample.index)]
        sd_sample = remaining.sample(n=min(len(remaining), n - len(cd_sample)), random_state=42)
        selected = pd.concat([cd_sample, sd_sample])
    else:
        selected = candidates.sample(n=min(n, len(candidates)), random_state=42)

    personas = [
        {"name": "Alex Chen", "avatar": "🎬", "taste": "Sci-Fi & Action Enthusiast"},
        {"name": "Sam Rivera", "avatar": "🎮", "taste": "RPG & Fantasy Gamer"},
        {"name": "Jordan Lee", "avatar": "🎭", "taste": "Story-Rich & Drama Fan"},
        {"name": "Morgan Kim", "avatar": "👻", "taste": "Horror & Thriller Lover"},
        {"name": "Casey Park", "avatar": "🌟", "taste": "Casual & Feel-Good Explorer"},
        {"name": "Riley Zhang", "avatar": "🔥", "taste": "Competitive & Strategy Gamer"},
    ]

    users = []
    for i, (uid, row) in enumerate(selected.iterrows()):
        persona = personas[i % len(personas)]
        user_ratings = interactions[interactions["user_external_id"] == uid].sort_values("timestamp", ascending=False)

        # Build rating history
        history = []
        for _, r in user_ratings.iterrows():
            ext_id = r["item_external_id"]
            meta = item_cat_lookup.get(ext_id, {})
            history.append({
                "item_external_id": ext_id,
                "rating": float(r["rating"]),
                "timestamp": str(r["timestamp"]) if pd.notna(r.get("timestamp")) else None,
                "title": meta.get("title", ext_id),
                "domain": meta.get("domain", "movie"),
            })

        users.append({
            "id": i + 1,
            "external_id": uid,
            "name": persona["name"],
            "avatar": persona["avatar"],
            "taste_summary": persona["taste"],
            "total_ratings": int(row["n_ratings"]),
            "avg_rating": round(float(row["avg_rating"]), 2),
            "ratings": history,
        })

    return users


def main() -> None:
    setup_logging("INFO")
    settings = get_settings()
    set_global_seed(settings.ml_seed)

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ── 1. Load data ─────────────────────────────────────────────────────
    logger.info("Loading data...")
    raw = settings.raw_data_path
    interactions, metadata_df = build_unified_dataset(
        movie_reviews_path=raw / "movies_reviews.jsonl.gz",
        game_reviews_path=raw / "games_reviews.jsonl.gz",
        movie_meta_path=raw / "movies_meta.jsonl.gz",
        game_meta_path=raw / "games_meta.jsonl.gz",
        max_reviews_per_domain=200000,
    )

    # ── 1b. Deduplicate cross-format / cross-platform variants ────────────
    interactions, metadata_df = deduplicate_dataset(interactions, metadata_df)
    logger.info("After dedup: %d interactions, %d items",
                len(interactions), metadata_df["external_id"].nunique())

    # ── 1c. Clean: require metadata match + filter accessories ────────────
    interactions, meta_indexed = clean_items_with_metadata(interactions, metadata_df)
    interactions = filter_dense(interactions, min_u=5, min_i=5)

    # Log domain balance
    domain_counts = interactions.groupby("domain")["item_external_id"].nunique()
    logger.info("Domain balance: %s", domain_counts.to_dict())

    all_users = sorted(interactions["user_external_id"].unique())
    all_items = sorted(interactions["item_external_id"].unique())
    user_to_idx = {u: i for i, u in enumerate(all_users)}
    item_to_idx = {it: i for i, it in enumerate(all_items)}
    idx_to_item = {i: it for it, i in item_to_idx.items()}

    train_df, val_df, test_df = leave_last_out_split(interactions, n_val=1, n_test=1)

    logger.info("Dataset: %d interactions, %d users, %d items",
                len(interactions), len(all_users), len(all_items))

    # ── 2. Build item catalogue ──────────────────────────────────────────
    logger.info("Building item catalogue...")
    catalogue = build_item_catalogue(interactions, meta_indexed)
    item_cat_lookup = {c["external_id"]: c for c in catalogue}

    # Add integer index
    for c in catalogue:
        c["idx"] = item_to_idx[c["external_id"]]

    with open(DEMO_DIR / "items.json", "w") as f:
        json.dump(catalogue, f, indent=1, default=str)
    logger.info("Saved %d items", len(catalogue))

    # ── 3. Pick sample users ─────────────────────────────────────────────
    logger.info("Selecting sample users...")
    sample_users = pick_sample_users(interactions, item_cat_lookup, n=6)
    with open(DEMO_DIR / "users.json", "w") as f:
        json.dump(sample_users, f, indent=1, default=str)
    logger.info("Saved %d sample users", len(sample_users))

    # ── 4. Save mappings ─────────────────────────────────────────────────
    with open(DEMO_DIR / "user_to_idx.json", "w") as f:
        json.dump(user_to_idx, f)
    with open(DEMO_DIR / "item_to_idx.json", "w") as f:
        json.dump(item_to_idx, f)
    with open(DEMO_DIR / "idx_to_item.json", "w") as f:
        json.dump(idx_to_item, f)

    # ── 5. Train LightGCN ────────────────────────────────────────────────
    logger.info("Training LightGCN...")
    lgcn = LightGCN(
        num_users=len(user_to_idx), num_items=len(item_to_idx),
        embedding_dim=64, n_layers=3, device="cpu",
    )
    lgcn.fit(train_df, user_to_idx, item_to_idx, epochs=300, lr=0.001, reg_lambda=1e-4)
    np.save(DEMO_DIR / "lightgcn_user.npy", lgcn._user_emb_cache)
    np.save(DEMO_DIR / "lightgcn_item.npy", lgcn._item_emb_cache)
    logger.info("LightGCN embeddings saved: user=%s item=%s",
                lgcn._user_emb_cache.shape, lgcn._item_emb_cache.shape)

    # ── 6. Train MF ──────────────────────────────────────────────────────
    logger.info("Training Matrix Factorization...")
    mf = MatrixFactorization(
        num_users=len(user_to_idx), num_items=len(item_to_idx),
        embedding_dim=64, device="cpu",
    )
    mf.fit(train_df, user_to_idx, item_to_idx, epochs=80, lr=0.005, reg_lambda=0.01, batch_size=4096)

    # Extract MF embeddings
    mf_model = mf.model
    mf_user_emb = mf_model.user_embeddings.weight.detach().cpu().numpy()
    mf_item_emb = mf_model.item_embeddings.weight.detach().cpu().numpy()
    mf_user_bias = mf_model.user_bias.weight.detach().cpu().numpy().flatten()
    mf_item_bias = mf_model.item_bias.weight.detach().cpu().numpy().flatten()
    mf_global_bias = mf_model.global_bias.detach().cpu().numpy()

    np.save(DEMO_DIR / "mf_user.npy", mf_user_emb)
    np.save(DEMO_DIR / "mf_item.npy", mf_item_emb)
    np.save(DEMO_DIR / "mf_user_bias.npy", mf_user_bias)
    np.save(DEMO_DIR / "mf_item_bias.npy", mf_item_bias)
    np.save(DEMO_DIR / "mf_global_bias.npy", mf_global_bias)
    logger.info("MF embeddings saved: user=%s item=%s", mf_user_emb.shape, mf_item_emb.shape)

    # Build item domain mapping for cross-domain models
    item_domain_map = {c["external_id"]: c["domain"] for c in catalogue}

    # ── 6b. Train Cross-Domain Transfer MF ───────────────────────────
    logger.info("Training Cross-Domain Transfer MF...")
    cd_mf = CrossDomainTransferMF(
        num_users=len(user_to_idx), num_items=len(item_to_idx),
        embedding_dim=64, transfer_weight=0.3, device="cpu",
    )
    cd_mf.fit(
        train_df, user_to_idx, item_to_idx, item_domain_map,
        epochs=80, lr=0.01, reg_lambda=0.02, batch_size=4096,
    )
    cd_user_emb = cd_mf.get_user_embeddings()
    cd_item_emb = cd_mf.get_item_embeddings()
    np.save(DEMO_DIR / "cd_transfer_user.npy", cd_user_emb)
    np.save(DEMO_DIR / "cd_transfer_item.npy", cd_item_emb)
    logger.info("Cross-Domain Transfer MF saved: user=%s item=%s", cd_user_emb.shape, cd_item_emb.shape)

    # ── 6c. Train Multi-Task MF ─────────────────────────────────
    logger.info("Training Multi-Task MF...")
    mt_mf = MultiTaskMF(
        num_users=len(user_to_idx), num_items=len(item_to_idx),
        shared_dim=48, domain_dim=16, device="cpu",
    )
    mt_mf.fit(
        train_df, user_to_idx, item_to_idx, item_domain_map,
        epochs=80, lr=0.005, reg_lambda=0.01, batch_size=4096,
    )
    mt_user_emb = mt_mf.get_user_embeddings()
    mt_item_emb = mt_mf.get_item_embeddings()
    np.save(DEMO_DIR / "mt_mf_user.npy", mt_user_emb)
    np.save(DEMO_DIR / "mt_mf_item.npy", mt_item_emb)
    logger.info("Multi-Task MF saved: user=%s item=%s", mt_user_emb.shape, mt_item_emb.shape)

    # ── 7. Compute content embeddings ────────────────────────────────────
    logger.info("Computing content embeddings...")
    text_pipeline = TextEmbeddingPipeline(model_name="all-MiniLM-L6-v2", batch_size=256)
    texts = []
    for c in catalogue:
        texts.append(build_item_text(
            title=c["title"], domain=c["domain"],
            genres=c.get("genres"), tags=c.get("tags"),
            description=c.get("description"),
        ))
    content_emb = text_pipeline.encode_batch(texts, normalize=True)
    np.save(DEMO_DIR / "content_emb.npy", content_emb)
    logger.info("Content embeddings saved: %s", content_emb.shape)

    # ── 8. Train LNAHGN (Content-Guided Cross-Domain) ─────────────────────
    logger.info("Training LNAHGN...")
    lnahgn = LNAHGN(
        num_users=len(user_to_idx), num_items=len(item_to_idx),
        content_dim=content_emb.shape[1], embedding_dim=128, n_layers=3, device="cpu",
    )
    lnahgn.set_content_embeddings(content_emb)
    lnahgn.fit(
        train_df, user_to_idx, item_to_idx, item_domain_map,
        epochs=80, lr=0.005, reg_lambda=1e-4,
    )
    lnahgn_user_emb = lnahgn._user_emb
    lnahgn_item_emb = lnahgn._item_emb
    np.save(DEMO_DIR / "lnahgn_user.npy", lnahgn_user_emb)
    np.save(DEMO_DIR / "lnahgn_item.npy", lnahgn_item_emb)
    logger.info("LNAHGN embeddings saved: user=%s item=%s", lnahgn_user_emb.shape, lnahgn_item_emb.shape)

    # ── 9. Precompute multi-signal similarity graph ───────────────────────
    logger.info("Computing multi-signal similarity graph...")
    K = 20

    # Signal 1: Semantic text similarity (from content embeddings)
    text_sim = content_emb @ content_emb.T  # cosine sim (already normalised)

    # Signal 2: Genre / category overlap (Jaccard similarity)
    logger.info("Computing genre overlap similarity...")
    n_items = len(catalogue)
    genre_sim = np.zeros((n_items, n_items), dtype=np.float32)
    item_genre_sets: list[set[str]] = []
    for c in catalogue:
        raw_genres = c.get("genres") or ""
        genre_set = {g.strip().lower() for g in raw_genres.split(",") if g.strip()}
        item_genre_sets.append(genre_set)

    for i in range(n_items):
        if not item_genre_sets[i]:
            continue
        for j in range(i + 1, n_items):
            if not item_genre_sets[j]:
                continue
            intersection = len(item_genre_sets[i] & item_genre_sets[j])
            if intersection == 0:
                continue
            union = len(item_genre_sets[i] | item_genre_sets[j])
            score = intersection / union
            genre_sim[i, j] = score
            genre_sim[j, i] = score

    # Signal 3: Same-domain boost (items in same domain are more comparable)
    domain_boost = np.zeros((n_items, n_items), dtype=np.float32)
    item_domains = [c["domain"] for c in catalogue]
    for i in range(n_items):
        for j in range(i + 1, n_items):
            if item_domains[i] == item_domains[j]:
                domain_boost[i, j] = 1.0
                domain_boost[j, i] = 1.0

    # Fuse signals: 0.55 text + 0.30 genre + 0.15 domain
    sim_matrix = 0.55 * text_sim + 0.30 * genre_sim + 0.15 * domain_boost
    np.fill_diagonal(sim_matrix, -1)

    top_k_indices = np.argsort(-sim_matrix, axis=1)[:, :K]
    top_k_scores = np.array([sim_matrix[i, top_k_indices[i]] for i in range(len(sim_matrix))])
    np.save(DEMO_DIR / "content_sim_indices.npy", top_k_indices)
    np.save(DEMO_DIR / "content_sim_scores.npy", top_k_scores)
    logger.info("Multi-signal similarity saved: top-%d for %d items (text+genre+domain)", K, len(catalogue))

    # ── 9. Save train interactions for collaborative signals ─────────────
    train_records = train_df[["user_external_id", "item_external_id", "rating"]].to_dict("records")
    with open(DEMO_DIR / "train_interactions.json", "w") as f:
        json.dump(train_records, f)
    logger.info("Saved %d train interactions", len(train_records))

    logger.info("=" * 60)
    logger.info("Demo data preparation complete! Total time: %.1fs", time.time() - t0)
    logger.info("Artifacts directory: %s", DEMO_DIR.resolve())


if __name__ == "__main__":
    main()
