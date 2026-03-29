"""Shared utilities for parallel benchmark scripts.

Contains data loading, ID mapping, evaluation, artifact saving,
and constants used by all per-model bench_*.py scripts.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ml.data.data_splitter import leave_last_out_split
from ml.evaluation.metrics import compute_all_metrics, aggregate_metrics

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

# Get absolute path from script location
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "ml" / "data" / "amazon_2023" / "processed"
DEMO_DIR = PROJECT_ROOT / "artifacts" / "demo"
RESULTS_DIR = PROJECT_ROOT / "artifacts" / "results"      # per-model result JSONs go here
PLOT_DIR = PROJECT_ROOT / "artifacts" / "plots"
K_VALUES = [5, 10, 20]
POSITIVE_THRESHOLD = 3.5
SEED = 42

ALGORITHMS = {
    "MF": {
        "category": "single-domain",
        "order": 1,
        "color": "#4C78A8",
        "label": "MF (Matrix Factorization)",
    },
    "NCF": {
        "category": "single-domain",
        "order": 2,
        "color": "#F58518",
        "label": "NCF / NeuMF",
    },
    "LightGCN": {
        "category": "single-domain",
        "order": 3,
        "color": "#E45756",
        "label": "LightGCN",
    },
    "Two-Tower": {
        "category": "single-domain",
        "order": 4,
        "color": "#440154",
        "label": "Two-Tower",
    },
    "DeepFM": {
        "category": "single-domain",
        "order": 5,
        "color": "#2E91E5",
        "label": "DeepFM",
    },
    "CMF": {
        "category": "cross-domain",
        "order": 6,
        "color": "#72B7B2",
        "label": "CMF (Collective MF)",
    },
    "Bi-TGCF": {
        "category": "cross-domain",
        "order": 7,
        "color": "#B279A2",
        "label": "Bi-TGCF",
    },
    "DeepAPF": {
        "category": "cross-domain",
        "order": 8,
        "color": "#1F77B4",
        "label": "DeepAPF",
    },
}


# ── Data loading ─────────────────────────────────────────────────────────────

def load_and_split(domain: str | None = None, cross_domain_only: bool = False, 
                   max_interactions: int | None = None) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame,
    dict[str, int], dict[str, int], dict[int, str], str,
]:
    """Load processed data, build mappings, split, detect device.

    Args:
        domain: If None, load all interactions. 
                If "movie" or "game", load only that domain (single-domain).
        cross_domain_only: If True, load only cross-domain users (for cross-domain models).
        max_interactions: If set, limit to this many interactions for faster benchmarks.

    Returns:
        (train_df, val_df, test_df, user_to_idx, item_to_idx, idx_to_item, device)
    """
    logger.info("Loading processed parquets from %s", PROCESSED_DIR)
    
    # Choose file based on whether we want cross-domain users only
    if cross_domain_only:
        interactions = pd.read_parquet(PROCESSED_DIR / "cross_domain_interactions.parquet")
        logger.info("Loaded cross-domain interactions: %d", len(interactions))
    else:
        interactions = pd.read_parquet(PROCESSED_DIR / "interactions.parquet")
        logger.info("Loaded all interactions: %d", len(interactions))
    
    # 1) Filter by domain FIRST (before sampling) so we keep density
    if domain is not None:
        original_count = len(interactions)
        interactions = interactions[interactions["domain"] == domain].copy()
        logger.info("Filtered to %s domain: %d interactions (was %d)", 
                   domain, len(interactions), original_count)

    # 2) Sample AFTER filtering to keep density
    if max_interactions is not None and len(interactions) > max_interactions:
        # Sample users (not random rows) to keep per-user history intact
        all_users = interactions["user_external_id"].unique()
        rng = np.random.RandomState(SEED)
        target_users = max_interactions // 10  # Assume avg 10 interactions per user
        if target_users < len(all_users):
            sampled_users = rng.choice(all_users, size=target_users, replace=False)
            interactions = interactions[interactions["user_external_id"].isin(sampled_users)].copy()
        logger.info("Sampled to %d interactions (%d users) for faster benchmarks",
                   len(interactions), interactions["user_external_id"].nunique())

    # Build mappings
    all_users = sorted(interactions["user_external_id"].unique())
    all_items = sorted(interactions["item_external_id"].unique())
    user_to_idx = {u: i for i, u in enumerate(all_users)}
    item_to_idx = {it: i for i, it in enumerate(all_items)}
    idx_to_item = {i: it for it, i in item_to_idx.items()}
    logger.info("Mappings: %d users, %d items", len(user_to_idx), len(item_to_idx))

    # Split
    np.random.seed(SEED)
    train_df, val_df, test_df = leave_last_out_split(interactions)
    logger.info("Split: train=%d, val=%d, test=%d", len(train_df), len(val_df), len(test_df))

    # Device
    device = (
        "mps" if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    logger.info("Using device: %s", device)

    return train_df, val_df, test_df, user_to_idx, item_to_idx, idx_to_item, device


# ── Evaluation ───────────────────────────────────────────────────────────────

def evaluate_model(
    model_name: str,
    predict_fn,
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    user_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
    max_users: int = 2000,
) -> dict[str, float]:
    """Evaluate a model using leave-last-out test set."""
    # Build per-user test set (items with rating >= threshold)
    test_relevant: dict[int, set[int]] = {}
    for _, row in test_df.iterrows():
        uid = user_to_idx.get(row["user_external_id"])
        iid = item_to_idx.get(row["item_external_id"])
        if uid is not None and iid is not None and row["rating"] >= POSITIVE_THRESHOLD:
            test_relevant.setdefault(uid, set()).add(iid)

    # Build per-user train set (to exclude)
    train_items: dict[int, set[int]] = {}
    for _, row in train_df.iterrows():
        uid = user_to_idx.get(row["user_external_id"])
        iid = item_to_idx.get(row["item_external_id"])
        if uid is not None and iid is not None:
            train_items.setdefault(uid, set()).add(iid)

    # Evaluate
    eval_users = sorted(test_relevant.keys())
    if len(eval_users) > max_users:
        rng = np.random.RandomState(SEED)
        eval_users = sorted(rng.choice(eval_users, max_users, replace=False))

    per_user = []
    for uid in eval_users:
        relevant = test_relevant.get(uid, set())
        if not relevant:
            continue
        try:
            scores = predict_fn(uid)
        except Exception:
            continue
        exclude = train_items.get(uid, set())
        for iid in exclude:
            if 0 <= iid < len(scores):
                scores[iid] = -np.inf

        max_k = max(K_VALUES)
        top_indices = np.argsort(scores)[::-1][:max_k]
        recommended = top_indices.tolist()
        metrics = compute_all_metrics(recommended, relevant, k_values=K_VALUES)
        per_user.append(metrics)

    agg = aggregate_metrics(per_user)
    logger.info(
        "%s evaluation: %d users | NDCG@10=%.4f | Recall@10=%.4f | HR@10=%.4f",
        model_name, len(per_user),
        agg.get("ndcg@10", 0), agg.get("recall@10", 0), agg.get("hit_rate@10", 0),
    )
    return agg


# ── Artifact saving ──────────────────────────────────────────────────────────

def save_embedding_artifacts(
    name: str, user_emb: np.ndarray, item_emb: np.ndarray, dest: Path,
) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    np.save(dest / f"{name}_user.npy", user_emb)
    np.save(dest / f"{name}_item.npy", item_emb)
    logger.info("Saved %s embeddings: user=%s item=%s", name, user_emb.shape, item_emb.shape)


def save_mappings(
    user_to_idx: dict, item_to_idx: dict, idx_to_item: dict,
    train_df: pd.DataFrame, dest: Path,
) -> None:
    """Save ID mappings and train interactions (idempotent)."""
    dest.mkdir(parents=True, exist_ok=True)
    with open(dest / "user_to_idx.json", "w") as f:
        json.dump(user_to_idx, f)
    with open(dest / "item_to_idx.json", "w") as f:
        json.dump(item_to_idx, f)
    with open(dest / "idx_to_item.json", "w") as f:
        json.dump(idx_to_item, f)
    train_records = train_df[["user_external_id", "item_external_id", "rating"]].to_dict("records")
    with open(dest / "train_interactions.json", "w") as f:
        json.dump(train_records, f)
    logger.info("Saved mappings + train interactions to %s", dest)


def save_result(algo_name: str, metrics: dict, train_time: float) -> None:
    """Save a single model's benchmark result to artifacts/results/{algo}.json."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result = {**metrics, "train_time_s": train_time}
    path = RESULTS_DIR / f"{algo_name}.json"
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info("Saved result to %s", path)


# ── Logging setup ────────────────────────────────────────────────────────────

def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
