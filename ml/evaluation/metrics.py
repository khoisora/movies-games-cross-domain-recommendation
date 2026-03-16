"""Recommendation evaluation metrics.

Implements standard information retrieval metrics for recommender
system evaluation:
- Recall@K
- Precision@K
- HitRate@K
- NDCG@K
- MAP@K
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def recall_at_k(
    recommended: list[int],
    relevant: set[int],
    k: int,
) -> float:
    """Compute Recall@K.

    Fraction of relevant items that appear in the top-K recommendations.

    Args:
        recommended: Ordered list of recommended item IDs.
        relevant: Set of ground-truth relevant item IDs.
        k: Cutoff position.

    Returns:
        Recall value in [0, 1].
    """
    if not relevant:
        return 0.0
    top_k = set(recommended[:k])
    hits = len(top_k & relevant)
    return hits / len(relevant)


def precision_at_k(
    recommended: list[int],
    relevant: set[int],
    k: int,
) -> float:
    """Compute Precision@K.

    Fraction of top-K recommendations that are relevant.

    Args:
        recommended: Ordered list of recommended item IDs.
        relevant: Set of ground-truth relevant item IDs.
        k: Cutoff position.

    Returns:
        Precision value in [0, 1].
    """
    if k == 0:
        return 0.0
    top_k = set(recommended[:k])
    hits = len(top_k & relevant)
    return hits / k


def hit_rate_at_k(
    recommended: list[int],
    relevant: set[int],
    k: int,
) -> float:
    """Compute HitRate@K (binary: did any relevant item appear in top-K?).

    Args:
        recommended: Ordered list of recommended item IDs.
        relevant: Set of ground-truth relevant item IDs.
        k: Cutoff position.

    Returns:
        1.0 if any hit, 0.0 otherwise.
    """
    top_k = set(recommended[:k])
    return 1.0 if len(top_k & relevant) > 0 else 0.0


def ndcg_at_k(
    recommended: list[int],
    relevant: set[int],
    k: int,
) -> float:
    """Compute Normalized Discounted Cumulative Gain at K.

    Uses binary relevance: relevant items have relevance 1, others 0.

    Args:
        recommended: Ordered list of recommended item IDs.
        relevant: Set of ground-truth relevant item IDs.
        k: Cutoff position.

    Returns:
        NDCG value in [0, 1].
    """
    if not relevant:
        return 0.0

    dcg = 0.0
    for i, item_id in enumerate(recommended[:k]):
        if item_id in relevant:
            dcg += 1.0 / np.log2(i + 2)  # +2 because i is 0-indexed

    # Ideal DCG: all relevant items ranked at the top
    ideal_len = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_len))

    if idcg == 0:
        return 0.0
    return dcg / idcg


def average_precision_at_k(
    recommended: list[int],
    relevant: set[int],
    k: int,
) -> float:
    """Compute Average Precision at K.

    AP@K = (1/min(|relevant|,K)) * sum_{i=1}^{K} P(i) * rel(i)

    Args:
        recommended: Ordered list of recommended item IDs.
        relevant: Set of ground-truth relevant item IDs.
        k: Cutoff position.

    Returns:
        AP value in [0, 1].
    """
    if not relevant:
        return 0.0

    hits = 0
    sum_precision = 0.0

    for i, item_id in enumerate(recommended[:k]):
        if item_id in relevant:
            hits += 1
            sum_precision += hits / (i + 1)

    return sum_precision / min(len(relevant), k)


def map_at_k(
    all_recommended: list[list[int]],
    all_relevant: list[set[int]],
    k: int,
) -> float:
    """Compute Mean Average Precision at K across all users.

    Args:
        all_recommended: List of recommendation lists (per user).
        all_relevant: List of relevant item sets (per user).
        k: Cutoff position.

    Returns:
        MAP@K value in [0, 1].
    """
    if not all_recommended:
        return 0.0
    aps = [
        average_precision_at_k(rec, rel, k)
        for rec, rel in zip(all_recommended, all_relevant)
    ]
    return float(np.mean(aps))


def compute_all_metrics(
    recommended: list[int],
    relevant: set[int],
    k_values: list[int] = None,
) -> dict[str, float]:
    """Compute all metrics for a single user at multiple K values.

    Args:
        recommended: Ordered list of recommended item IDs.
        relevant: Set of ground-truth relevant item IDs.
        k_values: List of K cutoffs to evaluate.

    Returns:
        Dict mapping metric names to values.
    """
    if k_values is None:
        k_values = [5, 10, 20, 50]

    results = {}
    for k in k_values:
        results[f"recall@{k}"] = recall_at_k(recommended, relevant, k)
        results[f"precision@{k}"] = precision_at_k(recommended, relevant, k)
        results[f"hit_rate@{k}"] = hit_rate_at_k(recommended, relevant, k)
        results[f"ndcg@{k}"] = ndcg_at_k(recommended, relevant, k)
        results[f"ap@{k}"] = average_precision_at_k(recommended, relevant, k)

    return results


def aggregate_metrics(
    per_user_metrics: list[dict[str, float]],
) -> dict[str, float]:
    """Aggregate per-user metrics into mean values.

    Args:
        per_user_metrics: List of per-user metric dicts.

    Returns:
        Dict mapping metric names to mean values.
    """
    if not per_user_metrics:
        return {}

    all_keys = per_user_metrics[0].keys()
    aggregated = {}
    for key in all_keys:
        values = [m[key] for m in per_user_metrics if key in m]
        aggregated[key] = float(np.mean(values))

    return aggregated
