"""Recommendation service: one row per algorithm.

Produces up to 6 recommendation rows (one per algorithm):
  Single-domain path:
    1. MF  — Matrix Factorization (adapts quickly to new ratings)
    2. NCF — Neural Collaborative Filtering / NeuMF (non-linear)
    3. LightGCN — Graph Convolution on user-item graph (long-term)
  Cross-domain path:
    4. CMF  — Collective MF (shared users across domains)
    5. EMCDR — Embedding & Mapping cross-domain transfer
    6. Bi-TGCF — Bi-directional Transfer Graph CF
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from backend.demo.store import DemoStore

logger = logging.getLogger(__name__)


def _normalise(scores: np.ndarray) -> np.ndarray:
    """Min-max normalise to [0, 1]."""
    mn, mx = scores.min(), scores.max()
    if mx - mn < 1e-9:
        return np.zeros_like(scores)
    return (scores - mn) / (mx - mn)


def _top_k_excluding(
    scores: np.ndarray,
    exclude: set[int],
    k: int,
    item_domains: dict[int, str] | None = None,
    min_per_domain: int = 3,
) -> list[tuple[int, float]]:
    """Return top-k (idx, score) excluding given indices.

    If item_domains is provided, ensures at least min_per_domain items
    from each domain appear in the results (domain diversity).
    """
    order = np.argsort(-scores)

    if item_domains is None:
        results = []
        for idx in order:
            idx = int(idx)
            if idx in exclude:
                continue
            results.append((idx, float(scores[idx])))
            if len(results) >= k:
                break
        return results

    # Domain-diverse selection
    all_domains = set(item_domains.values())
    domain_buckets: dict[str, list[tuple[int, float]]] = {d: [] for d in all_domains}
    overflow: list[tuple[int, float]] = []

    for idx in order:
        idx = int(idx)
        if idx in exclude:
            continue
        dom = item_domains.get(idx, "unknown")
        bucket = domain_buckets.get(dom)
        if bucket is not None and len(bucket) < min_per_domain:
            bucket.append((idx, float(scores[idx])))
        else:
            overflow.append((idx, float(scores[idx])))
        all_filled = all(len(b) >= min_per_domain for b in domain_buckets.values())
        total = sum(len(b) for b in domain_buckets.values()) + len(overflow)
        if all_filled and total >= k * 3:
            break

    guaranteed: list[tuple[int, float]] = []
    guaranteed_ids: set[int] = set()
    for bucket in domain_buckets.values():
        for item in bucket[:min_per_domain]:
            guaranteed.append(item)
            guaranteed_ids.add(item[0])

    remaining = k - len(guaranteed)
    filler = [x for x in overflow if x[0] not in guaranteed_ids]
    filler.sort(key=lambda x: -x[1])

    results = guaranteed + filler[:max(0, remaining)]
    results.sort(key=lambda x: -x[1])
    return results[:k]


# ── Row definitions: one per algorithm ────────────────────────────────────────

_ALGO_ROWS = [
    # Single-domain path
    {
        "key": "mf",
        "title": "Matrix Factorization",
        "subtitle": "Classic latent-factor model — adapts quickly to your newest ratings",
        "user_attr": "mf_user",
        "item_attr": "mf_item",
        "has_bias": True,
        "icon": "⚡",
        "reason": "Recommended by Matrix Factorization",
    },
    {
        "key": "ncf",
        "title": "Neural Collaborative Filtering (NeuMF)",
        "subtitle": "Deep non-linear user-item interactions via GMF + MLP fusion",
        "user_attr": "ncf_user",
        "item_attr": "ncf_item",
        "has_bias": False,
        "icon": "🧪",
        "reason": "Recommended by NeuMF",
    },
    {
        "key": "lightgcn",
        "title": "LightGCN",
        "subtitle": "Graph convolution on the user-item interaction graph — captures long-term taste",
        "user_attr": "lgcn_user",
        "item_attr": "lgcn_item",
        "has_bias": False,
        "icon": "🧠",
        "reason": "Recommended by LightGCN",
    },
    # Cross-domain path
    {
        "key": "cmf",
        "title": "Collective Matrix Factorization",
        "subtitle": "Shared user embeddings across movies & games — simplest cross-domain transfer",
        "user_attr": "cmf_user",
        "item_attr": "cmf_item",
        "has_bias": False,
        "icon": "🔗",
        "reason": "Recommended by Collective MF",
    },
    {
        "key": "emcdr",
        "title": "EMCDR (Cross-Domain Mapping)",
        "subtitle": "Maps your movie taste to games and vice-versa via learned transfer functions",
        "user_attr": "emcdr_user",
        "item_attr": "emcdr_item",
        "has_bias": False,
        "icon": "🌉",
        "reason": "Recommended by EMCDR cross-domain transfer",
    },
    {
        "key": "bi_tgcf",
        "title": "Bi-TGCF (Bi-directional Transfer Graph CF)",
        "subtitle": "Graph-based bi-directional knowledge transfer between movie & game domains",
        "user_attr": "bi_tgcf_user",
        "item_attr": "bi_tgcf_item",
        "has_bias": False,
        "icon": "🔄",
        "reason": "Recommended by Bi-TGCF",
    },
]


class HybridRecommender:
    """Produces one recommendation row per algorithm (up to 6 rows)."""

    def __init__(self, store: DemoStore) -> None:
        self.store = store

    def recommend_rows(
        self,
        user_ext_id: str,
        k_per_row: int = 15,
        weights: Optional[dict[str, float]] = None,
    ) -> list[dict]:
        """Generate up to 6 recommendation rows (one per algorithm).

        Returns list of dicts: {key, title, subtitle, items: [{idx, score, reason, ...}]}
        """
        s = self.store
        user_idx = s.user_to_idx.get(user_ext_id)

        rated = s.get_user_rated_item_indices(user_ext_id)
        rated = rated | s.blocked_indices

        item_domains = {c["idx"]: c["domain"] for c in s.items_list}

        # Cold-start fallback
        if user_idx is None:
            recent_liked = s.get_recent_liked_items(user_ext_id, n=10, threshold=3.5)
            return self._cold_start_rows(user_ext_id, rated, recent_liked, item_domains, k_per_row)

        all_seen: set[int] = set()
        rows: list[dict] = []

        for algo in _ALGO_ROWS:
            user_emb = getattr(s, algo["user_attr"], None)
            item_emb = getattr(s, algo["item_attr"], None)
            if user_emb is None or item_emb is None:
                continue
            if user_idx >= user_emb.shape[0]:
                continue

            # Compute scores via dot product
            scores = item_emb @ user_emb[user_idx]

            # Add MF biases if applicable
            if algo["has_bias"]:
                scores = scores + s.mf_item_bias + s.mf_user_bias[user_idx] + s.mf_global_bias

            norm = _normalise(scores)
            items = _top_k_excluding(norm, rated, k_per_row + 5, item_domains)
            deduped = self._dedupe(items, all_seen, k_per_row, item_domains)

            rows.append({
                "key": algo["key"],
                "title": algo["title"],
                "subtitle": algo["subtitle"],
                "items": self._enrich(deduped, algo["reason"]),
            })

        return rows

    def _cold_start_rows(
        self,
        user_ext_id: str,
        exclude: set[int],
        recent_liked: list[tuple[int, float]],
        item_domains: dict[int, str],
        k_per_row: int = 15,
    ) -> list[dict]:
        """Generate recommendation rows for users without precomputed embeddings."""
        s = self.store
        all_seen: set[int] = set()
        rows = []

        if recent_liked:
            rct_scores = np.zeros(s.num_items, dtype=np.float32)
            for item_idx, rating in recent_liked:
                sim = s.content_emb @ s.content_emb[item_idx]
                rct_scores += sim * (rating / 5.0)
            rct_scores /= len(recent_liked)
            rct_norm = _normalise(rct_scores)
            r1 = _top_k_excluding(rct_norm, exclude, k_per_row + 5, item_domains)
            r1d = self._dedupe(r1, all_seen, k_per_row, item_domains)
            rows.append({
                "key": "content_similarity",
                "title": "Similar in Theme to Your Ratings",
                "subtitle": "Based on what you've rated so far",
                "items": self._enrich(r1d, "Content similarity to your ratings"),
            })

        popular = sorted(
            [(it["idx"], it.get("rating_count", 0))
             for it in s.items_list if it["idx"] not in exclude],
            key=lambda x: -x[1],
        )
        pop_filtered = [(idx, float(score)) for idx, score in popular if idx not in all_seen][:k_per_row * 3]
        pop_deduped = self._dedupe(pop_filtered, all_seen, k_per_row, item_domains)
        rows.append({
            "key": "popular",
            "title": "Most Popular Right Now",
            "subtitle": "Highly rated by the community",
            "items": self._enrich(pop_deduped, "Popular with many users"),
        })

        return rows

    def _dedupe(
        self,
        items: list[tuple[int, float]],
        seen: set[int],
        k: int,
        item_domains: dict[int, str] | None = None,
        min_per_domain: int = 3,
    ) -> list[tuple[int, float]]:
        """Cross-row deduplication preserving domain diversity."""
        if item_domains is None:
            result = []
            for idx, score in items:
                if idx not in seen:
                    result.append((idx, score))
                    seen.add(idx)
                    if len(result) >= k:
                        break
            return result

        domain_counts: dict[str, int] = {}
        result: list[tuple[int, float]] = []
        deferred: list[tuple[int, float]] = []

        for idx, score in items:
            if idx in seen:
                continue
            dom = item_domains.get(idx, "unknown")
            dc = domain_counts.get(dom, 0)
            if dc < min_per_domain:
                result.append((idx, score))
                seen.add(idx)
                domain_counts[dom] = dc + 1
            else:
                deferred.append((idx, score))

        for idx, score in deferred:
            if len(result) >= k:
                break
            result.append((idx, score))
            seen.add(idx)

        return result[:k]

    def _enrich(self, items: list[tuple[int, float]], default_reason: str) -> list[dict]:
        """Attach item metadata to scored items."""
        s = self.store
        enriched = []
        for idx, score in items:
            meta = s.items_by_idx.get(idx, {})
            enriched.append({
                "idx": idx,
                "external_id": meta.get("external_id", ""),
                "title": meta.get("title", "Unknown"),
                "domain": meta.get("domain", "movie"),
                "genres": meta.get("genres", ""),
                "image_url": meta.get("image_url", ""),
                "description": meta.get("description", "")[:150],
                "tags": meta.get("tags", ""),
                "avg_rating": meta.get("avg_rating"),
                "rating_count": meta.get("rating_count", 0),
                "year": meta.get("year", ""),
                "score": round(score, 4),
                "reason": default_reason,
            })
        return enriched
