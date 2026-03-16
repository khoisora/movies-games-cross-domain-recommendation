"""Hybrid recommender service with 8 scoring signals.

Produces up to 9 recommendation rows:
  1. Long-term collaborative (LightGCN)
  2. Adapted from newest ratings (MF)
  3. Behaviorally related to recent likes (collaborative item-item)
  4. Semantically similar to recent likes (content item-item)
  5. Feature-Enhanced MF (with content features)
  6. Conditional Multi-VAE (generative with features)
  7. Cross-Domain Transfer MF (preference transfer between movies/games)
  8. Multi-Task MF (shared + domain-specific embeddings)
  9. Hybrid fusion of all signals
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from app.demo.store import DemoStore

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

    # Domain-diverse selection: guarantee min_per_domain from each domain
    # First, find all unique domains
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
        # Stop only when every domain has min_per_domain AND we have enough overflow
        all_filled = all(len(b) >= min_per_domain for b in domain_buckets.values())
        total = sum(len(b) for b in domain_buckets.values()) + len(overflow)
        if all_filled and total >= k * 3:
            break

    # Guaranteed slots first (min_per_domain from each domain)
    guaranteed: list[tuple[int, float]] = []
    guaranteed_ids: set[int] = set()
    for bucket in domain_buckets.values():
        for item in bucket[:min_per_domain]:
            guaranteed.append(item)
            guaranteed_ids.add(item[0])

    # Fill remaining slots from overflow by score
    remaining = k - len(guaranteed)
    filler = [x for x in overflow if x[0] not in guaranteed_ids]
    filler.sort(key=lambda x: -x[1])

    results = guaranteed + filler[:max(0, remaining)]
    results.sort(key=lambda x: -x[1])
    return results[:k]


class HybridRecommender:
    """Produces multi-row recommendations from 6 signals."""

    def __init__(self, store: DemoStore) -> None:
        self.store = store

    def recommend_rows(
        self,
        user_ext_id: str,
        k_per_row: int = 15,
        weights: Optional[dict[str, float]] = None,
    ) -> list[dict]:
        """Generate 5 recommendation rows for a user.

        Returns list of dicts: {key, title, subtitle, items: [{idx, score, reason}]}
        """
        s = self.store
        user_idx = s.user_to_idx.get(user_ext_id)

        rated = s.get_user_rated_item_indices(user_ext_id)
        recent_liked = s.get_recent_liked_items(user_ext_id, n=10, threshold=3.5)

        # Exclude rated + blocked items
        rated = rated | s.blocked_indices

        # Build item_idx -> domain map for diversity
        item_domains = {c["idx"]: c["domain"] for c in s.items_list}

        # Cold-start fallback for new users with no embedding
        if user_idx is None:
            return self._cold_start_rows(user_ext_id, rated, recent_liked, item_domains, k_per_row)

        # ── Signal 1: LightGCN (long-term collaborative) ────────────────
        lgcn_scores = s.lgcn_item @ s.lgcn_user[user_idx]
        lgcn_norm = _normalise(lgcn_scores)

        # ── Signal 2: MF (adapts to newest ratings) ─────────────────────
        mf_scores = (
            s.mf_item @ s.mf_user[user_idx]
            + s.mf_item_bias
            + s.mf_user_bias[user_idx]
            + s.mf_global_bias
        )
        mf_norm = _normalise(mf_scores)

        # ── Signal 3: Recent collaborative (item-item via LightGCN emb) ─
        recent_collab_scores = np.zeros(s.num_items, dtype=np.float32)
        if recent_liked:
            for item_idx, rating in recent_liked:
                sim = s.lgcn_item @ s.lgcn_item[item_idx]
                recent_collab_scores += sim * (rating / 5.0)
            recent_collab_scores /= len(recent_liked)
        rc_norm = _normalise(recent_collab_scores)

        # ── Signal 4: Recent content (item-item via content emb) ────────
        recent_content_scores = np.zeros(s.num_items, dtype=np.float32)
        if recent_liked:
            for item_idx, rating in recent_liked:
                sim = s.content_emb @ s.content_emb[item_idx]
                recent_content_scores += sim * (rating / 5.0)
            recent_content_scores /= len(recent_liked)
        rct_norm = _normalise(recent_content_scores)

        # ── Build rows ──────────────────────────────────────────────────
        w = weights or {"lgcn": 0.25, "mf": 0.20, "feat_mf": 0.15, "lnahgn": 0.10, "cond_vae": 0.10, "rc": 0.15, "rct": 0.15}
        all_seen: set[int] = set()

        rows = []

        # Row 1: Recent content (best for thematic discovery)
        r1_items = _top_k_excluding(rct_norm, rated, k_per_row + 5, item_domains)
        r1_deduped = self._dedupe(r1_items, all_seen, k_per_row, item_domains)
        rows.append({
            "key": "recent_content",
            "title": "Similar in Theme to Your Recent Picks",
            "subtitle": "Shares genres, tags, and thematic elements with your favorites",
            "items": self._enrich_recent(r1_deduped, recent_liked, "content"),
        })

        # Row 2: MF blended with content — so it adapts to recent taste AND theme
        mf_blended = 0.5 * mf_norm + 0.5 * rct_norm
        r2_items = _top_k_excluding(mf_blended, rated, k_per_row + 5, item_domains)
        r2_deduped = self._dedupe(r2_items, all_seen, k_per_row, item_domains)
        rows.append({
            "key": "mf",
            "title": "Updated From Your Newest Ratings",
            "subtitle": "Quickly adapts to your latest activity",
            "items": self._enrich(r2_deduped, "Reflects your most recent taste"),
        })

        # Row 3: Hybrid fusion
        hybrid_scores = (
            w["lgcn"] * lgcn_norm
            + w["mf"] * mf_norm
            + w["rc"] * rc_norm
            + w["rct"] * rct_norm
        )
        
        # Add feature-enhanced models if available
        feat_mf_scores = self._compute_feature_mf_scores(user_idx, recent_liked)
        if feat_mf_scores is not None:
            feat_mf_norm = _normalise(feat_mf_scores)
            hybrid_scores += w["feat_mf"] * feat_mf_norm
        
        # Add LNAHGN if available
        lnahgn_scores = self._compute_lnahgn_scores(user_idx)
        if lnahgn_scores is not None:
            lnahgn_norm = _normalise(lnahgn_scores)
            hybrid_scores += w["lnahgn"] * lnahgn_norm
        
        cond_vae_scores = self._compute_conditional_vae_scores(user_idx, recent_liked)
        if cond_vae_scores is not None:
            cond_vae_norm = _normalise(cond_vae_scores)
            hybrid_scores += w["cond_vae"] * cond_vae_norm
        r3_items = _top_k_excluding(hybrid_scores, rated, k_per_row + 10, item_domains)
        r3_deduped = self._dedupe(r3_items, all_seen, k_per_row, item_domains)
        rows.append({
            "key": "hybrid",
            "title": "A Curated Mix For You",
            "subtitle": "Our best picks blending all signals together",
            "items": self._enrich(r3_deduped, "Selected by hybrid fusion of all signals"),
        })

        # Row 4: Recent collaborative
        r4_items = _top_k_excluding(rc_norm, rated, k_per_row + 5, item_domains)
        r4_deduped = self._dedupe(r4_items, all_seen, k_per_row, item_domains)
        rows.append({
            "key": "recent_collab",
            "title": "People With Similar Taste Also Enjoyed",
            "subtitle": "Users who liked the same items also enjoyed these",
            "items": self._enrich_recent(r4_deduped, recent_liked, "collaborative"),
        })

        # Row 5: Cross-Domain Transfer MF
        cd_scores = self._compute_cross_domain_scores(user_idx)
        if cd_scores is not None:
            cd_norm = _normalise(cd_scores)
            r5_items = _top_k_excluding(cd_norm, rated, k_per_row + 5, item_domains)
            r5_deduped = self._dedupe(r5_items, all_seen, k_per_row, item_domains)
            rows.append({
                "key": "cross_domain_transfer",
                "title": "Cross-Domain Discovery",
                "subtitle": "Your movie taste informs game picks and vice-versa",
                "items": self._enrich(r5_deduped, "Transferred from your cross-domain preferences"),
            })

        # Row 6: Multi-Task MF
        mt_scores = self._compute_multi_task_scores(user_idx)
        if mt_scores is not None:
            mt_norm = _normalise(mt_scores)
            r6_items = _top_k_excluding(mt_norm, rated, k_per_row + 5, item_domains)
            r6_deduped = self._dedupe(r6_items, all_seen, k_per_row, item_domains)
            rows.append({
                "key": "multi_task_mf",
                "title": "Smart Domain-Aware Picks",
                "subtitle": "Learns shared patterns and domain-specific tastes together",
                "items": self._enrich(r6_deduped, "Blends shared and domain-specific preferences"),
            })

        # Row 7: LNAHGN (content-guided cross-domain)
        lnahgn_scores = self._compute_lnahgn_scores(user_idx)
        if lnahgn_scores is not None:
            lnahgn_norm = _normalise(lnahgn_scores)
            r7_items = _top_k_excluding(lnahgn_norm, rated, k_per_row + 5, item_domains)
            r7_deduped = self._dedupe(r7_items, all_seen, k_per_row, item_domains)
            rows.append({
                "key": "lnahgn",
                "title": "Content-Guided Cross-Domain Discovery",
                "subtitle": "Uses item descriptions to bridge movies and games",
                "items": self._enrich(r7_deduped, "Guided by content similarity across domains"),
            })

        # Row 8: Feature-Enhanced MF (content-aware)
        feat_mf_scores = self._compute_feature_mf_scores(user_idx, recent_liked)
        if feat_mf_scores is not None:
            feat_mf_norm = _normalise(feat_mf_scores)
            r7_items = _top_k_excluding(feat_mf_norm, rated, k_per_row + 5, item_domains)
            r7_deduped = self._dedupe(r7_items, all_seen, k_per_row, item_domains)
            rows.append({
                "key": "feature_enhanced_mf",
                "title": "Content-Aware Personal Picks",
                "subtitle": "Combines your taste with item descriptions and themes",
                "items": self._enrich(r7_deduped, "Enhanced with content features"),
            })

        # Row 8: Conditional Multi-VAE (generative)
        vae_scores = self._compute_conditional_vae_scores(user_idx, recent_liked)
        if vae_scores is not None:
            vae_norm = _normalise(vae_scores)
            r8_items = _top_k_excluding(vae_norm, rated, k_per_row + 5, item_domains)
            r8_deduped = self._dedupe(r8_items, all_seen, k_per_row, item_domains)
            rows.append({
                "key": "conditional_multi_vae",
                "title": "Creative Discovery Picks",
                "subtitle": "Generative recommendations exploring diverse themes",
                "items": self._enrich(r8_deduped, "Generated by conditional VAE"),
            })

        # Row 9: LightGCN long-term
        r7_items = _top_k_excluding(lgcn_norm, rated, k_per_row + 5, item_domains)
        r7_deduped = self._dedupe(r7_items, all_seen, k_per_row, item_domains)
        rows.append({
            "key": "lightgcn",
            "title": "Based on Your Overall Favorites",
            "subtitle": "Matches your long-term taste profile",
            "items": self._enrich(r7_deduped, "Fits your long-term preferences"),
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

        # If user has rated items, use content similarity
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
                "key": "recent_content",
                "title": "Similar in Theme to Your Ratings",
                "subtitle": "Based on what you've rated so far",
                "items": self._enrich_recent(r1d, recent_liked, "content"),
            })

        # Popular items by rating count (diverse)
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

        # Highest rated items
        top_rated = sorted(
            [(it["idx"], it.get("avg_rating", 0) or 0)
             for it in s.items_list if it["idx"] not in exclude and it.get("rating_count", 0) >= 5],
            key=lambda x: -x[1],
        )
        tr_filtered = [(idx, float(score)) for idx, score in top_rated if idx not in all_seen][:k_per_row * 3]
        tr_deduped = self._dedupe(tr_filtered, all_seen, k_per_row, item_domains)
        rows.append({
            "key": "top_rated",
            "title": "Highest Rated",
            "subtitle": "Top picks according to average ratings",
            "items": self._enrich(tr_deduped, "Highly rated by the community"),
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

        # Domain-aware: guarantee min_per_domain from each domain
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

        # Fill remaining slots from deferred (already in score order)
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

    def _enrich_recent(self, items: list[tuple[int, float]], recent_liked: list[tuple[int, float]], mode: str) -> list[dict]:
        """Enrich with reason referencing the closest recent item."""
        s = self.store
        enriched = []
        for idx, score in items:
            meta = s.items_by_idx.get(idx, {})
            # Find closest recent item
            reason = ""
            if recent_liked:
                if mode == "collaborative":
                    sims = [(ri, float(s.lgcn_item[idx] @ s.lgcn_item[ri])) for ri, _ in recent_liked]
                else:
                    sims = [(ri, float(s.content_emb[idx] @ s.content_emb[ri])) for ri, _ in recent_liked]
                best_ri, best_sim = max(sims, key=lambda x: x[1])
                ref_meta = s.items_by_idx.get(best_ri, {})
                ref_title = ref_meta.get("title", "an item you liked")
                if mode == "collaborative":
                    reason = f"Users who liked \"{ref_title}\" also enjoyed this"
                else:
                    reason = f"Similar in theme to \"{ref_title}\""

            enriched.append({
                "idx": idx,
                "external_id": meta.get("external_id", ""),
                "title": meta.get("title", "Unknown"),
                "domain": meta.get("domain", "movie"),
                "genres": meta.get("genres", ""),
                "tags": meta.get("tags", ""),
                "image_url": meta.get("image_url", ""),
                "description": meta.get("description", "")[:150],
                "avg_rating": meta.get("avg_rating"),
                "rating_count": meta.get("rating_count", 0),
                "year": meta.get("year", ""),
                "score": round(score, 4),
                "reason": reason,
            })
        return enriched

    def _compute_feature_mf_scores(self, user_idx: Optional[int], recent_liked: list[tuple[int, float]]) -> Optional[np.ndarray]:
        """Compute scores using Feature-Enhanced MF if available."""
        s = self.store
        
        # Check if feature-enhanced MF embeddings are available
        if not hasattr(s, 'feat_mf_user') or not hasattr(s, 'feat_mf_item'):
            logger.debug("Feature-Enhanced MF embeddings not available")
            return None
        
        if user_idx is None:
            return None
            
        # Use precomputed feature-enhanced MF embeddings
        scores = s.feat_mf_item @ s.feat_mf_user[user_idx]
        return scores

    def _compute_conditional_vae_scores(self, user_idx: Optional[int], recent_liked: list[tuple[int, float]]) -> Optional[np.ndarray]:
        """Compute scores using Conditional Multi-VAE if available."""
        s = self.store
        
        # Check if conditional VAE embeddings are available
        if not hasattr(s, 'cond_vae_user') or not hasattr(s, 'cond_vae_item'):
            logger.debug("Conditional Multi-VAE embeddings not available")
            return None
        
        if user_idx is None:
            return None
            
        # Use precomputed conditional VAE embeddings
        scores = s.cond_vae_item @ s.cond_vae_user[user_idx]
        return scores

    def _compute_cross_domain_scores(self, user_idx: Optional[int]) -> Optional[np.ndarray]:
        """Compute scores using Cross-Domain Transfer MF if available."""
        s = self.store
        if s.cd_transfer_user is None or s.cd_transfer_item is None:
            return None
        if user_idx is None:
            return None
        return s.cd_transfer_item @ s.cd_transfer_user[user_idx]

    def _compute_multi_task_scores(self, user_idx: Optional[int]) -> Optional[np.ndarray]:
        """Compute scores using Multi-Task MF if available."""
        s = self.store
        if s.mt_mf_user is None or s.mt_mf_item is None:
            return None
        if user_idx is None:
            return None
        return s.mt_mf_item @ s.mt_mf_user[user_idx]

    def _compute_lnahgn_scores(self, user_idx: Optional[int]) -> Optional[np.ndarray]:
        """Compute scores using LNAHGN if available."""
        s = self.store
        if not hasattr(s, 'lnahgn_user') or not hasattr(s, 'lnahgn_item'):
            logger.debug("LNAHGN embeddings not available")
            return None
        if user_idx is None:
            return None
        return s.lnahgn_item @ s.lnahgn_user[user_idx]
