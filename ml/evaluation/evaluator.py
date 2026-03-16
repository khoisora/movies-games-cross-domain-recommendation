"""Unified evaluator for all recommendation models.

Runs evaluation experiments across:
- In-domain movie recommendations
- In-domain game recommendations
- Cross-domain movie→game transfer
- Cross-domain game→movie transfer
- Cold-start scenarios
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ml.config import MLConfig
from ml.evaluation.metrics import aggregate_metrics, compute_all_metrics

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluates recommendation models on test data.

    Provides a unified interface to evaluate all model types
    (hybrid, MF, item CF, user CF, popularity) on the same
    test split for fair comparison.
    """

    def __init__(
        self,
        test_df: pd.DataFrame,
        train_df: Optional[pd.DataFrame],
        user_to_idx: dict[str, int],
        item_to_idx: dict[str, int],
        k_values: Optional[list[int]] = None,
        positive_threshold: float = 3.5,
    ) -> None:
        """
        Args:
            test_df: Test interactions DataFrame.
            train_df: Training interactions DataFrame used to exclude seen items.
            user_to_idx: User ID mapping.
            item_to_idx: Item ID mapping.
            k_values: K cutoffs for evaluation metrics.
            positive_threshold: Rating threshold for positive relevance.
        """
        self.test_df = test_df
        self.train_df = train_df
        self.user_to_idx = user_to_idx
        self.item_to_idx = item_to_idx
        self.k_values = k_values or [5, 10, 20, 50]
        self.positive_threshold = positive_threshold

        # Build ground truth per user
        self.user_relevant: dict[int, set[int]] = {}
        self.user_relevant_by_domain: dict[int, dict[str, set[int]]] = {}
        self.user_seen: dict[int, set[int]] = {}

        if train_df is not None:
            for _, row in train_df.iterrows():
                uid = user_to_idx.get(row["user_external_id"])
                iid = item_to_idx.get(row["item_external_id"])
                if uid is None or iid is None:
                    continue
                self.user_seen.setdefault(uid, set()).add(iid)

        for _, row in test_df.iterrows():
            uid = user_to_idx.get(row["user_external_id"])
            iid = item_to_idx.get(row["item_external_id"])
            if uid is None or iid is None:
                continue
            if float(row["rating"]) >= positive_threshold:
                self.user_relevant.setdefault(uid, set()).add(iid)
                domain = row.get("domain", "unknown")
                self.user_relevant_by_domain.setdefault(uid, {}).setdefault(
                    domain, set()
                ).add(iid)

        logger.info(
            "Evaluator initialized: %d test users with relevant items, %d users with seen-item exclusions",
            len(self.user_relevant),
            len(self.user_seen),
        )

    def evaluate_model(
        self,
        model_name: str,
        recommend_fn,
        domain: Optional[str] = None,
        max_users: Optional[int] = None,
    ) -> dict[str, float]:
        """Evaluate a model using a recommendation function.

        Args:
            model_name: Name for logging.
            recommend_fn: Callable(user_idx, top_k, exclude_items) -> list[(item_id, score)].
            domain: Optional domain filter for evaluation.
            max_users: Limit number of users to evaluate (for speed).

        Returns:
            Aggregated metrics dict.
        """
        per_user = []
        users_to_eval = list(self.user_relevant.keys())
        if max_users:
            users_to_eval = users_to_eval[:max_users]

        for uid in users_to_eval:
            if domain:
                relevant = self.user_relevant_by_domain.get(uid, {}).get(domain, set())
            else:
                relevant = self.user_relevant.get(uid, set())

            if not relevant:
                continue

            try:
                max_k = max(self.k_values)
                exclude = self.user_seen.get(uid, set())
                recs = recommend_fn(uid, max_k, exclude)
                rec_ids = [item_id for item_id, _ in recs]
                metrics = compute_all_metrics(rec_ids, relevant, self.k_values)
                per_user.append(metrics)
            except Exception as e:
                logger.debug("Error evaluating user %d: %s", uid, e)
                continue

        if not per_user:
            logger.warning("No users evaluated for %s (domain=%s)", model_name, domain)
            return {}

        aggregated = aggregate_metrics(per_user)
        logger.info(
            "%s [domain=%s]: %d users evaluated | NDCG@10=%.4f | Recall@10=%.4f",
            model_name,
            domain or "all",
            len(per_user),
            aggregated.get("ndcg@10", 0),
            aggregated.get("recall@10", 0),
        )
        return aggregated

    def evaluate_all(self, config: MLConfig) -> dict[str, Any]:
        """Run evaluation on all available models.

        Attempts to load each model type from checkpoints and evaluate.
        Returns a comparison dict.

        Args:
            config: ML configuration with artifact paths.

        Returns:
            Dict mapping model names to their metrics.
        """
        results: dict[str, Any] = {}

        # Popularity baseline
        try:
            from ml.models.popularity import PopularityModel
            pop = PopularityModel()
            pop.load(config.checkpoint_dir / "popularity")

            def pop_recommend(uid, top_k, exclude):
                return pop.recommend(top_k=top_k, exclude_items=exclude)

            results["popularity"] = self.evaluate_model("Popularity", pop_recommend)
            results["popularity_movies"] = self.evaluate_model(
                "Popularity(movies)", pop_recommend, domain="movie"
            )
            results["popularity_games"] = self.evaluate_model(
                "Popularity(games)", pop_recommend, domain="game"
            )
        except Exception as e:
            logger.warning("Popularity evaluation skipped: %s", e)

        # Matrix Factorization
        try:
            from ml.models.matrix_factorization import MatrixFactorization
            mf = MatrixFactorization(0, 0)
            mf.load(config.checkpoint_dir / "mf")

            def mf_recommend(uid, top_k, exclude):
                return mf.recommend(uid, top_k=top_k, exclude_items=exclude)

            results["mf"] = self.evaluate_model("MF", mf_recommend)
            results["mf_movies"] = self.evaluate_model("MF(movies)", mf_recommend, domain="movie")
            results["mf_games"] = self.evaluate_model("MF(games)", mf_recommend, domain="game")
        except Exception as e:
            logger.warning("MF evaluation skipped: %s", e)

        # Item CF
        try:
            from ml.models.item_cf import ItemBasedCF
            icf = ItemBasedCF()
            icf.load(config.checkpoint_dir / "item_cf")

            def icf_recommend(uid, top_k, exclude):
                return icf.recommend(uid, top_k=top_k, exclude_items=exclude)

            results["item_cf"] = self.evaluate_model("ItemCF", icf_recommend)
        except Exception as e:
            logger.warning("ItemCF evaluation skipped: %s", e)

        # User CF
        try:
            from ml.models.user_cf import UserBasedCF
            ucf = UserBasedCF()
            ucf.load(config.checkpoint_dir / "user_cf")

            def ucf_recommend(uid, top_k, exclude):
                return ucf.recommend(uid, top_k=top_k, exclude_items=exclude)

            results["user_cf"] = self.evaluate_model("UserCF", ucf_recommend)
        except Exception as e:
            logger.warning("UserCF evaluation skipped: %s", e)

        # Hybrid (FAISS retriever)
        try:
            from ml.retrieval.retriever import Retriever
            # Use final (two-tower transformed) item embeddings if available
            item_emb_path = config.embedding_cache_dir / "final_item_embeddings.npy"
            if not item_emb_path.exists():
                item_emb_path = config.embedding_cache_dir / "item_embeddings.npy"
            retriever = Retriever.load(
                index_path=config.index_dir / "faiss",
                user_embeddings_path=config.embedding_cache_dir / "user_embeddings.npy",
                item_embeddings_path=item_emb_path,
            )

            def hybrid_recommend(uid, top_k, exclude):
                return retriever.retrieve(
                    user_idx=uid, top_k=top_k, exclude_items=exclude
                )

            results["hybrid"] = self.evaluate_model("Hybrid", hybrid_recommend)
            results["hybrid_movies"] = self.evaluate_model(
                "Hybrid(movies)", hybrid_recommend, domain="movie"
            )
            results["hybrid_games"] = self.evaluate_model(
                "Hybrid(games)", hybrid_recommend, domain="game"
            )
        except Exception as e:
            logger.warning("Hybrid evaluation skipped: %s", e)

        return results

    @staticmethod
    def save_results(results: dict[str, Any], path: Path) -> None:
        """Save evaluation results to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        logger.info("Saved evaluation results to %s", path)

    @staticmethod
    def print_comparison(results: dict[str, Any]) -> None:
        """Print a formatted comparison table of model metrics."""
        print("\n" + "=" * 80)
        print("MODEL COMPARISON")
        print("=" * 80)

        # Collect all metric keys
        all_metrics: set[str] = set()
        for model_results in results.values():
            if isinstance(model_results, dict):
                all_metrics.update(model_results.keys())

        key_metrics = sorted(
            [m for m in all_metrics if "@10" in m],
            key=lambda x: x.split("@")[0],
        )

        # Header
        header = f"{'Model':<25}"
        for metric in key_metrics:
            header += f" {metric:>12}"
        print(header)
        print("-" * len(header))

        # Rows
        for model_name, model_results in sorted(results.items()):
            if not isinstance(model_results, dict) or not model_results:
                continue
            row = f"{model_name:<25}"
            for metric in key_metrics:
                val = model_results.get(metric, 0.0)
                row += f" {val:>12.4f}"
            print(row)

        print("=" * 80 + "\n")
