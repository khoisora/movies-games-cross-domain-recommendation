from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config.settings import get_settings
from app.utils.logging import setup_logging
from app.utils.seeds import set_global_seed
from ml.config import MLConfig
from ml.data.amazon_dataset import build_unified_dataset
from ml.data.data_splitter import leave_last_out_split
from ml.data.item_dedup import deduplicate_dataset
from ml.evaluation.evaluator import Evaluator
from ml.evaluation.metrics import aggregate_metrics, compute_all_metrics
from ml.models.ease import EASE
from ml.models.feature_enhanced_mf import FeatureMatrixFactorization
from ml.models.lightgcn import LightGCN
from ml.models.matrix_factorization import MatrixFactorization
from ml.models.multi_vae import MultiVAE
from ml.models.conditional_vae import ConditionalMultiVAE
from ml.models.cross_domain_transfer_mf import CrossDomainTransferMF
from ml.models.multi_task_mf import MultiTaskMF

logger = logging.getLogger(__name__)
POSITIVE_THRESHOLD = 3.5


class EmbeddingRetriever:
    def __init__(self, user_embeddings: np.ndarray, item_embeddings: np.ndarray) -> None:
        self.user_embeddings = np.asarray(user_embeddings, dtype=np.float32)
        self.item_embeddings = np.asarray(item_embeddings, dtype=np.float32)

    def recommend(
        self,
        user_idx: int,
        top_k: int = 10,
        exclude_items: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        user_vec = self.user_embeddings[user_idx]
        scores = self.item_embeddings @ user_vec
        if exclude_items:
            exclude_idx = [iid for iid in exclude_items if 0 <= iid < len(scores)]
            if exclude_idx:
                scores = scores.copy()
                scores[exclude_idx] = -np.inf
        k = min(top_k, len(scores))
        if k <= 0:
            return []
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [(int(i), float(scores[i])) for i in top_idx]


def setup_runtime(config: MLConfig) -> MLConfig:
    if config.device == "cpu":
        threads = mp.cpu_count()
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(max(1, threads // 2))
        logger.info("CPU mode with %d threads", threads)
    elif config.device == "cuda" and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        logger.info("CUDA mode enabled")
    else:
        logger.info("Using device from config: %s", config.device)
    return config


def filter_dense_interactions(
    interactions: pd.DataFrame,
    min_user_interactions: int,
    min_item_interactions: int,
) -> pd.DataFrame:
    filtered = interactions.copy()
    user_counts = filtered["user_external_id"].value_counts()
    filtered = filtered[
        filtered["user_external_id"].isin(user_counts[user_counts >= min_user_interactions].index)
    ]
    item_counts = filtered["item_external_id"].value_counts()
    filtered = filtered[
        filtered["item_external_id"].isin(item_counts[item_counts >= min_item_interactions].index)
    ]
    return filtered.reset_index(drop=True)


def build_dense_dataset(
    max_rows: int,
    min_user_interactions: int,
    min_item_interactions: int,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    settings = get_settings()
    raw_dir = settings.raw_data_path
    interactions, items_df = build_unified_dataset(
        movie_reviews_path=raw_dir / "movies_reviews.jsonl.gz",
        game_reviews_path=raw_dir / "games_reviews.jsonl.gz",
        movie_meta_path=raw_dir / "movies_meta.jsonl.gz",
        game_meta_path=raw_dir / "games_meta.jsonl.gz",
        max_reviews_per_domain=max_rows,
    )
    # Deduplicate cross-format / cross-platform variants
    interactions, items_df = deduplicate_dataset(interactions, items_df)
    interactions = filter_dense_interactions(
        interactions,
        min_user_interactions=min_user_interactions,
        min_item_interactions=min_item_interactions,
    )
    if interactions.empty:
        raise ValueError(
            "No interactions remain after density filtering. "
            "Lower the minimum interaction thresholds or increase max_rows."
        )
    item_rows = items_df.drop_duplicates("external_id").set_index("external_id")
    item_domains = interactions.groupby("item_external_id")["domain"].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0])
    records: list[dict] = []
    for item_id in sorted(interactions["item_external_id"].unique()):
        if item_id in item_rows.index:
            row = item_rows.loc[item_id]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            record = row.to_dict()
        else:
            record = {}
        record["external_id"] = item_id
        title = record.get("title")
        domain = record.get("domain")
        if pd.isna(title) or title is None or title == "":
            record["title"] = str(item_id)
        if pd.isna(domain) or domain is None or domain == "":
            record["domain"] = item_domains.get(item_id, "unknown")
        records.append(record)
    items_aligned = pd.DataFrame(records).sort_values("external_id").reset_index(drop=True)
    density = len(interactions) / max(
        interactions["user_external_id"].nunique() * interactions["item_external_id"].nunique(),
        1,
    )
    return interactions, items_aligned, density


def build_item_embeddings(items_df: pd.DataFrame, config: MLConfig, batch_size: int) -> np.ndarray:
    pipeline = TextEmbeddingPipeline(
        model_name=config.embedding_model,
        device=config.device if config.device != "cpu" else None,
        batch_size=batch_size,
    )
    texts = [
        build_item_text(
            title=str(row["title"]),
            domain=str(row["domain"]),
            genres=None if pd.isna(row.get("categories")) else str(row.get("categories")),
            description=None if pd.isna(row.get("description")) else str(row.get("description")),
            developer=None if pd.isna(row.get("developer")) else str(row.get("developer")),
            publisher=None if pd.isna(row.get("publisher")) else str(row.get("publisher")),
        )
        for _, row in items_df.iterrows()
    ]
    return pipeline.encode_batch(texts)


def evaluate_recommendations(
    evaluator: Evaluator,
    recommend_fn,
    k: int = 10,
) -> dict[str, float]:
    per_user = []
    evaluated_users = 0
    for user_idx, relevant in evaluator.user_relevant.items():
        if not relevant:
            continue
        exclude = evaluator.user_seen.get(user_idx, set())
        try:
            recs = recommend_fn(user_idx, k, exclude)
        except Exception as exc:
            logger.debug("Evaluation failed for user %d: %s", user_idx, exc)
            continue
        rec_ids = [item_id for item_id, _ in recs]
        per_user.append(compute_all_metrics(rec_ids, relevant, [k]))
        evaluated_users += 1
    aggregated = aggregate_metrics(per_user)
    return {
        "precision_at_k": aggregated.get(f"precision@{k}", 0.0),
        "recall_at_k": aggregated.get(f"recall@{k}", 0.0),
        "ndcg_at_k": aggregated.get(f"ndcg@{k}", 0.0),
        "evaluated_users": evaluated_users,
    }


def generate_plots(results: dict[str, dict[str, float]], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    models = list(results.keys())
    ndcg = [results[name]["ndcg_at_k"] for name in models]
    recall = [results[name]["recall_at_k"] for name in models]
    precision = [results[name]["precision_at_k"] for name in models]
    train_times = [results[name]["training_time"] for name in models]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    x = np.arange(len(models))
    width = 0.25

    axes[0, 0].bar(x - width, ndcg, width=width, label="NDCG@10")
    axes[0, 0].bar(x, recall, width=width, label="Recall@10")
    axes[0, 0].bar(x + width, precision, width=width, label="Precision@10")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels([m.upper() for m in models], rotation=20)
    axes[0, 0].legend()
    axes[0, 0].set_title("Ranking Metrics")

    axes[0, 1].bar(x, train_times)
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels([m.upper() for m in models], rotation=20)
    axes[0, 1].set_title("Training Time (s)")

    axes[1, 0].scatter(train_times, ndcg, s=160)
    for idx, model in enumerate(models):
        axes[1, 0].annotate(model.upper(), (train_times[idx], ndcg[idx]), xytext=(5, 5), textcoords="offset points")
    axes[1, 0].set_xlabel("Training Time (s)")
    axes[1, 0].set_ylabel("NDCG@10")
    axes[1, 0].set_title("Quality vs Speed")

    table_rows = [
        [
            model.upper(),
            f"{results[model]['ndcg_at_k']:.4f}",
            f"{results[model]['recall_at_k']:.4f}",
            f"{results[model]['precision_at_k']:.4f}",
            f"{results[model]['training_time']:.2f}",
        ]
        for model in models
    ]
    axes[1, 1].axis("off")
    table = axes[1, 1].table(
        cellText=table_rows,
        colLabels=["Model", "NDCG@10", "Recall@10", "Precision@10", "Train Time"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.1, 1.4)

    plt.tight_layout()
    plot_path = output_dir / "authoritative_model_comparison.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return plot_path


def main() -> None:
    setup_logging("INFO")
    parser = argparse.ArgumentParser(description="Authoritative 6-model benchmark")
    parser.add_argument("--max-rows", type=int, default=100000)
    parser.add_argument("--epochs", type=int, default=20, help="Default epochs for all models")
    parser.add_argument("--mf-epochs", type=int, default=None, help="Override epochs for MF")
    parser.add_argument("--lgcn-epochs", type=int, default=None, help="Override epochs for LightGCN")
    parser.add_argument("--vae-epochs", type=int, default=None, help="Override epochs for Multi-VAE")
    parser.add_argument("--feat-mf-epochs", type=int, default=None, help="Override epochs for Feature-Enhanced MF")
    parser.add_argument("--cond-vae-epochs", type=int, default=None, help="Override epochs for Conditional Multi-VAE")
    parser.add_argument("--ease-lambda", type=float, default=500.0, help="EASE regularization lambda")
    parser.add_argument("--min-user-interactions", type=int, default=5)
    parser.add_argument("--min-item-interactions", type=int, default=10)
    args = parser.parse_args()

    settings = get_settings()
    set_global_seed(settings.ml_seed)
    config = MLConfig.from_settings()
    config = setup_runtime(config)
    config.mf_epochs = args.mf_epochs if args.mf_epochs is not None else args.epochs
    lgcn_epochs = args.lgcn_epochs if args.lgcn_epochs is not None else args.epochs
    vae_epochs = args.vae_epochs if args.vae_epochs is not None else args.epochs
    feat_mf_epochs = args.feat_mf_epochs if args.feat_mf_epochs is not None else args.epochs
    cond_vae_epochs = args.cond_vae_epochs if args.cond_vae_epochs is not None else args.epochs

    logger.info("=" * 100)
    logger.info("AUTHORITATIVE 6-MODEL BENCHMARK")
    logger.info("Rows/domain=%d | mf_epochs=%d | lgcn_epochs=%d | vae_epochs=%d | feat_mf_epochs=%d | cond_vae_epochs=%d | min_user=%d | min_item=%d",
                args.max_rows, config.mf_epochs, lgcn_epochs, vae_epochs, feat_mf_epochs, cond_vae_epochs,
                args.min_user_interactions, args.min_item_interactions)
    logger.info("=" * 100)

    t_start = time.time()
    interactions, items_df, density = build_dense_dataset(
        max_rows=args.max_rows,
        min_user_interactions=args.min_user_interactions,
        min_item_interactions=args.min_item_interactions,
    )
    train_df, val_df, test_df = leave_last_out_split(interactions, n_val=1, n_test=1)

    all_users = sorted(interactions["user_external_id"].unique())
    all_items = sorted(items_df["external_id"].unique())
    user_to_idx = {uid: idx for idx, uid in enumerate(all_users)}
    item_to_idx = {iid: idx for idx, iid in enumerate(all_items)}
    items_df = items_df.set_index("external_id").loc[all_items].reset_index()

    logger.info("Dataset: interactions=%d train=%d test=%d users=%d items=%d density=%.4f",
                len(interactions), len(train_df), len(test_df), len(user_to_idx), len(item_to_idx), density)

    # Build item domain mapping for cross-domain models
    item_domain_map = dict(zip(items_df["external_id"], items_df["domain"]))

    # Build item features for feature-enhanced models
    from ml.features.text_embeddings import TextEmbeddingPipeline, build_item_text
    
    def build_item_embeddings(items_df: pd.DataFrame, config, batch_size: int) -> np.ndarray:
        pipeline = TextEmbeddingPipeline(
            model_name=config.embedding_model,
            device=config.device if config.device != "cpu" else None,
            batch_size=batch_size,
        )
        texts = [
            build_item_text(
                title=str(row["title"]),
                domain=str(row["domain"]),
                genres=None if pd.isna(row.get("categories")) else str(row.get("categories")),
                description=None if pd.isna(row.get("description")) else str(row.get("description")),
                developer=None if pd.isna(row.get("developer")) else str(row.get("developer")),
                publisher=None if pd.isna(row.get("publisher")) else str(row.get("publisher")),
            )
            for _, row in items_df.iterrows()
        ]
        return pipeline.encode_batch(texts)
    
    item_embeddings = build_item_embeddings(items_df, config, batch_size=256)
    
    evaluator = Evaluator(test_df, train_df, user_to_idx, item_to_idx, k_values=[10], positive_threshold=POSITIVE_THRESHOLD)

    results: dict[str, dict[str, float]] = {}

    mf_start = time.time()
    mf = MatrixFactorization(
        num_users=len(user_to_idx),
        num_items=len(item_to_idx),
        embedding_dim=config.mf_embedding_dim,
        device=config.device,
    )
    mf.fit(train_df, user_to_idx, item_to_idx, epochs=config.mf_epochs, lr=config.mf_lr, reg_lambda=config.mf_reg_lambda)
    mf_train_time = time.time() - mf_start
    mf_eval_start = time.time()
    mf_metrics = evaluate_recommendations(evaluator, mf.recommend)
    mf_metrics["training_time"] = mf_train_time
    mf_metrics["evaluation_time"] = time.time() - mf_eval_start
    results["matrix_factorization"] = mf_metrics

    # ── LightGCN ──────────────────────────────────────────────────────────
    lgcn_start = time.time()
    lgcn = LightGCN(
        num_users=len(user_to_idx),
        num_items=len(item_to_idx),
        embedding_dim=128,  # Larger for sparse data
        n_layers=4,         # More propagation depth
        device=config.device,
    )
    # Filter LightGCN training data to positive interactions only (≥3.5)
    positive_train_df = train_df[train_df["rating"] >= POSITIVE_THRESHOLD].copy()
    if positive_train_df.empty:
        logger.warning("No positive interactions for LightGCN training, using all data")
        positive_train_df = train_df
    
    lgcn.fit(
        positive_train_df, user_to_idx, item_to_idx,
        epochs=lgcn_epochs, lr=0.01, reg_lambda=1e-4, batch_size=1024,  # Higher lr, stronger reg
    )
    lgcn_train_time = time.time() - lgcn_start
    lgcn_eval_start = time.time()
    lgcn_metrics = evaluate_recommendations(evaluator, lgcn.recommend)
    lgcn_metrics["training_time"] = lgcn_train_time
    lgcn_metrics["evaluation_time"] = time.time() - lgcn_eval_start
    results["lightgcn"] = lgcn_metrics

    # ── Multi-VAE ─────────────────────────────────────────────────────────
    vae_start = time.time()
    mvae = MultiVAE(
        num_items=len(item_to_idx),
        hidden_dim=600,
        latent_dim=200,
        dropout=0.5,
        device=config.device,
    )
    mvae.fit(
        positive_train_df, user_to_idx, item_to_idx,
        epochs=vae_epochs, lr=1e-3, batch_size=512,
        beta_max=0.2, anneal_steps=2000,
    )
    vae_train_time = time.time() - vae_start
    vae_eval_start = time.time()
    vae_metrics = evaluate_recommendations(evaluator, mvae.recommend)
    vae_metrics["training_time"] = vae_train_time
    vae_metrics["evaluation_time"] = time.time() - vae_eval_start
    results["multi_vae"] = vae_metrics

    # ── EASE^R ────────────────────────────────────────────────────────────
    ease_start = time.time()
    ease = EASE(reg_lambda=args.ease_lambda)
    ease.fit(positive_train_df, user_to_idx, item_to_idx)
    ease_train_time = time.time() - ease_start
    ease_eval_start = time.time()
    ease_metrics = evaluate_recommendations(evaluator, ease.recommend)
    ease_metrics["training_time"] = ease_train_time
    ease_metrics["evaluation_time"] = time.time() - ease_eval_start
    results["ease"] = ease_metrics

    # ── Feature-Enhanced MF ───────────────────────────────────────────────────
    feat_mf_start = time.time()
    feat_mf = FeatureMatrixFactorization(
        num_users=len(user_to_idx),
        num_items=len(item_to_idx),
        collaborative_dim=config.mf_embedding_dim,
        content_dim=item_embeddings.shape[1],
        hidden_dim=256,
        device=config.device,
    )
    feat_mf.set_item_features(item_embeddings)
    feat_mf.fit(
        positive_train_df, user_to_idx, item_to_idx,
        epochs=feat_mf_epochs, lr=0.01, reg_lambda=0.01, batch_size=512,
    )
    feat_mf_train_time = time.time() - feat_mf_start
    feat_mf_eval_start = time.time()
    feat_mf_metrics = evaluate_recommendations(evaluator, feat_mf.recommend)
    feat_mf_metrics["training_time"] = feat_mf_train_time
    feat_mf_metrics["evaluation_time"] = time.time() - feat_mf_eval_start
    results["feature_enhanced_mf"] = feat_mf_metrics

    # ── Conditional Multi-VAE ───────────────────────────────────────────────────
    cond_vae_start = time.time()
    cond_vae = ConditionalMultiVAE(
        num_items=len(item_to_idx),
        feature_dim=item_embeddings.shape[1],
        hidden_dim=400,
        latent_dim=100,
        dropout=0.5,
        device=config.device,
    )
    cond_vae.set_item_features(item_embeddings)
    cond_vae.fit(
        positive_train_df, user_to_idx, item_to_idx,
        epochs=cond_vae_epochs, lr=1e-3, batch_size=256,
        beta_max=0.2, anneal_steps=2000,
    )
    cond_vae_train_time = time.time() - cond_vae_start
    cond_vae_eval_start = time.time()
    cond_vae_metrics = evaluate_recommendations(evaluator, cond_vae.recommend)
    cond_vae_metrics["training_time"] = cond_vae_train_time
    cond_vae_metrics["evaluation_time"] = time.time() - cond_vae_eval_start
    results["conditional_multi_vae"] = cond_vae_metrics

    # ── Cross-Domain Transfer MF ────────────────────────────────────────────
    cd_start = time.time()
    cd_mf = CrossDomainTransferMF(
        num_users=len(user_to_idx),
        num_items=len(item_to_idx),
        embedding_dim=64,
        transfer_weight=0.3,
        device=config.device,
    )
    cd_mf.fit(
        train_df, user_to_idx, item_to_idx, item_domain_map,
        epochs=config.mf_epochs, lr=0.01, reg_lambda=0.02, batch_size=1024,
    )
    cd_train_time = time.time() - cd_start
    cd_eval_start = time.time()
    cd_metrics = evaluate_recommendations(evaluator, cd_mf.recommend)
    cd_metrics["training_time"] = cd_train_time
    cd_metrics["evaluation_time"] = time.time() - cd_eval_start
    results["cross_domain_transfer_mf"] = cd_metrics

    # ── Multi-Task MF ───────────────────────────────────────────────────────
    mt_start = time.time()
    mt_mf = MultiTaskMF(
        num_users=len(user_to_idx),
        num_items=len(item_to_idx),
        shared_dim=48,
        domain_dim=16,
        device=config.device,
    )
    mt_mf.fit(
        train_df, user_to_idx, item_to_idx, item_domain_map,
        epochs=config.mf_epochs, lr=0.005, reg_lambda=0.01, batch_size=1024,
    )
    mt_train_time = time.time() - mt_start
    mt_eval_start = time.time()
    mt_metrics = evaluate_recommendations(evaluator, mt_mf.recommend)
    mt_metrics["training_time"] = mt_train_time
    mt_metrics["evaluation_time"] = time.time() - mt_eval_start
    results["multi_task_mf"] = mt_metrics

    logger.info("\n%-20s %-8s %-12s %-12s %-14s %-12s", "Model", "Users", "NDCG@10", "Recall@10", "Precision@10", "Train Time")
    logger.info("%s", "-" * 90)
    for name, metrics in results.items():
        logger.info(
            "%-20s %-8d %-12.4f %-12.4f %-14.4f %-12.2f",
            name,
            int(metrics["evaluated_users"]),
            metrics["ndcg_at_k"],
            metrics["recall_at_k"],
            metrics["precision_at_k"],
            metrics["training_time"],
        )

    best_model = max(results, key=lambda name: results[name]["ndcg_at_k"])
    plot_path = generate_plots(results, config.artifacts_dir)

    output = {
        "metrics": results,
        "data_info": {
            "interactions": len(interactions),
            "train": len(train_df),
            "test": len(test_df),
            "users": len(user_to_idx),
            "items": len(item_to_idx),
            "density": density,
        },
        "config": {
            "max_rows": args.max_rows,
            "epochs": args.epochs,
            "min_user_interactions": args.min_user_interactions,
            "min_item_interactions": args.min_item_interactions,
            "ease_lambda": args.ease_lambda,
            "device": config.device,
        },
        "analysis": {
            "best_model": best_model,
            "total_time": time.time() - t_start,
            "plot_path": str(plot_path),
        },
    }

    results_path = config.artifacts_dir / "authoritative_benchmark_results.json"
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)

    logger.info("Best model: %s | NDCG@10=%.4f", best_model.upper(), results[best_model]["ndcg_at_k"])
    logger.info("Plot saved to %s", plot_path)
    logger.info("Results saved to %s", results_path)
    logger.info("Total time: %.1fs", time.time() - t_start)


if __name__ == "__main__":
    main()
