"""Main training pipeline script.

Orchestrates the full training flow:
1. Load and split data
2. Compute text embeddings
3. Build graph
4. Train GraphSAGE
5. Train two-tower model
6. Train baselines
7. Build ANN index
8. Evaluate all models
9. Save artifacts

Usage:
    python scripts/run_training.py --config default
    python scripts/run_training.py --max-rows 10000 --epochs 5
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config.settings import get_settings
from app.utils.logging import setup_logging
from app.utils.seeds import set_global_seed

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging("INFO")

    parser = argparse.ArgumentParser(description="Run the full training pipeline")
    parser.add_argument("--max-rows", type=int, default=None, help="Limit rows per domain")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    parser.add_argument("--skip-baselines", action="store_true", help="Skip baseline training")
    parser.add_argument("--skip-graphsage", action="store_true", help="Skip GraphSAGE training")
    parser.add_argument("--skip-two-tower", action="store_true", help="Skip two-tower training")
    args = parser.parse_args()

    settings = get_settings()
    set_global_seed(settings.ml_seed)

    from ml.config import MLConfig
    config = MLConfig.from_settings()

    if args.epochs:
        config.graphsage_epochs = args.epochs
        config.two_tower_epochs = args.epochs
        config.mf_epochs = args.epochs

    logger.info("=" * 60)
    logger.info("TRAINING PIPELINE START")
    logger.info("Device: %s | Seed: %d", config.device, config.seed)
    logger.info("=" * 60)

    # Step 1: Load data
    logger.info("[Step 1] Loading and splitting data...")
    raw_dir = settings.raw_data_path
    movie_reviews = raw_dir / "movies_reviews.jsonl.gz"
    game_reviews = raw_dir / "games_reviews.jsonl.gz"
    movie_meta = raw_dir / "movies_meta.jsonl.gz"
    game_meta = raw_dir / "games_meta.jsonl.gz"

    if not movie_reviews.exists() or not game_reviews.exists():
        logger.error(
            "Dataset files not found. Run 'python scripts/download_data.py' first."
        )
        sys.exit(1)

    from ml.data.amazon_dataset import build_unified_dataset
    interactions, items_df = build_unified_dataset(
        movie_reviews_path=movie_reviews,
        game_reviews_path=game_reviews,
        movie_meta_path=movie_meta if movie_meta.exists() else None,
        game_meta_path=game_meta if game_meta.exists() else None,
        max_reviews_per_domain=args.max_rows,
    )
    interacted_items = set(interactions["item_external_id"].unique())
    items_df = items_df[items_df["external_id"].isin(interacted_items)].copy()

    from ml.data.data_splitter import temporal_split
    train_df, val_df, test_df = temporal_split(interactions)

    # Save processed splits
    processed_dir = settings.processed_data_path
    train_df.to_parquet(processed_dir / "train.parquet", index=False)
    val_df.to_parquet(processed_dir / "val.parquet", index=False)
    test_df.to_parquet(processed_dir / "test.parquet", index=False)
    items_df.to_parquet(processed_dir / "items.parquet", index=False)
    logger.info("Saved processed data splits to %s", processed_dir)

    # Step 2: Compute text embeddings
    logger.info("[Step 2] Computing text embeddings...")
    from ml.features.text_embeddings import TextEmbeddingPipeline

    text_pipeline = TextEmbeddingPipeline(model_name=config.embedding_model)
    texts = items_df.apply(
        lambda row: f"Title: {row['title']} | Domain: {row['domain']}"
        + (f" | Genres: {row['categories']}" if row.get('categories') else "")
        + (f" | Description: {row['description']}" if row.get('description') else ""),
        axis=1,
    ).tolist()
    item_embeddings = text_pipeline.encode_batch(texts)
    text_pipeline.save_embeddings(
        item_embeddings, config.embedding_cache_dir / "item_embeddings.npy"
    )
    logger.info("Item embeddings shape: %s", item_embeddings.shape)

    # Step 3: Build ID mappings
    logger.info("[Step 3] Building canonical ID mappings...")
    all_users = sorted(interactions["user_external_id"].unique())
    all_items = sorted(items_df["external_id"].unique())
    user_to_idx = {uid: i for i, uid in enumerate(all_users)}
    item_to_idx = {iid: i for i, iid in enumerate(all_items)}

    import json
    mappings_dir = config.artifacts_dir / "mappings"
    mappings_dir.mkdir(parents=True, exist_ok=True)
    with open(mappings_dir / "user_to_idx.json", "w") as f:
        json.dump(user_to_idx, f)
    with open(mappings_dir / "item_to_idx.json", "w") as f:
        json.dump(item_to_idx, f)

    num_users = len(user_to_idx)
    num_items = len(item_to_idx)
    logger.info("Users: %d, Items: %d", num_users, num_items)

    graph_data = None
    graph_embeddings = None
    two_tower_item_inputs = item_embeddings
    two_tower_user_inputs = None

    # Step 4: Train GraphSAGE
    if not args.skip_graphsage:
        logger.info("[Step 4] Training GraphSAGE...")
        from ml.graphs.graph_builder import build_interaction_graph
        from ml.training.graphsage_trainer import GraphSAGETrainer

        graph_data = build_interaction_graph(
            train_df, user_to_idx, item_to_idx, item_embeddings, config
        )
        gs_trainer = GraphSAGETrainer(config)
        gs_trainer.train(graph_data)
        graph_embeddings = gs_trainer.get_embeddings(graph_data)
        if "item" in graph_embeddings:
            two_tower_item_inputs = graph_embeddings["item"]
        if "user" in graph_embeddings:
            two_tower_user_inputs = graph_embeddings["user"]
        gs_trainer.save(config.checkpoint_dir / "graphsage")
        logger.info(
            "GraphSAGE embeddings ready for two-tower: items %s, users %s",
            two_tower_item_inputs.shape,
            None if two_tower_user_inputs is None else two_tower_user_inputs.shape,
        )
        logger.info("GraphSAGE training complete.")
    else:
        logger.info("[Step 4] Skipping GraphSAGE.")

    # Step 5: Train two-tower
    if not args.skip_two_tower:
        logger.info("[Step 5] Training two-tower model...")
        from ml.training.two_tower_trainer import TwoTowerTrainer

        tt_trainer = TwoTowerTrainer(config)
        tt_trainer.train(
            train_df,
            val_df,
            user_to_idx,
            item_to_idx,
            two_tower_item_inputs,
            two_tower_user_inputs,
        )
        tt_trainer.save(config.checkpoint_dir / "two_tower")
        logger.info("Two-tower training complete.")
    else:
        logger.info("[Step 5] Skipping two-tower.")

    # Step 6: Train baselines
    if not args.skip_baselines:
        logger.info("[Step 6] Training baseline models...")
        from ml.models.matrix_factorization import MatrixFactorization
        from ml.models.item_cf import ItemBasedCF
        from ml.models.user_cf import UserBasedCF
        from ml.models.popularity import PopularityModel

        # MF
        mf = MatrixFactorization(
            num_users,
            num_items,
            config.mf_embedding_dim,
            device=config.device,
        )
        mf.fit(train_df, user_to_idx, item_to_idx, epochs=config.mf_epochs, lr=config.mf_lr)
        mf.save(config.checkpoint_dir / "mf")

        # Item CF
        icf = ItemBasedCF(num_neighbors=config.cf_num_neighbors)
        icf.fit(train_df, user_to_idx, item_to_idx)
        icf.save(config.checkpoint_dir / "item_cf")

        # User CF
        ucf = UserBasedCF(num_neighbors=config.cf_num_neighbors)
        ucf.fit(train_df, user_to_idx, item_to_idx)
        ucf.save(config.checkpoint_dir / "user_cf")

        # Popularity
        pop = PopularityModel()
        pop.fit(train_df, item_to_idx)
        pop.save(config.checkpoint_dir / "popularity")

        logger.info("Baseline training complete.")
    else:
        logger.info("[Step 6] Skipping baselines.")

    # Step 7: Build FAISS index for serving
    logger.info("[Step 7] Building FAISS index and saving serving artifacts...")
    import numpy as np
    from ml.retrieval.ann_index import FAISSIndex

    # Compute raw user embeddings from interaction history
    from ml.features.user_features import compute_user_interaction_features
    raw_user_emb = compute_user_interaction_features(
        train_df, user_to_idx, item_to_idx, item_embeddings, num_users
    )
    serving_user_inputs = two_tower_user_inputs if two_tower_user_inputs is not None else raw_user_emb
    serving_item_inputs = two_tower_item_inputs

    # Determine final embeddings: use two-tower output if available, else raw
    final_item_emb = item_embeddings
    user_embeddings = raw_user_emb
    if not args.skip_two_tower:
        try:
            from ml.training.two_tower_trainer import TwoTowerTrainer
            tt = TwoTowerTrainer(config)
            from ml.models.two_tower import load_two_tower
            tt.model = load_two_tower(config.checkpoint_dir / "two_tower")
            tt.model = tt.model.to(tt.device)
            final_item_emb = tt.compute_all_item_embeddings(serving_item_inputs)
            user_embeddings = tt.compute_all_user_embeddings(serving_user_inputs)
            logger.info(
                "Two-tower transformed: items %s, users %s",
                final_item_emb.shape, user_embeddings.shape,
            )
        except Exception as exc:
            logger.warning("Could not compute two-tower embeddings, using raw: %s", exc)

    # Item domains for domain-filtered retrieval
    item_domains = []
    for iid in all_items:
        rows = items_df[items_df["external_id"] == iid]["domain"]
        item_domains.append(rows.iloc[0] if len(rows) > 0 else "unknown")

    # Build and save FAISS index
    faiss_index = FAISSIndex(
        dimension=final_item_emb.shape[1],
        nlist=config.ann_nlist,
        nprobe=config.ann_nprobe,
    )
    faiss_index.build(
        final_item_emb,
        item_ids=np.arange(num_items),
        item_domains=item_domains,
        version="train_run",
    )
    faiss_index.save(config.index_dir / "faiss")
    logger.info("FAISS index built: %d items, dim=%d", num_items, final_item_emb.shape[1])

    # Save user and item embeddings
    np.save(config.embedding_cache_dir / "user_embeddings.npy", user_embeddings)
    np.save(config.embedding_cache_dir / "final_item_embeddings.npy", final_item_emb)

    # Promote to active directory for the recommendation service
    active_dir = config.artifacts_dir / "active"
    active_dir.mkdir(parents=True, exist_ok=True)
    import shutil
    faiss_src = config.index_dir / "faiss"
    faiss_dst = active_dir / "faiss_index"
    if faiss_dst.exists():
        shutil.rmtree(faiss_dst)
    shutil.copytree(faiss_src, faiss_dst)
    np.save(active_dir / "user_embeddings.npy", user_embeddings)
    np.save(active_dir / "final_item_embeddings.npy", final_item_emb)
    with open(active_dir / "version.txt", "w") as f:
        f.write("train_run")
    logger.info("Active artifacts promoted to %s", active_dir)

    # Step 8: Evaluate
    logger.info("[Step 8] Running evaluation...")
    from ml.evaluation.evaluator import Evaluator

    evaluator = Evaluator(test_df, train_df, user_to_idx, item_to_idx)
    results = evaluator.evaluate_all(config)
    evaluator.print_comparison(results)
    evaluator.save_results(results, config.artifacts_dir / "evaluation_results.json")

    logger.info("=" * 60)
    logger.info("TRAINING PIPELINE COMPLETE")
    logger.info("Artifacts saved to: %s", config.artifacts_dir)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
