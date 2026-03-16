"""Run training pipeline on synthetic data for benchmarking."""

import argparse
import logging
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config.settings import get_settings
from app.utils.logging import setup_logging
from app.utils.seeds import set_global_seed

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Run training on synthetic data")
    parser.add_argument("--epochs", type=int, default=5, help="Epoch override")
    parser.add_argument("--skip-baselines", action="store_true", help="Skip baseline training")
    parser.add_argument("--skip-graphsage", action="store_true", help="Skip GraphSAGE training")
    parser.add_argument("--skip-two-tower", action="store_true", help="Skip two-tower training")
    
    args = parser.parse_args()
    
    settings = get_settings()
    set_global_seed(settings.ml_seed)
    
    logger.info("=" * 60)
    logger.info("TRAINING PIPELINE START (SYNTHETIC DATA)")
    logger.info("Device: %s | Seed: %d", settings.ml_device, settings.ml_seed)
    logger.info("=" * 60)
    
    t_start = time.time()
    
    # Step 1: Load synthetic processed data
    logger.info("[Step 1] Loading synthetic data...")
    processed_dir = settings.processed_data_path
    
    import pandas as pd
    interactions_df = pd.read_parquet(processed_dir / "interactions.parquet")
    items_df = pd.read_parquet(processed_dir / "items.parquet")
    
    logger.info("Loaded %d interactions, %d items", len(interactions_df), len(items_df))
    
    # Step 2: Split data
    logger.info("[Step 2] Splitting data...")
    from ml.data.data_splitter import temporal_split
    train_df, val_df, test_df = temporal_split(interactions_df)
    logger.info("Split: train=%d, val=%d, test=%d", len(train_df), len(val_df), len(test_df))
    
    # Step 3: Build mappings
    logger.info("[Step 3] Building user/item mappings...")
    # Build user and item external_id mappings
    unique_users = sorted(train_df["user_external_id"].unique())
    unique_items = sorted(train_df["item_external_id"].unique())
    
    user_to_idx = {user_external_id: idx for idx, user_external_id in enumerate(unique_users)}
    item_to_idx = {item_external_id: idx for idx, item_external_id in enumerate(unique_items)}
    num_users = len(user_to_idx)
    num_items = len(item_to_idx)
    
    logger.info("Built mappings: %d users, %d items", num_users, num_items)
    
    # Step 4: Compute text embeddings
    logger.info("[Step 4] Computing text embeddings...")
    from ml.features.text_embeddings import TextEmbeddingPipeline
    text_pipeline = TextEmbeddingPipeline(settings.embedding_model)
    
    # Create ordered item list matching item_to_idx mapping
    ordered_items = [item_external_id for item_external_id in sorted(item_to_idx.keys())]
    item_texts = []
    for item_external_id in ordered_items:
        item_row = items_df[items_df["item_external_id"] == item_external_id]
        if len(item_row) > 0:
            item_texts.append(item_row.iloc[0]["description"] or "")
        else:
            item_texts.append("")
    
    item_embeddings = text_pipeline.encode_batch(item_texts)
    
    # Save embeddings
    from ml.config import MLConfig
    config = MLConfig.from_settings()
    text_pipeline.save_embeddings(item_embeddings, config.embedding_cache_dir / "item_embeddings.npy")
    logger.info("Computed item embeddings: %s", item_embeddings.shape)
    
    # Step 5: Train GraphSAGE (if not skipped)
    if not args.skip_graphsage:
        logger.info("[Step 5] Training GraphSAGE...")
        config.device = settings.ml_device
        
        from ml.graphs.graph_builder import build_interaction_graph
        graph_data = build_interaction_graph(
            train_df, user_to_idx, item_to_idx, item_embeddings, config
        )
        
        from ml.training.graphsage_trainer import GraphSAGETrainer
        gs_trainer = GraphSAGETrainer(config)
        gs_metrics = gs_trainer.train(graph_data, epochs=args.epochs)
        
        # Save enriched embeddings
        enriched = gs_trainer.get_embeddings(graph_data)
        enriched_user = enriched.get("user")
        enriched_item = enriched.get("item")
        
        version_dir = settings.checkpoint_dir / "graphsage"
        version_dir.mkdir(parents=True, exist_ok=True)
        
        gs_trainer.save(version_dir)
        if enriched_user is not None:
            import numpy as np
            np.save(version_dir / "user_embeddings.npy", enriched_user)
        if enriched_item is not None:
            np.save(version_dir / "item_embeddings.npy", enriched_item)
        
        logger.info("GraphSAGE training complete: %s", gs_metrics)
    else:
        logger.info("[Step 5] Skipping GraphSAGE.")
        enriched_user = None
        enriched_item = None
    
    # Step 6: Train two-tower (if not skipped)
    if not args.skip_two_tower:
        logger.info("[Step 6] Training two-tower model...")
        from ml.config import MLConfig
        config = MLConfig.from_settings()
        config.device = settings.ml_device
        
        from ml.training.two_tower_trainer import TwoTowerTrainer
        tt_trainer = TwoTowerTrainer(config)
        
        # Use enriched embeddings if available, otherwise raw
        tt_item_emb = enriched_item if enriched_item is not None else item_embeddings
        tt_user_emb = enriched_user if enriched_user is not None else None
        
        tt_metrics = tt_trainer.train(
            train_df, val_df, user_to_idx, item_to_idx,
            tt_item_emb, tt_user_emb, epochs=args.epochs
        )
        tt_trainer.save(settings.checkpoint_dir / "two_tower")
        
        logger.info("Two-tower training complete: %s", tt_metrics)
    else:
        logger.info("[Step 6] Skipping two-tower.")
    
    # Step 7: Train baselines (if not skipped)
    if not args.skip_baselines:
        logger.info("[Step 7] Training baseline models...")
        from ml.config import MLConfig
        config = MLConfig.from_settings()
        
        # Matrix Factorization
        from ml.models.matrix_factorization import MatrixFactorization
        mf = MatrixFactorization(
            num_users=num_users,
            num_items=num_items,
            embedding_dim=config.mf_embedding_dim,
            lr=config.mf_lr,
            reg_lambda=config.mf_reg_lambda,
            epochs=args.epochs,
            device=settings.ml_device,
        )
        mf.fit(train_df, user_to_idx, item_to_idx)
        mf.save(settings.checkpoint_dir / "matrix_factorization")
        
        # Item CF
        from ml.models.item_cf import ItemBasedCF
        item_cf = ItemBasedCF(
            num_neighbors=config.cf_num_neighbors,
            similarity=config.cf_similarity,
        )
        item_cf.fit(train_df, user_to_idx, item_to_idx)
        item_cf.save(settings.checkpoint_dir / "item_cf")
        
        # User CF
        from ml.models.user_cf import UserBasedCF
        user_cf = UserBasedCF(
            num_neighbors=config.cf_num_neighbors,
            similarity=config.cf_similarity,
        )
        user_cf.fit(train_df, user_to_idx, item_to_idx)
        user_cf.save(settings.checkpoint_dir / "user_cf")
        
        # Popularity
        from ml.models.popularity import PopularityModel
        popularity = PopularityModel()
        popularity.fit(train_df)
        popularity.save(settings.checkpoint_dir / "popularity")
        
        logger.info("Baseline training complete.")
    else:
        logger.info("[Step 7] Skipping baselines.")
    
    # Step 8: Build FAISS index for serving
    logger.info("[Step 8] Building FAISS index and saving serving artifacts...")
    import numpy as np
    from ml.retrieval.ann_index import FAISSIndex
    
    # Compute raw user embeddings from interaction history
    from ml.features.user_features import compute_user_interaction_features
    raw_user_emb = compute_user_interaction_features(
        train_df, user_to_idx, item_to_idx, item_embeddings, num_users
    )
    
    # Determine final embeddings: use two-tower output if available, else raw
    final_item_emb = item_embeddings
    user_embeddings = raw_user_emb
    if not args.skip_two_tower:
        try:
            from ml.training.two_tower_trainer import TwoTowerTrainer
            tt = TwoTowerTrainer(config)
            from ml.models.two_tower import load_two_tower
            tt.model = load_two_tower(settings.checkpoint_dir / "two_tower")
            tt.model = tt.model.to(tt.device)
            final_item_emb = tt.compute_all_item_embeddings(item_embeddings)
            user_embeddings = tt.compute_all_user_embeddings(raw_user_emb)
            logger.info(
                "Two-tower transformed: items %s, users %s",
                final_item_emb.shape, user_embeddings.shape,
            )
        except Exception as exc:
            logger.warning("Could not compute two-tower embeddings, using raw: %s", exc)
    
    # Item domains for domain-filtered retrieval
    item_domains = []
    all_items = list(range(num_items))
    for iid in all_items:
        # Get the item_external_id for this index
        item_external_id = ordered_items[iid]
        # Find the item in items_df
        item_row = items_df[items_df["item_external_id"] == item_external_id]
        if len(item_row) > 0:
            item_domains.append(item_row.iloc[0]["domain"])
        else:
            item_domains.append("unknown")
    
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
        version="synthetic_run",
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
        f.write("synthetic_run")
    logger.info("Active artifacts promoted to %s", active_dir)
    
    # Step 9: Run evaluation
    logger.info("[Step 9] Running evaluation...")
    from ml.evaluation.evaluator import Evaluator
    evaluator = Evaluator(test_df, user_to_idx, item_to_idx, config)
    
    results = evaluator.evaluate_all(
        checkpoint_dir=config.checkpoint_dir,
        index_path=config.index_dir / "faiss",
        user_embeddings_path=config.embedding_cache_dir / "user_embeddings.npy",
        item_embeddings_path=config.embedding_cache_dir / "final_item_embeddings.npy",
    )
    
    evaluator.save_results(config.artifacts_dir / "evaluation_results.json")
    evaluator.print_comparison(results)
    
    elapsed = time.time() - t_start
    logger.info("=" * 60)
    logger.info("TRAINING PIPELINE COMPLETED in %.1fs", elapsed)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
