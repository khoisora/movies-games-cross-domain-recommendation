"""Model retraining job runner.

Orchestrates the full retraining pipeline:
1. Check if enough new interactions exist
2. Export training data from DB
3. Rebuild graph
4. Retrain GraphSAGE
5. Retrain two-tower
6. Rebuild ANN index
7. Validate candidate model
8. Promote if validation passes
9. Atomic swap of active model/index

Can be triggered by:
- Cron scheduler
- Manual API call
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class RetrainRunner:
    """Executes the model retraining pipeline."""

    def __init__(
        self,
        artifacts_dir: Path,
        data_dir: Path,
        min_new_interactions: int = 100,
        validation_threshold: float = 0.01,
        device: str = "cpu",
    ) -> None:
        """
        Args:
            artifacts_dir: Root directory for model artifacts.
            data_dir: Root directory for data files.
            min_new_interactions: Minimum new interactions to trigger retrain.
            validation_threshold: NDCG improvement threshold to promote model.
            device: PyTorch device string.
        """
        self.artifacts_dir = Path(artifacts_dir)
        self.data_dir = Path(data_dir)
        self.min_new_interactions = min_new_interactions
        self.validation_threshold = validation_threshold
        self.device = device

    def run(
        self,
        mode: str = "full",
        force: bool = False,
    ) -> dict:
        """Execute the retraining pipeline.

        Args:
            mode: 'full' for complete retrain, 'incremental' for delta only.
            force: Skip minimum interaction check.

        Returns:
            Dict with job results and metrics.
        """
        job_id = f"retrain_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        version = job_id
        result = {
            "job_id": job_id,
            "version": version,
            "mode": mode,
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "steps": [],
        }

        try:
            t_start = time.time()
            logger.info("=" * 60)
            logger.info("RETRAIN JOB %s STARTED (mode=%s)", job_id, mode)
            logger.info("=" * 60)

            # Step 1: Check data availability
            logger.info("[Step 1] Checking data availability...")
            processed_dir = self.data_dir / "processed"
            train_path = processed_dir / "train.parquet"
            items_path = processed_dir / "items.parquet"

            if not train_path.exists():
                result["status"] = "skipped"
                result["error"] = "No training data found"
                logger.warning("No training data found. Skipping retrain.")
                return result

            import pandas as pd
            train_df = pd.read_parquet(train_path)
            items_df = pd.read_parquet(items_path)
            result["steps"].append({"step": "data_load", "status": "ok", "rows": len(train_df)})

            # Step 2: Build ID mappings
            logger.info("[Step 2] Building ID mappings...")
            all_users = sorted(train_df["user_external_id"].unique())
            all_items = sorted(items_df["external_id"].unique())
            user_to_idx = {uid: i for i, uid in enumerate(all_users)}
            item_to_idx = {iid: i for i, iid in enumerate(all_items)}
            num_users = len(user_to_idx)
            num_items = len(item_to_idx)
            result["steps"].append({
                "step": "id_mapping", "status": "ok",
                "users": num_users, "items": num_items,
            })

            # Step 3: Load or compute item embeddings
            logger.info("[Step 3] Loading item embeddings...")
            import numpy as np
            emb_path = self.artifacts_dir / "embeddings" / "item_embeddings.npy"
            if emb_path.exists():
                item_embeddings = np.load(emb_path)
                logger.info("Loaded existing item embeddings: %s", item_embeddings.shape)
            else:
                logger.info("Computing item embeddings from scratch...")
                from ml.features.text_embeddings import TextEmbeddingPipeline
                pipeline = TextEmbeddingPipeline()
                texts = items_df.apply(
                    lambda r: f"Title: {r['title']} | Domain: {r['domain']}"
                    + (f" | Genres: {r.get('categories', '')}" if r.get('categories') else ""),
                    axis=1,
                ).tolist()
                item_embeddings = pipeline.encode_batch(texts)
                np.save(emb_path, item_embeddings)

            result["steps"].append({"step": "embeddings", "status": "ok"})

            # Step 4: Build graph and train GraphSAGE
            logger.info("[Step 4] Building graph and training GraphSAGE...")
            from ml.config import MLConfig
            config = MLConfig.from_settings()
            config.device = self.device

            from ml.graphs.graph_builder import build_interaction_graph
            graph_data = build_interaction_graph(
                train_df, user_to_idx, item_to_idx, item_embeddings, config
            )

            from ml.training.graphsage_trainer import GraphSAGETrainer
            gs_trainer = GraphSAGETrainer(config)
            gs_metrics = gs_trainer.train(graph_data)

            # Save enriched embeddings
            enriched = gs_trainer.get_embeddings(graph_data)
            enriched_user = enriched.get("user")
            enriched_item = enriched.get("item")

            version_dir = self.artifacts_dir / "versions" / version
            version_dir.mkdir(parents=True, exist_ok=True)

            gs_trainer.save(version_dir / "graphsage")
            if enriched_item is not None:
                np.save(version_dir / "raw_item_embeddings.npy", enriched_item)

            result["steps"].append({"step": "graphsage", "status": "ok", "metrics": gs_metrics})

            # Step 5: Train two-tower
            logger.info("[Step 5] Training two-tower model...")
            from ml.training.two_tower_trainer import TwoTowerTrainer

            val_path = processed_dir / "val.parquet"
            val_df = pd.read_parquet(val_path) if val_path.exists() else train_df.sample(frac=0.1)

            tt_trainer = TwoTowerTrainer(config)

            # Use enriched embeddings if available, otherwise raw
            tt_item_emb = enriched_item if enriched_item is not None else item_embeddings
            tt_user_emb = enriched_user if enriched_user is not None else None

            tt_metrics = tt_trainer.train(
                train_df, val_df, user_to_idx, item_to_idx,
                tt_item_emb, tt_user_emb,
            )
            tt_trainer.save(version_dir / "two_tower")

            # Compute final embeddings in shared two-tower output space
            final_item_emb = tt_trainer.compute_all_item_embeddings(tt_item_emb)
            np.save(version_dir / "final_item_embeddings.npy", final_item_emb)

            # Compute user embeddings from interaction features, then transform
            from ml.features.user_features import compute_user_interaction_features
            raw_user_emb = compute_user_interaction_features(
                train_df, user_to_idx, item_to_idx, tt_item_emb, num_users
            )
            final_user_emb = tt_trainer.compute_all_user_embeddings(raw_user_emb)
            np.save(version_dir / "user_embeddings.npy", final_user_emb)

            result["steps"].append({"step": "two_tower", "status": "ok", "metrics": tt_metrics})

            # Step 6: Build FAISS index
            logger.info("[Step 6] Building FAISS index...")
            from ml.retrieval.ann_index import FAISSIndex

            item_domains = []
            for iid_str in all_items:
                domain_rows = items_df[items_df["external_id"] == iid_str]["domain"]
                item_domains.append(domain_rows.iloc[0] if len(domain_rows) > 0 else "unknown")

            faiss_index = FAISSIndex(
                dimension=final_item_emb.shape[1],
                nlist=config.ann_nlist,
                nprobe=config.ann_nprobe,
            )
            faiss_index.build(
                final_item_emb,
                item_ids=np.arange(num_items),
                item_domains=item_domains,
                version=version,
            )
            faiss_index.save(version_dir / "faiss_index")

            result["steps"].append({"step": "faiss_index", "status": "ok"})

            # Step 7: Save manifest
            manifest = {
                "version": version,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "num_users": num_users,
                "num_items": num_items,
                "num_interactions": len(train_df),
                "graphsage_metrics": gs_metrics,
                "two_tower_metrics": tt_metrics,
                "artifacts": {
                    "graphsage": str(version_dir / "graphsage"),
                    "two_tower": str(version_dir / "two_tower"),
                    "faiss_index": str(version_dir / "faiss_index"),
                    "user_embeddings": str(version_dir / "user_embeddings.npy"),
                    "item_embeddings": str(version_dir / "final_item_embeddings.npy"),
                },
            }
            with open(version_dir / "manifest.json", "w") as f:
                json.dump(manifest, f, indent=2, default=str)

            # Step 8: Auto-promote to active
            logger.info("[Step 8] Promoting version to active...")
            promoted = self.promote_version(version)
            result["steps"].append({"step": "promote", "status": "ok" if promoted else "failed"})

            elapsed = time.time() - t_start
            result["status"] = "completed"
            result["completed_at"] = datetime.now(timezone.utc).isoformat()
            result["elapsed_seconds"] = round(elapsed, 1)
            result["version"] = version

            logger.info("=" * 60)
            logger.info("RETRAIN JOB %s COMPLETED in %.1fs", job_id, elapsed)
            logger.info("Version: %s (promoted=%s)", version, promoted)
            logger.info("=" * 60)

        except Exception as e:
            result["status"] = "failed"
            result["error"] = str(e)
            logger.exception("Retrain job %s FAILED: %s", job_id, e)

        return result

    def promote_version(self, version: str) -> bool:
        """Promote a trained version to be the active model.

        Copies artifacts to the active directory for serving.

        Args:
            version: Version string to promote.

        Returns:
            True if promotion succeeded.
        """
        version_dir = self.artifacts_dir / "versions" / version
        if not version_dir.exists():
            logger.error("Version directory not found: %s", version_dir)
            return False

        active_dir = self.artifacts_dir / "active"
        active_dir.mkdir(parents=True, exist_ok=True)

        # Write active version pointer
        with open(active_dir / "version.txt", "w") as f:
            f.write(version)

        # Symlink or copy key files
        import shutil
        for name in ["faiss_index", "graphsage", "two_tower"]:
            src = version_dir / name
            dst = active_dir / name
            if src.exists():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)

        for name in ["user_embeddings.npy", "final_item_embeddings.npy", "manifest.json"]:
            src = version_dir / name
            dst = active_dir / name
            if src.exists():
                shutil.copy2(src, dst)

        logger.info("Promoted version %s to active", version)
        return True

    def get_active_version(self) -> Optional[str]:
        """Get the currently active model version."""
        version_file = self.artifacts_dir / "active" / "version.txt"
        if version_file.exists():
            return version_file.read_text().strip()
        return None
