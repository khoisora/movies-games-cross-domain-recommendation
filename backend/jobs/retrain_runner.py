"""Model retraining job runner.

Orchestrates retraining of the 6 target recommendation algorithms:
  Single-domain: MF, NCF/NeuMF, LightGCN
  Cross-domain:  CMF, EMCDR, Bi-TGCF

Can be triggered by:
- Cron scheduler
- Manual API call
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class RetrainRunner:
    """Executes the model retraining pipeline for the 6 target algorithms."""

    def __init__(
        self,
        artifacts_dir: Path,
        data_dir: Path,
        min_new_interactions: int = 100,
        validation_threshold: float = 0.01,
        device: str = "cpu",
    ) -> None:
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

            # Step 1: Load data
            logger.info("[Step 1] Loading training data...")
            processed_dir = self.data_dir / "processed"
            train_path = processed_dir / "train.parquet"
            if not train_path.exists():
                train_path = processed_dir / "interactions.parquet"
            if not train_path.exists():
                result["status"] = "skipped"
                result["error"] = "No training data found"
                return result

            train_df = pd.read_parquet(train_path)
            result["steps"].append({"step": "data_load", "status": "ok", "rows": len(train_df)})

            # Step 2: Build ID mappings
            logger.info("[Step 2] Building ID mappings...")
            all_users = sorted(train_df["user_external_id"].unique())
            all_items = sorted(train_df["item_external_id"].unique())
            user_to_idx = {uid: i for i, uid in enumerate(all_users)}
            item_to_idx = {iid: i for i, iid in enumerate(all_items)}
            num_users = len(user_to_idx)
            num_items = len(item_to_idx)
            result["steps"].append({
                "step": "id_mapping", "status": "ok",
                "users": num_users, "items": num_items,
            })

            version_dir = self.artifacts_dir / "versions" / version
            version_dir.mkdir(parents=True, exist_ok=True)

            from ml.config import MLConfig
            config = MLConfig.from_settings()
            config.device = self.device

            # Step 3: Train all 6 algorithms
            logger.info("[Step 3] Training all 6 algorithms...")

            # 3a. MF
            from ml.models.matrix_factorization import MatrixFactorization
            logger.info("Training MF...")
            mf = MatrixFactorization(num_users, num_items, config.mf_embedding_dim, device=self.device)
            mf.fit(train_df, user_to_idx, item_to_idx, epochs=config.mf_epochs, lr=config.mf_lr)
            mf.save(version_dir / "mf")

            # 3b. NCF
            from ml.models.ncf import NCF
            logger.info("Training NCF...")
            ncf = NCF(num_users=num_users, num_items=num_items,
                       gmf_dim=config.ncf_gmf_dim, mlp_dim=config.ncf_mlp_dim,
                       mlp_layers=(128, 64), device=self.device)
            ncf.fit(train_df, user_to_idx, item_to_idx,
                     epochs=config.ncf_epochs, lr=config.ncf_lr,
                     batch_size=1024, num_negatives=config.ncf_num_negatives)
            ncf.save(version_dir / "ncf")

            # 3c. LightGCN
            from ml.models.lightgcn import LightGCN
            logger.info("Training LightGCN...")
            lgcn = LightGCN(num_users=num_users, num_items=num_items,
                             embedding_dim=config.lgcn_embedding_dim,
                             n_layers=config.lgcn_n_layers, device=self.device)
            lgcn.fit(train_df, user_to_idx, item_to_idx,
                      epochs=config.lgcn_epochs, lr=config.lgcn_lr,
                      reg_lambda=config.lgcn_reg_lambda)
            lgcn.save(version_dir / "lightgcn")

            # 3d. CMF
            from ml.models.cmf import CMF
            logger.info("Training CMF...")
            cmf = CMF(num_users=num_users, num_items=num_items,
                       embedding_dim=config.cmf_embedding_dim, device=self.device)
            cmf.fit(train_df, user_to_idx, item_to_idx,
                     epochs=config.cmf_epochs, lr=config.cmf_lr, batch_size=4096)
            cmf.save(version_dir / "cmf")

            # 3e. EMCDR
            from ml.models.emcdr import EMCDR
            logger.info("Training EMCDR...")
            emcdr = EMCDR(num_users=num_users, num_items=num_items,
                           embedding_dim=config.emcdr_embedding_dim, device=self.device)
            emcdr.fit(train_df, user_to_idx, item_to_idx,
                       epochs_mf=config.emcdr_epochs_mf, epochs_map=config.emcdr_epochs_map,
                       lr=config.emcdr_lr, lr_map=config.emcdr_lr_map, batch_size=4096)
            emcdr.save(version_dir / "emcdr")

            # 3f. Bi-TGCF
            from ml.models.bi_tgcf import BiTGCF
            logger.info("Training Bi-TGCF...")
            bt = BiTGCF(num_users=num_users, num_items=num_items,
                         embedding_dim=config.bi_tgcf_embedding_dim,
                         n_layers=config.bi_tgcf_n_layers, device=self.device)
            bt.fit(train_df, user_to_idx, item_to_idx,
                    epochs=config.bi_tgcf_epochs, lr=config.bi_tgcf_lr,
                    reg_lambda=config.lgcn_reg_lambda,
                    align_lambda=config.bi_tgcf_align_lambda)
            bt.save(version_dir / "bi_tgcf")

            result["steps"].append({"step": "train_all", "status": "ok"})

            # Step 4: Save manifest
            manifest = {
                "version": version,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "num_users": num_users,
                "num_items": num_items,
                "num_interactions": len(train_df),
                "algorithms": ["mf", "ncf", "lightgcn", "cmf", "emcdr", "bi_tgcf"],
            }
            with open(version_dir / "manifest.json", "w") as f:
                json.dump(manifest, f, indent=2, default=str)

            # Step 5: Promote
            logger.info("[Step 5] Promoting version to active...")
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
        """Promote a trained version to be the active model."""
        version_dir = self.artifacts_dir / "versions" / version
        if not version_dir.exists():
            logger.error("Version directory not found: %s", version_dir)
            return False

        active_dir = self.artifacts_dir / "active"
        active_dir.mkdir(parents=True, exist_ok=True)

        with open(active_dir / "version.txt", "w") as f:
            f.write(version)

        for name in ["mf", "ncf", "lightgcn", "cmf", "emcdr", "bi_tgcf"]:
            src = version_dir / name
            dst = active_dir / name
            if src.exists():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)

        for name in ["manifest.json"]:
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
