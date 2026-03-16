"""ML-specific configuration and hyperparameters."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from app.config.settings import get_settings


@dataclass
class MLConfig:
    """Consolidated ML configuration derived from app settings."""

    # Device
    device: str = "cpu"
    seed: int = 42

    # Paths
    artifacts_dir: Path = field(default_factory=lambda: Path("artifacts"))
    data_dir: Path = field(default_factory=lambda: Path("data"))

    # Embedding
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384

    # GraphSAGE
    graphsage_hidden_dim: int = 256
    graphsage_out_dim: int = 128
    graphsage_num_layers: int = 2
    graphsage_dropout: float = 0.3
    graphsage_lr: float = 0.001
    graphsage_epochs: int = 50

    # Two-Tower
    two_tower_hidden_dim: int = 256
    two_tower_out_dim: int = 128
    two_tower_lr: float = 0.001
    two_tower_epochs: int = 30
    two_tower_batch_size: int = 512
    two_tower_neg_samples: int = 5

    # ANN
    ann_backend: Literal["faiss", "annoy"] = "faiss"
    ann_nlist: int = 100
    ann_nprobe: int = 10
    ann_top_k: int = 50

    # Matrix Factorization
    mf_embedding_dim: int = 64
    mf_lr: float = 0.01
    mf_epochs: int = 30
    mf_reg_lambda: float = 0.01

    # Collaborative Filtering
    cf_num_neighbors: int = 50
    cf_similarity: Literal["cosine", "pearson"] = "cosine"

    @classmethod
    def from_settings(cls) -> MLConfig:
        """Build MLConfig from application settings."""
        s = get_settings()
        return cls(
            device=s.ml_device,
            seed=s.ml_seed,
            artifacts_dir=s.artifacts_path,
            data_dir=s.data_path,
            embedding_model=s.embedding_model,
            embedding_dim=s.embedding_dim,
            graphsage_hidden_dim=s.graphsage_hidden_dim,
            graphsage_out_dim=s.graphsage_out_dim,
            graphsage_num_layers=s.graphsage_num_layers,
            graphsage_dropout=s.graphsage_dropout,
            graphsage_lr=s.graphsage_lr,
            graphsage_epochs=s.graphsage_epochs,
            two_tower_hidden_dim=s.two_tower_hidden_dim,
            two_tower_out_dim=s.two_tower_out_dim,
            two_tower_lr=s.two_tower_lr,
            two_tower_epochs=s.two_tower_epochs,
            two_tower_batch_size=s.two_tower_batch_size,
            two_tower_neg_samples=s.two_tower_neg_samples,
            ann_backend=s.ann_backend,
            ann_nlist=s.ann_nlist,
            ann_nprobe=s.ann_nprobe,
            ann_top_k=s.ann_top_k,
        )

    @property
    def checkpoint_dir(self) -> Path:
        p = self.artifacts_dir / "checkpoints"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def index_dir(self) -> Path:
        p = self.artifacts_dir / "indexes"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def embedding_cache_dir(self) -> Path:
        p = self.artifacts_dir / "embeddings"
        p.mkdir(parents=True, exist_ok=True)
        return p
