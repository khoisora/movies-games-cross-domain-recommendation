"""Text embedding pipeline using Sentence-BERT.

Encodes item text representations into a shared semantic vector space
so movies and games are directly comparable via cosine similarity.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class TextEmbeddingPipeline:
    """Encodes text into dense vectors using a Sentence-BERT model.

    Both movie and game text is encoded with the same model, producing
    embeddings in a shared semantic space.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: Optional[str] = None,
        batch_size: int = 128,
    ) -> None:
        """
        Args:
            model_name: HuggingFace model identifier for SentenceTransformer.
            device: 'cuda', 'mps', or 'cpu'. Auto-detected if None.
            batch_size: Batch size for encoding.
        """
        self.model_name = model_name
        self.batch_size = batch_size

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device

        logger.info("Loading SentenceTransformer '%s' on %s", model_name, device)
        self.model = SentenceTransformer(model_name, device=device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        logger.info("Embedding dimension: %d", self.embedding_dim)

    def encode_batch(
        self,
        texts: list[str],
        show_progress: bool = True,
        normalize: bool = True,
    ) -> np.ndarray:
        """Encode a list of text strings into embeddings.

        Args:
            texts: List of text strings to encode.
            show_progress: Show progress bar during encoding.
            normalize: L2-normalize embeddings (recommended for cosine sim).

        Returns:
            NumPy array of shape (len(texts), embedding_dim).
        """
        logger.info("Encoding %d texts with batch_size=%d", len(texts), self.batch_size)
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
        )
        return embeddings

    def encode_single(self, text: str, normalize: bool = True) -> np.ndarray:
        """Encode a single text string into an embedding vector.

        Args:
            text: Text string to encode.
            normalize: L2-normalize the embedding.

        Returns:
            1D NumPy array of shape (embedding_dim,).
        """
        embedding = self.model.encode(
            [text],
            normalize_embeddings=normalize,
            convert_to_numpy=True,
        )
        return embedding[0]

    @staticmethod
    def save_embeddings(embeddings: np.ndarray, path: Path) -> None:
        """Save embeddings to a NumPy file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, embeddings)
        logger.info("Saved embeddings (%s) to %s", embeddings.shape, path)

    @staticmethod
    def load_embeddings(path: Path) -> np.ndarray:
        """Load embeddings from a NumPy file."""
        path = Path(path)
        embeddings = np.load(path)
        logger.info("Loaded embeddings (%s) from %s", embeddings.shape, path)
        return embeddings


def build_item_text(
    title: str,
    domain: str,
    genres: Optional[str] = None,
    tags: Optional[str] = None,
    description: Optional[str] = None,
    developer: Optional[str] = None,
    publisher: Optional[str] = None,
) -> str:
    """Build a unified text representation for an item.

    This concatenation format ensures consistent encoding for both
    movies and games in the shared embedding space.
    """
    parts = [f"Title: {title}", f"Domain: {domain}"]
    if genres:
        parts.append(f"Genres: {genres}")
    if tags:
        parts.append(f"Tags: {tags}")
    if description:
        # Truncate description to keep text manageable
        parts.append(f"Description: {description[:500]}")
    if developer:
        parts.append(f"Developer/Studio: {developer}")
    if publisher:
        parts.append(f"Publisher: {publisher}")
    return " | ".join(parts)
