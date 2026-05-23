"""Embedding encoder with support for sentence-transformers and OpenAI."""

from __future__ import annotations

import os
from typing import Protocol

import numpy as np
import structlog

from src.config import EmbeddingConfig

logger = structlog.get_logger(__name__)


class EmbeddingModel(Protocol):
    """Protocol for embedding model implementations."""

    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerModel:
    """Local sentence-transformers embedding model."""

    def __init__(self, model_name: str, normalize: bool = True) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.normalize = normalize
        logger.info("model_loaded", model=model_name, backend="sentence-transformers")

    def encode(self, texts: list[str]) -> np.ndarray:
        embeddings = self.model.encode(
            texts, normalize_embeddings=self.normalize, show_progress_bar=False
        )
        return np.array(embeddings)


class OpenAIEmbeddingModel:
    """OpenAI API embedding model."""

    def __init__(self, model_name: str = "text-embedding-ada-002") -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.model_name = model_name
        logger.info("model_loaded", model=model_name, backend="openai")

    def encode(self, texts: list[str]) -> np.ndarray:
        response = self.client.embeddings.create(input=texts, model=self.model_name)
        embeddings = [item.embedding for item in response.data]
        return np.array(embeddings)


class EmbeddingEncoder:
    """Unified embedding encoder that batches inputs for efficiency."""

    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        config = config or EmbeddingConfig()
        self.batch_size = config.batch_size
        self.dimension = config.dimension

        if config.provider == "openai":
            self._model: EmbeddingModel = OpenAIEmbeddingModel(config.model)
        else:
            self._model = SentenceTransformerModel(config.model, config.normalize)

    def encode(self, text: str) -> np.ndarray:
        """Encode a single text string."""
        return self.encode_batch([text])[0]

    def encode_batch(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch of texts, processing in configurable batch sizes."""
        if not texts:
            return []

        all_embeddings: list[np.ndarray] = []

        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            batch_embeddings = self._model.encode(batch)
            all_embeddings.append(batch_embeddings)

        combined = np.vstack(all_embeddings)
        logger.debug("batch_encoded", total_texts=len(texts), dimension=combined.shape[1])
        return combined.tolist()
